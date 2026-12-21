import pickle, datetime, warnings
from fractions import Fraction

import pandas as pd
import numpy as np
from scipy import signal

from SWaN_accel import config
from SWaN_accel import utils
from SWaN_accel import feature_set

pd.options.mode.chained_assignment = None  # default='warn'


col = ["HEADER_TIME_STAMP", "X_ACCELERATION_METERS_PER_SECOND_SQUARED",
       "Y_ACCELERATION_METERS_PER_SECOND_SQUARED", "Z_ACCELERATION_METERS_PER_SECOND_SQUARED"]

TIME_COL = col[0]
AXIS_COLS = col[1:]

GRAVITY_MS2 = 9.80665

# The shipped StandardScalar was fit on data in units of gravity: its mean for
# SMV_ENERGY_SUM is 30.17, i.e. 30 one-second sub-windows x (1 g)^2.  Despite
# the "METERS_PER_SECOND_SQUARED" column names, feeding the model m/s^2 scales
# every energy feature by 9.80665^2 ~ 96 and every spectral power feature by
# 9.80665, which silently destroys the predictions.
G_MEDIAN_SVM_MAX = 3.0


def get_axes(tdf):
    """Return the three acceleration axes as a float64 array.

    Columns are matched by name when the standard names are present, and fall
    back to "every column that is not the timestamp" otherwise.  The previous
    implementation always took ``tdf.values[:, 1:]``, so any extra column in the
    caller's frame was silently fed to the model as a fourth axis.
    """
    if all(c in tdf.columns for c in AXIS_COLS):
        return utils.as_float64(tdf[AXIS_COLS].values)
    other = [c for c in tdf.columns if c != TIME_COL]
    if len(other) != 3:
        raise ValueError(
            "Expected 3 acceleration columns (named %s, or any 3 columns "
            "besides %s); got %d: %s" % (AXIS_COLS, TIME_COL, len(other), other))
    return utils.as_float64(tdf[other].values)


def median_svm(df, max_rows=100000):
    """Median signal vector magnitude, used to tell g from m/s^2."""
    X = get_axes(df.head(max_rows))
    X = X[np.isfinite(X).all(axis=1)]
    if X.shape[0] == 0:
        return np.nan
    return float(np.median(np.linalg.norm(X, ord=2, axis=1)))


def check_units(df, units=None, verbose=True):
    """Verify, and if needed convert, the acceleration units to gravity (g).

    ``units`` may be ``"g"``, ``"m/s2"``, or ``None`` to detect from the data.
    Returns ``(df, units_in)``.
    """
    svm = median_svm(df)
    detected = 'm/s2' if (np.isfinite(svm) and svm > G_MEDIAN_SVM_MAX) else 'g'

    if units is None:
        units = detected
        if verbose:
            print("Detected acceleration units: %s (median SVM = %.3f)" % (units, svm))
    elif units not in ('g', 'm/s2'):
        raise ValueError("units must be one of 'g', 'm/s2' or None; got %r" % (units,))
    elif units != detected:
        warnings.warn(
            "units was given as %r but the median signal vector magnitude is "
            "%.3f, which looks like %r. SWaN's model expects g." %
            (units, svm, detected))

    if units == 'm/s2':
        df = df.copy()
        for c in [c for c in df.columns if c != TIME_COL]:
            df[c] = df[c] / GRAVITY_MS2
    return df, units


def resample_to(df, sampling_rate, target_rate=config.samplingRate):
    """Polyphase-resample the acceleration to ``target_rate`` Hz.

    The model and the StandardScalar were fit on 80 Hz data.  ``*_TOTPOW`` and
    ``*_DOMFREQ_POWER`` come from ``scipy.signal.spectrogram`` with
    ``nperseg = len(window)`` and ``scaling='density'``, so their scale depends
    on the sampling rate; the paper resamples every input to 80 Hz for exactly
    this reason.
    """
    if sampling_rate == target_rate:
        return df, target_rate

    # resample_poly treats the input as a uniform grid and the timestamps are
    # regenerated from the first one, so a gap would silently shift everything
    # after it.  Refuse rather than mislabel.
    t = df[TIME_COL]
    if len(t.index) > 1:
        step = np.diff(t.values).astype('timedelta64[ns]').astype(np.float64) / 1e9
        expected = 1.0 / float(sampling_rate)
        if np.nanmax(step) > 2 * expected:
            raise ValueError(
                "Cannot resample: the timestamps have a gap of %.3f s, more "
                "than twice the %.4f s sample period. Resample each "
                "uninterrupted block separately, or pass resample=False."
                % (float(np.nanmax(step)), expected))

    axes = [c for c in df.columns if c != TIME_COL]
    frac = Fraction(int(target_rate), int(sampling_rate)).limit_denominator()
    X = signal.resample_poly(utils.as_float64(df[axes].values),
                             up=frac.numerator, down=frac.denominator, axis=0)

    out = pd.DataFrame(X, columns=axes)
    start = df[TIME_COL].iloc[0]
    out[TIME_COL] = start + pd.to_timedelta(np.arange(X.shape[0]) / float(target_rate), unit='s')
    return out[[TIME_COL] + axes], target_rate


def get_feature_sleep(tdf, sampling):
    return feature_set.compute_extra_features(get_axes(tdf), sampling)


def estimate_nonwear(df=None, sampling_rate=None, units=None, resample=True,
                     verbose=True):
    """Window-level wear / sleep / non-wear probabilities for raw accelerometry.

    Parameters
    ----------
    df : DataFrame with a ``HEADER_TIME_STAMP`` column and three acceleration
        columns.
    sampling_rate : samples per second of ``df``.
    units : ``"g"``, ``"m/s2"`` or ``None`` to detect.  Converted to g.
    resample : resample to 80 Hz when ``sampling_rate`` differs.  A no-op at
        80 Hz.
    """
    if df is None or sampling_rate is None:
        raise ValueError("Both 'df' and 'sampling_rate' are required.")
    if TIME_COL not in df.columns:
        raise ValueError("'df' must have a %s column." % TIME_COL)
    if len(df.index) == 0:
        if verbose:
            print("No data supplied.")
        return None

    try:
        import importlib.resources as pkg_resources
    except ImportError:
        # Try backported to PY<37 `importlib_resources`.
        import importlib_resources as pkg_resources

    trainedModel = pickle.load(pkg_resources.open_binary(__package__, config.modelPath))
    standardScalar = pickle.load(pkg_resources.open_binary(__package__, config.scalePath))

    df, _ = check_units(df, units=units, verbose=verbose)

    if sampling_rate != config.samplingRate:
        if resample:
            if verbose:
                print("Resampling from %s Hz to %s Hz." % (sampling_rate, config.samplingRate))
            df, sampling_rate = resample_to(df, sampling_rate)
        else:
            warnings.warn(
                "sampling_rate is %s Hz but the model was trained at %s Hz; the "
                "spectral features are not comparable. Use resample=True." %
                (sampling_rate, config.samplingRate))

    time_grouper = pd.Grouper(key=TIME_COL, freq='30s')
    grouped_df = df.groupby(time_grouper)

    if verbose:
        print("Computing features...")
    frames = []
    for name, group in grouped_df:
        # require a (nearly) full window: a short window changes nperseg, and so
        # the frequency grid and the scale of every spectral feature
        if len(group) > sampling_rate * config.winSize * config.min_window_fraction:
            op = get_feature_sleep(group, sampling_rate)
            op[TIME_COL] = name
            frames.append(op)

    if not frames:
        if verbose:
            print("No complete 30-second window found. So not moving to prediction.")
        return None

    feature_df = pd.concat(frames, ignore_index=True)
    final_feature_df = feature_df.dropna(how='any', axis=0, inplace=False)
    if final_feature_df.empty:
        if verbose:
            print("No feature row computed or remaining after dropping zero rows. "
                  "So not moving to prediction.")
        return None

    final_feature_df.rename(columns={TIME_COL: 'START_TIME'}, inplace=True)
    final_feature_df[TIME_COL] = final_feature_df['START_TIME']
    final_feature_df['STOP_TIME'] = final_feature_df['START_TIME'] + pd.Timedelta(seconds=config.winSize)

    if verbose:
        print(datetime.datetime.now().strftime("%H:%M:%S") + " Performing window-level classification...")
    subfdata = final_feature_df[config.feature_lis]
    sfdata = standardScalar.transform(subfdata)
    prediction_prob = trainedModel.predict_proba(sfdata)
    final_feature_df["PREDICTED"] = np.argmax(prediction_prob, axis=1).reshape((-1, 1))
    final_feature_df['PROB_WEAR'] = prediction_prob[:, 0]
    final_feature_df['PROB_SLEEP'] = prediction_prob[:, 1]
    final_feature_df['PROB_NWEAR'] = prediction_prob[:, 2]
    return final_feature_df


def main(df=None, file_path=None, sampling_rate=None, **kwargs):
    if (df is None) or (file_path is None) or (sampling_rate is None):
        print("One or all input arguments missing.")
        return

    final_feature_df = estimate_nonwear(df=df, sampling_rate=sampling_rate, **kwargs)
    if final_feature_df is None:
        return

    final_feature_df.to_csv(file_path, index=False, float_format="%.3f", compression='infer')
    print("Created prediction file:" + file_path)
    return
