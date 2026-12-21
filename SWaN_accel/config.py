# length of a classification window, in seconds
winSize = 30

# sampling rate the model and the StandardScalar were fit at; input at any
# other rate is resampled to this before features are computed, because the
# spectral features are not scale-free in the sampling rate
samplingRate = 80

# smallest fraction of a full window that is still classified.  Short windows
# change `nperseg` in the spectrogram, and so the frequency grid and the scale
# of every spectral feature; 0.5 is the long-standing default.
min_window_fraction = 0.5

scalePath = 'StandardScalar_all_data.sav'
modelPath = 'LogisticRegression_all_data_F1score_0.70.sav'

timeString = 'HEADER_TIME_STAMP'

# feature_lis = ['X_DOMFREQ','Y_DOMFREQ','Z_DOMFREQ', 'X_DOMFREQ_POWER','Y_DOMFREQ_POWER','Z_DOMFREQ_POWER',
#                'X_TOTPOW','Y_TOTPOW','Z_TOTPOW', 'ORI_VAR_SUM',	'ORI_X_MEDIAN','ORI_Y_MEDIAN','ORI_Z_MEDIAN',
#                'SMV_ENERGY_SUM','SMV_ENERGY_VAR']

feature_lis = ['SMV_ENERGY_SUM','SMV_ENERGY_VAR', 'ORI_VAR_SUM', 'X_DOMFREQ','Y_DOMFREQ','Z_DOMFREQ','X_DOMFREQ_POWER',
               'Y_DOMFREQ_POWER','Z_DOMFREQ_POWER','X_TOTPOW','Y_TOTPOW','Z_TOTPOW']

MHEALTH_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"