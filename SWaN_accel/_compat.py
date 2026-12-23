"""Loading the shipped model under scikit-learn newer than 0.23.2.

The pickled ``CalibratedClassifierCV`` was fitted with scikit-learn 0.23.2.
It still unpickles under every later release, and the fitted numbers are
untouched, but scikit-learn twice renamed attributes on the calibration
internals, so ``predict_proba`` raises ``AttributeError``:

    1.1  ``_CalibratedClassifier.calibrators_`` -> ``.calibrators``
    1.3  ``base_estimator``                     -> ``estimator``

``load_model`` restores the names.  Predictions are then bitwise identical to
scikit-learn 0.23.2; this has been verified on 902 feature vectors spanning
the range the real features take, for 1.0.2, 1.1.3, 1.2.2, 1.3.2, 1.4.2,
1.5.2, 1.6.1, 1.7.2, 1.8.0 and 1.9.0.

scikit-learn 1.10 is a different matter and is refused.  There,
``_CLASSIFIER_RESPONSE_METHODS`` became ``("predict_proba",
"decision_function")``, so the calibrators are fed logits derived from
``predict_proba`` rather than the ``decision_function`` scores they were
fitted on.  The model loads and runs but returns wrong probabilities: on the
same 902 vectors the predicted label changes for 578 of them.  That is a
silent failure, so it is turned into a loud one.
"""
import pickle

MAX_SKLEARN_EXCLUSIVE = (1, 10)


def _sklearn_version():
    import sklearn
    parts = []
    for piece in sklearn.__version__.split(".")[:2]:
        digits = "".join(c for c in piece if c.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return tuple(parts)


def _repair_calibration(clf):
    """Restore the attribute names scikit-learn renamed.  No fitted value is
    changed; only names are added alongside the originals."""
    members = getattr(clf, "calibrated_classifiers_", None)
    if members is None:
        return clf
    for member in members:
        held = vars(member)
        if "calibrators" not in held and "calibrators_" in held:
            member.calibrators = held["calibrators_"]
        if "estimator" not in held and "base_estimator" in held:
            member.estimator = held["base_estimator"]
    held = vars(clf)
    if "estimator" not in held and "base_estimator" in held:
        clf.estimator = held["base_estimator"]
    if not hasattr(clf, "ensemble"):
        clf.ensemble = True
    return clf


def load_model(fileobj):
    """Unpickle the classifier and make it usable on this scikit-learn."""
    version = _sklearn_version()
    if version >= MAX_SKLEARN_EXCLUSIVE:
        import sklearn
        raise RuntimeError(
            "SWaN's model was fitted with scikit-learn 0.23.2 and cannot be "
            "used with scikit-learn %s. From 1.10 the calibrators are fed "
            "predict_proba-derived logits instead of the decision_function "
            "scores they were fitted on, which changes the predictions "
            "without raising an error. Install scikit-learn<1.10."
            % sklearn.__version__)
    return _repair_calibration(pickle.load(fileobj))


def load_scaler(fileobj):
    """Unpickle the StandardScaler.  It needs no repair on any version tested,
    but it is loaded through here so both artifacts share one entry point."""
    return pickle.load(fileobj)
