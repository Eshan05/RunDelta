"""Named fitted state for the two numeric classifiers used by the CPU controls."""

from numpy import ndarray

from .fingerprint import fingerprint


def node_fields(nodes):
    # Structured records may contain padding bytes; hash their named values instead.
    return {name: nodes[name] for name in nodes.dtype.names}


def fitted_fingerprint(model):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.utils.validation import check_is_fitted

    if type(model) not in (RandomForestClassifier, HistGradientBoostingClassifier):
        raise ValueError("This fitted-state control only supports random forest and histogram boosting")
    check_is_fitted(model)
    if not isinstance(model.classes_, ndarray) or model.classes_.dtype.hasobject:
        raise ValueError("This fitted-state control requires single-output, non-object class labels")
    state = {"type": type(model).__name__, "classes": model.classes_, "n_features": model.n_features_in_}
    if type(model) is RandomForestClassifier:
        state["trees"] = [
            {"nodes": node_fields(tree.tree_.__getstate__()["nodes"]), "values": tree.tree_.value}
            for tree in model.estimators_
        ]
    else:
        if model.is_categorical_ is not None and model.is_categorical_.any():
            raise ValueError("This fitted-state control only supports numeric histogram boosting")
        state.update(
            baseline=model._baseline_prediction,
            bins=model._bin_mapper.bin_thresholds_,
            loss=type(model._loss).__name__,
            stages=[[node_fields(tree.nodes) for tree in stage] for stage in model._predictors],
        )
    return fingerprint(state)
