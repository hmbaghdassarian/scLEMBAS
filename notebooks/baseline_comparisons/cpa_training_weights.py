"""Use training-only CPA perturbation weights without changing the input AnnData.

For the supplied CPA implementation and explicit train_indices. The wrapper
changes only the drug_weights argument used to construct CPATrainingPlan. It
retains CPA's original train method, registered classes, minibatches, optimizer
configuration, callbacks and save behavior. The temporary constructor override
is restored when the train call returns or raises. Use sequential train calls
within each Python process, as in the supplied fold loops.
"""
from unittest.mock import patch


def train_cpa_with_train_only_weights(model, **train_kwargs):
    """Call the existing model.train, replacing only its perturbation weights.

    Replace ``model.train(...)`` with this function and pass ``model`` as the
    first argument. Keep every original keyword argument. The return value is
    exactly the return value of the original model.train call.
    """
    import cpa._model as cpa_model

    native_train = model.train
    train_function = getattr(native_train, "__func__", native_train)
    original_plan = cpa_model.CPATrainingPlan
    if (getattr(train_function, "__globals__", {}).get("CPATrainingPlan") is not original_plan
            or "CPATrainingPlan" not in getattr(getattr(train_function, "__code__", None), "co_names", ())):
        raise RuntimeError("Unsupported CPA.train implementation; the expected training-plan constructor was not found.")

    if model.train_indices is None:
        raise ValueError("Explicit CPA train_indices are required; do not infer an automatic split here.")
    train_indices = list(model.train_indices)
    if (not train_indices or len(set(train_indices)) != len(train_indices)
            or any(i < 0 or i >= model.adata.n_obs for i in train_indices)):
        raise ValueError("CPA train_indices must be nonempty, unique and within the AnnData rows.")

    perturbation_key = cpa_model.CPA_REGISTRY_KEYS.PERTURBATION_KEY
    categories = list(model.adata_manager.registry["field_registries"][perturbation_key]
                      ["state_registry"]["categorical_mapping"])
    train_labels = model.adata.obs.iloc[train_indices][perturbation_key]
    if train_labels.isna().any():
        raise ValueError("Missing perturbation labels in training cells.")
    counts = train_labels.value_counts()
    missing = [category for category in categories if counts.get(category, 0) == 0]
    if missing:
        raise ValueError("Registered perturbations absent from training: {}".format(missing))

    # Use the EXACT class order already registered by CPA. No setup_anndata,
    # input subsetting, category recoding or index changes are performed.
    weights = [float(len(train_labels) / int(counts[category]) - 1.0)
               for category in categories]
    plan_calls = 0

    def make_training_plan(*args, **kwargs):
        nonlocal plan_calls
        plan_calls += 1
        if plan_calls != 1:
            raise RuntimeError("Unexpected multiple training-plan constructions in one CPA.train call.")
        kwargs["drug_weights"] = weights.copy()
        return original_plan(*args, **kwargs)

    with patch.object(cpa_model, "CPATrainingPlan", make_training_plan):
        result = native_train(**train_kwargs)
    if plan_calls != 1:
        raise RuntimeError("CPA did not construct its expected training plan.")
    return result
