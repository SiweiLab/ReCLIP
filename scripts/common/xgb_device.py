"""XGBoost execution settings shared by the task pipelines."""


def xgb_device_params(use_gpu: bool) -> dict:
    """Select histogram training without changing the classifier hyperparameters."""
    import xgboost

    if int(xgboost.__version__.split(".", 1)[0]) >= 2:
        return {"tree_method": "hist", "device": "cuda" if use_gpu else "cpu"}
    if use_gpu:
        return {"tree_method": "gpu_hist", "predictor": "gpu_predictor"}
    return {"tree_method": "hist"}
