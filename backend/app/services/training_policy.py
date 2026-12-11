"""Backend policy shared by admission and workers; history remains immutable."""
import re

from backend.app.core.application_error import ApplicationError

# Admin decision 11/12/2026: only Kaggle CPU trains reliably today. Kaggle GPU notebooks
# wait in Kaggle's queue and Local jobs wait for node memory, so NEW runs may not ask for
# either. Runs already admitted are not touched. Reopen by setting a lock to False here
# and GPU_TRAINING_LOCKED in frontend/src/trainingConfiguration.js, in one release.
GPU_TRAINING_LOCKED = True
LOCAL_TRAINING_LOCKED = True
GPU_LOCKED_REASON = "Kaggle GPU training is temporarily disabled. LSTM and GRU train on a Kaggle CPU."
LOCAL_LOCKED_REASON = "Local training is temporarily disabled. Models train on Kaggle CPU."


def require_unlocked(configuration):
    """Refuse a new run that asks for a locked training option."""
    if LOCAL_TRAINING_LOCKED and configuration.get("training_backend", "kaggle") == "local":
        raise ApplicationError("local_training_locked", LOCAL_LOCKED_REASON, 409)
    if GPU_TRAINING_LOCKED and configuration.get("neural_accelerator") == "gpu":
        raise ApplicationError("gpu_training_locked", GPU_LOCKED_REASON, 409)


def allowed_accelerator(value):
    """Hardware a system-built run (retry, automatic retrain) may ask for."""
    return "cpu" if GPU_TRAINING_LOCKED else value


def cloud_configuration(configuration):
    backend = configuration.get("training_backend", "kaggle")
    if backend not in {"kaggle", "local"}:
        raise ApplicationError("training_backend_invalid", "Choose Kaggle or Local training.", 422)
    if backend != "kaggle" and (configuration.get("trigger_source") == "feature_drift"
                                or configuration.get("retrain_source_model_id")):
        raise ApplicationError("retrain_requires_kaggle", "Retraining always runs on Kaggle.", 422)
    return {**configuration, "training_backend": backend}


def local_ready(settings):
    return bool(getattr(settings, "training_control_enabled", False) and getattr(settings, "local_training_enabled", False)
                and re.fullmatch(r"[a-zA-Z0-9./:_-]+@sha256:[a-f0-9]{64}", settings.local_training_image)
                and 512 <= settings.local_training_memory_mib <= 6144
                and 1 <= settings.local_training_cpu <= 2
                and settings.local_training_reserve_mib >= 1024
                and 60 <= settings.local_training_deadline_seconds <= 86400)


def require_backend(settings, configuration):
    backend = cloud_configuration(configuration)["training_backend"]
    ready = local_ready(settings) if backend == "local" else settings.training_control_enabled and settings.cloud_training_enabled
    if not ready:
        raise ApplicationError("local_training_not_ready" if backend == "local" else "cloud_training_not_ready",
                               f"{backend.title()} training is not configured on this system.", 503)
    return backend
