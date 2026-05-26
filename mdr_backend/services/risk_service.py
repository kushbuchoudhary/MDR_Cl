"""
services/risk_service.py — ML risk prediction service.
Singleton wrapper around RiskMLModel to avoid reloading the model on every call.
"""

import logging
import os

from config import get_config

logger = logging.getLogger(__name__)

_model_instance = None


def _get_model():
    """Return (or initialise) the singleton RiskMLModel."""
    global _model_instance
    if _model_instance is None:
        try:
            from models.ml_model import RiskMLModel
            cfg = get_config()
            _model_instance = RiskMLModel(model_dir=cfg.MODEL_DIR)
            _model_instance.load()
            logger.info("RiskMLModel initialised.")
        except Exception as exc:
            logger.error("RiskMLModel init error: %s", exc)
    return _model_instance


def predict_risk(features: dict) -> dict:
    """
    Predict infection risk for a contact event.

    Parameters
    ----------
    features : dict with keys:
        contact_duration_seconds, distance_meters, mask_status,
        zone_multiplier, mdr_patient_present, repeated_contact_count,
        same_room_duration, ventilation_score

    Returns
    -------
    {"risk_score": float, "risk_level": str, "shap_reasons": list}
    """
    try:
        model = _get_model()
        if model is None:
            return {"risk_score": 0.0, "risk_level": "Unknown", "shap_reasons": []}
        return model.predict(features)
    except Exception as exc:
        logger.error("predict_risk error: %s", exc)
        return {"risk_score": 0.0, "risk_level": "Unknown", "shap_reasons": []}


def retrain_model(df=None, use_real_data: bool = True, dataset_path: str = None) -> dict:
    """
    Retrain the ML model.
    Priority: explicit DataFrame > CSV dataset_path > MongoDB contacts.
    Falls back to synthetic data only if no usable dataset is available.
    """
    try:
        model = _get_model()
        if model is None:
            return {}

        training_meta = {}
        if df is None and dataset_path:
            from services.threshold_service import get_effective_thresholds
            from services.training_data_service import load_dataset_from_csv

            thresholds = get_effective_thresholds()
            df, training_meta = load_dataset_from_csv(
                dataset_path,
                label_threshold=float(thresholds.get("high_risk_score", 0.61)),
            )
            if df is not None:
                logger.info(
                    "Training on CSV dataset (%d rows, positive rate %.1f%%)",
                    training_meta.get("n_samples", 0),
                    100 * float(training_meta.get("positive_rate", 0)),
                )
            else:
                logger.warning(
                    "CSV training unavailable: %s — trying MongoDB or synthetic fallback.",
                    training_meta.get("reason", "unknown"),
                )

        if df is None and use_real_data:
            from services.threshold_service import get_effective_thresholds
            from services.training_data_service import build_training_dataset

            thresholds = get_effective_thresholds()
            df, training_meta = build_training_dataset(
                label_threshold=float(thresholds.get("high_risk_score", 0.61)),
            )
            if df is not None:
                logger.info(
                    "Training on %d real contact events (positive rate %.1f%%)",
                    training_meta.get("n_samples", 0),
                    100 * float(training_meta.get("positive_rate", 0)),
                )
            elif not dataset_path:
                logger.warning(
                    "Real-data training unavailable: %s — using synthetic fallback.",
                    training_meta.get("reason", "unknown"),
                )

        metrics = model.train(df)
        if metrics and training_meta:
            metrics["training_source"] = training_meta.get("source", "unknown")
            metrics["positive_rate"] = training_meta.get("positive_rate", 0)
            if training_meta.get("reason"):
                metrics["training_note"] = training_meta["reason"]
        logger.info("Model retrained. Metrics: %s", metrics)
        return metrics
    except Exception as exc:
        logger.error("retrain_model error: %s", exc)
        return {}


def get_model_metrics() -> dict:
    """Return the last recorded training metrics."""
    try:
        model = _get_model()
        if not model:
            return {"status": "unavailable"}

        metrics = dict(model.metrics or {})
        vals = [
            float(metrics.get("accuracy", 0.0) or 0.0),
            float(metrics.get("precision", 0.0) or 0.0),
            float(metrics.get("recall", 0.0) or 0.0),
            float(metrics.get("f1_score", 0.0) or 0.0),
            float(metrics.get("roc_auc", 0.0) or 0.0),
        ]
        # Flag implausible perfect score sets so UI can avoid misleading clinicians.
        perfectish = all(v >= 0.999 for v in vals if v > 0)
        if perfectish:
            metrics["quality_warning"] = "Metrics look artificially perfect; hold out validation required."
            metrics["is_clinically_reliable"] = False
        else:
            metrics["is_clinically_reliable"] = True
        return metrics
    except Exception as exc:
        logger.error("get_model_metrics error: %s", exc)
        return {}
