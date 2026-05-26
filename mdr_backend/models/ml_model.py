"""
models/ml_model.py — Machine learning risk prediction model wrapper.
Automatically uses XGBoost if installed, otherwise Random Forest.
Handles training, prediction, SHAP explanations, and model persistence.
"""

import logging
import os
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ── Feature columns (must match risk_service.py) ─────────────────────────────
FEATURE_COLS = [
    "contact_duration_seconds",
    "distance_meters",
    "mask_status",
    "zone_multiplier",
    "mdr_patient_present",
    "repeated_contact_count",
    "same_room_duration",
    "ventilation_score",
]

# ── Risk level mapping ────────────────────────────────────────────────────────
def score_to_level(score: float) -> str:
    if score <= 0.30:
        return "Low"
    elif score <= 0.60:
        return "Medium"
    elif score <= 0.80:
        return "High"
    return "Critical"


class RiskMLModel:
    """
    Wrapper around the chosen classifier.
    Exposes train(), predict(), explain(), save(), and load().
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.model = None
        self.scaler = StandardScaler()
        self.model_type = "RandomForest"
        self.metrics: dict = {}
        self._explainer = None

    # ── Build a fresh model instance ─────────────────────────────────────────
    def _build_model(self):
        """Return XGBoost if available, else Random Forest."""
        try:
            from xgboost import XGBClassifier
            logger.info("XGBoost available — using XGBClassifier")
            self.model_type = "XGBoost"
            return XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        except ImportError:
            logger.info("XGBoost not found — using RandomForestClassifier")
            self.model_type = "RandomForest"
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight="balanced",
            )

    # ── Synthetic training data (bootstraps the system on first run) ──────────
    def _generate_synthetic_data(self, n_samples: int = 500) -> pd.DataFrame:
        """
        Generate a plausible synthetic dataset so the model can be trained
        on first launch before real data accumulates.
        """
        rng = np.random.default_rng(42)
        data = {
            "contact_duration_seconds": rng.uniform(5, 900, n_samples),
            "distance_meters":          rng.uniform(0.3, 5.0, n_samples),
            "mask_status":              rng.integers(0, 2, n_samples),
            "zone_multiplier":          rng.choice([1.0, 1.5, 2.0, 2.5], n_samples),
            "mdr_patient_present":      rng.integers(0, 2, n_samples),
            "repeated_contact_count":   rng.integers(0, 10, n_samples),
            "same_room_duration":       rng.uniform(0, 3600, n_samples),
            "ventilation_score":        rng.uniform(0.0, 1.0, n_samples),
        }
        df = pd.DataFrame(data)

        # Synthesise a realistic risk label
        raw = (
            0.3 * (df["contact_duration_seconds"] / 900)
            + 0.25 * (1 - df["distance_meters"] / 5.0)
            + 0.15 * (1 - df["mask_status"])
            + 0.1  * (df["zone_multiplier"] / 2.5)
            + 0.1  * df["mdr_patient_present"]
            + 0.05 * (df["repeated_contact_count"] / 10)
            + 0.05 * (1 - df["ventilation_score"])
        )
        df["label"] = (raw > 0.45).astype(int)
        return df

    # ── Train ─────────────────────────────────────────────────────────────────
    def train(self, df: Optional[pd.DataFrame] = None) -> dict:
        """
        Train the model.  If no DataFrame is provided, uses synthetic data.
        Returns a metrics dict.
        """
        try:
            data_source = "real_contacts"
            if df is None or len(df) < 20:
                logger.info("Using synthetic data for initial training.")
                df = self._generate_synthetic_data()
                data_source = "synthetic"

            X = df[FEATURE_COLS].values
            y = df["label"].values

            split_kwargs = {"test_size": 0.2, "random_state": 42}
            if len(np.unique(y)) > 1:
                split_kwargs["stratify"] = y
            X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)

            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled  = self.scaler.transform(X_test)

            # Build and fit
            self.model = self._build_model()
            self.model.fit(X_train_scaled, y_train)

            # Evaluate
            y_pred  = self.model.predict(X_test_scaled)
            y_proba = self.model.predict_proba(X_test_scaled)[:, 1]

            self.metrics = {
                "model_type": self.model_type,
                "accuracy":   round(accuracy_score(y_test, y_pred), 4),
                "precision":  round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall":     round(recall_score(y_test, y_pred, zero_division=0), 4),
                "f1_score":   round(f1_score(y_test, y_pred, zero_division=0), 4),
                "roc_auc":    round(roc_auc_score(y_test, y_proba), 4) if len(np.unique(y_test)) > 1 else 0.0,
                "trained_at": datetime.utcnow().isoformat(),
                "n_samples":  len(df),
                "training_source": data_source,
                "positive_rate": round(float(np.mean(y)), 4),
            }

            # Build SHAP explainer
            self._explainer = shap.TreeExplainer(self.model)

            self.save()
            logger.info("Model trained: %s | AUC=%.4f", self.model_type, self.metrics["roc_auc"])
            return self.metrics
        except Exception as exc:
            logger.error("train() error: %s", exc)
            return {}

    # ── Predict ───────────────────────────────────────────────────────────────
    def predict(self, features: dict) -> dict:
        """
        Predict risk for a single contact event.
        features: dict with keys matching FEATURE_COLS.
        Returns {"risk_score": float, "risk_level": str, "shap_reasons": list}
        """
        try:
            if self.model is None:
                self.load()

            row = np.array([[features.get(c, 0) for c in FEATURE_COLS]])
            row_scaled = self.scaler.transform(row)

            risk_score = float(self.model.predict_proba(row_scaled)[0][1])
            risk_level = score_to_level(risk_score)
            reasons    = self.explain(row_scaled)

            return {
                "risk_score": round(risk_score, 4),
                "risk_level": risk_level,
                "shap_reasons": reasons,
            }
        except Exception as exc:
            logger.error("predict() error: %s", exc)
            return {"risk_score": 0.0, "risk_level": "Low", "shap_reasons": []}

    # ── SHAP Explain ──────────────────────────────────────────────────────────
    def explain(self, row_scaled: np.ndarray) -> list:
        """Return top SHAP reasons as human-readable strings."""
        try:
            if self._explainer is None:
                return []
            shap_vals = self._explainer.shap_values(row_scaled)
            # For binary classifiers shap_values returns list [neg, pos]
            vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
            paired = sorted(zip(FEATURE_COLS, vals), key=lambda x: abs(x[1]), reverse=True)
            label_map = {
                "contact_duration_seconds": "Long contact duration",
                "distance_meters":          "Very close proximity",
                "mask_status":              "No mask detected",
                "zone_multiplier":          "High-risk zone (ICU/isolation)",
                "mdr_patient_present":      "MDR patient in proximity",
                "repeated_contact_count":   "Repeated contact events",
                "same_room_duration":       "Extended same-room exposure",
                "ventilation_score":        "Poor ventilation",
            }
            return [label_map.get(feat, feat) for feat, _ in paired[:4]]
        except Exception as exc:
            logger.debug("explain() error: %s", exc)
            return []

    # ── Persist ───────────────────────────────────────────────────────────────
    def save(self):
        """Persist model + scaler to disk."""
        try:
            payload = {"model": self.model, "scaler": self.scaler,
                       "model_type": self.model_type, "metrics": self.metrics}
            path = os.path.join(self.model_dir, "latest_model.pkl")
            typed = os.path.join(
                self.model_dir,
                f"{'random_forest' if self.model_type == 'RandomForest' else 'xgboost'}_v1.pkl"
            )
            joblib.dump(payload, path)
            joblib.dump(payload, typed)
            logger.info("Model saved to %s", path)
        except Exception as exc:
            logger.error("save() error: %s", exc)

    def load(self):
        """Load model + scaler from disk."""
        try:
            path = os.path.join(self.model_dir, "latest_model.pkl")
            if not os.path.exists(path):
                logger.warning("No saved model found — training from scratch.")
                self.train()
                return
            payload = joblib.load(path)
            self.model      = payload["model"]
            self.scaler     = payload["scaler"]
            self.model_type = payload.get("model_type", "Unknown")
            self.metrics    = payload.get("metrics", {})
            self._explainer = shap.TreeExplainer(self.model)
            logger.info("Model loaded: %s", self.model_type)
        except Exception as exc:
            logger.error("load() error: %s — retraining.", exc)
            self.train()
