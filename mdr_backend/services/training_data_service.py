"""
services/training_data_service.py — Build ML training datasets from MongoDB contacts or CSV files.
"""

import logging
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from models.ml_model import FEATURE_COLS
from services.contact_service import ZONE_MULTIPLIERS

logger = logging.getLogger(__name__)

MIN_REAL_SAMPLES = 20
DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "training_dataset.csv",
)
# User-provided dataset.csv at project root (zone_type 1–3, risk_label 0–3)
ZONE_TYPE_TO_MULTIPLIER = {1: 1.0, 2: 1.5, 3: 2.0, 4: 2.5}


def _zone_to_multiplier(zone: str) -> float:
    if not zone:
        return 1.5
    key = str(zone).strip().lower().replace(" ", "_")
    return float(ZONE_MULTIPLIERS.get(key, 1.5))


def _contact_to_row(doc: dict, label_threshold: float) -> Optional[dict]:
    """Map one Mongo contact document to a training row."""
    try:
        duration = doc.get("contact_duration_seconds")
        if duration in (None, ""):
            duration = doc.get("duration_seconds", 0)
        if duration in (None, ""):
            duration = doc.get("contact_duration", 0)
        duration = float(duration or 0)
        if duration <= 0:
            return None

        distance = doc.get("distance_meters")
        if distance in (None, ""):
            normalized = doc.get("distance_normalized")
            distance = float(normalized) * 2.0 if normalized not in (None, "") else 0.0
        distance = float(distance or 0)

        zone_multiplier = doc.get("zone_multiplier")
        if zone_multiplier in (None, ""):
            zone_multiplier = _zone_to_multiplier(doc.get("zone") or doc.get("location", ""))
        zone_multiplier = float(zone_multiplier)

        mdr_present = int(
            bool(doc.get("mdr_patient_present"))
            or doc.get("person_b_is_mdr")
            or doc.get("mdr_patient_id")
            or doc.get("patient_id")
        )

        repeated = int(doc.get("repeated_contact_count") or doc.get("repeated_count") or 1)
        ventilation = float(doc.get("ventilation_score", 0.5))
        mask_status = int(doc.get("mask_status", 0))

        # Label priority: clinician label > risk_level > risk_score threshold
        if "label" in doc and doc["label"] is not None:
            label = int(bool(doc["label"]))
        else:
            level = str(doc.get("risk_level", "")).strip().title()
            if level in ("High", "Critical"):
                label = 1
            elif level == "Low":
                label = 0
            else:
                risk_score = doc.get("risk_score", doc.get("risk_probability", 0))
                try:
                    risk_score = float(risk_score or 0)
                except (TypeError, ValueError):
                    risk_score = 0.0
                label = int(risk_score >= label_threshold)

        return {
            "contact_duration_seconds": duration,
            "distance_meters": max(0.01, distance),
            "mask_status": mask_status,
            "zone_multiplier": zone_multiplier,
            "mdr_patient_present": mdr_present,
            "repeated_contact_count": max(0, repeated),
            "same_room_duration": float(doc.get("same_room_duration", duration)),
            "ventilation_score": ventilation,
            "label": label,
        }
    except Exception as exc:
        logger.debug("skip contact row: %s", exc)
        return None


def build_training_dataset(
    limit: int = 5000,
    label_threshold: float = 0.61,
    min_samples: int = MIN_REAL_SAMPLES,
) -> Tuple[Optional[pd.DataFrame], dict]:
    """
    Load contacts from MongoDB and return (DataFrame, meta).
    meta includes: source, n_samples, positive_rate, skipped.
    """
    meta = {
        "source": "synthetic_fallback",
        "n_samples": 0,
        "positive_rate": 0.0,
        "skipped": 0,
        "label_threshold": label_threshold,
    }
    try:
        from app import mongo

        cursor = mongo.db.contacts.find().sort("timestamp", -1).limit(limit)
        rows = []
        skipped = 0
        for doc in cursor:
            row = _contact_to_row(doc, label_threshold=label_threshold)
            if row:
                rows.append(row)
            else:
                skipped += 1

        if len(rows) < min_samples:
            meta["skipped"] = skipped
            meta["reason"] = f"Need at least {min_samples} valid contacts; found {len(rows)}."
            return None, meta

        df = pd.DataFrame(rows)
        # Require both classes for supervised training
        if df["label"].nunique() < 2:
            meta["skipped"] = skipped
            meta["reason"] = "Need both low-risk and high-risk examples in contacts collection."
            return None, meta

        meta.update({
            "source": "mongodb_contacts",
            "n_samples": len(df),
            "positive_rate": round(float(df["label"].mean()), 4),
            "skipped": skipped,
        })
        return df[FEATURE_COLS + ["label"]], meta
    except Exception as exc:
        logger.error("build_training_dataset error: %s", exc)
        meta["reason"] = str(exc)
        return None, meta


def export_training_csv(filepath: str, limit: int = 5000) -> Tuple[bool, dict]:
    """Export real training rows to CSV for external review."""
    df, meta = build_training_dataset(limit=limit, min_samples=1)
    if df is None or df.empty:
        return False, meta
    try:
        df.to_csv(filepath, index=False)
        meta["export_path"] = filepath
        return True, meta
    except Exception as exc:
        meta["reason"] = str(exc)
        return False, meta


def _derive_label_from_row(row: pd.Series, label_threshold: float) -> int:
    """Infer binary label from explicit label, risk_level, or risk_score."""
    if "label" in row.index and pd.notna(row.get("label")):
        return int(bool(row["label"]))
    if "risk_label" in row.index and pd.notna(row.get("risk_label")):
        rl = int(row["risk_label"])
        # 0=Low, 1=Medium, 2=High, 3=Critical → high-risk if High or Critical
        return int(rl >= 2)
    category = str(row.get("risk_category", "")).strip().title()
    if category in ("High", "Critical"):
        return 1
    if category in ("Low", "Medium"):
        return 0
    level = str(row.get("risk_level", "")).strip().title()
    if level in ("High", "Critical"):
        return 1
    if level == "Low":
        return 0
    risk_score = row.get("risk_score", row.get("risk_probability", 0))
    try:
        risk_score = float(risk_score or 0)
    except (TypeError, ValueError):
        risk_score = 0.0
    return int(risk_score >= label_threshold)


def _normalize_csv_row(row: pd.Series, label_threshold: float) -> Optional[dict]:
    """Map a CSV row to the canonical training feature dict."""
    try:
        duration = row.get("contact_duration_seconds", row.get("duration_seconds"))
        if pd.isna(duration):
            duration = row.get("duration", row.get("contact_duration", 0))
        duration = float(duration or 0)
        if duration <= 0:
            return None

        distance = row.get("distance_meters")
        if pd.isna(distance):
            distance = row.get("distance")
        if pd.isna(distance):
            normalized = row.get("distance_normalized")
            distance = float(normalized) * 2.0 if pd.notna(normalized) else 0.0
        distance = float(distance or 0)

        zone_multiplier = row.get("zone_multiplier")
        if pd.isna(zone_multiplier) and pd.notna(row.get("zone_type")):
            zone_multiplier = ZONE_TYPE_TO_MULTIPLIER.get(int(row["zone_type"]), 1.5)
        if pd.isna(zone_multiplier):
            zone = str(row.get("zone", row.get("location", ""))).strip().lower().replace(" ", "_")
            zone_multiplier = _zone_to_multiplier(zone)
        zone_multiplier = float(zone_multiplier)

        mdr_present = int(
            bool(row.get("mdr_patient_present"))
            or row.get("mdr_present")
            or row.get("person_b_is_mdr")
            or row.get("mdr_patient_id")
            or row.get("patient_id")
        )

        repeated = int(
            row.get("repeated_contact_count", row.get("contacts_today", row.get("repeated_count", 1)))
            or 1
        )
        ventilation = row.get("ventilation_score")
        if pd.isna(ventilation) and pd.notna(row.get("ppe_level")):
            ventilation = float(row["ppe_level"]) / 2.0
        ventilation = float(ventilation if pd.notna(ventilation) else 0.5)

        mask_status = row.get("mask_status")
        if pd.isna(mask_status) and pd.notna(row.get("mask_worn")):
            mask_status = int(row["mask_worn"])
        mask_status = int(mask_status or 0)

        return {
            "contact_duration_seconds": duration,
            "distance_meters": max(0.01, distance),
            "mask_status": mask_status,
            "zone_multiplier": zone_multiplier,
            "mdr_patient_present": mdr_present,
            "repeated_contact_count": max(0, repeated),
            "same_room_duration": float(row.get("same_room_duration", duration) or duration),
            "ventilation_score": ventilation,
            "label": _derive_label_from_row(row, label_threshold),
        }
    except Exception as exc:
        logger.debug("skip csv row: %s", exc)
        return None


def load_dataset_from_csv(
    filepath: str,
    label_threshold: float = 0.61,
    min_samples: int = MIN_REAL_SAMPLES,
) -> Tuple[Optional[pd.DataFrame], dict]:
    """
    Load a labeled training dataset from CSV.
    Required columns: FEATURE_COLS + label (or risk_level / risk_score for auto-labeling).
    """
    meta = {
        "source": "csv_dataset",
        "n_samples": 0,
        "positive_rate": 0.0,
        "skipped": 0,
        "label_threshold": label_threshold,
        "dataset_path": filepath,
    }
    if not os.path.isfile(filepath):
        meta["reason"] = f"Dataset file not found: {filepath}"
        return None, meta

    try:
        raw = pd.read_csv(filepath)

        # Fast path for project dataset.csv schema (5000+ rows)
        if "duration" in raw.columns and "risk_label" in raw.columns:
            df = _load_project_dataset_vectorized(raw, label_threshold=label_threshold)
            if df is not None and len(df) >= min_samples:
                meta.update({
                    "n_samples": len(df),
                    "positive_rate": round(float(df["label"].mean()), 4),
                    "skipped": int(len(raw) - len(df)),
                    "loader": "vectorized",
                })
                return df[FEATURE_COLS + ["label"]], meta

        rows = []
        skipped = 0
        for _, row in raw.iterrows():
            mapped = _normalize_csv_row(row, label_threshold=label_threshold)
            if mapped:
                rows.append(mapped)
            else:
                skipped += 1

        if len(rows) < min_samples:
            meta["skipped"] = skipped
            meta["reason"] = f"Need at least {min_samples} valid rows; found {len(rows)}."
            return None, meta

        df = pd.DataFrame(rows)
        if df["label"].nunique() < 2:
            meta["skipped"] = skipped
            meta["reason"] = "Need both low-risk (0) and high-risk (1) examples in the CSV."
            return None, meta

        meta.update({
            "n_samples": len(df),
            "positive_rate": round(float(df["label"].mean()), 4),
            "skipped": skipped,
        })
        return df[FEATURE_COLS + ["label"]], meta
    except Exception as exc:
        logger.error("load_dataset_from_csv error: %s", exc)
        meta["reason"] = str(exc)
        return None, meta


def _load_project_dataset_vectorized(
    raw: pd.DataFrame,
    label_threshold: float,
) -> Optional[pd.DataFrame]:
    """Vectorized loader for dataset.csv (duration, distance, mask_worn, zone_type, ...)."""
    try:
        df = raw.copy()
        df = df[df["duration"] > 0].copy()
        if df.empty:
            return None

        out = pd.DataFrame({
            "contact_duration_seconds": df["duration"].astype(float),
            "distance_meters": df["distance"].astype(float).clip(lower=0.01),
            "mask_status": df["mask_worn"].fillna(0).astype(int),
            "zone_multiplier": df["zone_type"].map(ZONE_TYPE_TO_MULTIPLIER).fillna(1.5).astype(float),
            "mdr_patient_present": df["mdr_present"].fillna(0).astype(int),
            "repeated_contact_count": df["contacts_today"].fillna(1).astype(int).clip(lower=0),
            "same_room_duration": df["duration"].astype(float),
            "ventilation_score": (df["ppe_level"].fillna(1) / 2.0).clip(0, 1).astype(float),
            "label": (df["risk_label"].astype(int) >= 2).astype(int),
        })
        if out["label"].nunique() < 2:
            out["label"] = df.apply(
                lambda r: _derive_label_from_row(r, label_threshold), axis=1
            ).astype(int)
        return out
    except Exception as exc:
        logger.debug("vectorized load failed: %s", exc)
        return None


def generate_sample_dataset_csv(
    filepath: str = DEFAULT_DATASET_PATH,
    n_samples: int = 400,
) -> Tuple[bool, dict]:
    """
    Write a realistic synthetic CSV dataset for offline training and demos.
    Uses the same feature distribution as RiskMLModel bootstrap data.
    """
    meta = {"source": "generated_csv", "n_samples": n_samples, "dataset_path": filepath}
    try:
        rng = np.random.default_rng(42)
        data = {
            "contact_duration_seconds": rng.uniform(5, 900, n_samples),
            "distance_meters": rng.uniform(0.3, 5.0, n_samples),
            "mask_status": rng.integers(0, 2, n_samples),
            "zone_multiplier": rng.choice([1.0, 1.5, 2.0, 2.5], n_samples),
            "mdr_patient_present": rng.integers(0, 2, n_samples),
            "repeated_contact_count": rng.integers(0, 10, n_samples),
            "same_room_duration": rng.uniform(0, 3600, n_samples),
            "ventilation_score": rng.uniform(0.0, 1.0, n_samples),
        }
        df = pd.DataFrame(data)
        raw = (
            0.3 * (df["contact_duration_seconds"] / 900)
            + 0.25 * (1 - df["distance_meters"] / 5.0)
            + 0.15 * (1 - df["mask_status"])
            + 0.1 * (df["zone_multiplier"] / 2.5)
            + 0.1 * df["mdr_patient_present"]
            + 0.05 * (df["repeated_contact_count"] / 10)
            + 0.05 * (1 - df["ventilation_score"])
        )
        df["label"] = (raw > 0.45).astype(int)

        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        df.to_csv(filepath, index=False)
        meta["positive_rate"] = round(float(df["label"].mean()), 4)
        return True, meta
    except Exception as exc:
        meta["reason"] = str(exc)
        return False, meta
