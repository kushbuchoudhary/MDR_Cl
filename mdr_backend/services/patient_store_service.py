"""
services/patient_store_service.py — Permanent on-disk backup for registered patients.
MongoDB is primary storage; this JSON registry survives DB restarts/clears.
"""

import json
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

_BACKUP_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_BACKUP_FILE = os.path.join(_BACKUP_DIR, "patients_registry.json")


def _ensure_dir():
    os.makedirs(_BACKUP_DIR, exist_ok=True)


def _serialize(doc: dict) -> dict:
    out = dict(doc)
    if "_id" in out:
        out["_id"] = str(out["_id"])
    for key in ("registered_at", "last_detected"):
        val = out.get(key)
        if hasattr(val, "isoformat"):
            out[key] = val.isoformat()
    return out


def _load_registry() -> list:
    _ensure_dir()
    if not os.path.exists(_BACKUP_FILE):
        return []
    try:
        with open(_BACKUP_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.error("patient backup read error: %s", exc)
        return []


def _save_registry(rows: list) -> None:
    _ensure_dir()
    with open(_BACKUP_FILE, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def upsert_patient_backup(doc: dict) -> None:
    """Persist one patient document to local JSON registry."""
    try:
        rows = _load_registry()
        pid = str(doc.get("patient_id", "")).strip().lower()
        mongo_id = str(doc.get("_id", ""))
        serialized = _serialize(doc)

        replaced = False
        for i, row in enumerate(rows):
            same_pid = pid and str(row.get("patient_id", "")).strip().lower() == pid
            same_id = mongo_id and str(row.get("_id", "")) == mongo_id
            if same_pid or same_id:
                rows[i] = serialized
                replaced = True
                break
        if not replaced:
            rows.append(serialized)

        _save_registry(rows)
        logger.info("Patient backed up permanently: %s", doc.get("name", "unknown"))
    except Exception as exc:
        logger.error("upsert_patient_backup error: %s", exc)


def remove_patient_backup(patient_id: str = "", mongo_id: str = "") -> None:
    """Remove patient from permanent JSON backup."""
    try:
        rows = _load_registry()
        pid = str(patient_id or "").strip().lower()
        mid = str(mongo_id or "").strip()
        filtered = [
            r for r in rows
            if str(r.get("patient_id", "")).strip().lower() != pid
            and str(r.get("_id", "")).strip() != mid
        ]
        if len(filtered) != len(rows):
            _save_registry(filtered)
    except Exception as exc:
        logger.error("remove_patient_backup error: %s", exc)


def sync_all_patients_to_backup() -> int:
    """Write all MongoDB patients to JSON backup file."""
    try:
        from app import mongo
        rows = []
        for doc in mongo.db.patients.find():
            rows.append(_serialize(doc))
        _save_registry(rows)
        return len(rows)
    except Exception as exc:
        logger.error("sync_all_patients_to_backup error: %s", exc)
        return 0


def restore_patients_to_mongo() -> int:
    """
    Restore patients from JSON backup into MongoDB when missing.
    Returns number of patients restored.
    """
    try:
        from app import mongo
        from bson import ObjectId

        rows = _load_registry()
        if not rows:
            return 0

        restored = 0
        for row in rows:
            patient_id = str(row.get("patient_id", "")).strip()
            if not patient_id:
                continue

            exists = mongo.db.patients.find_one({"patient_id": patient_id})
            if exists:
                continue

            doc = dict(row)
            if "_id" in doc:
                try:
                    doc["_id"] = ObjectId(doc["_id"])
                except Exception:
                    doc.pop("_id", None)

            if isinstance(doc.get("registered_at"), str):
                try:
                    doc["registered_at"] = datetime.fromisoformat(doc["registered_at"])
                except Exception:
                    doc["registered_at"] = datetime.utcnow()

            doc.setdefault("is_active", True)
            doc.setdefault("embeddings", [])
            mongo.db.patients.insert_one(doc)
            restored += 1

        if restored:
            logger.info("Restored %d patients from permanent backup file.", restored)
        return restored
    except Exception as exc:
        logger.error("restore_patients_to_mongo error: %s", exc)
        return 0
