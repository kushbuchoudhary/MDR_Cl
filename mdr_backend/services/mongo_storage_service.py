"""
services/mongo_storage_service.py — Permanent binary storage in MongoDB (GridFS).
Used for patient registration photos and other uploaded assets.
"""

import logging
import mimetypes
import os
from typing import Optional, Tuple

from bson import ObjectId
from gridfs import GridFS
from gridfs.errors import NoFile

from app import mongo

logger = logging.getLogger(__name__)


def _gridfs() -> GridFS:
    return GridFS(mongo.db)


def save_patient_photo(
    file_path: str,
    patient_id: str,
    original_filename: str,
) -> Optional[str]:
    """
    Store a patient registration photo permanently in MongoDB GridFS.
    Returns the GridFS file id as a string, or None on failure.
    """
    try:
        if not os.path.isfile(file_path):
            logger.error("save_patient_photo: file not found %s", file_path)
            return None

        content_type = mimetypes.guess_type(original_filename)[0] or "image/jpeg"
        metadata = {
            "kind": "patient_registration_photo",
            "patient_id": patient_id,
            "original_filename": original_filename,
        }
        with open(file_path, "rb") as fh:
            file_id = _gridfs().put(
                fh,
                filename=original_filename,
                content_type=content_type,
                metadata=metadata,
            )
        logger.info("Patient photo stored in MongoDB GridFS: %s", file_id)
        return str(file_id)
    except Exception as exc:
        logger.error("save_patient_photo error: %s", exc)
        return None


def get_photo(file_id: str) -> Optional[Tuple[bytes, str, str]]:
    """
    Read a GridFS file by id.
    Returns (binary_data, content_type, filename) or None.
    """
    try:
        oid = ObjectId(file_id)
        grid_out = _gridfs().get(oid)
        data = grid_out.read()
        content_type = grid_out.content_type or "image/jpeg"
        filename = grid_out.filename or "photo.jpg"
        return data, content_type, filename
    except (NoFile, Exception) as exc:
        logger.debug("get_photo miss for %s: %s", file_id, exc)
        return None


def delete_photo(file_id: str) -> bool:
    """Remove a GridFS file when a patient is deleted."""
    try:
        if not file_id:
            return False
        _gridfs().delete(ObjectId(file_id))
        logger.info("Deleted GridFS photo %s", file_id)
        return True
    except Exception as exc:
        logger.debug("delete_photo %s: %s", file_id, exc)
        return False
