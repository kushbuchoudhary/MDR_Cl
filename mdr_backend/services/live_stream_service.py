"""
services/live_stream_service.py — Real-time webcam analysis.
When 2+ people are visible: match registered MDR patients and monitor close contacts.
"""

import logging
import math
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Per Socket.IO client session state
_sessions: Dict[str, dict] = {}

# How long (seconds) before an unseen track is dropped
_TRACK_TTL = 3.0
# Max centre-pixel distance to match the same person across frames
_MATCH_RADIUS = 90


def _get_session(sid: str) -> dict:
    if sid not in _sessions:
        _sessions[sid] = {
            "tracks": {},           # track_id -> track dict
            "next_id": 1,
            "contact_frames": {},   # (mdr_tid, other_tid) -> frame count
            "recorded_contacts": set(),
            "contact_progress_at": {},  # key -> last logged duration bucket
        }
    return _sessions[sid]


def clear_session(sid: str) -> None:
    _sessions.pop(sid, None)


def _centroid(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _assign_tracks(session: dict, detections: list, now: float) -> List[dict]:
    """Map YOLO boxes to stable track IDs using IOU / centre distance."""
    tracks = session["tracks"]
    assigned = []

    for det in detections:
        x1, y1, x2, y2, conf = det
        if float(conf) < 0.45:
            continue
        bbox = (int(x1), int(y1), int(x2), int(y2))
        cx, cy = _centroid(bbox)

        best_id = None
        best_score = 0.0
        for tid, tr in tracks.items():
            if now - tr["last_seen"] > _TRACK_TTL:
                continue
            iou = _iou(bbox, tr["bbox"])
            tcx, tcy = _centroid(tr["bbox"])
            dist = math.hypot(cx - tcx, cy - tcy)
            score = iou * 2.0 + max(0.0, 1.0 - dist / _MATCH_RADIUS)
            if score > best_score and (iou > 0.15 or dist < _MATCH_RADIUS):
                best_score = score
                best_id = tid

        if best_id is None:
            best_id = f"T{session['next_id']}"
            session["next_id"] += 1
            tracks[best_id] = {
                "bbox": bbox,
                "last_seen": now,
                "patient": None,
                "patient_name": "",
                "is_mdr": False,
            }
        else:
            tracks[best_id]["bbox"] = bbox
            tracks[best_id]["last_seen"] = now

        assigned.append(tracks[best_id] | {"track_id": best_id, "confidence": float(conf)})

    # Drop stale tracks
    stale = [tid for tid, tr in tracks.items() if now - tr["last_seen"] > _TRACK_TTL]
    for tid in stale:
        tracks.pop(tid, None)

    return assigned


def _bbox_distance_meters(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int],
                          frame_shape: tuple) -> float:
    from services.video_analysis_service import _calculate_distance
    return float(_calculate_distance(b1, b2, frame_shape))


def _identify_patients(frame_small, tracks: List[dict], registered_patients: list) -> None:
    """Face-match registered patients on each track (mutates tracks in place)."""
    if not registered_patients:
        return
    try:
        from services.face_service import get_embedding
        from services.video_analysis_service import _match_face_to_patient
    except Exception as exc:
        logger.debug("identify imports failed: %s", exc)
        return

    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        y1c, y2c = max(0, y1), min(frame_small.shape[0], y2)
        x1c, x2c = max(0, x1), min(frame_small.shape[1], x2)
        if y2c <= y1c or x2c <= x1c:
            continue
        roi = frame_small[y1c:y2c, x1c:x2c]
        embeddings = get_embedding(roi)
        if not embeddings:
            continue
        matched = _match_face_to_patient(np.array(embeddings[0]), registered_patients)
        if matched:
            tr["patient"] = matched
            tr["patient_name"] = matched.name
            tr["is_mdr"] = True


def _check_contacts(
    session: dict,
    tracks: List[dict],
    frame_shape: tuple,
    ward: str,
    camera_id: str,
    socketio,
) -> Tuple[List[dict], List[dict], int]:
    """
    When 2+ people: measure pairwise distance; record MDR↔other contacts.
    Returns (active_contacts, new_events, contacts_saved_count).
    """
    from services.threshold_service import get_effective_thresholds
    from services.risk_service import predict_risk
    from app import mongo

    active: List[dict] = []
    events: List[dict] = []
    saved = 0

    if len(tracks) < 2:
        return active, events, saved

    mdr_tracks = [t for t in tracks if t.get("is_mdr") and t.get("patient")]
    if not mdr_tracks:
        return active, events, saved

    frame_fps = 2.0  # stream_frame throttle ≈ 0.5 s
    thresholds = get_effective_thresholds(ward=ward or "general_ward")
    max_distance = float(thresholds.get("distance_meters", 2.0))
    min_duration = float(thresholds.get("duration_seconds", 30))
    high_risk_score = float(thresholds.get("high_risk_score", 0.61))
    zone_mult = 1.5

    for mdr_tr in mdr_tracks:
        patient = mdr_tr["patient"]
        mdr_tid = mdr_tr["track_id"]
        for other in tracks:
            other_tid = other["track_id"]
            if other_tid == mdr_tid:
                continue

            dist_m = _bbox_distance_meters(mdr_tr["bbox"], other["bbox"], frame_shape)
            key = (mdr_tid, other_tid)

            if dist_m <= max_distance:
                session["contact_frames"][key] = session["contact_frames"].get(key, 0) + 1
                duration_s = session["contact_frames"][key] / frame_fps
                active.append({
                    "mdr_name": patient.name,
                    "mdr_track": mdr_tid,
                    "other_track": other_tid,
                    "distance_meters": round(dist_m, 2),
                    "duration_seconds": round(duration_s, 1),
                })

                bucket = int(duration_s // 5)
                last_bucket = session["contact_progress_at"].get(key, -1)
                if duration_s >= 5 and bucket > last_bucket:
                    session["contact_progress_at"][key] = bucket
                    events.append({
                        "type": "contact_progress",
                        "message": f"Contact: {patient.name} ↔ Person {other_tid} ({duration_s:.0f}s, {dist_m:.1f}m)",
                        "duration_seconds": duration_s,
                        "distance_meters": dist_m,
                    })

                if duration_s >= min_duration and key not in session["recorded_contacts"]:
                    session["recorded_contacts"].add(key)
                    risk_features = {
                        "contact_duration_seconds": float(duration_s),
                        "distance_meters": float(dist_m),
                        "mask_status": 0,
                        "zone_multiplier": zone_mult,
                        "mdr_patient_present": 1,
                        "repeated_contact_count": session["contact_frames"][key],
                        "same_room_duration": float(duration_s),
                        "ventilation_score": 0.5,
                    }
                    risk_pred = predict_risk(risk_features)
                    risk_score = float(risk_pred.get("risk_score", 0.0))
                    risk_level = risk_pred.get("risk_level", "Unknown")
                    shap_reasons = risk_pred.get("shap_reasons", [])

                    contact_doc = {
                        "timestamp": datetime.utcnow(),
                        "mdr_patient_id": patient.id,
                        "mdr_patient_name": patient.name,
                        "person_a_id": str(patient.patient_id or patient.id),
                        "person_a_name": patient.name,
                        "person_b_id": other_tid,
                        "person_b_name": f"Person {other_tid}",
                        "person_b_is_mdr": False,
                        "duration_seconds": round(duration_s, 2),
                        "contact_duration_seconds": duration_s,
                        "distance_meters": round(dist_m, 2),
                        "mask_status": 0,
                        "zone_multiplier": zone_mult,
                        "mdr_patient_present": 1,
                        "repeated_contact_count": session["contact_frames"][key],
                        "same_room_duration": duration_s,
                        "ventilation_score": 0.5,
                        "risk_score": round(risk_score, 4),
                        "risk_level": risk_level,
                        "shap_reasons": shap_reasons,
                        "zone": ward or "general_ward",
                        "camera_id": camera_id or "webcam",
                        "source": "live_webcam",
                    }
                    try:
                        mongo.db.contacts.insert_one(contact_doc)
                        saved += 1
                        msg = (
                            f"{risk_level.upper()} contact: {patient.name} with {other_tid} "
                            f"({duration_s:.0f}s, {dist_m:.1f}m)"
                        )
                        events.append({
                            "type": "contact_recorded",
                            "message": msg,
                            "risk_score": risk_score,
                            "risk_level": risk_level,
                        })
                        if socketio:
                            socketio.emit("detection_event", {
                                "timestamp": datetime.utcnow().isoformat(),
                                "event": f"⚠️ {msg}",
                            })
                            if risk_score >= high_risk_score:
                                from services.alert_service import trigger_alert
                                trigger_alert(
                                    alert_type="high_risk",
                                    entity_key=f"live_{key}",
                                    message=msg,
                                    risk_score=risk_score,
                                    socketio=socketio,
                                )
                                socketio.emit("new_alert", {
                                    "message": msg,
                                    "risk_score": risk_score,
                                    "risk_level": risk_level,
                                })
                    except Exception as exc:
                        logger.error("live contact insert error: %s", exc)
            else:
                if key in session["contact_frames"]:
                    session["contact_frames"].pop(key, None)

    return active, events, saved


def analyze_live_frame(
    frame_small,
    sid: str,
    ward: str = "general_ward",
    camera_id: str = "webcam",
    socketio=None,
) -> dict:
    """
    Run person detection and face-match registered MDR patients (1+ people).
    Close-contact monitoring runs only when 2+ people are in frame.
    """
    from services.detect_service import detect_persons
    from models.patient_model import Patient

    now = datetime.utcnow().timestamp()
    session = _get_session(sid)
    detections = detect_persons(frame_small)
    tracks = _assign_tracks(session, detections, now)
    person_count = len(tracks)

    registered_patients = []
    mdr_detected = 0
    mdr_patient_name = ""
    active_contacts: List[dict] = []
    contact_events: List[dict] = []
    contacts_saved = 0

    # Face-match registered patients whenever at least one person is visible.
    if person_count >= 1:
        registered_patients = Patient.get_all_active()
        if registered_patients:
            _identify_patients(frame_small, tracks, registered_patients)
            mdr_tracks = [t for t in tracks if t.get("is_mdr")]
            mdr_detected = len(mdr_tracks)
            if mdr_tracks:
                mdr_patient_name = mdr_tracks[0].get("patient_name", "")

    # Contact checks need a second person in frame.
    if person_count >= 2 and mdr_detected > 0:
        active_contacts, contact_events, contacts_saved = _check_contacts(
            session, tracks, frame_small.shape, ward, camera_id, socketio
        )

    payload_detections = []
    for tr in tracks:
        is_mdr = bool(tr.get("is_mdr"))
        pname = tr.get("patient_name", "")
        label = f"MDR: {pname}" if is_mdr else f"Person {tr['track_id']}"
        payload_detections.append({
            "x1": tr["bbox"][0],
            "y1": tr["bbox"][1],
            "x2": tr["bbox"][2],
            "y2": tr["bbox"][3],
            "confidence": tr.get("confidence", 0.0),
            "track_id": tr["track_id"],
            "label": label,
            "is_mdr": is_mdr,
            "patient_name": pname,
            "risk_score": 0.95 if is_mdr else 0.0,
        })

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "persons_detected": person_count,
        "mdr_detected": mdr_detected,
        "mdr_candidates": mdr_detected,
        "mdr_patient_name": mdr_patient_name,
        "registered_patients_count": len(registered_patients),
        "multi_person": person_count >= 2,
        "active_contacts": active_contacts,
        "contact_events": contact_events,
        "contacts_saved": contacts_saved,
        "fps": 2.0,
        "detections": payload_detections,
        "status": "ok",
    }
