"""
routes/api_routes.py — REST API endpoints (JSON) + SocketIO event handlers.
Used by the frontend JavaScript for live data updates.
"""

import logging
import os
import time
import base64
from datetime import datetime

from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import jwt_required
from flask_login import current_user, login_required
from app import socketio
from flask_socketio import emit
import cv2
import numpy as np

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)
_stream_state = {}


# ════════════════════════════════════════════════════════════════════
# REST Endpoints
# ════════════════════════════════════════════════════════════════════

@api_bp.route("/stats")
@login_required
def stats():
    """Return live dashboard stats as JSON."""
    try:
        from models.contact_model import Contact
        from models.patient_model import Patient
        from services.risk_service import get_model_metrics
        from services.threshold_service import get_effective_thresholds

        thresholds = get_effective_thresholds()
        today_count   = Contact.count_today()
        high_risk     = Contact.get_high_risk(threshold=float(thresholds.get("high_risk_score", 0.61)))
        patients      = Patient.get_all_active()
        active_persons = Contact.count_active_persons(hours=24)
        metrics       = get_model_metrics()

        return jsonify({
            "active_persons": active_persons,
            "contacts_today": today_count,
            "high_risk_count": len(high_risk),
            "registered_patients": len(patients),
            "model_metrics": metrics,
            "thresholds": thresholds,
        })
    except Exception as exc:
        logger.error("api/stats error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@api_bp.route("/contacts")
@login_required
def contacts():
    """Return recent contact events as JSON."""
    try:
        from models.contact_model import Contact
        limit    = min(int(request.args.get("limit", 50)), 500)
        contacts = Contact.get_recent(limit=limit)
        rows = [c.to_dict() for c in contacts]
        return jsonify({"contacts": rows, "count": len(rows)})
    except Exception as exc:
        logger.error("api/contacts error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@api_bp.route("/alerts")
@login_required
def alerts():
    """Return recent alerts as JSON."""
    try:
        from services.alert_service import get_recent_alerts
        return jsonify(get_recent_alerts(limit=50))
    except Exception as exc:
        logger.error("api/alerts error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@api_bp.route("/retrain", methods=["POST"])
@login_required
def retrain():
    """Retrain risk model from real MongoDB contact events."""
    try:
        if getattr(current_user, "role", "") not in ("admin", "super_admin"):
            return jsonify({"error": "Admin access required."}), 403
        from services.risk_service import retrain_model
        metrics = retrain_model(use_real_data=True)
        if not metrics:
            return jsonify({"error": "Retraining failed."}), 500
        return jsonify(metrics)
    except Exception as exc:
        logger.error("api/retrain error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@api_bp.route("/predict", methods=["POST"])
@login_required
def predict():
    """
    Manually predict risk for a given feature set.
    Body (JSON): { contact_duration_seconds, distance_meters, mask_status, ... }
    """
    try:
        data = request.get_json(force=True)
        from services.risk_service import predict_risk
        result = predict_risk(data)
        return jsonify(result)
    except Exception as exc:
        logger.error("api/predict error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@api_bp.route("/video/process", methods=["POST"])
@login_required
def process_video():
    """
    Accept a video upload from the live-feed page and hand it to the backend.
    This endpoint is the stable /api/v1 connection point for offline processing.
    """
    try:
        video_file = request.files.get("video")
        if not video_file or not video_file.filename:
            return jsonify({"error": "No video file uploaded."}), 400

        from services.storage_service import save_file

        filename = save_file(
            video_file,
            current_app.config["UPLOAD_FOLDER"],
            kind="video",
        )
        if not filename:
            return jsonify({"error": "Unsupported video type."}), 400

        saved_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
        metadata = {
            "filename": filename,
            "size_bytes": os.path.getsize(saved_path),
            "frames": None,
            "fps": None,
            "duration_seconds": None,
        }

        try:
            import cv2

            cap = cv2.VideoCapture(saved_path)
            if cap.isOpened():
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                metadata["frames"] = frames
                metadata["fps"] = round(fps, 2) if fps else None
                metadata["duration_seconds"] = round(frames / fps, 2) if fps else None
            cap.release()
        except Exception as exc:
            logger.warning("Video metadata extraction skipped: %s", exc)

        camera_id = request.form.get("camera_id", "cam_01")
        ward = request.form.get("ward", "general_ward")

        app = current_app._get_current_object()
        user_id = current_user.get_id()
        user_email = getattr(current_user, "email", "")

        socketio.emit("video_processing_started", {
            "filename": filename,
            "user": user_email,
            "metadata": metadata,
            "camera_id": camera_id,
            "ward": ward,
        })

        def run_video_detection():
            """Background task to process video with detection."""
            with app.app_context():
                try:
                    from services.video_analysis_service import process_video_file
                    logger.info("🔍 Starting video detection for: %s", saved_path)
                    socketio.emit("detection_event", {
                        "timestamp": datetime.utcnow().isoformat(),
                        "event": "🔄 Initializing detection pipeline...",
                    })
                    
                    result = process_video_file(saved_path, user_id=user_id, camera_id=camera_id, ward=ward)
                    if "error" in result or result.get("status") != "complete":
                        logger.error("❌ Video detection failed: %s", result.get("error", "Unknown error"))
                        socketio.emit("detection_error", {
                            "error": result.get("error", "Detection failed"),
                            "filename": filename
                        })
                except Exception as e:
                    logger.error("❌ Background detection error: %s", e, exc_info=True)
                    socketio.emit("detection_error", {"error": f"Processing failed: {str(e)}"})

        socketio.start_background_task(run_video_detection)

        return jsonify({
            "status": "accepted",
            "message": "Video uploaded. Detection starting in background...",
            "metadata": metadata,
        }), 202
    except Exception as exc:
        logger.error("api/video/process error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@api_bp.route("/risk-chart-data")
@login_required
def risk_chart_data():
    """Return hourly contact counts with no-data fallback metadata."""
    try:
        from app import mongo
        from datetime import datetime, timedelta

        now   = datetime.utcnow()
        start = now - timedelta(hours=24)

        pipeline = [
            {"$match": {"timestamp": {"$gte": start}}},
            {"$group": {
                "_id": {
                    "hour": {"$hour": "$timestamp"},
                    "level": "$risk_level",
                },
                "count": {"$sum": 1},
            }},
        ]
        raw = list(mongo.db.contacts.aggregate(pipeline))
        has_data = len(raw) > 0

        # If there is no data in last 24h, expose latest data timestamp.
        latest = mongo.db.contacts.find_one(sort=[("timestamp", -1)])
        latest_ts = ""
        if latest and latest.get("timestamp"):
            ts = latest["timestamp"]
            latest_ts = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)

        return jsonify({
            "series": raw,
            "has_data": has_data,
            "window_start": start.isoformat(),
            "window_end": now.isoformat(),
            "latest_contact_ts": latest_ts,
        })
    except Exception as exc:
        logger.error("api/risk-chart-data error: %s", exc)
        return jsonify({"series": [], "has_data": False, "latest_contact_ts": ""})


# ════════════════════════════════════════════════════════════════════
# SocketIO Event Handlers
# ════════════════════════════════════════════════════════════════════

@socketio.on("connect")
def handle_connect():
    logger.debug("SocketIO client connected: %s", request.sid)
    emit("connected", {"msg": "MDR AI System connected."})


@socketio.on("disconnect")
def handle_disconnect():
    sid = request.sid
    _stream_state.pop(sid, None)
    try:
        from services.live_stream_service import clear_session
        clear_session(sid)
    except Exception:
        pass
    logger.debug("SocketIO client disconnected: %s", sid)


@socketio.on("request_stats")
def handle_request_stats():
    """Client requests a fresh stats push."""
    try:
        from models.contact_model import Contact
        from models.patient_model import Patient
        from services.threshold_service import get_effective_thresholds
        thresholds = get_effective_thresholds()
        emit("stats_update", {
            "active_persons":        Contact.count_active_persons(hours=24),
            "contacts_today":       Contact.count_today(),
            "registered_patients":  len(Patient.get_all_active()),
            "high_risk_count":      len(Contact.get_high_risk(float(thresholds.get("high_risk_score", 0.61)))),
        })
    except Exception as exc:
        logger.error("SocketIO request_stats error: %s", exc)


@socketio.on("stream_frame")
def handle_stream_frame(payload):
    """
    Real-time webcam frame analysis endpoint over SocketIO.
    Payload: { image: "data:image/jpeg;base64,...", ts: <number> }.
    """
    try:
        if not isinstance(payload, dict):
            return

        sid = request.sid
        now = time.time()
        # Limit processing to 2 FPS per client to keep CPU stable.
        last_processed = _stream_state.get(sid, 0.0)
        if now - last_processed < 0.5:
            return
        _stream_state[sid] = now

        raw_image = payload.get("image")
        if not raw_image or not isinstance(raw_image, str):
            return

        if "," in raw_image:
            raw_image = raw_image.split(",", 1)[1]

        frame_bytes = base64.b64decode(raw_image)
        np_frame = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_frame, cv2.IMREAD_COLOR)
        if frame is None:
            return

        frame_small = cv2.resize(frame, (416, 312))
        from services.live_stream_service import analyze_live_frame

        ward = str(payload.get("ward") or "general_ward")
        camera_id = str(payload.get("camera_id") or "webcam")
        result = analyze_live_frame(
            frame_small,
            sid=sid,
            ward=ward,
            camera_id=camera_id,
            socketio=socketio,
        )
        emit("stream_analysis", result)
    except Exception as exc:
        logger.debug("stream_frame error: %s", exc)
        emit("stream_analysis", {
            "timestamp": datetime.utcnow().isoformat(),
            "persons_detected": 0,
            "mdr_candidates": 0,
            "status": "error",
        })




def broadcast_detection(track_id: str, is_mdr: bool, risk_score: float = 0.0):
    """
    Called from the processing pipeline to push detection events to all clients.
    """
    try:
        socketio.emit("detection", {
            "track_id":   track_id,
            "is_mdr":     is_mdr,
            "risk_score": round(risk_score, 4),
        })
    except Exception as exc:
        logger.error("broadcast_detection error: %s", exc)
