"""
routes/dashboard_routes.py — Main dashboard, live feed, and patient management.
"""

import logging
import os
from datetime import datetime

from flask import (Blueprint, flash, jsonify, redirect,
                   render_template, request, url_for)
from flask_login import current_user, login_required
from bson import ObjectId

logger = logging.getLogger(__name__)

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
@login_required
def index():
    """Render the main analytics dashboard."""
    try:
        from models.contact_model import Contact
        from models.patient_model import Patient
        from services.alert_service import get_recent_alerts
        from services.risk_service import get_model_metrics
        from services.threshold_service import get_effective_thresholds

        thresholds      = get_effective_thresholds()
        recent_contacts = Contact.get_recent(limit=20)
        high_risk       = Contact.get_high_risk(threshold=float(thresholds.get("high_risk_score", 0.61)))
        alerts          = get_recent_alerts(limit=10)
        metrics         = get_model_metrics()
        patients        = Patient.get_all_active()
        contacts_today  = Contact.count_today()
        active_persons  = Contact.count_active_persons(hours=24)

        # ── Risk level distribution for chart ──────────────────────────────
        all_recent = Contact.get_recent(limit=200)
        level_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
        for c in all_recent:
            lvl = (c.risk_level or "").strip().title()
            if lvl in level_counts:
                level_counts[lvl] += 1

        return render_template(
            "dashboard.html",
            recent_contacts=recent_contacts,
            high_risk_contacts=high_risk,
            alerts=alerts,
            model_metrics=metrics,
            patients=patients,
            contacts_today=contacts_today,
            level_counts=level_counts,
            active_persons=active_persons,
        )
    except Exception as exc:
        logger.error("dashboard.index error: %s", exc)
        flash("Could not load dashboard data.", "danger")
        return render_template("dashboard.html",
                               recent_contacts=[], high_risk_contacts=[],
                               alerts=[], model_metrics={}, patients=[],
                               contacts_today=0, level_counts={},
                               active_persons=0)


@dashboard_bp.route("/register-patient", methods=["GET", "POST"])
@login_required
def register_patient():
    """Admin/Doctor: register a new MDR patient with face image upload."""
    from utils.decorators import doctor_or_admin_required

    if current_user.role not in ("admin", "super_admin", "doctor", "ward_admin"):
        flash("Access denied.", "danger")
        return redirect(url_for("dashboard.index"))

    if request.method == "POST":
        try:
            name       = request.form.get("name", "").strip()
            patient_id = request.form.get("patient_id", "").strip()
            ward       = request.form.get("ward", "general_ward").strip()
            mdr_type   = request.form.get("mdr_type", "").strip()
            face_file  = request.files.get("face_image")

            if not all([name, patient_id, ward, mdr_type, face_file]):
                flash("All fields including face image are required.", "warning")
                return render_template("register_patient.html")

            from flask import current_app
            from utils.helpers import save_upload
            from services.face_service import generate_embedding
            from models.patient_model import Patient

            # Save image temporarily to generate embedding
            upload_folder = current_app.config["UPLOAD_FOLDER"]
            filename = save_upload(face_file, upload_folder, kind="image")
            if not filename:
                flash("Invalid image file.", "danger")
                return render_template("register_patient.html")

            img_path  = os.path.join(upload_folder, filename)
            embedding = generate_embedding(img_path)

            if not embedding:
                try:
                    os.remove(img_path)
                except Exception:
                    pass
                flash("No face detected in uploaded image. Please retry.", "warning")
                return render_template("register_patient.html")

            from services.mongo_storage_service import save_patient_photo

            photo_file_id = save_patient_photo(
                img_path,
                patient_id=patient_id,
                original_filename=face_file.filename or filename,
            )

            # Remove temp disk copy after MongoDB GridFS save
            try:
                os.remove(img_path)
            except Exception:
                pass

            if not photo_file_id:
                flash("Failed to store patient photo in MongoDB.", "danger")
                return render_template("register_patient.html")

            patient = Patient.create(
                name=name,
                patient_id=patient_id,
                ward=ward,
                mdr_type=mdr_type,
                embeddings=[embedding],
                registered_by=current_user.id,
                photo_file_id=photo_file_id,
                photo_filename=face_file.filename or filename,
            )

            if patient:
                flash(f"Patient '{name}' registered successfully.", "success")
                logger.info("Patient registered: %s by %s", name, current_user.email)
                return redirect(url_for("dashboard.index"))
            else:
                flash("Failed to save patient record.", "danger")
        except Exception as exc:
            logger.error("register_patient error: %s", exc)
            flash("An error occurred during registration.", "danger")

    return render_template("register_patient.html")


@dashboard_bp.route("/live-feed")
@login_required
def live_feed():
    """Render the live camera feed page."""
    cameras = [
        {"id": "cam_01", "name": "Ward A - Camera 1", "ward": "general_ward"},
        {"id": "cam_02", "name": "Ward B - Camera 2", "ward": "icu"},
        {"id": "cam_03", "name": "Isolation - Camera 3", "ward": "isolation"},
    ]
    return render_template("live_feed.html", cameras=cameras)


@dashboard_bp.route("/alerts")
@login_required
def alerts():
    """Show all recent alerts."""
    from services.alert_service import get_recent_alerts
    all_alerts = get_recent_alerts(limit=100)
    return render_template("alerts.html", alerts=all_alerts)


@dashboard_bp.route("/alerts/<alert_id>/action", methods=["POST"])
@login_required
def alert_action(alert_id):
    """Apply acknowledge/dismiss/escalate/resolve to an alert."""
    try:
        from services.alert_service import update_alert_status
        payload = request.get_json(silent=True) or {}
        action = (request.form.get("action") or payload.get("action") or "").strip().lower()
        ok = update_alert_status(alert_id=alert_id, action=action, actor=getattr(current_user, "email", ""))
        if not ok:
            return jsonify({"success": False, "error": "Invalid action or alert"}), 400
        return jsonify({"success": True, "alert_id": alert_id, "action": action})
    except Exception as exc:
        logger.error("alert_action error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 500


@dashboard_bp.route("/patients/<patient_id>/photo")
@login_required
def patient_photo(patient_id):
    """Serve the permanently stored patient registration photo from MongoDB GridFS."""
    try:
        from flask import Response
        from app import mongo
        from services.mongo_storage_service import get_photo

        patient = mongo.db.patients.find_one({"_id": ObjectId(patient_id)})
        if not patient or not patient.get("photo_file_id"):
            return "Photo not found", 404

        result = get_photo(str(patient["photo_file_id"]))
        if not result:
            return "Photo not found", 404

        data, content_type, _ = result
        return Response(data, mimetype=content_type)
    except Exception as exc:
        logger.error("patient_photo error: %s", exc)
        return "Photo not found", 404


@dashboard_bp.route("/patients/<patient_id>")
@login_required
def patient_profile(patient_id):
    """Patient profile with contact timeline and trend."""
    try:
        from app import mongo
        from models.contact_model import Contact

        patient = mongo.db.patients.find_one({"_id": ObjectId(patient_id)})
        if not patient:
            flash("Patient not found.", "warning")
            return redirect(url_for("dashboard.index"))

        patient_name = patient.get("name", "")
        patient_code = patient.get("patient_id", "")
        contacts = Contact.get_filtered(patient=patient_name or patient_code, limit=300)
        rows = [c.to_dict() for c in contacts]

        trend = {}
        for row in rows:
            ts = row.get("timestamp", "")[:10]
            if not ts:
                continue
            trend.setdefault(ts, {"total": 0, "high": 0})
            trend[ts]["total"] += 1
            if row.get("risk_level") in ("High", "Critical"):
                trend[ts]["high"] += 1

        timeline = sorted(
            [{"date": k, **v} for k, v in trend.items()],
            key=lambda x: x["date"],
        )

        patient["_id"] = str(patient["_id"])
        event_timeline = []
        for row in rows[:120]:
            ts = (row.get("timestamp", "") or "")[:16]
            event_timeline.append(
                f"On {ts}, {patient_name or patient_code} was within "
                f"{float(row.get('distance_meters') or 0):.2f}m of "
                f"{row.get('person_b_name') or row.get('person_b_id') or 'Unknown'} "
                f"for {float(row.get('duration_seconds') or 0):.1f}s."
            )

        return render_template(
            "patient_profile.html",
            patient=patient,
            contacts=rows,
            timeline=timeline,
            event_timeline=event_timeline,
            now=datetime.utcnow().isoformat(),
        )
    except Exception as exc:
        logger.error("patient_profile error: %s", exc)
        flash("Could not load patient profile.", "danger")
        return redirect(url_for("dashboard.index"))
