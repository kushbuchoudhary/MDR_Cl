"""
routes/admin_routes.py — Admin-only management: users, model retraining, system stats.
"""

import logging

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from utils.decorators import admin_required

logger = logging.getLogger(__name__)

admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/")
@login_required
@admin_required
def index():
    """Admin control panel."""
    try:
        from models.user_model import User
        from models.patient_model import Patient
        from services.risk_service import get_model_metrics
        from services.threshold_service import get_effective_thresholds
        from app import mongo

        users    = User.get_all()
        patients = Patient.get_all(include_inactive=True)
        metrics  = get_model_metrics()

        # Quick stats
        total_contacts = mongo.db.contacts.count_documents({})
        total_alerts   = mongo.db.alerts.count_documents({})

        return render_template(
            "admin.html",
            users=users,
            patients=patients,
            model_metrics=metrics,
            total_contacts=total_contacts,
            total_alerts=total_alerts,
            thresholds=get_effective_thresholds(),
        )
    except Exception as exc:
        logger.error("admin.index error: %s", exc)
        flash("Error loading admin panel.", "danger")
        return render_template("admin.html", users=[], patients=[],
                               model_metrics={}, total_contacts=0, total_alerts=0,
                               thresholds={"distance_meters": 2.0, "duration_seconds": 30, "high_risk_score": 0.61})


@admin_bp.route("/thresholds", methods=["POST"])
@login_required
@admin_required
def save_thresholds():
    """Save global threshold configuration."""
    try:
        from services.threshold_service import upsert_threshold
        distance_meters = float(request.form.get("distance_meters", 2.0))
        duration_seconds = float(request.form.get("duration_seconds", 30))
        high_risk_score = float(request.form.get("high_risk_score", 0.61))
        scope = request.form.get("scope", "global").strip()
        ward = request.form.get("ward", "").strip()
        patient_id = request.form.get("patient_id", "").strip()
        ok = upsert_threshold(
            scope=scope,
            distance_meters=distance_meters,
            duration_seconds=duration_seconds,
            high_risk_score=high_risk_score,
            ward=ward,
            patient_id=patient_id,
            updated_by=getattr(current_user, "email", ""),
        )
        flash("Thresholds updated." if ok else "Failed to update thresholds.", "success" if ok else "danger")
    except Exception as exc:
        logger.error("save_thresholds error: %s", exc)
        flash("Could not save thresholds.", "danger")
    return redirect(url_for("admin.index"))


@admin_bp.route("/retrain", methods=["POST"])
@login_required
@admin_required
def retrain():
    """Trigger ML model retraining."""
    try:
        from services.risk_service import retrain_model
        metrics = retrain_model()
        if metrics:
            source = metrics.get("training_source", "unknown")
            n = metrics.get("n_samples", 0)
            flash(
                f"Model retrained on {source} data ({n} samples). "
                f"AUC={metrics.get('roc_auc', 'N/A')}  F1={metrics.get('f1_score', 'N/A')}",
                "success",
            )
            logger.info("Admin triggered retraining. Metrics: %s", metrics)
        else:
            flash("Retraining failed — check server logs.", "danger")
    except Exception as exc:
        logger.error("retrain error: %s", exc)
        flash("Retraining error.", "danger")
    return redirect(url_for("admin.index"))


@admin_bp.route("/delete-user/<user_id>", methods=["POST"])
@login_required
@admin_required
def delete_user(user_id):
    """Remove a user account (cannot delete yourself)."""
    try:
        from flask_login import current_user
        if str(user_id) == str(current_user.id):
            flash("You cannot delete your own account.", "warning")
            return redirect(url_for("admin.index"))

        from app import mongo
        from bson import ObjectId
        mongo.db.users.delete_one({"_id": ObjectId(user_id)})
        flash("User deleted.", "success")
        logger.info("User %s deleted by admin %s", user_id, current_user.email)
    except Exception as exc:
        logger.error("delete_user error: %s", exc)
        flash("Could not delete user.", "danger")
    return redirect(url_for("admin.index"))


@admin_bp.route("/delete-patient/<patient_id>", methods=["POST"])
@login_required
@admin_required
def delete_patient(patient_id):
    """Permanently delete patient from MongoDB and backup file."""
    try:
        from models.patient_model import Patient
        if Patient.hard_delete(patient_id):
            flash("Patient permanently deleted.", "success")
        else:
            flash("Could not delete patient.", "danger")
    except Exception as exc:
        logger.error("delete_patient error: %s", exc)
        flash("Could not delete patient.", "danger")
    return redirect(url_for("admin.index"))


@admin_bp.route("/reactivate-patient/<patient_id>", methods=["POST"])
@login_required
@admin_required
def reactivate_patient(patient_id):
    """Reactivate a previously hidden patient."""
    try:
        from app import mongo
        from bson import ObjectId
        result = mongo.db.patients.update_one(
            {"_id": ObjectId(patient_id)},
            {"$set": {"is_active": True}},
        )
        if result.modified_count:
            doc = mongo.db.patients.find_one({"_id": ObjectId(patient_id)})
            if doc:
                from services.patient_store_service import upsert_patient_backup
                upsert_patient_backup(doc)
            flash("Patient reactivated.", "success")
        else:
            flash("Patient not found or already active.", "warning")
    except Exception as exc:
        logger.error("reactivate_patient error: %s", exc)
        flash("Could not reactivate patient.", "danger")
    return redirect(url_for("admin.index"))


@admin_bp.route("/deactivate-patient/<patient_id>", methods=["POST"])
@login_required
@admin_required
def deactivate_patient(patient_id):
    """Deactivate (hide) an MDR patient — still kept in MongoDB."""
    try:
        from app import mongo
        from bson import ObjectId
        result = mongo.db.patients.update_one(
            {"_id": ObjectId(patient_id)},
            {"$set": {"is_active": False}},
        )
        if result.modified_count:
            doc = mongo.db.patients.find_one({"_id": ObjectId(patient_id)})
            if doc:
                from services.patient_store_service import upsert_patient_backup
                upsert_patient_backup(doc)
        flash("Patient deactivated.", "success")
    except Exception as exc:
        logger.error("deactivate_patient error: %s", exc)
        flash("Could not deactivate patient.", "danger")
    return redirect(url_for("admin.index"))
