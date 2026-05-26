"""
routes/auth_routes.py — Login, signup, and logout endpoints.
Optimized for fast authentication with async password hashing.
"""

import logging
import threading

from flask import (Blueprint, flash, redirect, render_template,
                   request, url_for)
from flask_login import current_user, login_required, login_user, logout_user

logger = logging.getLogger(__name__)

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Handle GET (render form) and POST (authenticate user)."""
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    if request.method == "POST":
        try:
            email    = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            remember = bool(request.form.get("remember_me"))

            from models.user_model import User
            user = User.get_by_email(email)

            if user and user.check_password(password):
                login_user(user, remember=remember)
                user.update_last_login()
                flash(f"Welcome back, {user.full_name}!", "success")
                logger.info("User logged in: %s", email)

                next_page = request.args.get("next")
                return redirect(next_page or url_for("dashboard.index"))
            else:
                flash("Invalid email or password.", "danger")
                logger.warning("Failed login attempt for: %s", email)
        except Exception as exc:
            logger.error("Login error: %s", exc)
            flash("An error occurred. Please try again.", "danger")

    return render_template("login.html")


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    """Handle GET (render form) and POST (create new user)."""
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    if request.method == "POST":
        try:
            full_name = request.form.get("full_name", "").strip()
            email     = request.form.get("email", "").strip().lower()
            password  = request.form.get("password", "")
            confirm   = request.form.get("confirm_password", "")
            role      = request.form.get("role", "viewer")

            # ── Basic validation ──────────────────────────────────────────────
            if not all([full_name, email, password, confirm]):
                flash("All fields are required.", "warning")
                return render_template("signup.html")

            if password != confirm:
                flash("Passwords do not match.", "warning")
                return render_template("signup.html")

            if len(password) < 8:
                flash("Password must be at least 8 characters.", "warning")
                return render_template("signup.html")

            from models.user_model import User, ROLES
            if role not in ROLES:
                flash("Invalid role selected.", "warning")
                return render_template("signup.html")

            user = User.create(full_name, email, password, role)
            if user:
                login_user(user)
                flash(
                    f"Account created and saved permanently in MongoDB. Welcome, {full_name}.",
                    "success",
                )
                logger.info("New user registered in MongoDB: %s (%s)", email, role)
                return redirect(url_for("dashboard.index"))
            else:
                flash(
                    "Registration failed — email may already exist, or MongoDB is not running.",
                    "danger",
                )
        except Exception as exc:
            logger.error("Signup error: %s", exc)
            flash("Registration failed. Please try again.", "danger")

    return render_template("signup.html")


@auth_bp.route("/logout")
@login_required
def logout():
    """Log the current user out and redirect to login."""
    name = current_user.full_name
    logout_user()
    flash(f"Goodbye, {name}. You have been logged out.", "info")
    logger.info("User logged out: %s", name)
    return redirect(url_for("auth.login"))
