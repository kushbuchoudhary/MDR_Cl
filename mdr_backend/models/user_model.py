"""
models/user_model.py — User document model for MongoDB.
Handles creation, retrieval, and password management for all users.
"""

import logging
import threading
from datetime import datetime
from bson import ObjectId
from flask_login import UserMixin
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHash
from app import mongo

# Use Argon2 instead of bcrypt for faster hashing
argon2_hasher = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=1)

logger = logging.getLogger(__name__)

# ── Valid roles ───────────────────────────────────────────────────────────────
ROLES = (
    "super_admin",
    "admin",
    "ward_admin",
    "infection_control_officer",
    "doctor",
    "nurse",
    "viewer",
)


class User(UserMixin):
    """
    Represents a hospital system user.
    Wraps a MongoDB document and provides Flask-Login integration.
    """

    def __init__(self, doc: dict):
        self._doc = doc

    # ── Flask-Login interface ─────────────────────────────────────────────────
    def get_id(self) -> str:
        return str(self._doc["_id"])

    @property
    def id(self) -> str:
        return str(self._doc["_id"])

    @property
    def full_name(self) -> str:
        return self._doc.get("full_name", "")

    @property
    def email(self) -> str:
        return self._doc.get("email", "")

    @property
    def role(self) -> str:
        return self._doc.get("role", "viewer")

    @property
    def is_admin(self) -> bool:
        return self.role in ("admin", "super_admin")

    @property
    def is_doctor(self) -> bool:
        return self.role == "doctor"

    # ── CRUD helpers ──────────────────────────────────────────────────────────
    @staticmethod
    def create(full_name: str, email: str, password: str, role: str = "viewer") -> "User | None":
        """
        Hash password and insert a new user document.
        Returns the created User or None on failure.
        """
        try:
            if role not in ROLES:
                raise ValueError(f"Invalid role: {role}")

            email_lower = email.lower().strip()
            
            # Check for duplicate email
            if mongo.db.users.find_one({"email": email_lower}):
                logger.warning("Signup attempt with existing email: %s", email)
                return None

            # Use Argon2 for faster hashing (instead of bcrypt)
            pw_hash = argon2_hasher.hash(password)
            doc = {
                "full_name": full_name.strip(),
                "email": email_lower,
                "password_hash": pw_hash,
                "role": role,
                "created_at": datetime.utcnow(),
                "last_login": None,
                "is_active": True,
                "storage": "mongodb",
                "signup_source": "web",
            }
            result = mongo.db.users.insert_one(doc)
            doc["_id"] = result.inserted_id
            logger.info("New user created: %s (%s)", email, role)
            return User(doc)
        except Exception as exc:
            logger.error("User.create error: %s", exc)
            return None

    @staticmethod
    def get_by_email(email: str) -> "User | None":
        """Fetch a user by email address (case-insensitive)."""
        try:
            doc = mongo.db.users.find_one({"email": email.lower().strip()})
            return User(doc) if doc else None
        except Exception as exc:
            logger.error("User.get_by_email error: %s", exc)
            return None

    @staticmethod
    def get_by_id(user_id: str) -> "User | None":
        """Fetch a user by their MongoDB ObjectId string."""
        try:
            doc = mongo.db.users.find_one({"_id": ObjectId(user_id)})
            return User(doc) if doc else None
        except Exception as exc:
            logger.error("User.get_by_id error: %s", exc)
            return None

    @staticmethod
    def get_all() -> list:
        """Return all users as a list of User objects."""
        try:
            return [User(d) for d in mongo.db.users.find()]
        except Exception as exc:
            logger.error("User.get_all error: %s", exc)
            return []

    def check_password(self, password: str) -> bool:
        """Verify a plaintext password against the stored hash."""
        try:
            argon2_hasher.verify(self._doc["password_hash"], password)
            return True
        except (VerifyMismatchError, InvalidHash):
            return False
        except Exception as exc:
            logger.error("check_password error: %s", exc)
            return False

    def update_last_login(self):
        """Stamp the current UTC time as last_login (async, non-blocking)."""
        def _async_update():
            try:
                mongo.db.users.update_one(
                    {"_id": self._doc["_id"]},
                    {"$set": {"last_login": datetime.utcnow()}},
                )
            except Exception as exc:
                logger.debug("async update_last_login error: %s", exc)
        
        # Run in background thread to not block login response
        thread = threading.Thread(target=_async_update, daemon=True)
        thread.start()

    def to_dict(self) -> dict:
        """Return a JSON-safe representation (no password hash)."""
        return {
            "id": self.id,
            "full_name": self.full_name,
            "email": self.email,
            "role": self.role,
            "created_at": self._doc.get("created_at", "").isoformat()
            if self._doc.get("created_at")
            else "",
        }
