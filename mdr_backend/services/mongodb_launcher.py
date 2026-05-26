"""
services/mongodb_launcher.py — Start MongoDB automatically when the app starts.
If localhost:27017 is already up, does nothing.
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_DB_PATH = _BACKEND_DIR / "data" / "db"
_LOG_PATH = _BACKEND_DIR / "data" / "mongod.log"
_mongod_proc = None


def _mongo_uri() -> str:
    return os.environ.get("MONGO_URI", "mongodb://localhost:27017/mdr_ai_system")


def is_mongo_running(uri: str = None, timeout_sec: float = 2.0) -> bool:
    """Return True if MongoDB accepts a ping at the configured URI."""
    uri = uri or _mongo_uri()
    try:
        from pymongo import MongoClient

        client = MongoClient(uri, serverSelectionTimeoutMS=int(timeout_sec * 1000))
        client.admin.command("ping")
        return True
    except Exception:
        return False


def _find_mongod() -> Path | None:
    """Locate mongod.exe on Windows."""
    if sys.platform != "win32":
        return None

    candidates = [
        Path(r"C:\Program Files\MongoDB\Server\8.2\bin\mongod.exe"),
        Path(r"C:\Program Files\MongoDB\Server\8.0\bin\mongod.exe"),
        Path(r"C:\Program Files\MongoDB\Server\7.0\bin\mongod.exe"),
    ]
    for path in candidates:
        if path.is_file():
            return path

    root = Path(r"C:\Program Files\MongoDB")
    if root.is_dir():
        for path in root.rglob("mongod.exe"):
            return path
    return None


def _try_windows_service() -> bool:
    """Attempt to start the MongoDB Windows service (no-op if already running)."""
    if sys.platform != "win32":
        return False
    try:
        result = subprocess.run(
            ["sc", "query", "MongoDB"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if "RUNNING" in (result.stdout or ""):
            return True
        subprocess.run(
            ["sc", "start", "MongoDB"],
            capture_output=True,
            timeout=30,
        )
        return is_mongo_running(timeout_sec=3.0)
    except Exception as exc:
        logger.debug("Windows MongoDB service start skipped: %s", exc)
        return False


def _start_mongod_process() -> bool:
    """Launch mongod in the background using the project data/db folder."""
    global _mongod_proc

    mongod = _find_mongod()
    if not mongod:
        logger.warning(
            "mongod.exe not found. Install MongoDB or run start-mongodb.ps1 manually."
        )
        return False

    _DB_PATH.mkdir(parents=True, exist_ok=True)
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    args = [
        str(mongod),
        "--dbpath",
        str(_DB_PATH),
        "--logpath",
        str(_LOG_PATH),
        "--bind_ip",
        "127.0.0.1",
        "--port",
        "27017",
    ]

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    try:
        _mongod_proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        logger.info("Starting MongoDB (mongod pid=%s, dbpath=%s)", _mongod_proc.pid, _DB_PATH)
        return True
    except Exception as exc:
        logger.error("Failed to launch mongod: %s", exc)
        return False


def ensure_mongodb_running(wait_seconds: int = 20) -> bool:
    """
    Ensure MongoDB is reachable before the Flask app uses it.
    Returns True if ping succeeds, False otherwise.
    """
    uri = _mongo_uri()

    if is_mongo_running(uri):
        logger.info("MongoDB is already running.")
        return True

    logger.info("MongoDB not detected — attempting to start automatically...")

    if _try_windows_service() and is_mongo_running(uri):
        logger.info("MongoDB started via Windows service.")
        return True

    if not _start_mongod_process():
        return False

    for i in range(wait_seconds):
        time.sleep(1)
        if is_mongo_running(uri):
            logger.info("MongoDB is ready (waited %ds).", i + 1)
            return True

    logger.error(
        "MongoDB did not become ready within %ds. Check %s or run start-mongodb.ps1.",
        wait_seconds,
        _LOG_PATH,
    )
    return False
