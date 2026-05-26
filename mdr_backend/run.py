"""
run.py — Entry point for the MDR AI System.
Run with:  python run.py
Or via Gunicorn:  gunicorn run:app
"""

import logging
import os

logger = logging.getLogger(__name__)

# Auto-start MongoDB before the app connects (skip in production if MONGO_AUTO_START=0)
if os.environ.get("MONGO_AUTO_START", "1") != "0":
    from services.mongodb_launcher import ensure_mongodb_running

    if not ensure_mongodb_running():
        logger.warning(
            "MongoDB is not available — signup/patient save will fail until MongoDB is running."
        )

from app import create_app, socketio

# Create the Flask app instance (used by Gunicorn via `run:app`)
app = create_app()


if __name__ == "__main__":
    # ── Development server ─────────────────────────────────────────────────────
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "development") == "development"

    logger.info("Starting MDR AI System on http://0.0.0.0:%d", port)

    # Use SocketIO's run() so WebSocket events work in development
    socketio.run(
        app,
        host="0.0.0.0",
        port=port,
        debug=debug,
        use_reloader=False,
        log_output=True,
    )
