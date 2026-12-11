"""Convenience entry point to launch the BloodEye Flask application."""

from __future__ import annotations

import os

from app import app

if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")
    print(f"Starting BloodGroup App at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug, threaded=True)
