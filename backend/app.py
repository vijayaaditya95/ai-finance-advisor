"""Flask API for the AI Finance Advisor."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from backend.ml_pipeline import insights_payload, train_and_save
from backend.utils import default_data_path, load_transactions, save_upload, validate_and_normalize

ACTIVE_UPLOAD = Path(__file__).resolve().parent.parent / "uploaded_data.csv"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_data_path() -> Path:
    if ACTIVE_UPLOAD.exists():
        return ACTIVE_UPLOAD
    return default_data_path()


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw))


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "service": "ai-finance-advisor"})

    @app.get("/api/insights")
    def insights():
        try:
            df = load_transactions(_resolve_data_path())
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(insights_payload(df))

    @app.post("/api/upload")
    def upload():
        if "file" not in request.files:
            return jsonify({"error": 'Missing file field (expected name: "file")'}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "Empty filename"}), 400
        raw = f.read()
        if not raw:
            return jsonify({"error": "Empty file"}), 400
        try:
            df = validate_and_normalize(_read_csv_bytes(raw))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        save_upload(raw, ACTIVE_UPLOAD)
        try:
            train_and_save(df)
        except ValueError as e:
            ACTIVE_UPLOAD.unlink(missing_ok=True)
            return jsonify({"error": f"Data valid but training failed: {e}"}), 400
        return jsonify(
            {
                "ok": True,
                "rows": len(df),
                "message": "File saved and model refreshed.",
            }
        )

    @app.post("/api/train")
    def train():
        try:
            df = load_transactions(_resolve_data_path())
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        try:
            out = train_and_save(df)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(out)

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
