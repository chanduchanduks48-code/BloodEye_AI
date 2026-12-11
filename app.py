"""BloodEye: Blood Group Detection Using Eye Images - Flask Web Application."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".cache" / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".cache" / "matplotlib"))

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from feature_Code_fundus import extract_fundus_features
from feature_Code_sclera import extract_sclera_features
from training import (
    BLOOD_GROUPS,
    DATASET_SCHEMA_FEATURES,
    build_feature_vector,
    generate_reference_dataset,
    resolve_feature_columns,
    train_and_evaluate,
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def create_app(config_overrides: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask BloodEye application."""
    app = Flask(
        __name__,
        static_folder=str(BASE_DIR / "static"),
        template_folder=str(BASE_DIR / "templates"),
    )

    app.config["SECRET_KEY"] = os.getenv(
        "SECRET_KEY",
        "bloodeye-local-flask-session-secret-change-in-production-2025",
    )
    app.config["UPLOAD_FOLDER"] = str(BASE_DIR / "uploads")
    app.config["DATABASE"] = str(BASE_DIR / "database.db")
    app.config["DATASET_PATH"] = str(BASE_DIR / "Dataset.csv")
    app.config["MODEL_DIR"] = str(BASE_DIR)
    app.config["PLOTS_DIR"] = str(BASE_DIR / "static" / "images")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    if config_overrides:
        app.config.update(config_overrides)

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["PLOTS_DIR"]).mkdir(parents=True, exist_ok=True)

    # In-process model cache keyed by file modification time
    model_cache: dict[str, Any] = {
        "mtime": None,
        "model": None,
        "scaler": None,
        "encoder": None,
        "meta": None,
    }

    def get_db() -> sqlite3.Connection:
        if "db" not in g:
            conn = sqlite3.connect(app.config["DATABASE"])
            conn.row_factory = sqlite3.Row
            g.db = conn
        return g.db

    @app.teardown_appcontext
    def close_db(_exc: BaseException | None = None) -> None:
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    def init_db() -> None:
        conn = sqlite3.connect(app.config["DATABASE"])
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    fundus_image TEXT NOT NULL,
                    sclera_image TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    predicted_blood_group TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    init_db()

    def allowed_file(filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

    def save_uploaded_image(file_storage: Any, prefix: str) -> str:
        if not file_storage or not file_storage.filename:
            raise ValueError("Please select an image file.")
        if not allowed_file(file_storage.filename):
            raise ValueError("Unsupported file type. Please upload a PNG, JPG, or JPEG image.")
        clean_name = secure_filename(file_storage.filename) or f"{prefix}.png"
        unique_name = f"{prefix}_{uuid.uuid4().hex[:10]}_{clean_name}"
        dest = Path(app.config["UPLOAD_FOLDER"]) / unique_name
        file_storage.save(dest)
        return unique_name

    def load_artifacts() -> tuple[Any, Any, Any, dict[str, Any]]:
        import tensorflow as tf

        model_dir = Path(app.config["MODEL_DIR"])
        model_path = model_dir / "trained_model.h5"
        scaler_path = model_dir / "scaler.pkl"
        encoder_path = model_dir / "encoder.pkl"
        meta_path = model_dir / "model_meta.json"

        if not (model_path.is_file() and scaler_path.is_file() and encoder_path.is_file()):
            raise FileNotFoundError(
                "Trained model artifacts are not available yet. Please run training on the Training page."
            )

        mtime = model_path.stat().st_mtime
        if model_cache["mtime"] != mtime or model_cache["model"] is None:
            model_cache["model"] = tf.keras.models.load_model(model_path, compile=False)
            model_cache["scaler"] = joblib.load(scaler_path)
            model_cache["encoder"] = joblib.load(encoder_path)
            if meta_path.is_file():
                with open(meta_path, "r", encoding="utf-8") as handle:
                    model_cache["meta"] = json.load(handle)
            else:
                model_cache["meta"] = {"feature_schema": "dataset_10"}
            model_cache["mtime"] = mtime

        return (
            model_cache["model"],
            model_cache["scaler"],
            model_cache["encoder"],
            model_cache["meta"] or {"feature_schema": "dataset_10"},
        )

    def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not session.get("user_id"):
                if request.accept_mimetypes.best == "application/json" and request.is_json:
                    return jsonify({"error": "Authentication required."}), 401
                flash("Please log in to continue.", "warning")
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped

    def _is_ajax_request() -> bool:
        return request.headers.get("X-Requested-With") == "XMLHttpRequest"

    @app.context_processor
    def inject_auth_context() -> dict[str, Any]:
        return {
            "logged_in_user": session.get("username"),
            "is_logged_in": bool(session.get("user_id")),
        }

    # --- Public & Authentication Routes ---

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if len(username) < 2:
                flash("Username must be at least 2 characters long.", "danger")
                return render_template("register.html"), 400
            if len(password) < 3:
                flash("Password must be at least 3 characters long.", "danger")
                return render_template("register.html"), 400

            db = get_db()
            existing = db.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            if existing:
                flash("Username already exists. Please choose another or login.", "danger")
                return render_template("register.html"), 409

            db.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, generate_password_hash(password)),
            )
            db.commit()
            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            db = get_db()
            user = db.execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()

            if user and check_password_hash(user["password_hash"], password):
                session.clear()
                session["user_id"] = int(user["id"])
                session["username"] = str(user["username"])
                return redirect(url_for("working"))

            flash("Invalid credentials.", "danger")
            return render_template("login.html"), 401

        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("index"))

    # --- Protected Workflow Pages ---

    @app.route("/working")
    @login_required
    def working():
        return render_template("working.html")

    @app.route("/uploads/<path:filename>")
    @login_required
    def uploaded_file(filename: str):
        safe_name = Path(filename).name
        return send_from_directory(app.config["UPLOAD_FOLDER"], safe_name)

    @app.route("/fundus_upload", methods=["GET", "POST"])
    @login_required
    def fundus_upload():
        if request.method == "POST":
            try:
                file_obj = request.files.get("file") or request.files.get("fundus_image")
                saved_name = save_uploaded_image(file_obj, prefix="fundus")
                saved_path = Path(app.config["UPLOAD_FOLDER"]) / saved_name
                features = extract_fundus_features(saved_path)

                session["fundus_features"] = features
                session["fundus_image"] = saved_name
                session.pop("sclera_features", None)
                session.pop("sclera_image", None)
                session.pop("last_logged_pair", None)

                image_url = url_for("uploaded_file", filename=saved_name)
                if _is_ajax_request():
                    return jsonify({"status": "ok", "features": features, "image_url": image_url})

                return render_template(
                    "fundus_upload.html",
                    features=features,
                    image_url=image_url,
                )
            except Exception as exc:
                if _is_ajax_request():
                    return jsonify({"error": str(exc)}), 400
                flash(str(exc), "danger")
                return render_template("fundus_upload.html"), 400

        existing_img = session.get("fundus_image")
        return render_template(
            "fundus_upload.html",
            features=session.get("fundus_features"),
            image_url=url_for("uploaded_file", filename=existing_img) if existing_img else None,
        )

    @app.route("/sclera_upload", methods=["GET", "POST"])
    @login_required
    def sclera_upload():
        if not session.get("fundus_features"):
            if _is_ajax_request():
                return jsonify({"error": "Please upload and extract features from a Fundus image first."}), 400
            flash("Please upload a retinal fundus image first.", "warning")
            return redirect(url_for("fundus_upload"))

        if request.method == "POST":
            try:
                file_obj = request.files.get("file") or request.files.get("sclera_image")
                saved_name = save_uploaded_image(file_obj, prefix="sclera")
                saved_path = Path(app.config["UPLOAD_FOLDER"]) / saved_name
                features = extract_sclera_features(saved_path)

                session["sclera_features"] = features
                session["sclera_image"] = saved_name
                session.pop("last_logged_pair", None)

                image_url = url_for("uploaded_file", filename=saved_name)
                if _is_ajax_request():
                    return jsonify({"status": "ok", "features": features, "image_url": image_url})

                return render_template(
                    "sclera_upload.html",
                    features=features,
                    image_url=image_url,
                )
            except Exception as exc:
                if _is_ajax_request():
                    return jsonify({"error": str(exc)}), 400
                flash(str(exc), "danger")
                return render_template("sclera_upload.html"), 400

        existing_img = session.get("sclera_image")
        return render_template(
            "sclera_upload.html",
            features=session.get("sclera_features"),
            image_url=url_for("uploaded_file", filename=existing_img) if existing_img else None,
        )

    @app.route("/results")
    @login_required
    def results():
        fundus_feats = session.get("fundus_features")
        sclera_feats = session.get("sclera_features")
        if not fundus_feats or not sclera_feats:
            flash("Please complete both Fundus and Sclera feature extraction first.", "warning")
            return redirect(url_for("fundus_upload"))

        try:
            model, scaler, encoder, meta = load_artifacts()
        except FileNotFoundError as exc:
            flash(str(exc), "warning")
            return redirect(url_for("train"))

        schema = str(meta.get("feature_schema", "dataset_10"))
        vector = build_feature_vector(fundus_feats, sclera_feats, feature_schema=schema)
        scaled = scaler.transform(np.asarray([vector], dtype=np.float32))
        probs = model.predict(scaled, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        predicted_blood_group = str(encoder.inverse_transform([pred_idx])[0])

        combined_features = {**fundus_feats, **sclera_feats}

        pair_key = f"{session.get('fundus_image')}|{session.get('sclera_image')}"
        if session.get("last_logged_pair") != pair_key:
            db = get_db()
            db.execute(
                """
                INSERT INTO predictions (user_id, fundus_image, sclera_image, features_json, predicted_blood_group)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session["user_id"],
                    session.get("fundus_image", ""),
                    session.get("sclera_image", ""),
                    json.dumps(combined_features),
                    predicted_blood_group,
                ),
            )
            db.commit()
            session["last_logged_pair"] = pair_key

        return render_template(
            "results.html",
            combined_features=combined_features,
            predicted_blood_group=predicted_blood_group,
            fundus_image_url=url_for("uploaded_file", filename=session["fundus_image"])
            if session.get("fundus_image")
            else None,
            sclera_image_url=url_for("uploaded_file", filename=session["sclera_image"])
            if session.get("sclera_image")
            else None,
        )

    @app.route("/train", methods=["GET", "POST"])
    @login_required
    def train():
        meta_path = Path(app.config["MODEL_DIR"]) / "model_meta.json"
        current_meta: dict[str, Any] = {}
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as handle:
                current_meta = json.load(handle)

        if request.method == "POST":
            csv_file = request.files.get("dataset") or request.files.get("file")
            target_csv = Path(app.config["DATASET_PATH"])
            try:
                if csv_file and csv_file.filename:
                    if not csv_file.filename.lower().endswith(".csv"):
                        raise ValueError("Please upload a valid .csv dataset file.")
                    staged_path = Path(app.config["UPLOAD_FOLDER"]) / f"train_{uuid.uuid4().hex[:8]}.csv"
                    csv_file.save(staged_path)
                    try:
                        df_check = pd.read_csv(staged_path)
                        if "blood_group" not in df_check.columns:
                            raise ValueError("Uploaded CSV must contain a 'blood_group' column.")
                        resolve_feature_columns(df_check)
                        df_check.to_csv(target_csv, index=False)
                    finally:
                        staged_path.unlink(missing_ok=True)
                elif not target_csv.is_file():
                    generate_reference_dataset(target_csv)

                epochs = int(request.form.get("epochs", 150))
                epochs = max(5, min(epochs, 200))
                summary = train_and_evaluate(
                    csv_path=target_csv,
                    output_dir=app.config["MODEL_DIR"],
                    plots_dir=app.config["PLOTS_DIR"],
                    epochs=epochs,
                )
                model_cache["mtime"] = None
                msg = "Training and evaluation complete. Check the Accuracy page for results."
                if _is_ajax_request():
                    return jsonify({"status": "ok", "message": msg, "summary": summary})
                flash(msg, "success")
                return render_template("train.html", model_meta=summary)
            except Exception as exc:
                if _is_ajax_request():
                    return jsonify({"error": str(exc)}), 400
                flash(str(exc), "danger")
                return render_template("train.html", model_meta=current_meta), 400

        return render_template("train.html", model_meta=current_meta)

    @app.route("/analysis")
    @login_required
    def analysis():
        plots_dir = Path(app.config["PLOTS_DIR"])
        acc_loss_file = plots_dir / "accuracy_loss_graphs.png"
        cm_file = plots_dir / "confusion_matrix.png"
        meta_path = Path(app.config["MODEL_DIR"]) / "model_meta.json"

        meta: dict[str, Any] = {}
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)

        acc_v = int(acc_loss_file.stat().st_mtime) if acc_loss_file.is_file() else 0
        cm_v = int(cm_file.stat().st_mtime) if cm_file.is_file() else 0

        return render_template(
            "analysis.html",
            has_acc_loss=acc_loss_file.is_file(),
            has_cm=cm_file.is_file(),
            acc_loss_url=url_for("static", filename="images/accuracy_loss_graphs.png", v=acc_v),
            cm_url=url_for("static", filename="images/confusion_matrix.png", v=cm_v),
            model_meta=meta,
        )

    @app.route("/chart")
    @login_required
    def chart():
        csv_path = Path(app.config["DATASET_PATH"])
        if not csv_path.is_file():
            generate_reference_dataset(csv_path)

        df = pd.read_csv(csv_path)
        group_order = [bg for bg in BLOOD_GROUPS if bg in set(df["blood_group"].astype(str))]
        if not group_order:
            group_order = list(BLOOD_GROUPS)

        grouped = df.groupby("blood_group")
        series: dict[str, list[float]] = {}
        for feat in DATASET_SCHEMA_FEATURES:
            if feat in df.columns:
                vals = [round(float(grouped[feat].mean().get(bg, 0.0)), 4) for bg in group_order]
            else:
                vals = [0.0 for _ in group_order]
            series[feat] = vals

        chart_payload = {
            "labels": group_order,
            "series": series,
            "total_records": int(len(df)),
        }
        return render_template("chart.html", chart_data=chart_payload)

    @app.route("/api/health")
    def health():
        model_ready = (Path(app.config["MODEL_DIR"]) / "trained_model.h5").is_file()
        return jsonify({"status": "ok", "model_ready": model_ready}), 200

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")
    print(f"Starting BloodGroup App at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug, threaded=True)
