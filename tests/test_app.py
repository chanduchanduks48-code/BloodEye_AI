"""End-to-end pytest suite for BloodEye Flask app, OpenCV extractors, and Keras training."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from app import BASE_DIR, create_app
from feature_Code_fundus import FUNDUS_FEATURE_KEYS, extract_fundus_features
from feature_Code_sclera import SCLERA_FEATURE_KEYS, extract_sclera_features
from training import (
    BLOOD_GROUPS,
    DATASET_SCHEMA_FEATURES,
    PAIRED_SCHEMA_FEATURES,
    build_feature_vector,
    generate_reference_dataset,
    resolve_feature_columns,
    train_and_evaluate,
)


def test_fundus_and_sclera_feature_extractors_deterministic():
    fundus_img = BASE_DIR / "Test Images" / "fundus_sample_1.jpg"
    sclera_img = BASE_DIR / "Test Images" / "sclera_sample_1.png"
    assert fundus_img.is_file() and sclera_img.is_file()

    f1 = extract_fundus_features(fundus_img)
    f2 = extract_fundus_features(fundus_img)
    assert f1 == f2
    assert set(f1.keys()) == set(FUNDUS_FEATURE_KEYS)
    assert all(isinstance(v, float) for v in f1.values())

    s1 = extract_sclera_features(sclera_img)
    s2 = extract_sclera_features(sclera_img)
    assert s1 == s2
    assert set(s1.keys()) == set(SCLERA_FEATURE_KEYS)
    assert all(isinstance(v, float) for v in s1.values())

    vec_ds = build_feature_vector(f1, s1, feature_schema="dataset_10")
    vec_paired = build_feature_vector(f1, s1, feature_schema="paired_10")
    assert len(vec_ds) == 10 and len(vec_paired) == 10

    with pytest.raises(FileNotFoundError):
        extract_fundus_features(BASE_DIR / "Test Images" / "nonexistent.jpg")


def test_all_eight_blood_group_held_out_test_folders():
    import joblib
    import numpy as np
    import training  # noqa: F401 - initializes KERAS_HOME before tensorflow
    import tensorflow as tf

    model = tf.keras.models.load_model(BASE_DIR / "trained_model.h5", compile=False)
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    encoder = joblib.load(BASE_DIR / "encoder.pkl")

    for bg in BLOOD_GROUPS:
        ds_dir = BASE_DIR / "dataset_blood_group" / bg
        ts_dir = BASE_DIR / "Test Images" / bg
        assert ds_dir.is_dir() and len(list(ds_dir.glob("*.png"))) >= 40
        fundus_files = sorted(ts_dir.glob("test_fundus_*.png"))
        sclera_files = sorted(ts_dir.glob("test_sclera_*.png"))
        assert len(fundus_files) >= 2 and len(sclera_files) >= 2

        for f_path, s_path in zip(fundus_files, sclera_files):
            vec = build_feature_vector(
                extract_fundus_features(f_path),
                extract_sclera_features(s_path),
                feature_schema="dataset_10",
            )
            scaled = scaler.transform(np.asarray([vec], dtype=np.float32))
            pred_idx = int(np.argmax(model.predict(scaled, verbose=0)[0]))
            pred_bg = str(encoder.inverse_transform([pred_idx])[0])
            assert pred_bg == bg, f"Expected {bg} for {f_path.name} + {s_path.name}, got {pred_bg}"


def test_training_pipeline_on_temp_dataset(tmp_path: Path):
    csv_path = generate_reference_dataset(tmp_path / "mini_dataset.csv", rows_per_class=15, seed=7)
    df = pd.read_csv(csv_path)
    cols, schema = resolve_feature_columns(df)
    assert cols == DATASET_SCHEMA_FEATURES
    assert schema == "dataset_10"
    assert len(df) == 15 * 8

    out_dir = tmp_path / "artifacts"
    plots_dir = tmp_path / "plots"
    summary = train_and_evaluate(
        csv_path=csv_path,
        output_dir=out_dir,
        plots_dir=plots_dir,
        epochs=6,
        batch_size=16,
    )
    assert (out_dir / "trained_model.h5").is_file()
    assert (out_dir / "scaler.pkl").is_file()
    assert (out_dir / "encoder.pkl").is_file()
    assert (out_dir / "model_meta.json").is_file()
    assert (plots_dir / "accuracy_loss_graphs.png").is_file()
    assert (plots_dir / "confusion_matrix.png").is_file()
    assert 0.0 <= summary["test_accuracy"] <= 1.0


def test_full_flask_workflow_auth_prediction_charts_and_retrain(tmp_path: Path):
    assert (BASE_DIR / "trained_model.h5").is_file(), "Baseline trained_model.h5 must exist"
    assert (BASE_DIR / "Dataset.csv").is_file(), "Reference Dataset.csv must exist"

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for fname in ("trained_model.h5", "scaler.pkl", "encoder.pkl", "model_meta.json"):
        shutil.copy2(BASE_DIR / fname, model_dir / fname)

    plots_dir = tmp_path / "static_plots"
    plots_dir.mkdir()
    for pname in ("accuracy_loss_graphs.png", "confusion_matrix.png"):
        shutil.copy2(BASE_DIR / "static" / "images" / pname, plots_dir / pname)

    dataset_copy = tmp_path / "Dataset.csv"
    shutil.copy2(BASE_DIR / "Dataset.csv", dataset_copy)

    db_path = tmp_path / "test.db"
    uploads_dir = tmp_path / "uploads"

    app = create_app(
        {
            "TESTING": True,
            "DATABASE": str(db_path),
            "UPLOAD_FOLDER": str(uploads_dir),
            "DATASET_PATH": str(dataset_copy),
            "MODEL_DIR": str(model_dir),
            "PLOTS_DIR": str(plots_dir),
        }
    )
    client = app.test_client()

    # 1. Public home page and unauthenticated redirect protection
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert b"Predicting Blood Group through Eye Image Analysis" in home_res.data

    assert client.get("/fundus_upload").status_code == 302
    assert client.get("/chart").status_code == 302

    # 2. Register, duplicate reject, bad login reject, valid login
    reg_ok = client.post("/register", data={"username": "kumar", "password": "123"}, follow_redirects=False)
    assert reg_ok.status_code == 302

    reg_dup = client.post("/register", data={"username": "kumar", "password": "123"})
    assert reg_dup.status_code == 409

    bad_login = client.post("/login", data={"username": "kumar", "password": "wrong"})
    assert bad_login.status_code == 401
    assert b"Invalid credentials." in bad_login.data

    good_login = client.post("/login", data={"username": "kumar", "password": "123"}, follow_redirects=False)
    assert good_login.status_code == 302
    assert "/working" in good_login.headers["Location"]

    # 3. Working page & step guard on sclera_upload
    work_res = client.get("/working")
    assert work_res.status_code == 200
    assert b"Project Workflow" in work_res.data
    assert client.get("/sclera_upload").status_code == 302

    # 4. Step 1: Fundus Upload (AJAX)
    with open(BASE_DIR / "Test Images" / "fundus_sample_1.jpg", "rb") as fh:
        f_res = client.post(
            "/fundus_upload",
            data={"file": (fh, "fundus_sample_1.jpg")},
            headers={"X-Requested-With": "XMLHttpRequest"},
            content_type="multipart/form-data",
        )
    assert f_res.status_code == 200
    f_json = f_res.get_json()
    assert set(f_json["features"].keys()) == set(FUNDUS_FEATURE_KEYS)

    # 5. Step 2: Sclera Upload (AJAX)
    with open(BASE_DIR / "Test Images" / "sclera_sample_1.png", "rb") as fh:
        s_res = client.post(
            "/sclera_upload",
            data={"file": (fh, "sclera_sample_1.png")},
            headers={"X-Requested-With": "XMLHttpRequest"},
            content_type="multipart/form-data",
        )
    assert s_res.status_code == 200
    s_json = s_res.get_json()
    assert set(s_json["features"].keys()) == set(SCLERA_FEATURE_KEYS)

    # 6. Step 3: Prediction Results & SQLite persistence (idempotent on refresh)
    res_page = client.get("/results")
    assert res_page.status_code == 200
    assert b"Combined Features" in res_page.data
    assert b"Predicted Blood Group" in res_page.data
    assert any(bg.encode("utf-8") in res_page.data for bg in BLOOD_GROUPS)

    client.get("/results")
    conn = sqlite3.connect(db_path)
    try:
        pred_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        assert pred_count == 1
    finally:
        conn.close()

    # 7. Accuracy (/analysis) and Data Visualization (/chart)
    analysis_res = client.get("/analysis")
    assert analysis_res.status_code == 200
    assert b"Model Analysis and Evaluation" in analysis_res.data

    chart_res = client.get("/chart")
    assert chart_res.status_code == 200
    assert b"Blood Group Feature Analysis" in chart_res.data
    assert b"chartCnnPca1" in chart_res.data and b"chartPulseStd" in chart_res.data

    # 8. Retraining (/train) with paired-schema CSV & invalid CSV rejection
    bad_csv_path = tmp_path / "bad.csv"
    bad_csv_path.write_text("col1,col2\n1,2\n", encoding="utf-8")
    with open(bad_csv_path, "rb") as fh:
        bad_train = client.post(
            "/train",
            data={"dataset": (fh, "bad.csv"), "epochs": "5"},
            headers={"X-Requested-With": "XMLHttpRequest"},
            content_type="multipart/form-data",
        )
    assert bad_train.status_code == 400

    # Paired schema CSV test
    df_ref = pd.read_csv(generate_reference_dataset(tmp_path / "paired_src.csv", rows_per_class=10, seed=99))
    paired_df = pd.DataFrame({col: df_ref[DATASET_SCHEMA_FEATURES[i % 10]] for i, col in enumerate(PAIRED_SCHEMA_FEATURES)})
    paired_df["blood_group"] = df_ref["blood_group"]
    paired_csv = tmp_path / "paired.csv"
    paired_df.to_csv(paired_csv, index=False)

    with open(paired_csv, "rb") as fh:
        retrain_res = client.post(
            "/train",
            data={"dataset": (fh, "paired.csv"), "epochs": "5"},
            headers={"X-Requested-With": "XMLHttpRequest"},
            content_type="multipart/form-data",
        )
    assert retrain_res.status_code == 200
    retrain_json = retrain_res.get_json()
    assert retrain_json["summary"]["feature_schema"] == "paired_10"

    # Re-run results with the newly retrained paired_10 model
    res_after = client.get("/results")
    assert res_after.status_code == 200
