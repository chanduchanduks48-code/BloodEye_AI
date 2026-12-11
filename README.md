# BloodEye: Blood Group Detection Using Eye Images

> **Academic & Research Disclaimer**
> Eye-image-based blood group classification is an **experimental academic/research prototype** and is **not** clinically validated. Standard laboratory serological testing is strictly required to confirm ABO and Rh blood groups.

---

## Overview
BloodEye (`BloodGroup App`) is a Flask + SQLite + TensorFlow/Keras + OpenCV web application implementing the two-step ocular blood group classification workflow demonstrated in **"Blood Group Detection with Eye Images"**:

1. **Retinal Fundus Feature Extraction (`feature_Code_fundus.py`)**: Extracts 5 quantitative biomarkers (`fundus_cnn_pca1`, `fundus_AVR`, `fundus_vessel_redness`, `fundus_tortuosity`, `fundus_vessel_density`) using OpenCV CLAHE vessel enhancement, morphological black-hat filtering, contour curvature, and multi-scale Gabor-PCA projection.
2. **Ocular Sclera Feature Extraction (`feature_Code_sclera.py`)**: Extracts 5 quantitative biomarkers (`sclera_cnn_pca1`, `sclera_AVR`, `sclera_mean_hue`, `sclera_redness`, `sclera_perivascular_contrast`) from the segmented bright sclera ROI.
3. **Deep Learning Classification (`training.py`)**: Scales the 10 combined features with `StandardScaler`, encodes the 8 ABO/Rh target classes (`A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-`) with `LabelEncoder`, and trains a Keras `Sequential` MLP (`512 -> 256 -> 128 -> 8 Softmax`) with `EarlyStopping`.
4. **Interactive Web Interface (`app.py`, `templates/`, `static/`)**:
   - `/` — Home overview (`Predicting Blood Group through Eye Image Analysis`)
   - `/register` & `/login` — SQLite (`database.db`) account registration and authentication
   - `/working` — 8-step workflow and 10 feature definitions
   - `/fundus_upload` — Step 1: Fundus image upload, scan animation & 5-feature extraction
   - `/sclera_upload` — Step 2: Sclera image upload, scan animation & 5-feature extraction
   - `/results` — Step 3: Combined 10 features + predicted ABO/Rh blood group (saved to SQLite)
   - `/train` — Upload a CSV dataset and retrain the Keras model + evaluation plots
   - `/analysis` — Model Accuracy & Loss curves, 8x8 Confusion Matrix, and per-class F1 table
   - `/chart` — 10 interactive Chart.js visualizations across blood groups from `Dataset.csv`

---

## Reference Dataset & Sample Folders Note
Because the proprietary clinical dataset shown in the reference demonstration is not publicly distributed, this repository includes:
- `dataset_blood_group/{A+, A-, B+, B-, AB+, AB-, O+, O-}/`: 320 synthetic benchmark retinal fundus & sclera images (20 pairs per class across all 8 ABO/Rh blood types).
- `Test Images/{A+, A-, B+, B-, AB+, AB-, O+, O-}/`: 32 held-out test images (2 fundus + 2 sclera per class) for testing all 8 predictions end-to-end.
- `Dataset.csv`: 4,000-row (500 per class) 17-column dataset generated from the extracted OpenCV features of `dataset_blood_group/`.

> **Important Scientific Note:** These images and `Dataset.csv` are synthetic demonstration benchmarks for testing the ML pipeline. Smartphone/camera eye photos are not clinically validated to determine a real person's biological blood group; always confirm blood groups via standard laboratory serological testing.

---

## Project Structure
```text
BloodEye_AI/
├── app.py                     # Main Flask web application & SQLite routes
├── run.py                     # Convenience entry point
├── feature_utils.py           # Shared OpenCV image loading, CLAHE, and Gabor-PCA helpers
├── feature_Code_fundus.py     # 5-feature Retinal Fundus extractor
├── feature_Code_sclera.py     # 5-feature Ocular Sclera extractor
├── training.py                # Keras MLP training, StandardScaler, LabelEncoder & plots
├── Training_Code.ipynb        # Jupyter notebook mirroring training & evaluation
├── Dataset.csv                # 2,000-row 17-column benchmark dataset
├── database.db                # SQLite database (auto-initialized on startup)
├── trained_model.h5           # Trained Keras Sequential MLP model
├── scaler.pkl                 # Fitted StandardScaler
├── encoder.pkl                # Fitted 8-class LabelEncoder
├── model_meta.json            # Saved training schema & evaluation metrics
├── Test Images/               # Sample Fundus & Sclera eye images for testing
├── static/                    # CSS, offline Chart.js/Bootstrap assets & generated PNG plots
├── templates/                 # Jinja2 HTML templates matching the 9 app screens
└── tests/                     # Pytest test suite
```

---

## Quick Start (Windows PowerShell)
```powershell
cd C:\Users\chand\.gemini\antigravity\scratch\BloodEye_AI
.\.venv\Scripts\Activate.ps1
python app.py
```
Then open `http://127.0.0.1:5000` in your browser, register a user account, log in, and test **Prediction** using the sample images in `Test Images/`.

To run automated tests:
```powershell
python -m pytest -v
```
