"""
================================================================
AI-Powered Lung Disease Research Platform - Flask Backend
================================================================
This is the ONLY backend file. It does three things:

1. Serves the three pages (Home, Dashboard, Prediction).
2. Exposes small JSON APIs that the Dashboard/Prediction pages call
   with JavaScript (fetch) to load results dynamically.
3. Runs your trained Keras models against an uploaded X-ray image.

NOTHING about your actual results is hardcoded. Every number, table
and image on the Dashboard is read live from the `results/` folder
at request time. If you add a 5th model or a 4th optimizer later,
you only need to add the folder + update the three lists below
(DATASETS / MODELS / OPTIMIZERS) -- no other code changes needed.

------------------------------------------------------------------
EXPECTED FOLDER LAYOUT (matches your Kaggle export)
------------------------------------------------------------------
results/
    <dataset>/                      e.g. pneumonia, Tuberculosis
        <model>/                    e.g. DenseNet121, ResNet50, VGG19, EfficientNetB0
            optimizer_comparison.csv        <- optional, compares Adam/AdamW/SGD for this model
            <optimizer>/            e.g. Adam, AdamW, SGD
                classification_report.txt
                confusion_matrix.png
                error_analysis.txt
                gradcam_*.png            (any number of these, any names)
                misclassified_cases.png
                pr_curve.png
                roc_curve.png
                test_metrics.csv
                training_curves.png

models/
    <dataset>/<model>/<optimizer>/model.h5      <- your saved/exported Keras model

See README.md for exactly how to copy your Kaggle folders into place.
================================================================
"""

import os
import io
import csv
import re
import time
import logging
import atexit
from datetime import datetime

from flask import (
    Flask, render_template, request, jsonify,
    send_from_directory, url_for, abort, send_file
)
from werkzeug.utils import secure_filename

# ----------------------------------------------------------------
# 1. BASIC CONFIG
# ----------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "bmp"}

# ----------------------------------------------------------------
# 1a. UPLOAD CLEANUP CONFIG
# ----------------------------------------------------------------
# How long (in seconds) an uploaded file is kept before automatic deletion.
# Default: 1800 seconds = 30 minutes. Change this value as needed.
UPLOAD_EXPIRY_TIME = 1800  # seconds

# How often (in minutes) the background cleanup job runs.
CLEANUP_INTERVAL_MINUTES = 10

# These three lists drive every dropdown on the site.
# Edit them if your combinations change.
DATASETS = ["pneumonia", "tuberculosis"]
MODELS = ["DenseNet121", "EfficientNetB0", "ResNet50", "VGG19"]
OPTIMIZERS = ["Adam", "AdamW", "SGD"]

# What the two classes are called for each dataset (used to label predictions)
CLASS_NAMES = {
    "pneumonia": ["NORMAL", "PNEUMONIA"],
    "tuberculosis": ["NORMAL", "Tuberculosis"],
}

app = Flask(__name__)
print("="*80)
print("RUNNING FROM")
print(BASE_DIR)
print("="*80)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
os.makedirs(UPLOAD_DIR, exist_ok=True)

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------
# 1c. HUGGING FACE MODEL STORAGE (on-demand TFLite loading)
# ----------------------------------------------------------------
# Models are no longer read from a local models/ folder. They live in a
# separate Hugging Face Model repo and get downloaded the first time each
# one is requested, then kept warm in a small in-memory cache.
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "ShresthaSuchitra/Medical_AI_Models")
HF_TOKEN = os.environ.get("HF_TOKEN")          # only needed if HF_MODEL_REPO is private
HF_CACHE_DIR = os.path.join("/tmp", "downloaded_models")
MAX_LOADED_MODELS = 3                           # interpreters kept warm in RAM at once
os.makedirs(HF_CACHE_DIR, exist_ok=True)


# ----------------------------------------------------------------
# 1b. AUTOMATIC UPLOAD CLEANUP (Background Scheduler)
# ----------------------------------------------------------------
def cleanup_upload_folder():
    """
    Scans static/uploads/ and deletes any file whose modification time
    is older than UPLOAD_EXPIRY_TIME seconds.  Runs automatically in the
    background via APScheduler — no user interaction required.

    Safety:
    - Only touches files inside UPLOAD_DIR (static/uploads/).
    - Silently skips directories, missing files, and permission errors.
    - Re-creates the uploads folder if it was deleted externally.
    """
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    current_time = time.time()
    removed = 0

    try:
        entries = os.listdir(UPLOAD_DIR)
    except OSError as exc:
        logger.warning("Cleanup: could not list %s — %s", UPLOAD_DIR, exc)
        return

    for filename in entries:
        filepath = os.path.join(UPLOAD_DIR, filename)
        try:
            if not os.path.isfile(filepath):
                continue
            file_age = current_time - os.path.getmtime(filepath)
            if file_age > UPLOAD_EXPIRY_TIME:
                os.remove(filepath)
                removed += 1
                logger.info("Cleanup: removed expired upload %s (age %.0fs)", filename, file_age)
        except FileNotFoundError:
            # Another process or a previous iteration already removed it
            pass
        except OSError as exc:
            logger.warning("Cleanup: could not remove %s — %s", filepath, exc)

    if removed:
        logger.info("Cleanup: removed %d expired file(s) from uploads.", removed)


def _start_cleanup_scheduler():
    """
    Initialises and starts the APScheduler background job that periodically
    calls cleanup_upload_folder().  Called once when the app module loads.

    When Flask runs with debug=True it uses a reloader that imports the
    module twice — the WERKZEUG_RUN_MAIN guard prevents a duplicate
    scheduler in the child process.
    """
    from apscheduler.schedulers.background import BackgroundScheduler

    scheduler = BackgroundScheduler(daemon=True)
    scheduler.add_job(
        cleanup_upload_folder,
        trigger="interval",
        minutes=CLEANUP_INTERVAL_MINUTES,
        id="upload_cleanup",
        replace_existing=True,
    )
    scheduler.start()
    logger.info(
        "Upload cleanup scheduler started — runs every %d min, "
        "deletes files older than %d s.",
        CLEANUP_INTERVAL_MINUTES,
        UPLOAD_EXPIRY_TIME,
    )
    # Ensure a clean shutdown so APScheduler doesn't log ugly warnings.
    atexit.register(lambda: scheduler.shutdown(wait=False))


# Start the scheduler (only in the main reloader process when debug=True).
if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
    _start_cleanup_scheduler()


# ----------------------------------------------------------------
# 2. HELPERS: locating folders
# ----------------------------------------------------------------
def combo_dir(dataset, model, optimizer):
    """results/<dataset>/<model>/<optimizer>/"""
    return os.path.join(RESULTS_DIR, dataset, model, optimizer)


def model_results_dir(dataset, model):
    """results/<dataset>/<model>/   (one level above the optimizer folders)"""
    return os.path.join(RESULTS_DIR, dataset, model)


# ----------------------------------------------------------------
# 3. HELPERS: reading + classifying whatever files exist
# ----------------------------------------------------------------

# (substring to look for in the filename, human label, group key)
# The first matching substring wins, so order matters a little
# (e.g. "misclassified" must be checked before a generic fallback).
IMAGE_PATTERNS = [
    ("training_curves", "Training Accuracy / Loss Curves", "training"),
    ("confusion_matrix", "Confusion Matrix", "confusion"),
    ("roc_curve", "ROC Curve", "roc"),
    ("pr_curve", "Precision-Recall Curve", "pr"),
    ("misclassified", "Misclassified Cases", "misclassified"),
    ("gradcam", "Grad-CAM Visualization", "gradcam"),
]


def classify_image(filename):
    """Decide which dashboard section an image belongs to, from its filename."""
    lower = filename.lower()
    for substring, label, group in IMAGE_PATTERNS:
        if substring in lower:
            return label, group
    # Anything we don't recognise still gets shown, just in an "Other" group.
    nice_name = os.path.splitext(filename)[0].replace("_", " ").title()
    return nice_name, "other"


def parse_classification_report(text):
    """
    Parses the plain-text output of sklearn's classification_report() into
    a list of row dicts. Handles multi-word row labels ("weighted avg",
    "macro avg") and the special "accuracy" line, which only has a single
    number instead of precision/recall/f1/support.

    Returns rows like:
      {"label": "PNEUMONIA", "precision": 0.94, "recall": 0.96,
       "f1_score": 0.95, "support": "390", "value": None}
      {"label": "accuracy", "precision": None, "recall": None,
       "f1_score": None, "support": "624", "value": 0.93}
    """
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("precision"):
            continue  # skip blank lines and the header row

        tokens = line.split()
        numeric_tokens = []
        # Pull numeric tokens off the END of the line until we hit text.
        while tokens and re.match(r"^-?\d+\.?\d*$", tokens[-1]):
            numeric_tokens.insert(0, tokens.pop())
        label = " ".join(tokens).strip()
        if not label or not numeric_tokens:
            continue

        if label.lower() == "accuracy":
            rows.append({
                "label": "accuracy",
                "precision": None,
                "recall": None,
                "f1_score": None,
                "support": numeric_tokens[1] if len(numeric_tokens) > 1 else "",
                "value": float(numeric_tokens[0]),
            })
        elif len(numeric_tokens) >= 4:
            rows.append({
                "label": label,
                "precision": float(numeric_tokens[0]),
                "recall": float(numeric_tokens[1]),
                "f1_score": float(numeric_tokens[2]),
                "support": numeric_tokens[3],
                "value": None,
            })
    return rows


def read_csv_as_dicts(path):
    """Reads a CSV file into a list of dicts (one dict per row). [] if missing."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_value_ci(row_dict, *possible_names):
    """
    Look up a value in a CSV row trying several possible column names,
    ignoring case. This is what lets the app survive small differences
    like 'F1' vs 'f1_score' vs 'F1-Score' between your CSV files.
    """
    lower_map = {k.lower().strip(): v for k, v in row_dict.items()}
    for name in possible_names:
        if name.lower() in lower_map:
            raw = lower_map[name.lower()]
            try:
                return float(raw)
            except (TypeError, ValueError):
                return raw
    return None


# ----------------------------------------------------------------
# 4. CORE FUNCTION: load everything for one Dataset+Model+Optimizer
# ----------------------------------------------------------------
def load_combo_results(dataset, model, optimizer):
    """
    Reads results/<dataset>/<model>/<optimizer>/ and returns ONE dict
    containing the metric cards, the parsed classification report, and
    every image grouped by type. This is what /api/results returns.
    """
    folder = combo_dir(dataset, model, optimizer)
    data = {
        "exists": os.path.isdir(folder),
        "metrics": {"accuracy": None, "precision": None, "recall": None, "f1_score": None},
        "classification_report": [],
        "error_analysis": None,
        "images": {"training": [], "confusion": [], "roc": [], "pr": [],
                   "misclassified": [], "gradcam": [], "other": []},
    }
    if not data["exists"]:
        return data

    # ---- classification_report.txt (also used as a fallback metric source) ----
    cr_path = os.path.join(folder, "classification_report.txt")
    cr_rows = []
    if os.path.exists(cr_path):
        with open(cr_path, encoding="utf-8") as f:
            cr_rows = parse_classification_report(f.read())
        data["classification_report"] = cr_rows

    # ---- test_metrics.csv: PRIMARY source for the 4 headline metric cards ----
    metrics_rows = read_csv_as_dicts(os.path.join(folder, "test_metrics.csv"))
    if metrics_rows:
        row = metrics_rows[0]  # expect one summary row
        data["metrics"]["accuracy"] = find_value_ci(row, "accuracy", "acc")
        data["metrics"]["precision"] = find_value_ci(row, "precision", "precision_weighted")
        data["metrics"]["recall"] = find_value_ci(row, "recall", "recall_weighted")
        data["metrics"]["f1_score"] = find_value_ci(row, "f1_score", "f1-score", "f1")

    # ---- Fallback: fill any still-missing metric from classification_report.txt ----
    if cr_rows:
        acc_row = next((r for r in cr_rows if r["label"] == "accuracy"), None)
        if data["metrics"]["accuracy"] is None and acc_row:
            data["metrics"]["accuracy"] = acc_row["value"]
        weighted = next((r for r in cr_rows if r["label"].lower() == "weighted avg"), None)
        if weighted:
            for key, field in (("precision", "precision"), ("recall", "recall"), ("f1_score", "f1_score")):
                if data["metrics"][key] is None:
                    data["metrics"][key] = weighted[field]

    # ---- error_analysis.txt (shown as a small text panel, if present) ----
    err_path = os.path.join(folder, "error_analysis.txt")
    if os.path.exists(err_path):
        with open(err_path, encoding="utf-8") as f:
            data["error_analysis"] = f.read()

    # ---- Images: scan the folder, classify and build a URL for each one ----
    for fname in sorted(os.listdir(folder)):
        ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
        if ext not in ALLOWED_IMAGE_EXT:
            continue
        label, group = classify_image(fname)
        file_url = url_for("serve_result_file", dataset=dataset, model=model,
                            optimizer=optimizer, filename=fname)
        data["images"][group].append({"label": label, "url": file_url, "filename": fname})

    return data


def load_optimizer_comparison(dataset, model):
    """Reads results/<dataset>/<model>/optimizer_comparison.csv, if it exists."""
    path = os.path.join(model_results_dir(dataset, model), "optimizer_comparison.csv")
    return read_csv_as_dicts(path)  # list of dicts, straight from the CSV


def find_best_combo(dataset):
    """
    Scans EVERY model/optimizer folder for a dataset and returns whichever
    one has the highest accuracy in its test_metrics.csv. This is how the
    "Best Performing Model + Optimizer" banner stays fully dynamic.
    """
    best = None
    for model in MODELS:
        for optimizer in OPTIMIZERS:
            result = load_combo_results(dataset, model, optimizer)
            if not result["exists"]:
                continue
            acc = result["metrics"]["accuracy"]
            if acc is None:
                continue
            if best is None or acc > best["accuracy"]:
                best = {"model": model, "optimizer": optimizer, "accuracy": acc}
    return best


# ----------------------------------------------------------------
# 5. PAGE ROUTES
# ----------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", datasets=DATASETS, models=MODELS, optimizers=OPTIMIZERS)


@app.route("/prediction")
def prediction():
    return render_template("prediction.html", datasets=DATASETS, models=MODELS, optimizers=OPTIMIZERS)


@app.route("/research")
def research():
    return render_template("research.html")



# ----------------------------------------------------------------
# 6. JSON API ROUTES (called by static/js/dashboard.js + prediction.js)
# ----------------------------------------------------------------
@app.route("/api/results")
def api_results():
    dataset = request.args.get("dataset")
    model = request.args.get("model")
    optimizer = request.args.get("optimizer")
    if dataset not in DATASETS or model not in MODELS or optimizer not in OPTIMIZERS:
        return jsonify({"error": "Invalid dataset, model or optimizer."}), 400

    data = load_combo_results(dataset, model, optimizer)
    if not data["exists"]:
        return jsonify({
            "error": (f"No results folder found for results/{dataset}/{model}/{optimizer}/. "
                      f"Double-check you copied your Kaggle results into the right place "
                      f"(see README.md).")
        }), 404
    return jsonify(data)


@app.route("/api/optimizer-comparison")
def api_optimizer_comparison():
    dataset = request.args.get("dataset")
    model = request.args.get("model")
    if dataset not in DATASETS or model not in MODELS:
        return jsonify({"error": "Invalid dataset or model."}), 400
    return jsonify({"rows": load_optimizer_comparison(dataset, model)})


@app.route("/api/best-combo")
def api_best_combo():
    dataset = request.args.get("dataset")
    if dataset not in DATASETS:
        return jsonify({"error": "Invalid dataset."}), 400
    return jsonify({"best": find_best_combo(dataset)})


@app.route("/results/<dataset>/<model>/<optimizer>/<filename>")
def serve_result_file(dataset, model, optimizer, filename):
    """Serves an individual graph/image straight out of the results folder."""
    folder = combo_dir(dataset, model, optimizer)
    if not os.path.isdir(folder):
        abort(404)
    return send_from_directory(folder, filename)


# ----------------------------------------------------------------
# 7. PREDICTION: downloading + running a TFLite model on demand
# ----------------------------------------------------------------
# Models are no longer bundled with the code or loaded all at once. Each
# one is pulled from the Hugging Face Hub the first time it's requested,
# converted to TFLite ahead of time (see convert_to_tflite.py), and kept
# warm in a small LRU cache so RAM stays bounded no matter how many of
# the 24 combinations get tested over the life of the running process.
import threading
from collections import OrderedDict
from huggingface_hub import hf_hub_download, HfApi

_loaded_interpreters = OrderedDict()  # small in-memory LRU cache of TFLite interpreters
_cache_lock = threading.Lock()
_repo_files_cache = None               # list_repo_files() result, fetched once per process


def get_repo_files():
    """Lists every file in the Hugging Face model repo once, then reuses
    that list for the life of the process (the repo's contents don't
    change while the app is running)."""
    global _repo_files_cache
    if _repo_files_cache is None:
        _repo_files_cache = HfApi().list_repo_files(repo_id=HF_MODEL_REPO, repo_type="model", token=HF_TOKEN)
    return _repo_files_cache


def find_case_insensitive_segment(valid_segments, component):
    """
    Same matching rules as the old local-disk version: exact match, then
    case-insensitive, then the 'EffiecientNetB0' typo -- just applied to
    the cached remote file list instead of os.listdir().
    """
    if component in valid_segments:
        return component
    lower_component = component.lower()
    for seg in valid_segments:
        if seg.lower() == lower_component:
            return seg
    if lower_component == "efficientnetb0":
        for seg in valid_segments:
            if seg.lower() == "effiecientnetb0":
                return seg
    return None


def get_model_relative_path(dataset, model, optimizer):
    """
    Resolves dataset/model/optimizer (handling case differences and the
    EfficientNetB0 typo, exactly like the old local-disk version) into the
    exact filename that exists in the Hugging Face model repo.

    Looks for models/<dataset>/<model>/<optimizer>/best_model.tflite
    first (the checkpoint with the best validation score), falling back
    to final_model.tflite only if best_model.tflite isn't present.
    """
    files = get_repo_files()

    datasets_seen = {p.split("/")[1] for p in files if p.startswith("models/") and len(p.split("/")) > 1}
    actual_dataset = find_case_insensitive_segment(datasets_seen, dataset)
    if not actual_dataset:
        return None

    prefix = f"models/{actual_dataset}/"
    models_seen = {p.split("/")[2] for p in files if p.startswith(prefix) and len(p.split("/")) > 2}
    actual_model = find_case_insensitive_segment(models_seen, model)
    if not actual_model:
        return None

    prefix = f"models/{actual_dataset}/{actual_model}/"
    optimizers_seen = {p.split("/")[3] for p in files if p.startswith(prefix) and len(p.split("/")) > 3}
    actual_optimizer = find_case_insensitive_segment(optimizers_seen, optimizer)
    if not actual_optimizer:
        return None

    base = f"models/{actual_dataset}/{actual_model}/{actual_optimizer}"
    for filename in ("best_model.tflite", "final_model.tflite"):
        candidate = f"{base}/{filename}"
        if candidate in files:
            return candidate
    return None


def load_tflite_interpreter(relative_path):
    """Downloads (if not already cached on disk) and loads a TFLite model,
    keeping at most MAX_LOADED_MODELS interpreters warm in memory."""
    with _cache_lock:
        if relative_path in _loaded_interpreters:
            _loaded_interpreters.move_to_end(relative_path)
            return _loaded_interpreters[relative_path]

        local_path = os.path.join(HF_CACHE_DIR, relative_path)
        if not os.path.exists(local_path):
            hf_hub_download(
                repo_id=HF_MODEL_REPO,
                filename=relative_path,
                local_dir=HF_CACHE_DIR,
                token=HF_TOKEN,
            )

        # Imported here (not at the top of the file) so the rest of the
        # site still works even before TensorFlow is installed.
        import tensorflow as tf

        interpreter = tf.lite.Interpreter(model_path=local_path)
        interpreter.allocate_tensors()

        _loaded_interpreters[relative_path] = interpreter
        _loaded_interpreters.move_to_end(relative_path)

        while len(_loaded_interpreters) > MAX_LOADED_MODELS:
            _loaded_interpreters.popitem(last=False)  # drop the least-recently-used model

        return interpreter


def load_selected_model(dataset, model_name, optimizer):
    """
    Resolves the model's path in the Hugging Face repo and loads/caches
    the TFLite interpreter. Raises FileNotFoundError if no model is found.
    """
    relative_path = get_model_relative_path(dataset, model_name, optimizer)
    if relative_path is None:
        raise FileNotFoundError(f"No trained model found in the Hugging Face repo for models/{dataset}/{model_name}/{optimizer}/")
    return load_tflite_interpreter(relative_path)


def get_preprocess_fn(model_name):
    """Each architecture was trained with its own ImageNet-style preprocessing."""
    from tensorflow.keras.applications import resnet50, densenet, vgg19, efficientnet
    return {
        "ResNet50": resnet50.preprocess_input,
        "DenseNet121": densenet.preprocess_input,
        "VGG19": vgg19.preprocess_input,
        "EfficientNetB0": efficientnet.preprocess_input,
    }[model_name]


def preprocess_uploaded_image(filepath, model_name, target_size=(224, 224)):
    """Loads the uploaded image and prepares it exactly the way the model expects."""
    import numpy as np
    from tensorflow.keras.preprocessing import image as keras_image

    img = keras_image.load_img(filepath, target_size=target_size)
    arr = keras_image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    return get_preprocess_fn(model_name)(arr)


def run_prediction(dataset, model_name, optimizer, filepath):
    """Loads the right model, runs it on the image, and returns a clean result dict."""
    try:
        interpreter = load_selected_model(dataset, model_name, optimizer)
    except FileNotFoundError:
        return {"error": (f"No trained model found in the Hugging Face repo for:\n"
                          f"models/{dataset}/{model_name}/{optimizer}/")}

    x = preprocess_uploaded_image(filepath, model_name)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    x = x.astype(input_details[0]["dtype"])

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    raw_output = interpreter.get_tensor(output_details[0]["index"])[0]

    classes = CLASS_NAMES.get(dataset, [f"Class {i}" for i in range(len(raw_output))])

    if len(raw_output) == 1:
        # Single sigmoid unit -> probability of the POSITIVE (2nd) class
        prob_positive = float(raw_output[0])
        predicted_idx = 1 if prob_positive >= 0.5 else 0
        confidence = prob_positive if predicted_idx == 1 else 1 - prob_positive
        class_probabilities = {
            classes[0]: round((1 - prob_positive) * 100, 2),
            classes[1]: round(prob_positive * 100, 2)
        }
    else:
        # Softmax over N classes -> take the highest-probability class
        predicted_idx = int(raw_output.argmax())
        confidence = float(raw_output[predicted_idx])
        class_probabilities = {
            cls_name: round(float(raw_output[i]) * 100, 2)
            for i, cls_name in enumerate(classes)
        }

    predicted_label = classes[predicted_idx] if predicted_idx < len(classes) else str(predicted_idx)
    return {
        "prediction": predicted_label,
        "confidence": round(confidence * 100, 2),
        "class_probabilities": class_probabilities
    }


@app.route("/api/predict", methods=["POST"])
def api_predict():
    dataset = request.form.get("dataset")
    model_name = request.form.get("model")
    optimizer = request.form.get("optimizer")
    file = request.files.get("image")

    if dataset not in DATASETS or model_name not in MODELS or optimizer not in OPTIMIZERS:
        return jsonify({"error": "Please select a dataset, model and optimizer."}), 400
    if file is None or file.filename == "":
        return jsonify({"error": "Please upload an X-ray image."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_IMAGE_EXT:
        return jsonify({"error": "Unsupported image type. Use PNG or JPG."}), 400

    safe_name = secure_filename(file.filename)
    saved_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{safe_name}"
    saved_path = os.path.join(UPLOAD_DIR, saved_name)
    file.save(saved_path)

    try:
        result = run_prediction(dataset, model_name, optimizer, saved_path)
    except Exception as exc:  # keep the demo running even if a model file is malformed
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    if "error" in result:
        return jsonify(result), 404

    # Bundle in the model's known test performance so the page can show
    # "this model is typically X% accurate" next to the live prediction.
    combo_data = load_combo_results(dataset, model_name, optimizer)

    return jsonify({
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "class_probabilities": result.get("class_probabilities", {}),
        "image_url": url_for("static", filename=f"uploads/{saved_name}"),
        "image_filename": saved_name,
        "metrics": combo_data["metrics"],
        "classification_report": combo_data["classification_report"],
    })


@app.route("/api/download-report", methods=["POST"])
def api_download_report():
    """Builds a multi-page PDF report using ReportLab Platypus."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm, inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    form = request.form
    image_filename = form.get("image_filename", "")
    dataset = form.get("dataset", "")
    model_name = form.get("model", "")
    optimizer = form.get("optimizer", "")
    pred = form.get("prediction", "")
    confidence = form.get("confidence", "")
    reliability = form.get("reliabilityLevel", "")

    # Get metrics and classification report
    combo_data = load_combo_results(dataset, model_name, optimizer)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            rightMargin=15*mm, leftMargin=15*mm,
                            topMargin=20*mm, bottomMargin=20*mm)

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        spaceAfter=6,
        alignment=1 # Center
    )
    subtitle_style = ParagraphStyle(
        'SubtitleStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        textColor=colors.HexColor('#666666'),
        spaceAfter=12,
        alignment=1 # Center
    )
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=colors.HexColor('#2c3e50'),
        spaceBefore=12,
        spaceAfter=6
    )
    normal_style = styles['Normal']
    normal_style.fontName = 'Helvetica'
    normal_style.fontSize = 10
    normal_style.leading = 14
    
    elements = []

    # --- Header ---
    elements.append(Paragraph("Pulmonary Disease Research Platform", title_style))
    elements.append(Paragraph("Chest X-Ray Prediction Report", subtitle_style))
    elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
                              ParagraphStyle('Date', parent=normal_style, alignment=1)))
    
    # Separator
    elements.append(Spacer(1, 10))
    elements.append(Table([['']], colWidths=[180*mm], 
                          style=[('LINEBELOW', (0,0), (-1,-1), 1, colors.HexColor('#bdc3c7'))]))
    elements.append(Spacer(1, 10))

    # --- Prediction Summary & Image (Two-Column) ---
    elements.append(Paragraph("Prediction Summary", section_heading))
    
    summary_data = [
        [Paragraph("<b>Dataset:</b>", normal_style), Paragraph(dataset, normal_style)],
        [Paragraph("<b>Model:</b>", normal_style), Paragraph(model_name, normal_style)],
        [Paragraph("<b>Optimizer:</b>", normal_style), Paragraph(optimizer, normal_style)],
        [Paragraph("<b>Prediction:</b>", normal_style), Paragraph(pred, normal_style)],
        [Paragraph("<b>Confidence:</b>", normal_style), Paragraph(f"{confidence}%", normal_style)],
        [Paragraph("<b>Reliability Level:</b>", normal_style), Paragraph(reliability, normal_style)],
    ]
    summary_table = Table(summary_data, colWidths=[40*mm, 60*mm])
    summary_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))

    image_path = os.path.join(UPLOAD_DIR, os.path.basename(image_filename))
    img_element = ""
    if os.path.exists(image_path):
        try:
            # max width and height 75mm
            img_element = Image(image_path, width=75*mm, height=75*mm, kind='proportional')
        except Exception:
            img_element = Paragraph("<i>Image not available</i>", normal_style)

    # Wrap summary and image into a main table
    layout_data = [[summary_table, img_element]]
    layout_table = Table(layout_data, colWidths=[105*mm, 75*mm])
    layout_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('ALIGN', (1,0), (1,0), 'CENTER'),
    ]))
    
    elements.append(layout_table)
    elements.append(Spacer(1, 10))

    # --- Dataset Scope ---
    elements.append(Paragraph("Dataset Scope", section_heading))
    if dataset.lower() == "pneumonia":
        scope_text = "This model distinguishes only Normal and Pneumonia chest X-ray images."
    else:
        scope_text = "This model distinguishes only Normal and Tuberculosis chest X-ray images."
    scope_text += " Predictions on images outside this scope may be unreliable."
    elements.append(Paragraph(scope_text, normal_style))
    elements.append(Spacer(1, 10))

    # --- Performance Metrics ---
    elements.append(Paragraph("Performance Metrics", section_heading))
    metrics = combo_data.get("metrics", {})
    
    def format_pct(val):
        if val is None: return "N/A"
        try:
            v = float(val)
            return f"{(v if v > 1.5 else v * 100):.2f}%"
        except:
            return str(val)
            
    metrics_data = [
        ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        [format_pct(metrics.get('accuracy')),
         format_pct(metrics.get('precision')),
         format_pct(metrics.get('recall')),
         format_pct(metrics.get('f1_score'))]
    ]
    
    metrics_table = Table(metrics_data, colWidths=[40*mm]*4)
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ecf0f1')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 10),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#bdc3c7')),
    ]))
    elements.append(metrics_table)
    elements.append(Spacer(1, 15))

    # --- Classification Report ---
    elements.append(Paragraph("Classification Report", section_heading))
    
    report_data = [['Class', 'Precision', 'Recall', 'F1 Score', 'Support']]
    for row in combo_data.get("classification_report", []):
        if row["label"] == "accuracy": continue
        report_data.append([
            row["label"],
            format_pct(row["precision"]),
            format_pct(row["recall"]),
            format_pct(row["f1_score"]),
            str(row.get("support", ""))
        ])
        
    report_table = Table(report_data, colWidths=[60*mm, 30*mm, 30*mm, 30*mm, 30*mm])
    report_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#34495e')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (0,-1), 'LEFT'),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 10),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#bdc3c7')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f9f9f9')]),
    ]))
    elements.append(report_table)
    elements.append(Spacer(1, 15))

    # --- Research Interpretation ---
    elements.append(Paragraph("Research Interpretation", section_heading))
    interp_text = (
        "Confidence scores represent the model's internal probability estimates and should not be "
        "interpreted as diagnostic certainty. The uploaded image may differ from the data distribution "
        "used during model training. These predictions are intended solely for research and educational purposes."
    )
    elements.append(Paragraph(interp_text, normal_style))

    # --- Footer Callback ---
    def add_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 9)
        canvas.setFillGray(0.5)
        # Left side
        canvas.drawString(15*mm, 15*mm, "Generated by Pulmonary Disease Research Platform | For research and educational purposes only.")
        # Right side
        page_num = canvas.getPageNumber()
        canvas.drawRightString(A4[0] - 15*mm, 15*mm, f"Page {page_num}")
        canvas.restoreState()

    # Build the PDF
    doc.build(elements, onFirstPage=add_footer, onLaterPages=add_footer)
    
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="prediction_report.pdf",
                      mimetype="application/pdf")


# ----------------------------------------------------------------
# 8. RUN
# ----------------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
