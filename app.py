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
DATASETS = ["pneumonia", "Tuberculosis"]
MODELS = ["DenseNet121", "EfficientNetB0", "ResNet50", "VGG19"]
OPTIMIZERS = ["Adam", "AdamW", "SGD"]

# What the two classes are called for each dataset (used to label predictions)
CLASS_NAMES = {
    "pneumonia": ["NORMAL", "PNEUMONIA"],
    "Tuberculosis": ["NORMAL", "Tuberculosis"],
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
os.makedirs(UPLOAD_DIR, exist_ok=True)

logger = logging.getLogger(__name__)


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
# 7. PREDICTION: loading a trained model + running inference
# ----------------------------------------------------------------
_MODEL_CACHE = {}  # keeps loaded Keras models in memory so repeat predictions are fast


def find_case_insensitive_path(base, component):
    """
    Finds a case-insensitive match for `component` in directory `base`.
    Also handles the common typo 'EffiecientNetB0' for 'EfficientNetB0'.
    """
    if not os.path.isdir(base):
        return None
    try:
        entries = os.listdir(base)
    except OSError:
        return None
    
    # Try exact match first
    if component in entries:
        return os.path.join(base, component)
        
    # Try case-insensitive match
    lower_component = component.lower()
    for entry in entries:
        if entry.lower() == lower_component:
            return os.path.join(base, entry)
            
    # Handle the specific typo 'EffiecientNetB0' <-> 'EfficientNetB0'
    if lower_component == "efficientnetb0":
        for entry in entries:
            if entry.lower() == "effiecientnetb0":
                return os.path.join(base, entry)
                
    return None


def get_model_path(dataset, model, optimizer):
    """
    Looks for your saved model at:
        models/<dataset>/<model>/<optimizer>/final_model.keras
    If not found, looks for:
        models/<dataset>/<model>/<optimizer>/best_model.keras
    """
    # Resolve dataset folder (e.g. Tuberculosis -> tuberculosis)
    dataset_dir = find_case_insensitive_path(MODELS_DIR, dataset)
    if not dataset_dir:
        dataset_dir = os.path.join(MODELS_DIR, dataset)
        
    # Resolve model folder (e.g. EfficientNetB0 -> EffiecientNetB0)
    model_dir = find_case_insensitive_path(dataset_dir, model)
    if not model_dir:
        model_dir = os.path.join(dataset_dir, model)
        
    # Resolve optimizer folder
    opt_dir = find_case_insensitive_path(model_dir, optimizer)
    if not opt_dir:
        opt_dir = os.path.join(model_dir, optimizer)
        
    possible_models = ["final_model.keras", "best_model.keras"]
    for file in possible_models:
        candidate = os.path.join(opt_dir, file)
        if os.path.exists(candidate):
            return candidate
            
    return None


def load_keras_model(path):
    if path in _MODEL_CACHE:
        return _MODEL_CACHE[path]
    # Imported here (not at the top of the file) so the rest of the site
    # still works even before TensorFlow is installed or before any
    # model files have been added yet.
    from tensorflow.keras.models import load_model
    keras_model = load_model(path)
    _MODEL_CACHE[path] = keras_model
    return keras_model


def load_selected_model(dataset, model_name, optimizer):
    """
    Resolves the model path and loads/caches the Keras model.
    Raises FileNotFoundError if no model is found in the path.
    """
    model_path = get_model_path(dataset, model_name, optimizer)
    if model_path is None:
        base_path = os.path.join("models", dataset, model_name, optimizer)
        raise FileNotFoundError(f"No trained model found in {base_path}")
    return load_keras_model(model_path)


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
        keras_model = load_selected_model(dataset, model_name, optimizer)
    except FileNotFoundError:
        return {"error": (f"No trained model file found at:\n"
                          f"models/{dataset}/{model_name}/{optimizer}/final_model.keras")}

    x = preprocess_uploaded_image(filepath, model_name)
    raw_output = keras_model.predict(x, verbose=0)[0]

    classes = CLASS_NAMES.get(dataset, [f"Class {i}" for i in range(len(raw_output))])

    if len(raw_output) == 1:
        # Single sigmoid unit -> probability of the POSITIVE (2nd) class
        prob_positive = float(raw_output[0])
        predicted_idx = 1 if prob_positive >= 0.5 else 0
        confidence = prob_positive if predicted_idx == 1 else 1 - prob_positive
    else:
        # Softmax over N classes -> take the highest-probability class
        predicted_idx = int(raw_output.argmax())
        confidence = float(raw_output[predicted_idx])

    predicted_label = classes[predicted_idx] if predicted_idx < len(classes) else str(predicted_idx)
    return {"prediction": predicted_label, "confidence": round(confidence * 100, 2)}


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
        "image_url": url_for("static", filename=f"uploads/{saved_name}"),
        "image_filename": saved_name,
        "metrics": combo_data["metrics"],
        "classification_report": combo_data["classification_report"],
    })


@app.route("/api/download-report", methods=["POST"])
def api_download_report():
    """Builds a one-page PDF report for the 'Download Result' button."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    form = request.form
    image_filename = form.get("image_filename", "")
    dataset = form.get("dataset", "")
    model_name = form.get("model", "")
    optimizer = form.get("optimizer", "")
    pred = form.get("prediction", "")
    confidence = form.get("confidence", "")

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(20 * mm, height - 25 * mm, "Chest X-Ray Prediction Report")
    c.setFont("Helvetica", 10)
    c.setFillGray(0.4)
    c.drawString(20 * mm, height - 31 * mm, "For academic / research purposes only -- not a certified diagnostic tool.")
    c.setFillGray(0)

    c.setFont("Helvetica", 11)
    y = height - 45 * mm
    for line in (
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Dataset: {dataset}",
        f"Model: {model_name}",
        f"Optimizer: {optimizer}",
        f"Prediction: {pred}",
        f"Confidence: {confidence}%",
    ):
        c.drawString(20 * mm, y, line)
        y -= 7 * mm

    image_path = os.path.join(UPLOAD_DIR, os.path.basename(image_filename))
    if os.path.exists(image_path):
        try:
            c.drawImage(image_path, 20 * mm, y - 95 * mm, width=85 * mm, height=85 * mm,
                        preserveAspectRatio=True, anchor="c")
        except Exception:
            pass  # if the image can't be embedded, the text report still downloads fine

    c.showPage()
    c.save()
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="prediction_report.pdf",
                      mimetype="application/pdf")


# ----------------------------------------------------------------
# 8. RUN
# ----------------------------------------------------------------
if __name__ == "__main__":
    # debug=True auto-reloads the server while you edit code locally.
    # Turn this OFF (debug=False) before deploying online.
    app.run(debug=True)
