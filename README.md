---
title: Pulmonary Disease AI Research Platform
emoji: 🩻
sdk: docker
app_port: 7860
---

# Pulmonary Disease Model Evaluation Platform

A professional research platform for chest X-ray classification using multiple pretrained CNN architectures and optimizer strategies. This project combines model benchmark reporting, live prediction, and dataset preparation workflows for Pneumonia and Tuberculosis chest X-ray datasets.

## Project Overview

This project evaluates multiple deep learning architectures and optimization strategies for chest X-ray classification. It is designed to compare how different model structures and optimizers perform on two medical image datasets, while providing a live Flask-based dashboard and prediction interface.

The workflow includes dataset preparation, transfer learning with ImageNet pretrained backbones, model training, result visualization, live inference, and Google Analytics integration for live user tracking on the web interface.

#### HuggingFace Link - [PulmoMetrics](https://huggingface.co/spaces/ShresthaSuchitra/pulmonary-disease-ai-platform)

## Key Features

- Multi-model evaluation across four CNN architectures
- Optimizer comparison for Adam, AdamW, and SGD
- Performance dashboard with live metric loading
- File-based model selection and dynamic result rendering
- Prediction system for uploaded chest X-ray images
- Classification report visualization
- Confusion matrix and ROC curve visualization
- Optimizer comparison from results CSV files
- PDF prediction report generation

## Screenshots

| View            | Preview                                          |
| --------------- | ------------------------------------------------ |
| Homepage        | ![Homepage](static/screenshots/homepage.png)     |
| Dashboard       | ![Dashboard](static/screenshots/dashboard.png)   |
| Prediction Page | ![Prediction](static/screenshots/prediction.png) |

## Dataset Information

| Dataset      | Source                                         | Classes              | Subset Used                                                    | Link                                                                                             |
| ------------ | ---------------------------------------------- | -------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Pneumonia    | Kaggle Pediatric Pneumonia Chest X-Ray Dataset | NORMAL, PNEUMONIA    | 2,000 images — 1,000 NORMAL + 1,000 PNEUMONIA (balanced split) | [Kaggle Link](https://www.kaggle.com/datasets/andrewmvd/pediatric-pneumonia-chest-xray)          |
| Tuberculosis | Kaggle Tuberculosis Chest X-Ray Dataset        | NORMAL, TUBERCULOSIS | Full dataset, preprocessed and reorganized for train/val/test  | [Kaggle Link](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) |

> Note: Datasets are not included in this repository due to size and licensing considerations.

## Dataset Preparation Workflow

```
Original Dataset
       ↓
Dataset Preparation Notebook
       ↓
Cleaning / Organization
       ↓
Train / Validation / Test Split
       ↓
Preprocessing
       ↓
Model Training
```

The notebook `notebooks_kaggle/pneumonia_dataset_preparation/pneumonia-dataset-truncation-code.ipynb` documents the pneumonia dataset truncation and split process.

## Deep Learning Models

| Model          | Architecture Highlight                                                       | Why It's Used Here                                                        |
| -------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| ResNet50       | Residual network with skip connections for stable deep training              | Strong feature extraction for dense chest X-ray patterns                  |
| DenseNet121    | Densely connected layers where each layer receives all previous feature maps | Efficient gradient flow and feature reuse for overlapping lung structures |
| VGG19          | Deep sequential architecture built from stacked 3×3 convolutional kernels    | Baseline medical image classification with simple, stable layer stacking  |
| EfficientNetB0 | Compound-scaled network using MBConv blocks for parameter efficiency         | High-performance inference with a compact model footprint                 |

Each architecture uses ImageNet pretrained weights and custom classifier heads, enabling transfer learning and fine-tuning on medical chest X-ray data.

## Transfer Learning Approach

ImageNet is used as the base pretraining source:

- 14M+ images
- 1,000 categories

Early CNN layers learn:

- edges
- textures
- simple patterns

Deep layers learn:

- complex visual representations

Transfer learning process:

```
ImageNet Pretrained Model
       ↓
Feature Extraction
       ↓
Freeze Layers
       ↓
Train Classifier
       ↓
Fine Tuning
```

## Training Strategy

The training workflow uses model-specific preprocessing, augmentation, and optimizer comparison.

- Image resizing to `224×224` pixels
- Model-specific ImageNet preprocessing via `preprocess_input`
- Binary crossentropy loss for two-class classification
- Optimizer comparison between Adam, AdamW, and SGD
- Fine-tuning in two stages with lower learning rates for unfrozen layers

Each architecture's training process is documented in its own notebook:

| Architecture   | Notebook                                                                |
| -------------- | ----------------------------------------------------------------------- |
| DenseNet121    | `notebooks_kaggle/densenet121-all-optimizers-ipynb (2)_pneumonia.ipynb` |
| ResNet50       | `notebooks_kaggle/resnet50-adam-adamw-sgd_pneumonia.ipynb`              |
| VGG19          | `notebooks_kaggle/vgg19-all-optimizers (1)_pneumonia.ipynb`             |
| EfficientNetB0 | `notebooks_kaggle/efficientnetb0-adam-adamw-sgd_pneumonia.ipynb`        |

Callbacks used where present:

- `EarlyStopping`
- `ReduceLROnPlateau`
- `ModelCheckpoint`

The backend also supports live model inference and result loading from saved `.keras` model files.

## Evaluation Metrics

The platform evaluates models using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Dashboard reports are loaded from saved result artifacts, including classification reports and curve images generated during model evaluation.

## Technology Stack

| Category      | Technology                       |
| ------------- | -------------------------------- |
| Programming   | Python                           |
| Deep Learning | TensorFlow, Keras                |
| Backend       | Flask                            |
| Frontend      | HTML, CSS, Bootstrap, JavaScript |
| Environment   | Kaggle Notebook                  |

## Project Structure

```
project-root/
├── app.py                          # Flask backend and prediction API
├── README.md
├── requirements.txt
├── models/
│   ├── pneumonia/
│   │   ├── ResNet50/{Adam,AdamW,SGD}/best_model.keras
│   │   ├── DenseNet121/{Adam,AdamW,SGD}/best_model.keras
│   │   ├── VGG19/{Adam,AdamW,SGD}/best_model.keras
│   │   └── EfficientNetB0/{Adam,AdamW,SGD}/best_model.keras
│   └── tuberculosis/
│       └── (same structure as pneumonia/)
├── results/
│   ├── pneumonia/
│   │   └── <Model>/
│   │       ├── optimizer_comparison.csv
│   │       └── <Optimizer>/
│   │           ├── classification_report.txt
│   │           ├── confusion_matrix.png
│   │           ├── roc_curve.png
│   │           ├── pr_curve.png
│   │           ├── misclassified_cases.png
│   │           ├── training_curves.png
│   │           └── test_metrics.csv
│   └── tuberculosis/
│       └── (same structure as pneumonia/)
├── static/
│   ├── css/
│   ├── js/
│   ├── home_page_video/
│   ├── screenshots/
│   └── uploads/
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── dashboard.html
│   ├── prediction.html
│   └── research.html
└── notebooks_kaggle/
    └── pneumonia_dataset_preparation/
        └── pneumonia-dataset-truncation-code.ipynb
```

## Installation and Setup

1. Clone the repository.
2. Create a virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install requirements.

```bash
pip install -r requirements.txt
```

4. Run the application.

```bash
python app.py
```

5. Open the browser at `http://127.0.0.1:5000`.

## Application Workflow

1. User selects a dataset, model, and optimizer in the web UI.
2. The backend loads training results from `results/<dataset>/<model>/<optimizer>/` for dashboard visualization.
3. For live prediction, the backend loads the corresponding saved model from `models/<dataset>/<model>/<optimizer>/`.
4. The uploaded X-ray image is preprocessed using the architecture-specific ImageNet preprocessing function.
5. The model predicts a class label and confidence score.
6. The result is returned to the browser with the live prediction report and associated metrics.

## Results and Analysis

The dashboard provides:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix
- ROC curve

Different architectures and optimizers are compared using organized benchmark artifacts from the `results/` directories.

## Authors / Team

| Name             | GitHub                                                     | Contact                     |
| ---------------- | ---------------------------------------------------------- | --------------------------- |
| Shrestha Swami   | [@Shrestha-Swami](https://github.com/Shrestha-Swami)       | shresthaswami25@gmail.com   |
| Suchitra Rathore | [@Suchitrarathore01](https://github.com/Suchitrarathore01) | suchitrarathore01@gmail.com |

## Disclaimer

This project is developed for educational and research purposes. It is not intended to replace professional medical diagnosis.

## Dataset References

- Pneumonia Dataset: https://www.kaggle.com/datasets/andrewmvd/pediatric-pneumonia-chest-xray
- Tuberculosis Dataset: https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset
