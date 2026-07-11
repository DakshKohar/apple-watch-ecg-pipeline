# Apple Watch ECG Processing Pipeline

A modular Python pipeline for processing Apple Watch ECG recordings and preparing them for atrial fibrillation (AFIB) detection.

This project demonstrates the software infrastructure required for an ECG prediction system, including preprocessing, feature extraction, visualization, and model-ready data generation.

---

## Features

- Import Apple Watch ECG CSV exports
- Parse recording metadata
- Validate ECG recordings
- Normalize ECG signals
- Extract descriptive statistical features
- Generate CNN-ready windows
- Save structured outputs (JSON, CSV, plots, reports)
- Modular pipeline architecture for future AFIB classifiers

---

## Project Structure

```
AFIB_DETECTION/
│
├── data/
├── outputs/
├── src/
│   ├── models/
│   ├── pipelines/
│   └── utils/
│
├── tests/
├── predict.py
├── requirements.txt
└── README.md
```

---

## Installation

Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the prediction pipeline:

```bash
python predict.py data/ecg_2026-06-25.csv
```

---

## Pipeline

```
Apple Watch ECG
        │
        ▼
Load ECG
        │
Validate Recording
        │
Normalize Signal
        │
Extract Features
        │
Generate CNN Windows
        │
Generate Reports
        │
Save Outputs
```

---

## Outputs

The pipeline automatically generates:

- prediction.json
- prediction_report.txt
- features.csv
- apple_watch_ecg_raw.png
- apple_watch_ecg_normalized.png

---

## Current Status

This project currently focuses on ECG preprocessing and software infrastructure.

A production-ready AFIB classifier is **not yet integrated**, but the pipeline has been designed so trained machine learning models can be added with minimal changes.

---

## Running Tests

```bash
pytest -q
```