from pathlib import Path

import numpy as np

from src.pipelines.apple_watch_pipeline import AppleWatchPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ECG_FILE = PROJECT_ROOT / "data" / "ecg_2026-06-25.csv"


def test_loads_apple_watch_ecg():
    pipeline = AppleWatchPipeline(ECG_FILE)
    pipeline.load()

    assert pipeline.raw_signal is not None
    assert len(pipeline.raw_signal) == 15360
    assert pipeline.metadata["Lead"] == "Lead I"
    assert pipeline.metadata["Sample Rate"] == "512 hertz"


def test_normalization():
    pipeline = AppleWatchPipeline(ECG_FILE)
    pipeline.load()
    pipeline.preprocess()

    values = pipeline.processed_signal["voltage_normalized"].to_numpy()

    assert np.isclose(values.mean(), 0.0, atol=1e-7)
    assert np.isclose(values.std(), 1.0, atol=1e-7)


def test_creates_cnn_windows():
    pipeline = AppleWatchPipeline(ECG_FILE)
    pipeline.load()
    pipeline.preprocess()
    pipeline.create_windows()

    assert pipeline.windows.shape == (6, 2560, 1)


def test_poor_recording_is_rejected():
    pipeline = AppleWatchPipeline(ECG_FILE)
    pipeline.load()

    warnings = pipeline.validate()

    pipeline.preprocess()
    pipeline.extract_features()
    pipeline.create_windows()
    pipeline.assess_signal(warnings)

    assert pipeline.result["signal_status"] == "rejected"
    assert pipeline.result["afib_prediction"] is None