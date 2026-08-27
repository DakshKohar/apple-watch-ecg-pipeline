from pathlib import Path

from src.pipelines.apple_watch_pipeline import AppleWatchPipeline

from new_integration.feature_extractor import (
    detect_rpeaks,
    extract_rr_features,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    csv_path = project_root / "data" / "ecg_2026-07-25.csv"

    pipeline = AppleWatchPipeline(csv_path=csv_path)

    pipeline.load()
    warnings = pipeline.validate()
    pipeline.preprocess()

    if pipeline.processed_signal is None:
        raise RuntimeError("Processed Apple Watch signal is unavailable.")

    sample_rate_hz = pipeline._parse_sample_rate(
        pipeline.metadata.get("Sample Rate")
    )

    if sample_rate_hz is None:
        raise ValueError(
            "Could not determine the Apple Watch sample rate."
        )

    # Use the raw voltage values for physiological feature extraction.
    # Standardized values are useful for CNN inputs, but can distort
    # amplitude-based ECG features later.
    signal = pipeline.processed_signal["voltage_uv"].to_numpy(
        dtype=float
    )

    peaks = detect_rpeaks(
        signal=signal,
        sample_rate_hz=float(sample_rate_hz),
    )

    rr_features = extract_rr_features(
        signal=signal,
        sample_rate_hz=float(sample_rate_hz),
    )

    duration_seconds = len(signal) / sample_rate_hz

    print("=" * 50)
    print("Apple Watch RR Feature Test")
    print("=" * 50)
    print(f"File: {csv_path.name}")
    print(f"Sample rate: {sample_rate_hz} Hz")
    print(f"Samples: {len(signal)}")
    print(f"Duration: {duration_seconds:.2f} seconds")
    print(f"Detected peaks: {len(peaks)}")
    print(f"Estimated heart rate: {rr_features['heart_rate']:.2f} bpm")

    print("\nValidation warnings:")
    if warnings:
        for warning in warnings:
            print(f"- {warning}")
    else:
        print("- None")

    print("\nRR features:")
    for feature_name, value in rr_features.items():
        print(f"{feature_name:24} {value:.4f}")


if __name__ == "__main__":
    main()