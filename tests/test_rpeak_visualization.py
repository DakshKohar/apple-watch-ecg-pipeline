from pathlib import Path

import matplotlib.pyplot as plt

from src.pipelines.apple_watch_pipeline import AppleWatchPipeline
from new_integration.feature_extractor import detect_rpeaks


def main():
    project_root = Path(__file__).resolve().parents[1]

    csv_path = project_root / "data" / "ecg_2026-07-25.csv"

    pipeline = AppleWatchPipeline(csv_path)

    pipeline.load()
    pipeline.validate()
    pipeline.preprocess()

    if pipeline.processed_signal is None:
        raise RuntimeError("Processed signal unavailable.")

    sample_rate = pipeline._parse_sample_rate(
        pipeline.metadata.get("Sample Rate")
    )

    if sample_rate is None:
        raise ValueError("Could not determine sample rate.")

    signal = pipeline.processed_signal["voltage_uv"].to_numpy(dtype=float)

    peaks = detect_rpeaks(
        signal=signal,
        sample_rate_hz=float(sample_rate),
    )

    time = [i / sample_rate for i in range(len(signal))]

    plt.figure(figsize=(16, 4))

    plt.plot(
        time,
        signal,
        linewidth=1,
        label="ECG",
    )

    plt.scatter(
        [time[p] for p in peaks],
        [signal[p] for p in peaks],
        color="red",
        s=25,
        label="Detected Peaks",
        zorder=3,
    )

    plt.title("Apple Watch ECG with Detected R-Peaks")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude (µV)")
    plt.legend()

    output_dir = project_root / "tests" / "output"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "rpeak_debug.png"

    plt.savefig(output_file, dpi=250)

    print(f"Saved figure to: {output_file}")

    plt.show()


if __name__ == "__main__":
    main()