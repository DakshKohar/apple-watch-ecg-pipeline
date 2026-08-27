import numpy as np

from new_integration.feature_extractor import (
    detect_rpeaks,
    extract_rr_features,
)


def main() -> None:
    sample_rate_hz = 512.0
    duration_seconds = 10.0

    time = np.arange(
        0,
        duration_seconds,
        1 / sample_rate_hz,
    )

    signal = np.zeros_like(time)

    beat_times_seconds = np.arange(
        0.8,
        duration_seconds,
        1.0,
    )

    for beat_time in beat_times_seconds:
        center = int(beat_time * sample_rate_hz)

        start = max(0, center - 3)
        end = min(len(signal), center + 4)

        signal[start:end] = np.array(
            [0.1, 0.4, 0.8, 1.2, 0.8, 0.4, 0.1]
        )[: end - start]

    peaks = detect_rpeaks(
        signal=signal,
        sample_rate_hz=sample_rate_hz,
    )

    features = extract_rr_features(
        signal=signal,
        sample_rate_hz=sample_rate_hz,
    )

    print(f"Detected peaks: {len(peaks)}")
    print("RR features:")

    for name, value in features.items():
        print(f"{name:24} {value:.4f}")


if __name__ == "__main__":
    main()