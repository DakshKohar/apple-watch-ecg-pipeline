from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


FEATURE_NAMES = [
    "rr_mean",
    "rr_std",
    "rr_cv",
    "rmssd",
    "sdsd",
    "pnn50",
    "pnn20",
    "rr_shannon_entropy",
    "rr_min",
    "rr_max",
    "rr_range",
    "heart_rate",
    "n_beats",
]


def _bandpass(
    signal: np.ndarray,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 2,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter to a one-dimensional ECG signal."""
    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        raise ValueError(
            f"Expected a one-dimensional ECG signal, got shape {signal.shape}."
        )

    if len(signal) < 3:
        raise ValueError("ECG signal is too short to filter.")

    nyquist = sample_rate_hz / 2.0

    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError(
            "Bandpass frequencies must satisfy "
            "0 < low_hz < high_hz < Nyquist frequency."
        )

    b, a = butter(
        order,
        [low_hz / nyquist, high_hz / nyquist],
        btype="band",
    )

    return filtfilt(b, a, signal)


def detect_rpeaks(
    signal: np.ndarray,
    sample_rate_hz: float,
) -> np.ndarray:
    """Detect R peaks using a Pan-Tompkins-style processing pipeline."""
    signal = np.asarray(signal, dtype=float)

    filtered = _bandpass(
        signal=signal,
        sample_rate_hz=sample_rate_hz,
        low_hz=5.0,
        high_hz=15.0,
    )

    derivative = np.diff(filtered, prepend=filtered[0])
    squared = derivative**2

    integration_window = max(
        1,
        int(0.15 * sample_rate_hz),
    )

    integrated = np.convolve(
        squared,
        np.ones(integration_window) / integration_window,
        mode="same",
    )

    threshold = 0.3 * np.mean(integrated)

    peaks, _ = find_peaks(
        integrated,
        distance=int(0.35 * sample_rate_hz),
        height=threshold,
    )

    return peaks


def rr_intervals_ms(
    signal: np.ndarray,
    sample_rate_hz: float,
) -> np.ndarray:
    """Return physiologic RR intervals in milliseconds."""
    peaks = detect_rpeaks(
        signal=signal,
        sample_rate_hz=sample_rate_hz,
    )

    if len(peaks) < 3:
        return np.array([], dtype=float)

    rr = np.diff(peaks) / sample_rate_hz * 1000.0

    return rr[
        (rr >= 350.0)
        & (rr < 2000.0)
    ]


def _shannon_entropy(
    rr_intervals: np.ndarray,
    bins: int = 16,
) -> float:
    """Compute normalized Shannon entropy of RR intervals."""
    rr_intervals = np.asarray(rr_intervals, dtype=float)

    if len(rr_intervals) < 2:
        return 0.0

    histogram, _ = np.histogram(
        rr_intervals,
        bins=bins,
        range=(300.0, 1500.0),
    )

    if histogram.sum() == 0:
        return 0.0

    probabilities = histogram[histogram > 0] / histogram.sum()

    return float(
        -np.sum(probabilities * np.log(probabilities))
        / np.log(bins)
    )


def extract_rr_features(
    signal: np.ndarray,
    sample_rate_hz: float,
) -> dict[str, float]:
    """Extract R-peak and RR-interval features from one Lead I ECG signal."""
    signal = np.asarray(signal, dtype=float)

    peaks = detect_rpeaks(
        signal=signal,
        sample_rate_hz=sample_rate_hz,
    )

    rr = rr_intervals_ms(
        signal=signal,
        sample_rate_hz=sample_rate_hz,
    )

    features = {
        name: 0.0
        for name in FEATURE_NAMES
    }

    features["n_beats"] = float(len(peaks))

    if len(rr) < 2:
        return features

    successive_differences = np.diff(rr)

    features.update(
        rr_mean=float(np.mean(rr)),
        rr_std=float(np.std(rr)),
        rr_cv=float(
            np.std(rr)
            / (np.mean(rr) + 1e-9)
        ),
        rmssd=float(
            np.sqrt(
                np.mean(successive_differences**2)
            )
        ),
        sdsd=float(
            np.std(successive_differences)
        ),
        pnn50=float(
            np.mean(
                np.abs(successive_differences) > 50.0
            )
        ),
        pnn20=float(
            np.mean(
                np.abs(successive_differences) > 20.0
            )
        ),
        rr_shannon_entropy=_shannon_entropy(rr),
        rr_min=float(np.min(rr)),
        rr_max=float(np.max(rr)),
        rr_range=float(
            np.max(rr) - np.min(rr)
        ),
        heart_rate=float(
            60000.0 / np.mean(rr)
        ),
    )

    return features