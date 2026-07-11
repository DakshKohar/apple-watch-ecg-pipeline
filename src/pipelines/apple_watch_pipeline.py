from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class AppleWatchPipeline:
    """
    Ingests and preprocesses an Apple Watch ECG CSV export.

    Current capabilities:
    - Parse Apple Watch metadata
    - Extract the Lead I voltage signal
    - Validate the recording
    - Normalize the waveform
    - Extract basic descriptive features
    - Create fixed-length CNN-ready windows
    - Save plots, features, and a structured JSON report

    This pipeline does not currently perform AFIB classification.
    """

    def __init__(
        self,
        csv_path: str | Path,
        output_dir: str | Path | None = None,
        window_seconds: int = 5,
    ) -> None:
        self.csv_path = Path(csv_path)

        project_root = Path(__file__).resolve().parents[2]
        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else project_root / "outputs"
        )

        self.window_seconds = window_seconds

        self.metadata: dict[str, str] = {}
        self.raw_signal: pd.DataFrame | None = None
        self.processed_signal: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None
        self.windows: np.ndarray | None = None
        self.scaler: StandardScaler | None = None
        self.result: dict[str, Any] | None = None

    @staticmethod
    def _is_float(value: str) -> bool:
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _parse_sample_rate(value: str | None) -> int | None:
        """
        Converts values such as '512 hertz' into 512.
        """

        if not value:
            return None

        for token in value.split():
            try:
                return int(float(token))
            except ValueError:
                continue

        return None

    def load(self) -> None:
        """
        Reads metadata and voltage samples from the Apple Watch CSV.
        """

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Apple Watch ECG file not found: {self.csv_path}"
            )

        metadata: dict[str, str] = {}
        signal_values: list[float] = []

        with self.csv_path.open("r", encoding="utf-8") as file:
            for line in file:
                clean_line = line.strip()

                if not clean_line:
                    continue

                parts = clean_line.split(",")
                first_value = parts[0].strip()

                if self._is_float(first_value):
                    signal_values.append(float(first_value))

                elif len(parts) >= 2:
                    key = first_value
                    value = ",".join(parts[1:]).strip().strip('"')
                    metadata[key] = value

        if not signal_values:
            raise ValueError(
                "No numeric ECG voltage samples were found in the CSV."
            )

        self.metadata = metadata
        self.raw_signal = pd.DataFrame(
            {
                "sample": np.arange(len(signal_values)),
                "voltage_uv": signal_values,
            }
        )

    def validate(self) -> list[str]:
        """
        Validates the recording format and returns warning messages.
        """

        if self.raw_signal is None:
            raise RuntimeError("Call load() before validate().")

        warnings: list[str] = []

        lead = self.metadata.get("Lead")
        sample_rate = self._parse_sample_rate(
            self.metadata.get("Sample Rate")
        )
        watch_classification = self.metadata.get(
            "Classification",
            "Unknown",
        )

        if lead != "Lead I":
            warnings.append(
                f"Expected Lead I, but recording reports {lead!r}."
            )

        if sample_rate is None:
            warnings.append("Sample rate could not be determined.")

        if len(self.raw_signal) < 1000:
            warnings.append(
                "Recording contains fewer than 1,000 ECG samples."
            )

        if watch_classification.lower() == "poor recording":
            warnings.append(
                "Apple Watch classified this ECG as a Poor Recording."
            )

        return warnings

    def preprocess(self) -> None:
        """
        Interpolates missing values and standardizes the ECG signal.
        """

        if self.raw_signal is None:
            raise RuntimeError("Call load() before preprocess().")

        signal_df = self.raw_signal.copy()

        signal_df["voltage_uv"] = pd.to_numeric(
            signal_df["voltage_uv"],
            errors="coerce",
        )

        signal_df["voltage_uv"] = (
            signal_df["voltage_uv"]
            .interpolate()
            .bfill()
            .ffill()
        )

        if signal_df["voltage_uv"].isna().any():
            raise ValueError(
                "The ECG contains missing values that could not be repaired."
            )

        scaler = StandardScaler()

        signal_df["voltage_normalized"] = scaler.fit_transform(
            signal_df[["voltage_uv"]]
        ).ravel()

        self.scaler = scaler
        self.processed_signal = signal_df

    def extract_features(self) -> None:
        """
        Extracts basic descriptive and signal-quality features.

        These features are not sufficient by themselves for clinically
        valid AFIB classification.
        """

        if self.processed_signal is None:
            raise RuntimeError(
                "Call preprocess() before extract_features()."
            )

        voltage = self.processed_signal["voltage_normalized"].to_numpy()

        self.features = pd.DataFrame(
            [
                {
                    "mean_voltage": float(np.mean(voltage)),
                    "std_voltage": float(np.std(voltage)),
                    "min_voltage": float(np.min(voltage)),
                    "max_voltage": float(np.max(voltage)),
                    "range_voltage": float(
                        np.max(voltage) - np.min(voltage)
                    ),
                    "median_voltage": float(np.median(voltage)),
                    "num_samples": int(len(voltage)),
                }
            ]
        )

    def create_windows(self) -> None:
        """
        Divides the normalized ECG into fixed-length windows suitable
        for a future 1D CNN.

        Output shape:
            (number_of_windows, samples_per_window, 1)
        """

        if self.processed_signal is None:
            raise RuntimeError(
                "Call preprocess() before create_windows()."
            )

        sample_rate = self._parse_sample_rate(
            self.metadata.get("Sample Rate")
        )

        if sample_rate is None:
            raise ValueError(
                "Cannot create windows without a valid sample rate."
            )

        window_size = sample_rate * self.window_seconds
        signal = self.processed_signal[
            "voltage_normalized"
        ].to_numpy()

        windows = []

        for start in range(
            0,
            len(signal) - window_size + 1,
            window_size,
        ):
            windows.append(signal[start : start + window_size])

        if not windows:
            raise ValueError(
                "The recording is too short to create even one window."
            )

        self.windows = np.asarray(windows, dtype=np.float32)[..., np.newaxis]

    def assess_signal(self, warnings: list[str]) -> None:
        """
        Produces a structured status result.

        This is a signal assessment, not an AFIB prediction.
        """

        if self.raw_signal is None:
            raise RuntimeError("The signal has not been loaded.")

        sample_rate = self._parse_sample_rate(
            self.metadata.get("Sample Rate")
        )

        duration_seconds = (
            len(self.raw_signal) / sample_rate
            if sample_rate
            else None
        )

        accepted = len(warnings) == 0

        self.result = {
            "source": "Apple Watch",
            "recorded_date": self.metadata.get("Recorded Date"),
            "device": self.metadata.get("Device"),
            "lead": self.metadata.get("Lead"),
            "sample_rate_hz": sample_rate,
            "num_samples": int(len(self.raw_signal)),
            "duration_seconds": (
                round(duration_seconds, 2)
                if duration_seconds is not None
                else None
            ),
            "watch_classification": self.metadata.get(
                "Classification",
                "Unknown",
            ),
            "signal_status": "accepted" if accepted else "rejected",
            "warnings": warnings,
            "afib_prediction": None,
            "model_status": "No trained single-lead classifier loaded",
            "recommendation": (
                "Recording is ready for a future single-lead classifier."
                if accepted
                else "Retake the ECG before attempting AFIB inference."
            ),
            "window_shape": (
                list(self.windows.shape)
                if self.windows is not None
                else None
            ),
        }

    def save_outputs(self) -> None:
        """
        Saves waveform plots, feature data, and JSON output.
        """

        if self.processed_signal is None:
            raise RuntimeError("No processed signal is available.")

        if self.features is None:
            raise RuntimeError("No extracted features are available.")

        if self.result is None:
            raise RuntimeError("No assessment result is available.")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.features.to_csv(
            self.output_dir / "features.csv",
            index=False,
        )

        with (self.output_dir / "prediction.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(self.result, file, indent=2)

        self._save_raw_plot()
        self._save_normalized_plot()
        self._save_text_report()

    def _save_raw_plot(self) -> None:
        if self.processed_signal is None:
            return

        plt.figure(figsize=(14, 4))
        plt.plot(
            self.processed_signal["sample"],
            self.processed_signal["voltage_uv"],
        )
        plt.title("Apple Watch ECG — Raw Lead I Signal")
        plt.xlabel("Sample")
        plt.ylabel("Voltage (µV)")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "apple_watch_ecg_raw.png",
            dpi=300,
        )
        plt.close()

    def _save_normalized_plot(self) -> None:
        if self.processed_signal is None:
            return

        plt.figure(figsize=(14, 4))
        plt.plot(
            self.processed_signal["sample"],
            self.processed_signal["voltage_normalized"],
        )
        plt.title("Apple Watch ECG — Normalized Lead I Signal")
        plt.xlabel("Sample")
        plt.ylabel("Normalized voltage")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "apple_watch_ecg_normalized.png",
            dpi=300,
        )
        plt.close()

    def _save_text_report(self) -> None:
        if self.result is None:
            return

        warnings = self.result["warnings"]

        report_lines = [
            "Apple Watch ECG Processing Report",
            "=================================",
            f"Recorded date: {self.result['recorded_date']}",
            f"Device: {self.result['device']}",
            f"Lead: {self.result['lead']}",
            f"Sample rate: {self.result['sample_rate_hz']} Hz",
            f"Samples: {self.result['num_samples']}",
            f"Duration: {self.result['duration_seconds']} seconds",
            (
                "Apple Watch classification: "
                f"{self.result['watch_classification']}"
            ),
            f"Signal status: {self.result['signal_status']}",
            f"AFIB prediction: {self.result['afib_prediction']}",
            f"Model status: {self.result['model_status']}",
            f"Recommendation: {self.result['recommendation']}",
            "",
            "Warnings:",
        ]

        if warnings:
            report_lines.extend(f"- {warning}" for warning in warnings)
        else:
            report_lines.append("- None")

        report_path = self.output_dir / "prediction_report.txt"

        report_path.write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

    def run(self) -> dict[str, Any]:
        """
        Runs the complete Apple Watch ECG processing workflow.
        """

        print("=" * 42)
        print("Apple Watch ECG Processing Pipeline")
        print("=" * 42)

        print("[1/7] Reading Apple Watch ECG...")
        self.load()
        print("      Success")

        print("[2/7] Validating recording...")
        warnings = self.validate()
        print("      Complete")

        print("[3/7] Normalizing ECG signal...")
        self.preprocess()
        print("      Success")

        print("[4/7] Extracting descriptive features...")
        self.extract_features()
        print("      Success")

        print("[5/7] Creating CNN-ready windows...")
        self.create_windows()
        print(f"      Window shape: {self.windows.shape}")

        print("[6/7] Assessing signal status...")
        self.assess_signal(warnings)
        print("      Complete")

        print("[7/7] Saving outputs...")
        self.save_outputs()
        print(f"      Outputs saved to: {self.output_dir}")

        print("\nCurrent status")
        print("- ECG successfully imported")
        print("- Metadata parsed")
        print("- Lead I extracted")
        print("- Signal normalized")
        print("- Features generated")
        print("- CNN-ready windows generated")
        print("- Trained AFIB classifier unavailable")

        return self.result