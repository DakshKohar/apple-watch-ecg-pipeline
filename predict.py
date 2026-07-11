import argparse
import json
from pathlib import Path

from src.pipelines.apple_watch_pipeline import AppleWatchPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Parse and preprocess an Apple Watch ECG CSV export."
        )
    )

    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to an Apple Watch ECG CSV file.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for generated output files.",
    )

    args = parser.parse_args()

    pipeline = AppleWatchPipeline(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
    )

    result = pipeline.run()

    print("\nStructured result")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()