# from kaggle_random_forest_model import train_random_forest
from pipelines.apple_watch_pipeline import create_apple_watch_pipeline, plot_apple_watch_ecg
# from ecg_cnn_exploration import show_cnn_summary

from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "Data"

# rf_model = train_random_forest(
#     DATA_DIR / "coorteeqsrafva.csv"
# )

apple_package = create_apple_watch_pipeline(
    DATA_DIR / "ecg_2026-06-25.csv"
)

#train_random_forest("../data/af_dataset.csv")


#show_cnn_summary()


# package = create_apple_watch_pipeline("../data/ecg_2026-06-25.csv")
# plot_apple_watch_ecg(package["processed_signal"])

plot_apple_watch_ecg(
    apple_package["processed_signal"],
    title="My Apple Watch ECG Recording"
)