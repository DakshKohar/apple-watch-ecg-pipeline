from archive.kaggle_random_forest_model import create_random_forest_model
from pipelines.apple_watch_pipeline import create_apple_watch_pipeline, plot_apple_watch_ecg
from archive.ecg_cnn_exploration import show_cnn_summary

choice = input("""
Choose demo:

1 - Kaggle Random Forest
2 - CNN Exploration
3 - Apple Watch Pipeline

Selection: """)

if choice == "1":
    create_random_forest_model("../data/af_dataset.csv")

elif choice == "2":
    show_cnn_summary()

elif choice == "3":
    package = create_apple_watch_pipeline("../data/ecg_2026-06-25.csv")
    plot_apple_watch_ecg(package["processed_signal"])

else:
    print("Invalid selection.")