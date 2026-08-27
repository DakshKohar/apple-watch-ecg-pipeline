from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "deepesh_sir_afib_model"
    / "outputs"
    / "models"
    / "rf_afib.joblib"
)