from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import MODEL_PATH


LABELS = {
    0: "Normal (SR)",
    1: "Atrial Fibrillation (AF)",
    2: "Other arrhythmia (VA)",
}


class AFibPredictor:
    """Load and run the trained Random Forest AFib classifier."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"AFib model not found at: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

    @property
    def required_features(self) -> list[str]:
        """Return the feature columns expected by the trained model."""
        if not hasattr(self.model, "feature_names_in_"):
            raise AttributeError(
                "The loaded model does not expose feature_names_in_."
            )

        return list(self.model.feature_names_in_)

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        """Predict rhythm class from one complete feature dictionary."""
        missing = [
            feature
            for feature in self.required_features
            if feature not in features
        ]

        if missing:
            raise ValueError(
                f"Missing required model features: {missing}"
            )

        ordered_features = {
            feature: features[feature]
            for feature in self.required_features
        }

        model_input = pd.DataFrame([ordered_features])

        predicted_class = int(self.model.predict(model_input)[0])
        probabilities = self.model.predict_proba(model_input)[0]

        class_probabilities = {
            LABELS[int(class_id)]: float(probability)
            for class_id, probability in zip(
                self.model.classes_,
                probabilities,
            )
        }

        return {
            "prediction": LABELS[predicted_class],
            "confidence": float(max(probabilities)),
            "probabilities": class_probabilities,
        }