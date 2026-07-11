import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def train_random_forest(csv_path, label_column="ritmi"):
    """
    Recreates the Kaggle Random Forest model.

    Expected CSV format:
    - Same format as Kaggle af_dataset.csv
    - Must contain column: ritmi
        0 = Sinus Rhythm
        1 = Atrial Fibrillation
        2 = Other Arrhythmia
    """

    df = pd.read_csv(csv_path)

    print("Loaded dataset:", df.shape)

    # Convert columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()

    X = df.drop(columns=[label_column])
    y = df[label_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=1234
    )

    rf = RandomForestClassifier()

    rf_param_grid = {
        "n_estimators": [45],
        "criterion": ["entropy"],
        "max_depth": [45]
    }

    rf_cv = GridSearchCV(
        rf,
        rf_param_grid,
        cv=7,
        n_jobs=-1,
        verbose=1
    )

    rf_cv.fit(X_train, y_train)

    y_pred = rf_cv.predict(X_test)

    print("Best Score:", rf_cv.best_score_)
    print("Best Parameters:", rf_cv.best_params_)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return {
        "model": rf_cv,
        "best_model": rf_cv.best_estimator_,
        "feature_columns": list(X.columns),
        "accuracy": accuracy_score(y_test, y_pred)
    }


def predict_with_random_forest(model_package, csv_path):
    """
    Predicts using a trained Random Forest package.
    Input CSV must have the same feature columns as the training dataset.
    """

    df = pd.read_csv(csv_path)

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_columns = model_package["feature_columns"]
    X = df[feature_columns].dropna()

    predictions = model_package["model"].predict(X)
    probabilities = model_package["model"].predict_proba(X)

    label_map = {
        0.0: "Sinus Rhythm",
        1.0: "Atrial Fibrillation",
        2.0: "Other Arrhythmia"
    }

    result = pd.DataFrame({
        "prediction": predictions,
        "condition": [label_map.get(p, "Unknown") for p in predictions],
        "confidence": probabilities.max(axis=1)
    })

    return result