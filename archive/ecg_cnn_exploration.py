import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization
from tensorflow.keras.layers import Flatten, Dense, Dropout


def build_ecg_cnn(input_shape=(5000, 12), num_classes=3):
    """
    Exploratory 1D CNN for ECG classification.

    This is not trained here.
    It shows what a CNN architecture could look like for ECG waveform data.

    input_shape=(5000, 12) means:
    - 5000 time steps
    - 12 ECG leads

    num_classes=3 means:
    - Sinus Rhythm
    - Atrial Fibrillation
    - Other Arrhythmia
    """

    model = Sequential([
        Conv1D(
            filters=32,
            kernel_size=7,
            activation="relu",
            input_shape=input_shape
        ),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Conv1D(
            filters=64,
            kernel_size=5,
            activation="relu"
        ),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Conv1D(
            filters=128,
            kernel_size=3,
            activation="relu"
        ),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Flatten(),

        Dense(128, activation="relu"),
        Dropout(0.3),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def show_cnn_summary():
    """
    Prints the CNN architecture.
    """

    model = build_ecg_cnn()
    model.summary()
    return model


if __name__ == "__main__":
    show_cnn_summary()