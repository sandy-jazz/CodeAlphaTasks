from typing import Tuple

from config import LEARNING_RATE, SUPPORTED_ARCHITECTURES


def build_cnn_model(
    input_shape: Tuple[int, int],
    num_classes: int,
    learning_rate: float = LEARNING_RATE,
):
    from tensorflow.keras import layers, models, optimizers

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(64, kernel_size=5, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.25),
            layers.Conv1D(128, kernel_size=5, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.25),
            layers.Conv1D(256, kernel_size=3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling1D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_rnn_model(
    input_shape: Tuple[int, int],
    num_classes: int,
    learning_rate: float = LEARNING_RATE,
):
    from tensorflow.keras import layers, models, optimizers

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.SimpleRNN(128, return_sequences=True),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.SimpleRNN(64),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm_model(
    input_shape: Tuple[int, int],
    num_classes: int,
    learning_rate: float = LEARNING_RATE,
):
    from tensorflow.keras import layers, models, optimizers

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Bidirectional(layers.LSTM(64)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_lstm_model(
    input_shape: Tuple[int, int],
    num_classes: int,
    learning_rate: float = LEARNING_RATE,
):
    from tensorflow.keras import layers, models, optimizers

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(64, kernel_size=5, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.25),
            layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.25),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(64),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model(
    architecture: str,
    input_shape: Tuple[int, int],
    num_classes: int,
    learning_rate: float = LEARNING_RATE,
):
    key = architecture.lower()
    if key == "cnn":
        return build_cnn_model(input_shape, num_classes, learning_rate=learning_rate)
    if key == "rnn":
        return build_rnn_model(input_shape, num_classes, learning_rate=learning_rate)
    if key == "lstm":
        return build_lstm_model(input_shape, num_classes, learning_rate=learning_rate)
    if key == "cnn_lstm":
        return build_cnn_lstm_model(input_shape, num_classes, learning_rate=learning_rate)
    raise ValueError(f"Unsupported architecture: {architecture}. Choose from {SUPPORTED_ARCHITECTURES}.")
