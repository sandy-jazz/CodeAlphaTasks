from typing import Tuple

from config import CHAR_IMAGE_SIZE, LEARNING_RATE, SUPPORTED_ARCHITECTURES, WORD_IMAGE_HEIGHT, WORD_IMAGE_WIDTH


def build_cnn_model(
    input_shape: Tuple[int, int, int] = (CHAR_IMAGE_SIZE, CHAR_IMAGE_SIZE, 1),
    num_classes: int = 10,
    learning_rate: float = LEARNING_RATE,
):
    from tensorflow.keras import layers, models, optimizers

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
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


def build_crnn_model(
    input_shape: Tuple[int, int, int] = (WORD_IMAGE_HEIGHT, WORD_IMAGE_WIDTH, 1),
    num_classes: int = 63,
    learning_rate: float = LEARNING_RATE,
):
    from tensorflow.keras import layers, models, optimizers

    height, width, _ = input_shape
    if height < 16 or width < 4:
        raise ValueError("CRNN input height must be >= 16 and width must be >= 4.")

    time_steps = width // 4
    reduced_height = height // 16

    inputs = layers.Input(shape=input_shape, name="image")
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1))(x)

    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1))(x)

    x = layers.Permute((2, 1, 3))(x)
    x = layers.Reshape((time_steps, reduced_height * 256))(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    outputs = layers.Dense(num_classes + 1, activation="softmax", name="ctc_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="crnn_inference")
    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate))
    return model


def build_crnn_training_model(base_model, learning_rate: float = LEARNING_RATE):
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers

    labels = layers.Input(shape=(None,), dtype="int32", name="label")
    input_length = layers.Input(shape=(1,), dtype="int32", name="input_length")
    label_length = layers.Input(shape=(1,), dtype="int32", name="label_length")

    def ctc_loss_fn(args):
        y_pred, y_true, in_len, lbl_len = args
        return tf.keras.backend.ctc_batch_cost(y_true, y_pred, in_len, lbl_len)

    loss_output = layers.Lambda(ctc_loss_fn, output_shape=(1,), name="ctc_loss")(
        [base_model.output, labels, input_length, label_length]
    )

    training_model = models.Model(
        inputs=[base_model.input, labels, input_length, label_length],
        outputs=loss_output,
        name="crnn_training",
    )
    training_model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=lambda y_true, y_pred: y_pred,
    )
    return training_model


def build_model(
    architecture: str,
    input_shape: Tuple[int, int, int],
    num_classes: int,
    learning_rate: float = LEARNING_RATE,
):
    key = architecture.lower()
    if key == "cnn":
        return build_cnn_model(input_shape, num_classes, learning_rate=learning_rate)
    if key == "crnn":
        return build_crnn_model(input_shape, num_classes, learning_rate=learning_rate)
    raise ValueError(f"Unsupported architecture: {architecture}. Choose from {SUPPORTED_ARCHITECTURES}.")
