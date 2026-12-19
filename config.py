from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

CHAR_IMAGE_SIZE = 28
WORD_IMAGE_HEIGHT = 32
WORD_IMAGE_WIDTH = 128

EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
VAL_SIZE = 0.1
RANDOM_STATE = 42

MNIST_CLASSES = list("0123456789")
EMNIST_DIGITS_CLASSES = list("0123456789")
EMNIST_LETTERS_CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
EMNIST_BALANCED_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
EMNIST_BYCLASS_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

DATASET_CLASSES = {
    "mnist": MNIST_CLASSES,
    "emnist_digits": EMNIST_DIGITS_CLASSES,
    "emnist_letters": EMNIST_LETTERS_CLASSES,
    "emnist_balanced": EMNIST_BALANCED_CLASSES,
    "emnist_byclass": EMNIST_BYCLASS_CLASSES,
}

CRNN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "

SUPPORTED_DATASETS = (
    "mnist",
    "emnist_digits",
    "emnist_letters",
    "emnist_balanced",
    "emnist_byclass",
    "custom_dir",
)

SUPPORTED_ARCHITECTURES = ("cnn", "crnn")
