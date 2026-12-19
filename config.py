from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

SAMPLE_RATE = 22050
DURATION = 3.0
OFFSET = 0.0
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
MAX_PAD_LEN = 130

EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.001
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42

RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

TESS_EMOTIONS = {
    "pleasant_surprised": "surprised",
    "pleasant_surprise": "surprised",
    "angry": "angry",
    "disgust": "disgust",
    "fearful": "fearful",
    "fear": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "surprised": "surprised",
    "sad": "sad",
    "ps": "surprised",
}

EMODB_EMOTIONS = {
    "W": "angry",
    "L": "boredom",
    "E": "disgust",
    "A": "fearful",
    "F": "happy",
    "T": "sad",
    "N": "neutral",
}

COMMON_EMOTIONS = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]

SUPPORTED_ARCHITECTURES = ("cnn", "rnn", "lstm", "cnn_lstm")
SUPPORTED_DATASETS = ("ravdess", "tess", "emodb", "all")
