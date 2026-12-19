# Emotion Recognition from Speech

Deep learning pipeline to recognize human emotions (e.g., happy, angry, sad, neutral, fearful, disgust, surprised) from speech audio using MFCC feature extraction and neural sequence models.

## Folder Structure

```text
Emotion-Recognition-from-Speech/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
├── src/
│   ├── __init__.py
│   ├── data_augmentation.py
│   ├── dataset_loader.py
│   ├── feature_extraction.py
│   ├── model_builder.py
│   └── visualization.py
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py
├── .gitignore
├── config.py
├── evaluate.py
├── predict.py
├── README.md
├── requirements.txt
└── train.py
```

## Key Features

- Extracts MFCCs along with delta and delta-delta coefficients (plus optional spectral summary features: Chroma, Mel spectrogram, Spectral Contrast, Zero-Crossing Rate).
- Supports four deep learning architectures: `cnn`, `rnn`, `lstm` (Bidirectional LSTM), and `cnn_lstm`.
- Supports three benchmark speech emotion datasets: **RAVDESS**, **TESS**, and **EMO-DB** (individually or combined).
- Leak-free preprocessing: train/val/test split is performed before augmentation and standardization.
- Includes optional training audio augmentation (white noise, time shift, time stretch, pitch shift).
- Saves evaluation metrics, classification reports, training curves, confusion matrices, and waveform/MFCC plots in `reports/`.

## Supported Datasets

Place downloaded `.wav` files under `data/raw/`:

```text
data/raw/
├── ravdess/
│   └── Actor_01/
│       └── 03-01-03-01-01-01-01.wav
├── tess/
│   └── OAF_happy/
│       └── OAF_back_happy.wav
└── emodb/
    └── 03a01Fa.wav
```

- **RAVDESS**: Ryerson Audio-Visual Database of Emotional Speech and Song
- **TESS**: Toronto Emotional Speech Set
- **EMO-DB**: Berlin Database of Emotional Speech

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Train a Model

```bash
python train.py --dataset ravdess --model lstm --epochs 60 --batch-size 32 --augment
```

Other model options: `--model cnn`, `--model rnn`, `--model lstm`, `--model cnn_lstm`.

Other dataset options: `--dataset ravdess`, `--dataset tess`, `--dataset emodb`, `--dataset all`.

Filter specific emotions:

```bash
python train.py --dataset all --model cnn_lstm --emotions neutral happy sad angry
```

### Evaluate a Saved Model

```bash
python evaluate.py --model-path models/lstm_ser_model.keras
```

### Predict Emotion from an Audio File

```bash
python predict.py --audio path/to/sample.wav --model-path models/lstm_ser_model.keras --plot
```

### Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

## Push to GitHub

```bash
cd Emotion-Recognition-from-Speech
git init
git add .
git commit -m "Initial commit: Emotion Recognition from Speech"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
