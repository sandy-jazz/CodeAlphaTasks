# Handwritten Character Recognition

Deep learning and image processing pipeline to recognize handwritten digits, alphabets, and words using Convolutional Neural Networks (CNN) and an extendable Convolutional Recurrent Neural Network (CRNN) with CTC decoding.

## Folder Structure

```text
Handwritten-Character-Recognition/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py
│   ├── image_preprocessing.py
│   ├── model_builder.py
│   ├── sequence_decoder.py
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

- Supports **MNIST** (digits `0-9`), **EMNIST** (`digits`, `letters`, `balanced`, `byclass`), and custom image folders (`class_name/*.png`).
- Automatic EMNIST orientation correction and 1-indexed label adjustment for `emnist_letters`.
- Image preprocessing pipeline: auto-inversion for light backgrounds, Otsu binarization, aspect-ratio-preserving crop and centering into `28x28`, and normalization.
- **CNN** architecture for single-character classification (`train.py --model cnn`).
- **CRNN** (`Conv2D + Bidirectional LSTM + CTC`) architecture extendable to full word or sentence recognition (`train.py --model crnn --manifest words.csv`).
- Three inference modes in `predict.py`: `single` (character CNN), `segment` (vertical projection word splitting + CNN), and `crnn` (end-to-end CRNN + CTC greedy decode).
- Saves sample grids, training curves, confusion matrices, prediction plots, metrics JSON, and classification reports in `reports/`.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Train CNN on MNIST or EMNIST

```bash
python train.py --model cnn --dataset mnist --epochs 20 --batch-size 128
python train.py --model cnn --dataset emnist_letters --epochs 25 --batch-size 128
python train.py --model cnn --dataset emnist_balanced --epochs 25 --batch-size 128
```

### Train CNN on a Custom Folder

Organize images as `data/raw/custom/<label>/*.png`, then run:

```bash
python train.py --model cnn --dataset custom_dir --raw-dir data/raw/custom --epochs 25
```

### Train CRNN for Word/Sentence Recognition

Prepare a CSV manifest with columns `filepath,text`, then run:

```bash
python train.py --model crnn --manifest data/raw/words.csv --epochs 40 --batch-size 32
```

### Evaluate a Saved Model

```bash
python evaluate.py --model-path models/cnn_mnist.keras
```

### Predict

Single character:

```bash
python predict.py --mode single --image path/to/char.png --model-path models/cnn_mnist.keras --plot
```

Multi-character word via segmentation + CNN:

```bash
python predict.py --mode segment --image path/to/word.png --model-path models/cnn_emnist_letters.keras
```

End-to-end word/sentence via CRNN + CTC decoding:

```bash
python predict.py --mode crnn --image path/to/word.png --model-path models/crnn_hcr_model.keras
```

### Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

## Push to GitHub

```bash
cd Handwritten-Character-Recognition
git init
git add .
git commit -m "Initial commit: Handwritten Character Recognition"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
