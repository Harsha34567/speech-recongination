# Speech Emotion Recognition System

A production-ready Python project to recognize emotion from speech audio using MFCC feature extraction, CNN and CNN+LSTM models, and a Streamlit web application.

## Project Overview

This system supports the following emotions:
- Happy
- Sad
- Angry
- Fear
- Neutral
- Calm
- Surprise
- Disgust

The code is built around the RAVDESS dataset folder structure and uses Librosa for audio preprocessing, feature extraction, and deep learning models with TensorFlow/Keras.

## Repository Structure

```
speech_emotion_recognition/
├── dataset/
├── models/
├── notebooks/
├── saved_models/
├── scripts/
├── tests/
├── utils/
│   ├── audio_processing.py
│   ├── feature_extraction.py
│   └── label_utils.py
├── app.py
├── config.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/python-app.yml
```

## Setup Guide

### 1. Create a virtual environment

> Recommended Python version: 3.12 for the best TensorFlow and NumPy compatibility.

```bash
python -m venv venv
```

### 2. Activate the environment

Windows:
```bash
venv\Scripts\activate
```

Linux / macOS:
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and update values if needed.

```bash
copy .env.example .env
```

## Dataset Setup

This repository does not include dataset audio files. Download the RAVDESS dataset separately and place it in the `dataset/` directory or update `DATASET_PATH` in `.env`.

The dataset files should follow RAVDESS naming conventions like:

```
03-01-05-01-02-01-12.wav
```

### Recommended download sources

- [RAVDESS on Zenodo](https://zenodo.org/record/1188976)

## Training

Train a model using:

```bash
python train.py --dataset-path dataset --model-type cnn_lstm --output-dir saved_models
```

Training artifacts saved to `saved_models/` include:
- model file (`.keras`)
- label encoder (`label_encoder.pkl`)
- training history (`training_history.json`)
- plots (`training_history.png`, `confusion_matrix.png`)

## Prediction

Predict emotion for a WAV file using the CLI:

```bash
python predict.py --file path/to/sample.wav --model saved_models/speech_emotion_cnn_lstm.keras --encoder saved_models/label_encoder.pkl
```

Example output:

```
Predicted Emotion: Happy
Confidence: 92.4%
```

## Streamlit App

Run the web application:

```bash
streamlit run app.py
```

The app includes:
- file upload interface for WAV files
- audio playback
- model selection dropdown
- emotion prediction display
- probability chart

## Maintenance Scripts

- `scripts/download_dataset.py`: download and extract dataset archives.
- `scripts/compress_model.py`: compress trained model files and optionally convert to TensorFlow Lite.
- `scripts/clean_project.py`: remove temporary caches, logs, and artifacts before GitHub upload.

## Docker Support

Build the container image:

```bash
docker build -t speech-emotion-app .
```

Run with Docker Compose:

```bash
docker-compose up --build
```

For GPU-enabled builds, set a build argument and use a GPU-capable base image:

```bash
docker build --build-arg BASE_IMAGE=tensorflow/tensorflow:2.14.1-gpu -t speech-emotion-app .
```

## Testing

Run the full test suite with pytest:

```bash
pytest tests
```

## Troubleshooting

- If `train.py` cannot find audio files, verify `DATASET_PATH` and dataset organization.
- If the app fails loading a model, ensure `saved_models/` contains the `.keras` file and `label_encoder.pkl`.
- For audio upload errors, confirm files are valid WAV format.
- If GPU is unavailable, training will continue on CPU.

## GitHub Upload Guide

Follow these rules before publishing:
- Do not upload the `dataset/` folder.
- Do not upload `saved_models/` or large model files.
- Keep `.env` out of source control.
- Use `.gitignore` to exclude temporary and sensitive files.

## Future Improvements

- real-time microphone emotion detection
- noise reduction and audio augmentation
- Hugging Face Wav2Vec2 model integration
- REST API with FastAPI
- distributed and GPU accelerated training

## License

This project is released under the MIT License. See `LICENSE` for details.
