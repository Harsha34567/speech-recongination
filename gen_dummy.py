
import numpy as np
import soundfile as sf
from pathlib import Path
from config import DATASET_PATH, AUDIO_SAMPLE_RATE, AUDIO_DURATION, SUPPORTED_EMOTIONS
from utils.label_utils import RAVDESS_EMOTION_MAP

def generate_dummy_audio(file_path, duration=AUDIO_DURATION, sr=AUDIO_SAMPLE_RATE):
    num_samples = int(duration * sr)
    audio = np.random.randn(num_samples) * 0.1
    audio = audio / np.max(np.abs(audio)) * 0.8
    sf.write(str(file_path), audio, sr)

DATASET_PATH.mkdir(parents=True, exist_ok=True)
emotion_to_code = {v: k for k, v in RAVDESS_EMOTION_MAP.items()}

for emotion in SUPPORTED_EMOTIONS:
    code = emotion_to_code[emotion]
    for i in range(10):
        filename = f"03-01-{code}-01-01-01-{i+1:02d}.wav"
        file_path = DATASET_PATH / filename
        generate_dummy_audio(file_path)
        print(f"Generated: {file_path}")

print("Done!")
