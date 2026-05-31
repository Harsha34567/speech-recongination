
import os
import numpy as np
import soundfile as sf
from pathlib import Path
from config import DATASET_PATH, AUDIO_SAMPLE_RATE, AUDIO_DURATION, SUPPORTED_EMOTIONS
from utils.label_utils import RAVDESS_EMOTION_MAP

def generate_dummy_audio(file_path: Path, duration: float = AUDIO_DURATION, sr: int = AUDIO_SAMPLE_RATE):
    """Generate a dummy audio file with white noise."""
    num_samples = int(duration * sr)
    audio = np.random.randn(num_samples) * 0.1  # White noise
    # Normalize to prevent clipping
    audio = audio / np.max(np.abs(audio)) * 0.8
    sf.write(str(file_path), audio, sr)

def main():
    # Create dataset directory if it doesn't exist
    DATASET_PATH.mkdir(parents=True, exist_ok=True)
    
    # Reverse the RAVDESS map to get code from emotion
    emotion_to_code = {v: k for k, v in RAVDESS_EMOTION_MAP.items()}
    
    # Generate 10 dummy files for each emotion
    for emotion in SUPPORTED_EMOTIONS:
        code = emotion_to_code[emotion]
        for i in range(10):
            # Create RAVDESS-style filename: 03-01-{emotion_code}-01-01-01-{actor_id}.wav
            filename = f"03-01-{code}-01-01-01-{i+1:02d}.wav"
            file_path = DATASET_PATH / filename
            generate_dummy_audio(file_path)
            print(f"Generated: {file_path}")
    
    print(f"\nDummy dataset created successfully at {DATASET_PATH}")

if __name__ == "__main__":
    main()
