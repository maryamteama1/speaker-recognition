import argparse
from pathlib import Path
import sys

import numpy as np

from .config import MODEL_PATH, SR, TEST_CHUNK_SEC
from .data_loader import read_audio
from .evaluator import load_models, predict_speaker
from .feature_extractor import FeatureExtractionError, extract_features


def predict_audio(audio, models):
    # ta7wel el audio l MFCC
    features = extract_features(audio)

    # moqarna b kol el speakers
    best_speaker, best_score, scores = predict_speaker(features, models)

    # el far2 ben top 2 speakers
    top_scores = sorted(scores.values(), reverse=True)
    margin = top_scores[0] - top_scores[1] if len(top_scores) > 1 else 0.0
    return best_speaker, best_score, margin, scores


def predict_file(file_path, models=None, model_path=MODEL_PATH):
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    if models is None:
        models = load_models(model_path)

    # qerayt el wav b 16kHz
    audio = read_audio(file_path)
    return predict_audio(audio, models)


def record_audio(duration=TEST_CHUNK_SEC, sr=SR):
    try:
        import sounddevice as sd
    except ImportError:
        raise RuntimeError("sounddevice is not installed. Run: pip install sounddevice")

    print(f"Recording for {duration} seconds...")
    # tsgel men el mic
    recording = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("Recording finished.")

    # ta7wel el mic audio l 1D
    return np.asarray(recording, dtype=np.float32).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description="Predict speaker from a WAV file or microphone.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="Path to a WAV audio file.")
    group.add_argument("--mic", action="store_true", help="Record audio from microphone.")
    args = parser.parse_args()

    models = load_models(MODEL_PATH)

    try:
        if args.file:
            speaker, score, margin, _ = predict_file(args.file, models=models)
        else:
            audio = record_audio()
            speaker, score, margin, _ = predict_audio(audio, models)
    except FeatureExtractionError as error:
        print(f"Feature extraction failed: {error}")
        sys.exit(1)

    print(f"Speaker: {speaker}")
    print(f"Log-Likelihood Score: {score:.4f}")
    print(f"Confidence Margin: {margin:.4f}")


if __name__ == "__main__":
    main()
