"""Training pipeline (enrollment): load files -> MFCC features -> GMMs -> save.

Run from the project root:  python main.py
"""

from src.config import MODEL_PATH
from src.data_loader import read_audio, split_files
from src.feature_extractor import extract_features
from src.speaker_model import add_features, save_models, train_speaker_models


def extract_training_features(train_files):
    """Read each training file and return {speaker_id: [feature matrices]}."""
    features_by_speaker = {}
    total = len(train_files)
    for i, (path, speaker_id) in enumerate(train_files, 1):
        try:
            audio = read_audio(path)
            features = extract_features(audio)
            add_features(features_by_speaker, speaker_id, features)
        except Exception as error:
            print(f"  Skipping {path.name} ({speaker_id}): {error}")
        if i % 50 == 0 or i == total:
            print(f"Extracted features: {i}/{total} files")
    return features_by_speaker


def main():
    print("Loading and splitting dataset...")
    train_files, test_files = split_files()
    print(f"Train files: {len(train_files)} | Test files (unused here): {len(test_files)}")

    print("Extracting features from training files...")
    features_by_speaker = extract_training_features(train_files)

    print("Training one GMM per speaker...")
    models = train_speaker_models(features_by_speaker)

    saved_path = save_models(models)
    print(f"Models saved to: {saved_path}")
    print(f"Enrolled speakers: {len(models)}")


if __name__ == "__main__":
    main()
