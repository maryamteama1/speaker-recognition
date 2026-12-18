import random
from pathlib import Path

import librosa

from .config import DATA_DIR, RANDOM_SEED, SR, TEST_CHUNK_SEC, TRAIN_RATIO


def split_files(dataset_dir=DATA_DIR, seed=RANDOM_SEED):
    """Return train and test lists of (WAV path, speaker ID) pairs."""
    dataset_dir = Path(dataset_dir)
    kaggle_folder = dataset_dir / "50_speakers_audio_data"
    if kaggle_folder.is_dir():
        dataset_dir = kaggle_folder

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")

    rng = random.Random(seed)
    train_files = []
    test_files = []

    for speaker_dir in sorted(dataset_dir.iterdir()):
        if not speaker_dir.is_dir():
            continue

        wav_files = sorted(
            path for path in speaker_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        if not wav_files:
            continue
        if len(wav_files) < 2:
            raise ValueError(f"{speaker_dir.name} needs at least two WAV files.")

        rng.shuffle(wav_files)
        # Keep at least one file on each side, even for small datasets.
        train_count = min(round(len(wav_files) * TRAIN_RATIO), len(wav_files) - 1)
        for path in wav_files[:train_count]:
            train_files.append((path, speaker_dir.name))
        for path in wav_files[train_count:]:
            test_files.append((path, speaker_dir.name))

    if not train_files:
        raise ValueError(f"No speaker folders with WAV files found in {dataset_dir}")

    return train_files, test_files


def read_audio(path):
    """Read WAV audio as a one-dimensional 16 kHz array."""
    # The Kaggle dataset includes recordings at both 16 kHz and 22,050 Hz.
    audio, _ = librosa.load(path, sr=SR, mono=True)
    return audio


def iter_test_chunks(test_files):
    """Yield (audio array, speaker ID) for each full 4-second test clip."""
    chunk_size = SR * TEST_CHUNK_SEC
    for path, speaker_id in test_files:
        audio = read_audio(path)
        # Take full chunks and skip the final remainder, if present.
        for start in range(0, len(audio) - chunk_size + 1, chunk_size):
            yield audio[start:start + chunk_size], speaker_id


def load_dataset(dataset_dir=DATA_DIR, seed=RANDOM_SEED):
    """Return training file pairs and an iterator over labeled test clips."""
    train_files, test_files = split_files(dataset_dir, seed)
    return train_files, iter_test_chunks(test_files)
