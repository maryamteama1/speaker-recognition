"""Module 3: Speaker modeling and enrollment (one GMM per speaker)."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture

from .config import MODEL_PATH, N_COMPONENTS, RANDOM_SEED


def add_features(features_by_speaker, speaker_id, features):
    """Store one file's (T, 39) feature matrix under its speaker."""
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"Bad feature matrix for {speaker_id}: {features.shape}")
    features_by_speaker.setdefault(speaker_id, []).append(features)


def train_speaker_model(feature_list):
    """Fit one GMM on all feature matrices of a single speaker."""
    # Stack all frames: (total_frames, 39)
    frames = np.vstack(feature_list)
    if len(frames) < N_COMPONENTS:
        raise ValueError(
            f"Only {len(frames)} frames; need at least {N_COMPONENTS}."
        )

    gmm = GaussianMixture(
        n_components=N_COMPONENTS,
        covariance_type="diag",
        max_iter=200,
        random_state=RANDOM_SEED,
    )
    gmm.fit(frames)
    return gmm


def train_speaker_models(features_by_speaker):
    """Train one GMM per speaker. Returns {speaker_id: GaussianMixture}."""
    if not features_by_speaker:
        raise ValueError("No training features were provided.")

    models = {}
    speakers = sorted(features_by_speaker)
    for i, speaker_id in enumerate(speakers, 1):
        print(f"[{i}/{len(speakers)}] Training GMM for {speaker_id}...")
        try:
            models[speaker_id] = train_speaker_model(features_by_speaker[speaker_id])
        except Exception as error:
            print(f"  Skipping {speaker_id}: {error}")

    if not models:
        raise RuntimeError("No speaker models could be trained.")
    return models


def save_models(models, model_path=MODEL_PATH):
    """Save the {speaker_id: GMM} dictionary with joblib."""
    if not models:
        raise ValueError("No models to save.")
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_path)
    return model_path
