
import numpy as np
import librosa

from .config import SR, FRAME_MS, HOP_MS, N_MFCC


TRIM_TOP_DB = 25
MIN_PEAK_AMPLITUDE = 1e-6
PRE_EMPHASIS_COEF = 0.97
N_FFT = 512
N_MELS = 40
FRAME_LENGTH = int(SR * FRAME_MS / 1000)
HOP_LENGTH = int(SR * HOP_MS / 1000)
DELTA_WIDTH = 9
CMVN_EPSILON = 1e-8


class FeatureExtractionError(ValueError):
    pass


def validate_audio(audio, sr=SR):
    if sr != SR:
        raise FeatureExtractionError(
            f"Expected sample rate {SR} Hz but got {sr} Hz."
        )

    audio = np.asarray(audio)

    if not np.issubdtype(audio.dtype, np.floating):
        raise TypeError(
            f"Audio must contain floating-point samples, got {audio.dtype}."
        )

    if audio.ndim != 1:
        raise FeatureExtractionError(
            f"Audio must be mono and 1-D, got shape {audio.shape}."
        )

    if audio.size == 0:
        raise FeatureExtractionError("Audio signal is empty.")

    if not np.all(np.isfinite(audio)):
        raise FeatureExtractionError(
            "Audio contains NaN or infinite values."
        )

    return np.ascontiguousarray(audio, dtype=np.float32)


def trim_silence(audio, top_db=TRIM_TOP_DB):
    audio = validate_audio(audio)

    if not np.isfinite(top_db) or top_db < 0:
        raise ValueError("top_db must be a finite non-negative number.")

    if np.max(np.abs(audio)) < MIN_PEAK_AMPLITUDE:
        raise FeatureExtractionError("Audio signal is silent.")

    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)

    if trimmed.size == 0:
        raise FeatureExtractionError(
            "No audio left after silence trimming."
        )

    return np.ascontiguousarray(trimmed, dtype=np.float32)


def apply_pre_emphasis(audio, coef=PRE_EMPHASIS_COEF):
    audio = validate_audio(audio)

    if not np.isfinite(coef) or not 0 <= coef < 1:
        raise ValueError("coef must be in the range [0, 1).")

    emphasized = np.empty_like(audio)
    emphasized[0] = audio[0]
    emphasized[1:] = audio[1:] - coef * audio[:-1]

    return emphasized


def extract_mfcc(audio):
    audio = validate_audio(audio)

    if audio.size < FRAME_LENGTH:
        raise FeatureExtractionError(
            f"Audio must contain at least {FRAME_LENGTH} samples."
        )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=FRAME_LENGTH,
        window="hamming",
        n_mels=N_MELS,
        fmin=0,
        fmax=SR / 2,
        center=True,
        pad_mode="constant"
    )

    if not np.all(np.isfinite(mfcc)):
        raise FeatureExtractionError(
            "MFCC extraction produced invalid values."
        )

    return np.asarray(mfcc, dtype=np.float32)


def _get_delta_width(n_frames):
    width = min(DELTA_WIDTH, n_frames)

    if width % 2 == 0:
        width -= 1

    if width < 3:
        raise FeatureExtractionError(
            "At least 3 frames are required for delta extraction."
        )

    return width


def extract_delta(mfcc):
    mfcc = np.asarray(mfcc, dtype=np.float32)

    if mfcc.ndim != 2 or mfcc.shape[0] != N_MFCC:
        raise FeatureExtractionError(
            f"Invalid MFCC shape: {mfcc.shape}."
        )

    if not np.all(np.isfinite(mfcc)):
        raise FeatureExtractionError(
            "MFCC contains NaN or infinite values."
        )

    width = _get_delta_width(mfcc.shape[1])

    delta = librosa.feature.delta(
        mfcc,
        width=width,
        order=1,
        mode="interp"
    )

    return np.asarray(delta, dtype=np.float32)


def extract_delta_delta(mfcc):
    mfcc = np.asarray(mfcc, dtype=np.float32)

    if mfcc.ndim != 2 or mfcc.shape[0] != N_MFCC:
        raise FeatureExtractionError(
            f"Invalid MFCC shape: {mfcc.shape}."
        )

    if not np.all(np.isfinite(mfcc)):
        raise FeatureExtractionError(
            "MFCC contains NaN or infinite values."
        )

    width = _get_delta_width(mfcc.shape[1])

    delta_delta = librosa.feature.delta(
        mfcc,
        width=width,
        order=2,
        mode="interp"
    )

    return np.asarray(delta_delta, dtype=np.float32)


def apply_cmvn(features, epsilon=CMVN_EPSILON):
    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2 or features.size == 0:
        raise FeatureExtractionError(
            "Features must be a non-empty 2-D matrix."
        )

    if not np.all(np.isfinite(features)):
        raise FeatureExtractionError(
            "Features contain NaN or infinite values."
        )

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number.")

    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True)

    normalized = (features - mean) / (std + epsilon)

    return np.ascontiguousarray(normalized, dtype=np.float32)

def extract_features(audio, sr=SR):
    audio = validate_audio(audio, sr)
    audio = trim_silence(audio)
    audio = apply_pre_emphasis(audio)

    mfcc = extract_mfcc(audio)
    delta = extract_delta(mfcc)
    delta_delta = extract_delta_delta(mfcc)

    features = np.concatenate(
        [mfcc, delta, delta_delta],
        axis=0
    ).T

    features = apply_cmvn(features)

    if features.shape[1] != N_MFCC * 3:
        raise FeatureExtractionError(
            f"Expected {N_MFCC * 3} features, "
            f"got {features.shape[1]}."
        )

    if not np.all(np.isfinite(features)):
        raise FeatureExtractionError(
            "Final features contain NaN or infinite values."
        )

    return features
