# Speaker Recognition / Identification System

A **closed-set speaker identification** project that predicts which enrolled speaker produced an audio recording. The current pipeline uses audio preprocessing, 39-dimensional MFCC-based features, and one Gaussian Mixture Model (GMM) per speaker.

## Project pipeline

1. **Data preparation:** read WAV recordings grouped by speaker and split each speaker's files into training (80%) and testing (20%) sets.
2. **Feature extraction:** trim silence, apply pre-emphasis, and extract 13 MFCC + 13 Delta + 13 Delta-Delta coefficients (39 features per frame), followed by utterance-level CMVN normalization.
3. **Speaker modeling:** combine the training feature frames for each speaker and fit one GMM per speaker.
4. **Model saving:** save the dictionary of trained GMMs to `saved-models/speakers_gmm.pkl`.
5. **Evaluation / inference:** compare test or incoming audio features against the saved speaker models. This stage is separate from the training entry point.

## Repository structure

```text
speaker-recognition/
├── data/
│   ├── raw/                       # Put the dataset here (not committed)
│   └── processed/
├── saved-models/
│   └── speakers_gmm.pkl           # Trained GMM models
├── src/
│   ├── config.py                  # Shared paths and parameters
│   ├── data_loader.py             # Dataset split and audio loading/chunking
│   ├── feature_extractor.py       # Audio preprocessing and 39-D features
│   ├── speaker_model.py           # GMM training and model saving
│   ├── evaluator.py               # Evaluation module (to be completed)
│   └── infer.py                   # Single-file/live inference (to be completed)
├── notebooks/
│   └── member3_training.ipynb     # Member 3 training notebook
├── main.py                        # End-to-end training entry point
├── requirements.txt
└── ARCHITECTURE.md                # Detailed architecture and technical design
```

## Dataset setup

The dataset is **not stored in this Git repository**. Download/access the Speaker Recognition Audio Dataset separately and place the speaker folders under `data/raw/`.

The loader also supports this common Kaggle layout:

```text
data/raw/
└── 50_speakers_audio_data/
    ├── Speaker0026/
    │   ├── *.wav
    │   └── ...
    ├── Speaker0027/
    └── ...
```

Each speaker folder must contain at least two `.wav` files. The folder name is used as the speaker ID.

## Installation

```bash
pip install -r requirements.txt
```

Dependencies currently listed: `librosa`, `soundfile`, `numpy`, and `scikit-learn`.

## Train the speaker models

Run from the repository root (the directory containing `main.py`):

```bash
python main.py
```

The training entry point:
- creates a reproducible 80/20 file split (seed 42);
- extracts features from the training files;
- trains one GMM per speaker (16 components, diagonal covariance, up to 200 iterations);
- saves the resulting model dictionary to `saved-models/speakers_gmm.pkl`.

**Important:** `main.py` currently uses only the training split. It prints the size of the test split but does not evaluate it. Evaluation and inference are separate tasks.

A trained model file is included in `saved-models/`, so evaluation can load it without retraining, provided the dependencies and a compatible environment are installed.

## Key configuration

Settings are defined in `src/config.py`:

| Parameter | Value |
|---|---:|
| Sample rate | 16,000 Hz |
| Frame length | 25 ms |
| Hop length | 10 ms |
| MFCC coefficients | 13 |
| Total features per frame | 39 |
| GMM components per speaker | 16 |
| Covariance type | diagonal |
| Train / test split | 80% / 20% |
| Random seed | 42 |
| Test chunk length | 4 seconds |

## Feature extraction (`src/feature_extractor.py`)

Converts a mono 16 kHz waveform into a `(T, 39)` feature matrix.

**Usage**

    from src.feature_extractor import extract_features, FeatureExtractionError

    try:
        features = extract_features(audio)   # audio: 1-D float array, 16 kHz
    except FeatureExtractionError:
        ...                                  # silent or too-short audio: skip it

**Processing steps**

1. Input validation (sample rate, dtype, shape, NaN/Inf)
2. Silence trimming at both ends (`top_db = 25`)
3. Pre-emphasis, `y[n] = x[n] - 0.97 * x[n-1]`
4. MFCC via librosa: 25 ms Hamming frames, 10 ms hop, 512-point FFT,
   40 Mel filters, 13 coefficients
5. Delta and delta-delta (13 + 13)
6. CMVN per utterance, applied per feature dimension

**Notes**

- Silent, empty, or too-short audio raises `FeatureExtractionError`
  (a subclass of `ValueError`); callers decide whether to skip the file.
- Framing and windowing are performed once, inside librosa's MFCC computation.
- CMVN statistics are computed per input clip, so short clips give less
  stable estimates.

## Team responsibilities

- **Member 1:** `src/config.py`, `src/data_loader.py` — configuration, audio loading, and train/test split.
- **Member 2:** `src/feature_extractor.py` — preprocessing and feature extraction.
- **Member 3:** `src/speaker_model.py`, `main.py` — train one GMM per speaker and save the trained models.
- **Member 4:** `src/evaluator.py`, `src/infer.py` — evaluate the saved models and implement prediction for new audio.

For the detailed technical design, see [ARCHITECTURE.md](ARCHITECTURE.md). For Member 4's implementation handoff, see [docs/MEMBER4_HANDOFF.md](docs/MEMBER4_HANDOFF.md).
