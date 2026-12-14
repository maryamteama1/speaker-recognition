# 🎙️ Speaker Identification System — Architecture, Pipeline & Team Blueprint

This document serves as the complete technical specification for our **Closed-Set Speaker Identification System** (identifying *who is speaking* from our enrolled speakers) using classical speech signal processing (**MFCC**) and statistical speaker modeling (**GMM**).

---

## 1. Dataset Specification & Splitting Strategy

* **Dataset:** Kaggle — *Speaker Recognition Audio Dataset* (`vjcalling/speaker-recognition-audio-dataset`).
* **Format:** `16 kHz`, `Mono`, `.wav` (no resampling or channel conversion required).
* **Structure:** 50 speaker folders (`Speaker_01` to `Speaker_50`), each containing ~60+ audio files of **1-minute duration** (~1 hour per speaker).
* **Data Split & Chunking Plan:**
  * **Enrollment / Training Set (80% of files per speaker, ~48 mins):** Used to extract acoustic features and train each speaker's GMM voiceprint.
  * **Evaluation / Test Set (20% of files per speaker, ~12 mins):** Sliced into **4-second non-overlapping segments** (`64,000 samples` per test clip) to simulate realistic short speech queries and yield ~180 test samples per speaker.

---

## 2. Project Directory & Module Structure

Each team member can own one or more modules below using clean interfaces:

```text
speaker_identification_project/
│
├── dataset/                        # Raw Kaggle dataset (50 speaker folders of 1-min .wav files)
│
├── models/
│   └── speakers_gmm.pkl            # Saved dictionary mapping {speaker_name: trained_GMM_model}
│
├── results/
│   ├── evaluation_report.txt       # Overall Accuracy, Precision, Recall, F1-Score
│   └── confusion_matrix.png        # Heatmap of predicted vs. actual speakers
│
├── src/
│   ├── config.py                   # Shared constants (SR=16000, N_MFCC=13, GMM_COMPONENTS=16, paths)
│   ├── data_loader.py              # Module 1: Train/Test file splitting & 4-sec test audio chunking
│   ├── feature_extractor.py        # Module 2: Silence trimming, Pre-emphasis, 39-D MFCC + CMVN
│   ├── speaker_model.py            # Module 3: Training & saving 1 GMM per speaker (Enrollment)
│   ├── evaluator.py                # Module 4: Batch testing, Log-Likelihood scoring & Accuracy metrics
│   └── infer.py                    # Module 5: Single audio file or live microphone speaker prediction
│
├── main.py                         # Master pipeline runner (Train -> Evaluate -> Save Results)
├── requirements.txt                # librosa, scikit-learn, numpy, soundfile, matplotlib, seaborn
└── README.md                       # Setup and execution instructions
```

---

## 3. End-to-End Pipeline Workflow

```mermaid
flowchart TD
    subgraph M1 [Module 1: Data Preparation]
        A[50 Speaker Folders<br/>1-min .wav files @ 16kHz Mono] --> B[80/20 File Split per Speaker]
        B -->|80% Train Files| C[Full 1-min Train Utterances]
        B -->|20% Test Files| D[Slice into 4-sec Test Clips]
    end

    subgraph M2 [Module 2: Signal Preprocessing & MFCC Extraction]
        C --> E[Silence Trimming top_db=25]
        D --> E
        E --> F[Pre-emphasis Filter α=0.97]
        F --> G[Framing 25ms + Hamming Window 10ms hop]
        G --> H[Extract 13 MFCC + 13 Δ + 13 ΔΔ = 39 Features]
        H --> I[Utterance-level CMVN Normalization]
    end

    subgraph M3 [Module 3: Speaker Modeling / Enrollment]
        I -->|Train Features| J[Stack all Frame Features per Speaker]
        J --> K[Fit GMM: 16 Components, Diagonal Cov]
        K --> L[(models/speakers_gmm.pkl)]
    end

    subgraph M4 [Module 4 & 5: Matching, Evaluation & Inference]
        I -->|Test / Live Features| M[Score Frames Against All 50 GMMs]
        L --> M
        M --> N[Compute Average Log-Likelihood per Speaker]
        N --> O[Decision: argmax Score -> Predicted Speaker]
        O --> P[Accuracy Metrics & Live Demo Output]
    end
```

---

## 4. Detailed System Architecture

```text
Raw Audio Signal (.wav, 16 kHz, Mono)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1: Signal Preprocessing (feature_extractor.py)     │
│   • Silence Trimming: Remove non-speech (top_db = 25)    │
│   • Pre-emphasis Filter: y[n] = x[n] - 0.97 * x[n-1]     │
│   • Framing: 25ms window (400 samples), 10ms hop (160)   │
│   • Windowing: Hamming Window applied to each frame      │
└──────────────────────────────────────────────────────────┘
       │  Framed Signal: (T_frames, 400)
       ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 2: Acoustic Feature Extraction (feature_extractor) │
│   • FFT (512-pt) → 40 Mel Filterbanks → Log → DCT        │
│   • Static Features: 13 MFCC coefficients                │
│   • Dynamic Features: 13 Delta (Δ) + 13 Delta-Delta (ΔΔ) │
│   • Normalization: Cepstral Mean & Variance Norm (CMVN)  │
└──────────────────────────────────────────────────────────┘
       │  Feature Matrix: (T_frames, 39)
       ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 3: Statistical Modeling / Enrollment (speaker_model)│
│   • Concatenate all training feature matrices per speaker│
│   • Train 1 Gaussian Mixture Model (GMM) per speaker     │
│   • EM Algorithm: 16 Gaussians, Diagonal Covariance      │
└──────────────────────────────────────────────────────────┘
       │  Model Database: {Speaker_01: GMM_1, ..., Speaker_50: GMM_50}
       ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 4: Pattern Matching & Decision (evaluator / infer) │
│   • Compute frame-averaged Log-Likelihood across GMMs    │
│   • Closed-Set Rule: Speaker_ID = argmax(Scores)         │
└──────────────────────────────────────────────────────────┘
```

### Technical Specifications & Module Interfaces

| Stage / Module | Input | Core Operation & Parameters | Output |
| :--- | :--- | :--- | :--- |
| **`config.py`** | — | Defines `SR=16000`, `FRAME_MS=25`, `HOP_MS=10`, `N_MFCC=13`, `N_COMPONENTS=16`, `TEST_CHUNK_SEC=4` | Shared constants |
| **`data_loader.py`** | `dataset/` root path | Splits each speaker's files `80%` train / `20%` test; splits test files into `4-sec` chunks | `train_list`, `test_chunks` |
| **`feature_extractor.py`** | 1D audio array `(N,)` | `librosa.effects.trim(top_db=25)` $\rightarrow$ Pre-emphasis ($\alpha=0.97$) $\rightarrow$ `MFCC(13) + Δ + ΔΔ` $\rightarrow$ `CMVN` | 2D numpy array `(T, 39)` |
| **`speaker_model.py`** | Speaker MFCC matrices | Fits `GaussianMixture(n_components=16, covariance_type='diag', max_iter=200)` per speaker | `models/speakers_gmm.pkl` |
| **`evaluator.py`** | Test chunks + GMM dict | Evaluates $\frac{1}{T}\sum_{t=1}^{T}\log p(x_t \mid \lambda_k)$ for all $k$, selects $\arg\max$, computes metrics | Accuracy %, Confusion Matrix |
| **`infer.py`** | Single `.wav` or Mic input | Runs feature extraction + GMM scoring, outputs top predicted speaker & confidence score | `"Speaker: <Name>"` |

---

## 5. Mathematical Formulations (For Documentation & Presentation)

1. **Pre-emphasis Filter:** Compensates for the natural $-6\text{ dB/octave}$ spectral tilt of human speech:
   $$y[n] = x[n] - \alpha \, x[n-1], \quad \alpha = 0.97$$

2. **Cepstral Mean and Variance Normalization (CMVN):** Ensures channel and volume invariance across recordings:
   $$\hat{c}_t[d] = \frac{c_t[d] - \mu[d]}{\sigma[d] + \epsilon}$$

3. **Gaussian Mixture Model (GMM) Likelihood:** Models the probability density of a speaker's 39-D feature vector $x_t$ as a weighted sum of $M=16$ Gaussian densities:
   $$p(x_t \mid \lambda_k) = \sum_{i=1}^{M} w_i \, \mathcal{N}(x_t \mid \mu_i, \Sigma_i)$$

4. **Maximum Likelihood Speaker Identification:** Assigns an unknown utterance $X = \{x_1, \dots, x_T\}$ to speaker $\hat{k}$:
   $$\hat{k} = \arg\max_{k \in \{1 \dots 50\}} \frac{1}{T} \sum_{t=1}^{T} \log p(x_t \mid \lambda_k)$$

---

## 6. Suggested Team Task Division

* **Member 1 (`config.py` & `data_loader.py`):** Dataset organization, 80/20 train-test splitting, and 4-second test audio chunking.
* **Member 2 (`feature_extractor.py`):** Signal preprocessing (silence trimming, pre-emphasis, Hamming windowing) and 39-D MFCC + CMVN extraction.
* **Member 3 (`speaker_model.py` & `main.py`):** GMM training loop per speaker, model serialization (`pickle`/`joblib`), and pipeline integration.
* **Member 4 (`evaluator.py` & `infer.py`):** Log-likelihood scoring, accuracy & confusion matrix plotting, and live microphone/file inference script.