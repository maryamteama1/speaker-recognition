from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_PATH = PROJECT_ROOT / "saved-models" / "speakers_gmm.pkl"
RESULTS_DIR = PROJECT_ROOT / "results"

# Audio and feature extraction settings.
SR = 16_000
FRAME_MS = 25
HOP_MS = 10
N_MFCC = 13

# Training and testing settings.
N_COMPONENTS = 16
TRAIN_RATIO = 0.8
RANDOM_SEED = 42
TEST_CHUNK_SEC = 4
