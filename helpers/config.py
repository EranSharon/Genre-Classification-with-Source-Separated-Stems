"""Project configuration: paths, hyperparameters, constants."""
import os
import random
from pathlib import Path
import numpy as np
import torch

SEED = 42

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Paths. Override any path via env var so the notebook runs on
# JupyterHub or locally without code changes.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR    = Path(os.environ.get('DATA_DIR',    PROJECT_ROOT / 'genres'))
STEMS_DIR   = Path(os.environ.get('STEMS_DIR',   PROJECT_ROOT / 'separated_stems'))
CACHE_DIR   = Path(os.environ.get('CACHE_DIR',   PROJECT_ROOT / 'cache'))
CKPT_DIR    = Path(os.environ.get('CKPT_DIR',    PROJECT_ROOT / 'checkpoints'))
RESULTS_DIR = Path(os.environ.get('RESULTS_DIR', PROJECT_ROOT / 'results'))
for d in [STEMS_DIR, CACHE_DIR, CKPT_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Dataset. Known GTZAN issues (Sturm 2013): duplicates, mislabels,
# artist leakage. Split is stratified by genre only; acknowledged
# as a limitation in the report.
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']
NUM_GENRES   = len(GENRES)
GENRE_TO_ID  = {g: i for i, g in enumerate(GENRES)}
ID_TO_GENRE  = {i: g for i, g in enumerate(GENRES)}
TRACKS_PER_GENRE       = 100
TRACK_DURATION_SECONDS = 30
TRAIN_PER_GENRE = 80
VAL_PER_GENRE   = 10
TEST_PER_GENRE  = 10

# Mel-spectrogram. n_mels=128: stems vs mix comparison needs spectral
# detail; 64 would smooth it.
SAMPLE_RATE = 22050
N_FFT       = 1024
HOP_LENGTH  = 512
N_MELS      = 128
MEL_FMIN    = 0.0
MEL_FMAX    = SAMPLE_RATE / 2
FRAME_RATE  = SAMPLE_RATE / HOP_LENGTH
NUM_FRAMES  = 1292  # floor(30*22050/512) + 1 with center=True

# Source separation. UMX-HQ outputs at 44.1 kHz; stems are resampled
# to SAMPLE_RATE for parity with the mix.
UMX_MODEL  = 'umxhq'
STEM_NAMES = ['vocals', 'drums', 'bass', 'other']

# Training. weight_decay=1e-4 (not 1e-5) given the small train set
# (800 tracks) and CNN tendency to overfit on GTZAN.
BATCH_SIZE          = 16 # 32 was too much for JHUB
LEARNING_RATE       = 1e-4
NUM_EPOCHS          = 65
EARLY_STOP_PATIENCE = 15
WEIGHT_DECAY        = 1e-4
DROPOUT_RATE        = 0.1

# Default to 0 because our TensorDatasets are in-RAM (no I/O per sample),
# and >0 triggers shared-memory issues on containerised JupyterHub.
NUM_WORKERS = int(os.environ.get('NUM_WORKERS', 0))
PIN_MEMORY  = True
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')