# Genre Classification with Source-Separated Stems

**ECS7013P — Deep Learning for Audio and Music (QMUL) · Coursework**
Author: Eran Sharon

This project applies two deep learning systems to music. **Task 1** is source
separation: the pre-trained **UMX-HQ** model splits each track into four stems
(vocals, drums, bass, other). **Task 2** is genre classification: a custom CNN
called **GenreCNN**, trained from scratch on **GTZAN**. The combined system
tests **seven fusion strategies** that feed UMX-HQ outputs to the classifier in
different ways, to see whether source separation helps a downstream
classification task.

## Key features

- **Pre-trained source separation** — UMX-HQ (Open-Unmix) wrapper that separates
  GTZAN tracks and MUSDB18 previews into `vocals / drums / bass / other`.
- **Custom classifier from scratch** — `GenreCNN`, plus `GenreCNNWide`,
  `EarlyFusionCNN`, and `FeatureFusionCNN` variants for the fusion experiments.
- **Seven fusion strategies** comparing the raw mix against stem-based inputs
  (early fusion, feature fusion, per-stem models, etc.).
- **Log-mel spectrogram pipeline** (128 mels, 22.05 kHz) with on-disk caching.
- **Reproducible multi-seed training** across seeds 42, 43, 44, with early
  stopping and deterministic runs.
- **Full evaluation suite** — accuracy, confusion matrices, and BSS metrics
  (via `museval`) — with publication-ready figures.
- **Environment-overridable paths** so the same code runs locally or on
  JupyterHub without edits.

## Tech stack

- **Python 3.10+**
- **PyTorch** / **torchaudio** — models, training, audio I/O
- **Open-Unmix (`openunmix`)** — pre-trained UMX-HQ separation
- **`musdb`** / **`museval`** — MUSDB18 data and BSS evaluation
- **`huggingface_hub`** — model/asset download
- **NumPy**, **scikit-learn**, **Matplotlib** — features, metrics, plotting

## Repository layout

| Path | Description |
|------|-------------|
| `notebook.ipynb` | Main notebook — 12 sections, ~65 cells, fully executed |
| `report.pdf` | Final 2000-word report |
| `helpers/` | Python modules used by the notebook |
| `requirements.txt` | Python dependencies |

The `helpers/` package:

| Module | Purpose |
|--------|---------|
| `config.py` | Paths, hyperparameters, constants, seeding |
| `data.py` | GTZAN download, splits, stem path resolution |
| `features.py` | Log-mel spectrograms with disk caching |
| `models.py` | `GenreCNN`, `GenreCNNWide`, `EarlyFusionCNN`, `FeatureFusionCNN` |
| `separation.py` | UMX-HQ wrapper for GTZAN and MUSDB18 |
| `training.py` | Train/eval loops, multi-seed training |
| `evaluation.py` | Predictions, confusion matrix, BSS metrics |
| `visualization.py` | Training curves, confusion matrices, heatmaps |

## Prerequisites

- Python 3.10 or newer
- PyTorch with CUDA (a CUDA GPU is strongly recommended)
- ~8 GB GPU memory (developed on a single 8 GB GPU)
- ~10 GB free disk for cached features and separated stems
- The **GTZAN** dataset (downloaded by the notebook on first run)

## Install / setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/genre-classification-source-separated-stems.git
cd genre-classification-source-separated-stems

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

Install a CUDA-enabled build of PyTorch matching your system if needed — see
[pytorch.org](https://pytorch.org/get-started/locally/).

### Optional: configure paths

Generated data and outputs default to subfolders of the project root. Override
any of them with environment variables (see `helpers/config.py`):

```bash
export DATA_DIR=/path/to/genres        # GTZAN audio
export STEMS_DIR=/path/to/stems        # separated stems
export CACHE_DIR=/path/to/cache        # mel-spectrogram cache
export CKPT_DIR=/path/to/checkpoints   # model weights
export RESULTS_DIR=/path/to/results    # JSON results + figures
```

## Usage

1. Open `notebook.ipynb` in Jupyter or JupyterLab.
2. Set `QUICK_TEST = False` for the full run (leave `True` for a fast smoke test).
3. Run all cells in order.

Heavy steps cache to disk and are safe to re-run:

- **UMX separation** (~2 h) → caches to `separated_stems/`
- **Mel features** (~10 min) → caches to `cache/`
- **BSS evaluation** on MUSDB18-7s (~10 min) → downloads preview clips automatically
- **Model training** (~60 min total for 13 configurations × 3 seeds)

Total first-run time is roughly **4 hours** on a single 8 GB GPU.

### Outputs

- `results/` — JSON summary, raw probabilities, and figures
- `checkpoints/` — trained model weights

## Reproducibility

All experiments use seeds **42, 43, 44**. Training is deterministic given the
seed. Exact hyperparameters live in `helpers/config.py`.

> **Note on GTZAN:** the dataset has known issues (Sturm, 2013) — duplicates,
> mislabels, and artist leakage. The split is stratified by genre only; this is
> acknowledged as a limitation in the report.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- **Open-Unmix / UMX-HQ** — Stöter et al., pre-trained music source separation.
- **GTZAN** genre dataset and **MUSDB18** separation benchmark.
- Coursework for **ECS7013P Deep Learning for Audio and Music**, Queen Mary
  University of London.
