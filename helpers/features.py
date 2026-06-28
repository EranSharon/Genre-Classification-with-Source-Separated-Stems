"""Mel-spectrogram features with disk caching."""
from __future__ import annotations
from pathlib import Path

import torch
import torch.nn.functional as nnF
import torchaudio
import torchaudio.functional as taF

from . import config as C
from . import data as D


_mel_transform = None


def _get_mel_transform() -> torchaudio.transforms.MelSpectrogram:
    global _mel_transform
    if _mel_transform is None:
        _mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=C.SAMPLE_RATE,
            n_fft=C.N_FFT,
            win_length=C.N_FFT,
            hop_length=C.HOP_LENGTH,
            n_mels=C.N_MELS,
            power=2.0,
        )
    return _mel_transform


def load_mono_audio(path: Path, target_sr: int = C.SAMPLE_RATE) -> torch.Tensor:
    """Load mono float32 audio at target_sr. Returns a 1-D tensor."""
    audio, sr = torchaudio.load(str(path))
    audio = audio.float()
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sr != target_sr:
        audio = taF.resample(audio, sr, target_sr)
    return audio.squeeze(0)


def extract_logmel(audio: torch.Tensor,
                   num_frames: int = C.NUM_FRAMES) -> torch.Tensor:
    """Log-mel spectrogram padded/truncated to (n_mels, num_frames)."""
    mel = _get_mel_transform()(audio.unsqueeze(0)).squeeze(0)
    log_mel = torch.log1p(mel)
    T = log_mel.shape[1]
    if T < num_frames:
        log_mel = nnF.pad(log_mel, (0, num_frames - T))
    return log_mel[:, :num_frames]


def build_feature_tensor(
    paths_and_labels: list[tuple[Path, int]],
    stem: str = 'mix',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute features for (path, label) pairs. stem='mix' or a C.STEM_NAMES."""
    feats, labs = [], []
    for path, label in paths_and_labels:
        src = path if stem == 'mix' else D.stem_path_for(path, stem)
        if stem != 'mix' and not src.exists():
            raise FileNotFoundError(f'Missing stem: {src}')
        audio = load_mono_audio(src)
        feats.append(extract_logmel(audio))
        labs.append(label)
    X = torch.stack(feats)
    y = torch.tensor(labs, dtype=torch.long)
    return X, y


def cached_features(
    paths_and_labels: list[tuple[Path, int]],
    stem: str,
    split_name: str,
    cache_dir: Path = C.CACHE_DIR,
    force_recompute: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute or load cached raw (X, y) for (stem, split). Not standardised."""
    n = len(paths_and_labels)
    cache_path = cache_dir / (
        f'{split_name}_{stem}_N{n}_sr{C.SAMPLE_RATE}'
        f'_n{C.N_MELS}_T{C.NUM_FRAMES}.pt'
    )
    if cache_path.exists() and not force_recompute:
        blob = torch.load(cache_path, weights_only=True)
        return blob['X'], blob['y']

    X, y = build_feature_tensor(paths_and_labels, stem=stem)
    torch.save({'X': X, 'y': y}, cache_path)
    return X, y


def standardize(
    X_train: torch.Tensor, X_val: torch.Tensor, X_test: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Z-score using training-set statistics. Apply per-stem (call separately)."""
    mean = X_train.mean().item()
    std  = X_train.std().item() + 1e-8
    return ((X_train - mean) / std,
            (X_val   - mean) / std,
            (X_test  - mean) / std,
            mean, std)