"""Evaluation: predictions, confusion matrix, accuracies, BSS metrics."""
from __future__ import annotations
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C


@torch.no_grad()
def collect_predictions(
    model, loader: DataLoader,
    device=C.DEVICE,
    forward_fn: Optional[Callable] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, probs). probs kept for late-fusion."""
    model.eval().to(device)
    ys, ps, probs = [], [], []
    for batch in loader:
        *xs, y = batch
        xs = [x.to(device, non_blocking=True) for x in xs]
        logits = forward_fn(model, xs) if forward_fn else model(xs[0])
        ys.append(y.numpy())
        ps.append(logits.argmax(dim=1).cpu().numpy())
        probs.append(logits.softmax(dim=1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int = C.NUM_GENRES) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                       num_classes: int = C.NUM_GENRES) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    counts = cm.sum(axis=1)
    counts = np.where(counts == 0, 1, counts)
    return np.diag(cm) / counts


def overall_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    """Fraction of samples whose true label is in the top-k predicted classes."""
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(y_true, topk)]))


def compare_predictions(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> dict:
    """Compare two models' predictions sample-wise.

    Returns counts of: both correct, only A correct, only B correct, both wrong.
    Plus indices for each bucket, useful for case studies.
    """
    a_ok = y_pred_a == y_true
    b_ok = y_pred_b == y_true
    return {
        'both_correct': {'count': int((a_ok & b_ok).sum()),
                         'idx':   np.where(a_ok & b_ok)[0]},
        'only_a':       {'count': int((a_ok & ~b_ok).sum()),
                         'idx':   np.where(a_ok & ~b_ok)[0]},
        'only_b':       {'count': int((~a_ok & b_ok).sum()),
                         'idx':   np.where(~a_ok & b_ok)[0]},
        'both_wrong':   {'count': int((~a_ok & ~b_ok).sum()),
                         'idx':   np.where(~a_ok & ~b_ok)[0]},
    }


def bss_evaluate_umx_on_musdb(
    musdb_root: Optional[Path] = None,
    download_samples: bool = False,
    subsets: str = 'test',
    is_wav: bool = False,
    max_tracks: Optional[int] = None,
    targets: Iterable[str] = ('vocals', 'drums', 'bass', 'other'),
) -> dict[str, dict[str, float]]:
    """Median SDR/SIR/SAR/ISR per target over MUSDB18.

    Args:
        musdb_root:       Path to MUSDB18 root. Ignored if download_samples.
        download_samples: If True, use musdb's auto-downloaded 7-second clips
                          (no Zenodo access required, faster evaluation).
        subsets:          'train' or 'test'.
        is_wav:           True for MUSDB18-HQ (wav), False for original (mp4).
        max_tracks:       Limit; None for all.
        targets:          Stems to evaluate.
    """
    import musdb
    import museval
    from openunmix import predict, umxhq

    if download_samples:
        mus = musdb.DB(download=True, subsets=subsets)
    else:
        mus = musdb.DB(root=str(musdb_root), subsets=subsets, is_wav=is_wav)

    sep = umxhq(targets=list(targets), device=C.DEVICE, pretrained=True)
    sep.freeze()

    metric_names = ['SDR', 'SIR', 'SAR', 'ISR']
    metrics = {t: {m: [] for m in metric_names} for t in targets}

    tracks = list(mus)
    if max_tracks is not None:
        tracks = tracks[:max_tracks]

    for i, track in enumerate(tracks):
        audio = torch.as_tensor(track.audio.T, dtype=torch.float32).to(C.DEVICE)
        with torch.no_grad():
            estimates = predict.separate(
                audio=audio, rate=track.rate,
                separator=sep, device=C.DEVICE,
            )
        estimates_np = {k: v.squeeze(0).cpu().numpy().T for k, v in estimates.items()}
        df = museval.eval_mus_track(track, estimates_np, output_dir=None).df

        for t in targets:
            sub = df[df['target'] == t]
            for m in metric_names:
                vals = sub[sub['metric'] == m]['score'].dropna().values
                if len(vals) > 0:
                    metrics[t][m].append(float(np.nanmedian(vals)))
        print(f'  [{i+1}/{len(tracks)}] {track.name}')

    return {
        t: {m: float(np.nanmedian(metrics[t][m])) if metrics[t][m] else float('nan')
            for m in metric_names}
        for t in targets
    }