"""UMX-HQ source separation."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Iterable

import torch
import torchaudio

from . import config as C


def load_umx_model(targets: list[str] | None = None, device=C.DEVICE):
    from openunmix import umxhq
    targets = targets or C.STEM_NAMES
    separator = umxhq(targets=targets, device=device, pretrained=True)
    separator.freeze()
    return separator


def separate_track(
    separator,
    in_path: Path,
    out_dir: Path,
    skip_existing: bool = True,
    target_sr: int = C.SAMPLE_RATE,
    device=C.DEVICE,
) -> str:
    """Separate one track. Returns 'done' | 'skipped' | 'failed'."""
    track_dir = out_dir / in_path.stem
    track_dir.mkdir(parents=True, exist_ok=True)

    expected = [track_dir / f'{s}.wav' for s in C.STEM_NAMES]
    if skip_existing and all(p.exists() for p in expected):
        return 'skipped'

    try:
        audio, sr = torchaudio.load(str(in_path))
    except Exception as e:
        print(f'  ! load failed {in_path.name}: {type(e).__name__}: {e}')
        return 'failed'

    try:
        if audio.shape[0] == 1:
            audio = audio.repeat(2, 1)
        audio = audio.unsqueeze(0).to(device)

        if sr != separator.sample_rate:
            audio = torchaudio.functional.resample(audio, sr, separator.sample_rate)

        with torch.no_grad():
            estimates = separator(audio)
            estimates = separator.to_dict(estimates)

        for stem_name, est in estimates.items():
            wav = est.squeeze(0).mean(dim=0, keepdim=True)
            if separator.sample_rate != target_sr:
                wav = torchaudio.functional.resample(wav, separator.sample_rate, target_sr)
            torchaudio.save(str(track_dir / f'{stem_name}.wav'), wav.cpu(), target_sr)
        return 'done'

    except Exception as e:
        print(f'  ! separation failed {in_path.name}: {type(e).__name__}: {e}')
        for p in expected:
            if p.exists():
                p.unlink()
        return 'failed'


def separate_all(
    track_paths: Iterable[Path],
    out_dir: Path = C.STEMS_DIR,
    target_sr: int = C.SAMPLE_RATE,
    device=C.DEVICE,
) -> dict:
    """Run UMX on a list of tracks. Resume-friendly."""
    separator = load_umx_model(device=device)
    track_paths = list(track_paths)
    total = len(track_paths)

    counts = {'done': 0, 'skipped': 0, 'failed': 0}
    failed_paths = []
    t_start = time.time()

    for i, p in enumerate(track_paths, 1):
        status = separate_track(separator, p, out_dir, target_sr=target_sr, device=device)
        counts[status] += 1
        if status == 'failed':
            failed_paths.append(p)

        if i % 20 == 0 or i == total:
            elapsed = time.time() - t_start
            rate = i / elapsed if elapsed > 0 else 0
            eta = (total - i) / rate if rate > 0 else 0
            print(f'  [{i}/{total}] done={counts["done"]} '
                  f'skipped={counts["skipped"]} failed={counts["failed"]} '
                  f'elapsed={elapsed:.0f}s eta={eta:.0f}s')

    print(f'\ndone={counts["done"]} skipped={counts["skipped"]} '
          f'failed={counts["failed"]}. total={time.time()-t_start:.0f}s')
    if failed_paths:
        print('Failed:')
        for p in failed_paths:
            print(f'  - {p.name}')

    return {**counts, 'failed_paths': failed_paths}


def separate_musdb_mixtures(
    mixture_paths: Iterable[Path],
    out_dir: Path,
    device=C.DEVICE,
) -> dict:
    """Separate MUSDB18 mixtures for BSS evaluation.

    Keeps native 44.1 kHz so museval compares against MUSDB ground-truth
    stems at matching rate. GTZAN pipeline uses 22.05 kHz via separate_all.
    """
    separator = load_umx_model(device=device)
    mixture_paths = list(mixture_paths)
    counts = {'done': 0, 'skipped': 0, 'failed': 0}
    failed_paths = []

    for i, p in enumerate(mixture_paths, 1):
        status = separate_track(
            separator, p, out_dir,
            target_sr=separator.sample_rate,
            device=device,
        )
        counts[status] += 1
        if status == 'failed':
            failed_paths.append(p)
        print(f'  [{i}/{len(mixture_paths)}] {p.parent.name}: {status}')

    return {**counts, 'failed_paths': failed_paths}


def verify_stems_exist(
    track_paths: Iterable[Path],
    out_dir: Path = C.STEMS_DIR,
) -> tuple[list[Path], list[Path]]:
    """Return (ok, missing) by stem availability."""
    ok, missing = [], []
    for p in track_paths:
        d = out_dir / p.stem
        if all((d / f'{s}.wav').exists() for s in C.STEM_NAMES):
            ok.append(p)
        else:
            missing.append(p)
    return ok, missing