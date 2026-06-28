"""GTZAN: download, splits, stem path resolution."""
from __future__ import annotations
import random
from pathlib import Path

from . import config as C


# jazz.00054.wav has a corrupt header.
KNOWN_BAD_GTZAN = {'jazz.00054.wav'}


def download_gtzan(target_dir: Path = C.DATA_DIR) -> None:
    """Download GTZAN tarball from HuggingFace and extract to target_dir.

    Uses huggingface_hub directly to avoid the deprecated dataset
    scripts API. The tarball's top-level folder is 'genres/', so
    target_dir should be named 'genres'.
    """
    if target_dir.exists() and any(target_dir.iterdir()):
        return

    import tarfile
    from huggingface_hub import hf_hub_download

    print('Downloading GTZAN from HuggingFace...')
    archive = hf_hub_download(
        repo_id='marsyas/gtzan',
        filename='data/genres.tar.gz',
        repo_type='dataset',
    )

    print('Extracting...')
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        tar.extractall(target_dir.parent)
    print(f'GTZAN ready at {target_dir}.')


def list_track_files(data_dir: Path = C.DATA_DIR) -> dict[str, list[Path]]:
    """Return {genre: [Path, ...]} of valid tracks per genre."""
    out: dict[str, list[Path]] = {}
    for genre in C.GENRES:
        out[genre] = sorted(
            f for f in (data_dir / genre).glob('*.wav')
            if not f.name.startswith('._')
            and f.stat().st_size > 1024
            and f.name not in KNOWN_BAD_GTZAN
        )
    return out


def make_stratified_split(
    track_files: dict[str, list[Path]],
    seed: int = C.SEED,
    n_train: int = C.TRAIN_PER_GENRE,
    n_val: int = C.VAL_PER_GENRE,
    n_test: int = C.TEST_PER_GENRE,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Deterministic stratified 80/10/10 split per genre."""
    rng = random.Random(seed)
    train, val, test = [], [], []

    for genre in C.GENRES:
        label = C.GENRE_TO_ID[genre]
        files = list(track_files[genre])
        rng.shuffle(files)
        train.extend((f, label) for f in files[:n_train])
        val.extend((f, label)   for f in files[n_train:n_train + n_val])
        test.extend((f, label)  for f in files[n_train + n_val:n_train + n_val + n_test])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def make_quick_test_split(
    track_files: dict[str, list[Path]],
    seed: int = C.SEED,
    per_genre: int = 5,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Tiny split (5/1/1 per genre) for pipeline smoke tests."""
    rng = random.Random(seed)
    train, val, test = [], [], []

    for genre in C.GENRES:
        label = C.GENRE_TO_ID[genre]
        files = list(track_files[genre])
        assert len(files) >= per_genre + 2, f'{genre}: only {len(files)} files'
        rng.shuffle(files)
        train.extend((f, label) for f in files[:per_genre])
        val.append((files[per_genre], label))
        test.append((files[per_genre + 1], label))

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def stem_path_for(track_path: Path, stem: str,
                  stems_dir: Path = C.STEMS_DIR) -> Path:
    """<stems_dir>/<track_stem>/<stem>.wav."""
    return stems_dir / track_path.stem / f'{stem}.wav'


def filter_splits_by_available_stems(
    splits: tuple[list, list, list],
    stems_dir: Path = C.STEMS_DIR,
    stem_names: list[str] | None = None,
) -> tuple[list, list, list]:
    """Drop tracks missing any UMX stem."""
    stem_names = stem_names or C.STEM_NAMES

    def ok(path: Path) -> bool:
        return all((stems_dir / path.stem / f'{s}.wav').exists() for s in stem_names)

    return tuple([(p, lab) for (p, lab) in split if ok(p)] for split in splits)