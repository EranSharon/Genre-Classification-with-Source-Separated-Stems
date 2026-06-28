"""Plotting: training curves, confusion matrices, heatmaps, bars, spectrograms."""
from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from . import config as C


def _save_or_show(savefig: Optional[Path]) -> None:
    if savefig is not None:
        plt.savefig(savefig, dpi=150, bbox_inches='tight')
    plt.show()


def plot_history(history: dict, title: str = '',
                 savefig: Optional[Path] = None) -> None:
    """Loss and accuracy curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))

    ax1.plot(history['train_loss'], label='train')
    ax1.plot(history['val_loss'],   label='val')
    ax1.set(xlabel='epoch', ylabel='loss', title=f'{title} loss')
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(history['train_acc'], label='train')
    ax2.plot(history['val_acc'],   label='val')
    ax2.set(xlabel='epoch', ylabel='accuracy', title=f'{title} accuracy')
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    _save_or_show(savefig)


def plot_confusion_matrix(cm: np.ndarray, title: str = 'Confusion matrix',
                          normalize: bool = True,
                          savefig: Optional[Path] = None) -> None:
    """Heatmap of cm. normalize=True shows recall per class."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_disp, fmt, vmax = cm / row_sums, '.2f', 1.0
    else:
        cm_disp, fmt, vmax = cm, 'd', None

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_disp, cmap='Blues', vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(C.GENRES)))
    ax.set_yticks(range(len(C.GENRES)))
    ax.set_xticklabels(C.GENRES, rotation=45, ha='right')
    ax.set_yticklabels(C.GENRES)
    ax.set(xlabel='predicted', ylabel='true', title=title)

    threshold = (vmax or cm_disp.max()) * 0.5
    for i in range(cm_disp.shape[0]):
        for j in range(cm_disp.shape[1]):
            v = cm_disp[i, j]
            if (normalize and v > 0.01) or (not normalize and v > 0):
                color = 'white' if v > threshold else 'black'
                ax.text(j, i, format(v, fmt), ha='center', va='center',
                        color=color, fontsize=8)

    plt.tight_layout()
    _save_or_show(savefig)


def plot_confusion_diff(cm_a: np.ndarray, cm_b: np.ndarray,
                        name_a: str = 'A', name_b: str = 'B',
                        savefig: Optional[Path] = None) -> None:
    """Row-normalised B - A. Green = B improved, red = B worsened."""
    def norm(cm):
        rs = cm.sum(axis=1, keepdims=True)
        return cm / np.where(rs == 0, 1, rs)

    diff = norm(cm_b) - norm(cm_a)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(diff, cmap='RdYlGn', vmin=-0.5, vmax=0.5)
    fig.colorbar(im, ax=ax, label=f'{name_b} - {name_a}')
    ax.set_xticks(range(len(C.GENRES)))
    ax.set_yticks(range(len(C.GENRES)))
    ax.set_xticklabels(C.GENRES, rotation=45, ha='right')
    ax.set_yticklabels(C.GENRES)
    ax.set(xlabel='predicted', ylabel='true',
           title=f'Confusion diff: {name_b} - {name_a}')

    for i in range(diff.shape[0]):
        for j in range(diff.shape[1]):
            v = diff[i, j]
            if abs(v) > 0.02:
                ax.text(j, i, f'{v:+.2f}', ha='center', va='center',
                        fontsize=7, color='black')

    plt.tight_layout()
    _save_or_show(savefig)


def plot_stem_genre_heatmap(per_class_accs: dict[str, np.ndarray],
                            title: str = 'Per-genre accuracy by input',
                            savefig: Optional[Path] = None) -> None:
    """Heatmap accuracy per (input, genre). Rows are inputs (mix/stems)."""
    stems = list(per_class_accs.keys())
    M = np.stack([per_class_accs[s] for s in stems], axis=0)

    fig, ax = plt.subplots(figsize=(11, 1 + 0.6 * len(stems)))
    im = ax.imshow(M, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    fig.colorbar(im, ax=ax, label='accuracy')
    ax.set_xticks(range(len(C.GENRES)))
    ax.set_xticklabels(C.GENRES, rotation=45, ha='right')
    ax.set_yticks(range(len(stems)))
    ax.set_yticklabels(stems)
    ax.set_title(title)

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            color = 'white' if v < 0.5 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    color=color, fontsize=8)

    plt.tight_layout()
    _save_or_show(savefig)


def plot_overall_bar(results: dict[str, float],
                     title: str = 'Overall test accuracy',
                     ylabel: str = 'accuracy',
                     ylim: tuple[float, float] | None = (0.0, 1.0),
                     savefig: Optional[Path] = None) -> None:
    """Bar plot for {name: value}. Values labelled above bars."""
    names = list(results.keys())
    vals = [results[n] for n in names]

    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(names)), 4))
    bars = ax.bar(names, vals)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)

    plt.xticks(rotation=20, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _save_or_show(savefig)


def plot_mel_grid(mels: dict[str, np.ndarray], title: str = '',
                  savefig: Optional[Path] = None) -> None:
    """Side-by-side log-mel spectrograms. mels: {name: (n_mels, T) array}."""
    names = list(mels.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.2),
                             sharey=True)
    if len(names) == 1:
        axes = [axes]

    vmin = min(m.min() for m in mels.values())
    vmax = max(m.max() for m in mels.values())

    for ax, name in zip(axes, names):
        im = ax.imshow(mels[name], origin='lower', aspect='auto',
                       cmap='magma', vmin=vmin, vmax=vmax)
        ax.set_title(name)
        ax.set_xlabel('frame')
    axes[0].set_ylabel('mel bin')
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.suptitle(title)
    _save_or_show(savefig)