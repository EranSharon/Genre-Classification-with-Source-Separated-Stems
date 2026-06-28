"""Training: loaders, train/eval loops, early stopping, checkpointing."""
from __future__ import annotations
import copy
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C


def make_loaders(
    X_train, y_train, X_val, y_val, X_test, y_test,
    batch_size: int = C.BATCH_SIZE,
    seed: int = C.SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Single-input loaders. X_* is one tensor per split."""
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=C.NUM_WORKERS, pin_memory=C.PIN_MEMORY)
    return (
        DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size,
                   shuffle=True, generator=g, **kw),
        DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size,
                   shuffle=False, **kw),
        DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size,
                   shuffle=False, **kw),
    )


def make_multi_input_loaders(
    Xs_train: dict, y_train,
    Xs_val: dict,   y_val,
    Xs_test: dict,  y_test,
    batch_size: int = C.BATCH_SIZE,
    seed: int = C.SEED,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Multi-input loaders. Xs_* are dicts {name: tensor}.

    Returns the three loaders plus the ordered list of input names so
    forward_fn can map batch positions back to names.
    """
    names = sorted(Xs_train.keys())

    def make(Xs: dict, y, shuffle: bool) -> DataLoader:
        tensors = [Xs[n] for n in names] + [y]
        g = torch.Generator().manual_seed(seed) if shuffle else None
        return DataLoader(
            TensorDataset(*tensors),
            batch_size=batch_size, shuffle=shuffle, generator=g,
            num_workers=C.NUM_WORKERS, pin_memory=C.PIN_MEMORY,
        )

    return make(Xs_train, y_train, True), \
           make(Xs_val, y_val, False), \
           make(Xs_test, y_test, False), \
           names


def multi_input_forward_fn(names: list[str]) -> Callable:
    """Build a forward_fn that unpacks batch tensors into a dict for the model."""
    def fwd(model: nn.Module, batch_xs: list[torch.Tensor]) -> torch.Tensor:
        return model({n: x for n, x in zip(names, batch_xs)})
    return fwd


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device=C.DEVICE,
             forward_fn: Optional[Callable] = None,
             ) -> tuple[float, float]:
    """Return (avg_loss, accuracy)."""
    model.eval()
    n, total_loss, correct = 0, 0.0, 0
    for batch in loader:
        *xs, y = batch
        xs = [x.to(device, non_blocking=True) for x in xs]
        y = y.to(device, non_blocking=True)
        logits = forward_fn(model, xs) if forward_fn else model(xs[0])
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += y.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    num_epochs: int = C.NUM_EPOCHS,
    learning_rate: float = C.LEARNING_RATE,
    weight_decay: float = C.WEIGHT_DECAY,
    patience: int = C.EARLY_STOP_PATIENCE,
    ckpt_path: Optional[Path] = None,
    forward_fn: Optional[Callable] = None,
    device=C.DEVICE,
    verbose: bool = True,
) -> dict:
    """Train with early stopping. Restores best-val weights before return."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'train_acc': [],
               'val_loss': [],   'val_acc':   []}
    best_val_acc, best_epoch, best_state = -1.0, -1, None
    epochs_since_improve = 0
    t0 = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        n, total_loss, correct = 0, 0.0, 0
        for batch in train_loader:
            *xs, y = batch
            xs = [x.to(device, non_blocking=True) for x in xs]
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = forward_fn(model, xs) if forward_fn else model(xs[0])
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += y.size(0)

        train_loss, train_acc = total_loss / n, correct / n
        val_loss, val_acc = evaluate(model, val_loader, criterion,
                                     device=device, forward_fn=forward_fn)
        for k, v in zip(['train_loss', 'train_acc', 'val_loss', 'val_acc'],
                        [train_loss, train_acc, val_loss, val_acc]):
            history[k].append(v)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_improve = 0
            if ckpt_path is not None:
                torch.save(best_state, ckpt_path)
        else:
            epochs_since_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or improved):
            mark = '*' if improved else ' '
            print(f'  ep{epoch:3d}{mark} '
                  f'tr_loss={train_loss:.3f} tr_acc={train_acc:.3f} | '
                  f'val_loss={val_loss:.3f} val_acc={val_acc:.3f}')

        if epochs_since_improve >= patience:
            if verbose:
                print(f'  early stop at epoch {epoch}')
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history['best_val_acc']  = best_val_acc
    history['best_epoch']    = best_epoch
    history['total_seconds'] = time.time() - t0
    return history


def train_multi_seed(
    model_factory: Callable[[], nn.Module],
    train_loader_factory: Callable[[int], DataLoader],
    val_loader: DataLoader,
    test_loader: DataLoader,
    seeds: list[int],
    *,
    ckpt_prefix: Optional[Path] = None,
    forward_fn: Optional[Callable] = None,
    device=C.DEVICE,
    verbose: bool = True,
    **train_kwargs,
) -> dict:
    """Train one architecture across multiple seeds and aggregate test results.

    Args:
        model_factory:        zero-arg callable returning a fresh model.
        train_loader_factory: callable(seed) returning a fresh train loader
                              seeded for shuffling.
        val_loader, test_loader: fixed across seeds.
        seeds:                list of integer seeds.
        ckpt_prefix:          if given, weights saved to <prefix>_seed{s}.pt.
        forward_fn:           passed to train() and evaluation.
        train_kwargs:         forwarded to train() (num_epochs, patience, etc.).

    Returns dict with:
        histories, test_accs, per_class, probs, y_true,
        mean_acc, std_acc, mean_per_class, std_per_class.
    """
    from . import evaluation as E

    histories, test_accs, per_class_list, probs_list = [], [], [], []
    y_true = None

    for s in seeds:
        if verbose:
            print(f'\n--- seed {s} ---')
        C.set_seed(s)
        model = model_factory().to(device)
        tl = train_loader_factory(s)
        ckpt = (ckpt_prefix.parent / f'{ckpt_prefix.name}_seed{s}.pt'
                if ckpt_prefix is not None else None)

        hist = train(model, tl, val_loader,
                     ckpt_path=ckpt, forward_fn=forward_fn,
                     device=device, verbose=verbose, **train_kwargs)
        histories.append(hist)

        yt, yp, pr = E.collect_predictions(
            model, test_loader, device=device, forward_fn=forward_fn,
        )
        if y_true is None:
            y_true = yt
        test_accs.append(E.overall_accuracy(yt, yp))
        per_class_list.append(E.per_class_accuracy(yt, yp))
        probs_list.append(pr)

    per_class = np.stack(per_class_list)
    probs = np.stack(probs_list)
    accs = np.array(test_accs)
    multi = len(seeds) > 1

    return {
        'histories':      histories,
        'test_accs':      test_accs,
        'per_class':      per_class,
        'probs':          probs,
        'y_true':         y_true,
        'mean_acc':       float(accs.mean()),
        'std_acc':        float(accs.std(ddof=1)) if multi else 0.0,
        'mean_per_class': per_class.mean(axis=0),
        'std_per_class':  per_class.std(axis=0, ddof=1) if multi else np.zeros_like(per_class[0]),
    }