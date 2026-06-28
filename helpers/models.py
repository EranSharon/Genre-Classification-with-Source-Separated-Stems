"""CNN architectures: GenreCNN + fusion variants."""
from __future__ import annotations
import torch
import torch.nn as nn

from . import config as C


def _conv_block(in_ch: int, out_ch: int, pool=(2, 4), final: bool = False) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    layers.append(nn.AdaptiveAvgPool2d((1, 1)) if final else nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


def _make_trunk(in_channels: int, widths: tuple[int, int, int, int]) -> nn.Sequential:
    c1, c2, c3, c4 = widths
    return nn.Sequential(
        _conv_block(in_channels, c1),
        _conv_block(c1, c2),
        _conv_block(c2, c3),
        _conv_block(c3, c4, final=True),
    )


def _make_head(emb_dim: int, num_classes: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Flatten(),
        nn.Dropout(C.DROPOUT_RATE),
        nn.Linear(emb_dim, hidden),
        nn.ReLU(inplace=True),
        nn.Dropout(C.DROPOUT_RATE),
        nn.Linear(hidden, num_classes),
    )


class GenreCNN(nn.Module):
    """4-block CNN over log-mel. Input (B, 1, n_mels, T) or (B, n_mels, T)."""

    WIDTHS = (32, 64, 128, 128)

    def __init__(self, num_classes: int = C.NUM_GENRES, in_channels: int = 1,
                 widths: tuple[int, int, int, int] | None = None):
        super().__init__()
        widths = widths or self.WIDTHS
        self.features = _make_trunk(in_channels, widths)
        self.classifier = _make_head(widths[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x))


class GenreCNNWide(GenreCNN):
    """Wider GenreCNN baseline matched in parameter count to FeatureFusionCNN."""

    WIDTHS = (64, 128, 256, 256)


class EarlyFusionCNN(nn.Module):
    """Stack inputs as channels. Sees (B, len(input_names), n_mels, T)."""

    def __init__(self, input_names: list[str], num_classes: int = C.NUM_GENRES):
        super().__init__()
        self.input_names = sorted(input_names)
        self.cnn = GenreCNN(num_classes=num_classes, in_channels=len(self.input_names))

    def forward(self, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.stack([x_dict[k] for k in self.input_names], dim=1)
        return self.cnn(x)


class LateFusionEnsemble(nn.Module):
    """Average logits of independently trained per-stem GenreCNN models."""

    def __init__(self, models: dict[str, GenreCNN]):
        super().__init__()
        self.models = nn.ModuleDict(models)

    def forward(self, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        logits = [m(x_dict[name]) for name, m in self.models.items()]
        return torch.stack(logits, dim=0).mean(dim=0)


class FeatureFusionCNN(nn.Module):
    """One trunk per input -> concat embeddings -> shared MLP head."""

    def __init__(self, input_names: list[str], num_classes: int = C.NUM_GENRES):
        super().__init__()
        self.input_names = sorted(input_names)
        widths = GenreCNN.WIDTHS
        self.encoders = nn.ModuleDict({
            s: _make_trunk(1, widths) for s in self.input_names
        })
        self.head = _make_head(widths[-1] * len(self.input_names), num_classes,
                               hidden=128)

    def forward(self, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        embs = []
        for s in self.input_names:
            x = x_dict[s]
            if x.dim() == 3:
                x = x.unsqueeze(1)
            embs.append(self.encoders[s](x).flatten(1))
        return self.head(torch.cat(embs, dim=1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)