"""Model and optimizer checkpoint management."""

from pathlib import Path
from torch import device
from torch.optim import Optimizer
from models.base_model import BaseModel


def save_checkpoint(model: BaseModel, optimizers: dict[str, Optimizer],
                    epoch: int, metrics: dict, path: str | Path) -> None:
    # TODO: Save model state, optimizer states, epoch and metrics.
    raise NotImplementedError


def load_checkpoint(model: BaseModel, path: str | Path,
                    optimizers: dict[str, Optimizer] | None = None,
                    device: device | None = None) -> dict:
    # TODO: Restore model and optional optimizer states with correct map location.
    # TODO: Return checkpoint metadata for resuming training.
    raise NotImplementedError


def save_best_model(model: BaseModel, path: str | Path) -> None:
    # TODO: Save selected model weights for later inference.
    raise NotImplementedError
