"""Validation during training."""

from torch import device
from torch.utils.data import DataLoader
from models.base_model import BaseModel


def validate(model: BaseModel, dataloader: DataLoader, device: device) -> dict[str, float]:
    """Evaluate the model on the validation split without updating weights."""
    # TODO: Switch to eval mode and disable gradient computation.
    # TODO: Generate predictions and compute metrics over the full split.
    # TODO: Restore the previous model mode and return aggregated metrics.
    raise NotImplementedError
