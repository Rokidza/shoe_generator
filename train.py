"""Training entry point."""

from torch import device
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from models.base_model import BaseModel


def train_epoch(model: BaseModel, dataloader: DataLoader,
                optimizers: dict[str, Optimizer], device: device) -> dict[str, float]:
    """Train the model for one epoch and aggregate its losses."""
    # TODO: Set train mode, move each batch to device and call training_step.
    # TODO: Aggregate named losses and report progress.
    raise NotImplementedError


def train(model: BaseModel, train_loader: DataLoader,
          val_loader: DataLoader, config: dict) -> dict:
    """Run the complete training process and return training history."""
    # TODO: Configure optimizers and device; iterate over epochs.
    # TODO: Call validation.validate, track metrics and save checkpoints.
    # TODO: Select the best checkpoint using only validation results.
    raise NotImplementedError


def main() -> None:
    """Load config, construct datasets/loaders/model and run training."""
    # TODO: Parse arguments, set random seed and initialize all components.
    # TODO: Invoke train and persist the training history.
    raise NotImplementedError


if __name__ == "__main__":
    main()
