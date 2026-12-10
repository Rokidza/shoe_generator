"""Final evaluation on the held-out test split (not a pytest module)."""

from pathlib import Path
from torch import device
from torch.utils.data import DataLoader
from models.base_model import BaseModel

__test__ = False


def test(model: BaseModel, dataloader: DataLoader, device: device) -> dict[str, float]:
    """Evaluate a trained model on unseen test images."""
    # TODO: Generate predictions without gradients and compute test metrics.
    # TODO: Aggregate over all samples; do not tune hyperparameters on test data.
    raise NotImplementedError


def save_test_results(results: dict, output_dir: str | Path) -> None:
    # TODO: Save metrics and any evaluation metadata in a reproducible format.
    raise NotImplementedError


def main() -> None:
    # TODO: Load config, held-out test data and selected trained checkpoint.
    # TODO: Run test, save metrics and visual comparisons.
    raise NotImplementedError


if __name__ == "__main__":
    main()
