"""Dataset, training and prediction visualization."""

from pathlib import Path
from torch import Tensor


def visualize_samples(edges: Tensor, targets: Tensor):
    # TODO: Display paired edge images and reference photos.
    raise NotImplementedError


def visualize_predictions(edges: Tensor, predictions: Tensor, targets: Tensor):
    # TODO: Display input, generated image and reference side by side.
    raise NotImplementedError


def plot_training_history(history: dict):
    # TODO: Plot training losses and validation metrics by epoch.
    raise NotImplementedError


def save_predictions(predictions: Tensor, output_dir: str | Path) -> None:
    # TODO: Convert normalized tensors to images and save them.
    raise NotImplementedError
