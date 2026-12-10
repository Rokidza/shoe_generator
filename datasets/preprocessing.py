"""Data discovery, preprocessing and deterministic dataset splitting."""

from pathlib import Path
from PIL import Image
from .dataset import Sample, PairedTransform


def load_samples(data_dir: str | Path) -> list[Sample]:
    """Discover source files containing paired images."""
    # TODO: Inspect the Edges2Shoes folder layout and collect valid paths.
    raise NotImplementedError


def preprocess_image(image: Image.Image) -> Image.Image:
    """Perform basic image preprocessing."""
    # TODO: Convert image mode and handle any required cleaning.
    raise NotImplementedError


def get_transforms(config: dict, split: str) -> PairedTransform:
    """Construct paired transforms for train, validation or test."""
    # TODO: Define resize, normalization and synchronized train-only augmentation.
    raise NotImplementedError


def split_dataset(samples: list[Sample], config: dict) -> dict[str, list[Sample]]:
    """Return disjoint train, validation and test sample lists."""
    # TODO: Respect official splits if appropriate; otherwise use a fixed seed.
    # TODO: Ensure no leakage between splits and save the split definition.
    raise NotImplementedError


def analyze_dataset(samples: list[Sample]) -> dict:
    """Collect basic dataset statistics."""
    # TODO: Analyze image count, sizes, channels and invalid samples.
    raise NotImplementedError
