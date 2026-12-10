"""Shared configuration and reproducibility utilities."""

from pathlib import Path
from torch import device


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    # TODO: Read YAML using safe_load and validate required keys.
    raise NotImplementedError


def set_seed(seed: int) -> None:
    # TODO: Set Python, NumPy and PyTorch random seeds.
    raise NotImplementedError


def get_device(config: dict) -> device:
    # TODO: Resolve auto to an available device, or validate an explicit device.
    raise NotImplementedError
