"""Interactive or command-line model demonstration."""

from pathlib import Path
from torch import Tensor
from models.base_model import BaseModel


def load_model(checkpoint_path: str | Path, config: dict) -> BaseModel:
    # TODO: Construct model, load checkpoint and switch to inference mode.
    raise NotImplementedError


def prepare_input(image_path: str | Path, config: dict) -> Tensor:
    # TODO: Read edge image and apply the same preprocessing used for evaluation.
    raise NotImplementedError


def generate_image(model: BaseModel, image: Tensor) -> Tensor:
    # TODO: Move input to model device and call generate without gradients.
    raise NotImplementedError


def launch_demo() -> None:
    # TODO: Implement an interface for uploading sketches and displaying results.
    raise NotImplementedError


if __name__ == "__main__":
    launch_demo()
