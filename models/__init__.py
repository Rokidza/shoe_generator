"""Model package and model factory."""

from .base_model import BaseModel


def build_model(config: dict) -> BaseModel:
    """Create the model selected in config['model']['type']."""
    # TODO: Select DiffusionModel or GANModel and validate model type.
    raise NotImplementedError
