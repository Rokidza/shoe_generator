"""Optional pix2pix conditional GAN alternative."""

from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from .base_model import BaseModel, Batch


class Generator(Module):
    def __init__(self, config: dict):
        # TODO: Initialize nn.Module and define generator architecture.
        raise NotImplementedError

    def forward(self, edges: Tensor) -> Tensor:
        # TODO: Generate a photograph conditioned on the input edges.
        raise NotImplementedError


class Discriminator(Module):
    def __init__(self, config: dict):
        # TODO: Initialize nn.Module and define conditional discriminator.
        raise NotImplementedError

    def forward(self, edges: Tensor, images: Tensor) -> Tensor:
        # TODO: Predict real/fake scores for paired edges and photos.
        raise NotImplementedError


class GANModel(BaseModel):
    def __init__(self, config: dict):
        # TODO: Initialize nn.Module, generator and discriminator.
        raise NotImplementedError

    def generate(self, edges: Tensor) -> Tensor:
        # TODO: Invoke the generator.
        raise NotImplementedError

    def compute_generator_loss(self, batch: Batch) -> Tensor:
        # TODO: Combine adversarial and reconstruction losses.
        raise NotImplementedError

    def compute_discriminator_loss(self, batch: Batch) -> Tensor:
        # TODO: Calculate real/fake classification loss.
        raise NotImplementedError

    def training_step(self, batch: Batch, optimizers: dict[str, Optimizer]) -> dict[str, float]:
        # TODO: Perform separate discriminator and generator updates.
        raise NotImplementedError

    def configure_optimizers(self, config: dict) -> dict[str, Optimizer]:
        # TODO: Create separate generator and discriminator optimizers.
        raise NotImplementedError
