"""Conditional diffusion model (primary model)."""

from torch import Tensor
from torch.optim import Optimizer
from .base_model import BaseModel, Batch


class DiffusionModel(BaseModel):
    def __init__(self, config: dict):
        # TODO: Initialize nn.Module, denoising network and noise scheduler.
        raise NotImplementedError

    def forward(self, noisy_images: Tensor, edges: Tensor, timesteps: Tensor) -> Tensor:
        # TODO: Predict noise (or the chosen diffusion target), conditioned on edges.
        raise NotImplementedError

    def add_noise(self, images: Tensor, timesteps: Tensor, noise: Tensor) -> Tensor:
        # TODO: Implement the forward diffusion process.
        raise NotImplementedError

    def denoise(self, noisy_images: Tensor, edges: Tensor, timesteps: Tensor) -> Tensor:
        # TODO: Implement one reverse diffusion step.
        raise NotImplementedError

    def compute_loss(self, batch: Batch) -> Tensor:
        # TODO: Sample timesteps and noise, then compute the training objective.
        raise NotImplementedError

    def generate(self, edges: Tensor) -> Tensor:
        # TODO: Implement the reverse diffusion sampling loop.
        raise NotImplementedError

    def training_step(self, batch: Batch, optimizers: dict[str, Optimizer]) -> dict[str, float]:
        # TODO: Compute loss, backpropagate, update parameters and return scalar loss.
        raise NotImplementedError

    def configure_optimizers(self, config: dict) -> dict[str, Optimizer]:
        # TODO: Configure optimizer for the diffusion network.
        raise NotImplementedError
