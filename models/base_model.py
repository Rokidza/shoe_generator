"""Common interface shared by generative models."""

from abc import ABC, abstractmethod
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer

Batch = tuple[Tensor, Tensor]


class BaseModel(Module, ABC):
    """Abstract conditional image generation model."""

    @abstractmethod
    def generate(self, edges: Tensor) -> Tensor:
        """Generate shoe photos from edge tensors of shape (B, C, H, W)."""
        # TODO: Implement model-specific inference in the subclass.
        raise NotImplementedError

    @abstractmethod
    def training_step(self, batch: Batch, optimizers: dict[str, Optimizer]) -> dict[str, float]:
        """Perform one training update and return named scalar losses."""
        # TODO: Implement zero_grad, forward, loss, backward and optimizer updates.
        raise NotImplementedError

    @abstractmethod
    def configure_optimizers(self, config: dict) -> dict[str, Optimizer]:
        """Construct all optimizers required by the model."""
        # TODO: Implement model-specific optimizer creation.
        raise NotImplementedError
