"""Dataset for paired edge images and shoe photographs."""

from collections.abc import Callable, Sequence
from pathlib import Path
from torch import Tensor
from torch.utils.data import Dataset

# A sample points to a source file; the loader can split paired images.
Sample = Path
PairedTransform = Callable[..., tuple[Tensor, Tensor]]


class Edges2ShoesDataset(Dataset):
    """Return (edge_image, target_image) for each sample."""

    def __init__(self, samples: Sequence[Sample], transform: PairedTransform | None = None):
        """Initialize dataset and paired transforms."""
        # TODO: Store sample paths and the optional paired transform.
        raise NotImplementedError

    def __len__(self) -> int:
        """Return the number of samples."""
        # TODO: Return the number of available image pairs.
        raise NotImplementedError

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return aligned edge and target tensors, each shaped (C, H, W)."""
        # TODO: Read the sample, separate edges and photo, convert to RGB.
        # TODO: Apply synchronized spatial transformations and normalization.
        raise NotImplementedError
