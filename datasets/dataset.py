"""Dataset for paired edge images and shoe photographs, formatted for SDXL ControlNet."""

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

# A sample points to a source file; the loader can split paired images.
Sample = Path
PairedTransform = Callable[..., tuple[Tensor, Tensor]]

# Edges2Shoes has no captions, so every example shares one prompt.
PROMPT = "a product photo of a shoe on a white background"


class Edges2ShoesDataset(Dataset):
    """Return one SDXL ControlNet training example per sample."""

    def __init__(self, samples: Sequence[Sample], transform: PairedTransform | None = None,
                 prompt: str = PROMPT):
        """Initialize dataset and paired transforms."""
        if transform is None:
            from .preprocessing import get_transforms  # local import: avoids a cycle
            transform = get_transforms({}, "val")
        self.samples = list(samples)
        self.transform = transform
        self.prompt = prompt

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        """Return target and edge tensors (C, H, W), SDXL time_ids and the prompt."""
        with Image.open(self.samples[index]) as file:
            image = file.convert("RGB")
        width, height = image.size
        half = width // 2
        edges = image.crop((0, 0, half, height))       # left: edges
        photo = image.crop((half, 0, width, height))   # right: photo
        conditioning, pixels = self.transform(edges, photo)
        # SDXL size conditioning: original (h, w), crop (top, left), target (h, w).
        # The true source size is passed so the model knows these images are upscaled.
        time_ids = torch.tensor([height, half, 0, 0, *pixels.shape[-2:]], dtype=torch.float32)
        return {
            "pixel_values": pixels,
            "conditioning_pixel_values": conditioning,
            "time_ids": time_ids,
            "prompt": self.prompt,
        }
