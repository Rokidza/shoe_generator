"""Data discovery, preprocessing and deterministic dataset splitting."""

import csv
import hashlib
import json
import random
import warnings
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .dataset import Sample, PairedTransform

# <project>/data/processed, found relative to this file so the working directory does not matter.
SPLIT_FILE = Path(__file__).resolve().parents[1] / "data" / "processed" / "splits.json"


def _is_pair(path: Path) -> bool:
    """Check the header only: a pair is two squares side by side."""
    try:
        with Image.open(path) as image:
            return image.width == 2 * image.height
    except OSError:
        return False


def load_samples(data_dir: str | Path) -> list[Sample]:
    """Read the image list from <data_dir>/metadata.csv."""
    data_dir = Path(data_dir)
    with open(data_dir / "metadata.csv", newline="") as file:
        paths = [data_dir / row["image_path"] for row in csv.DictReader(file)]
    samples = [p for p in paths if _is_pair(p)]
    if not samples:
        raise FileNotFoundError(f"None of the images in metadata.csv were found under {data_dir}")
    if len(samples) < len(paths):
        warnings.warn(f"Skipped {len(paths) - len(samples)} of {len(paths)} listed images "
                      "(missing, unreadable or not a side-by-side pair)")
    return samples


def preprocess_image(image: Image.Image) -> Image.Image:
    """Perform basic image preprocessing."""
    return image.convert("RGB")


def _paired_transform(edges: Image.Image, photo: Image.Image, *, size: int,
                      flip_prob: float) -> tuple[Tensor, Tensor]:
    flip = torch.rand(()).item() < flip_prob  # one draw for both images
    tensors = []
    for image in (edges, photo):
        image = TF.resize(preprocess_image(image), [size, size], InterpolationMode.BICUBIC)
        if flip:
            image = TF.hflip(image)
        tensors.append(TF.to_tensor(image))
    conditioning, pixels = tensors
    # ControlNet expects the condition in [0, 1]; the SDXL VAE expects [-1, 1].
    # Edges2Shoes has black lines on white; invert to white on black, as Canny ControlNets expect.
    return 1 - conditioning, pixels * 2 - 1


def get_transforms(config: dict, split: str) -> PairedTransform:
    """Construct paired transforms for train, validation or test."""
    size = config.get("resolution", 1024)
    if size % 8:
        raise ValueError("resolution must be divisible by 8 for the SDXL VAE")
    flip_prob = config.get("flip_prob", 0.5) if split == "train" else 0.0
    # partial, not a closure, so DataLoader workers can pickle it
    return partial(_paired_transform, size=size, flip_prob=flip_prob)


def split_dataset(samples: list[Sample], config: dict) -> dict[str, list[Sample]]:
    """Official val/ becomes test; a seeded slice of train/ becomes validation."""
    def digest(path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    test = sorted(p for p in samples if p.parent.name == "val")
    seen = {digest(p) for p in test}
    pool = []
    # Drop byte-identical copies, within train and against test.
    for path in sorted(p for p in samples if p.parent.name != "val"):
        key = digest(path)
        if key not in seen:
            seen.add(key)
            pool.append(path)

    random.Random(config.get("seed", 42)).shuffle(pool)
    n = max(1, round(len(pool) * config.get("val_fraction", 0.01)))
    if not test:  # no official held-out folder: take test from the shuffled pool
        test, pool = pool[:n], pool[n:]
    splits = {"train": pool[n:], "val": pool[:n], "test": test}

    definition = {name: [f"{p.parent.name}/{p.name}" for p in paths]
                  for name, paths in splits.items()}
    split_file = Path(config.get("split_file", SPLIT_FILE))
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(definition, indent=2))
    return splits


def analyze_dataset(samples: list[Sample]) -> dict:
    """Collect basic dataset statistics."""
    sizes, modes, invalid = Counter(), Counter(), []
    for path in samples:
        try:
            with Image.open(path) as image:
                image.load()  # full decode catches truncated files
        except OSError:
            invalid.append(str(path))
            continue
        sizes[image.size] += 1
        modes[image.mode] += 1
        if image.width != 2 * image.height:
            invalid.append(str(path))
    return {"count": len(samples), "sizes": dict(sizes), "modes": dict(modes), "invalid": invalid}
