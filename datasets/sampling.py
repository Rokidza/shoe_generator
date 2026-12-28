"""Sampling strategies and DataLoader construction."""

import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, Sampler, SequentialSampler


def create_sampler(dataset: Dataset, config: dict, split: str) -> Sampler | None:
    """Seeded shuffling for train, fixed order for evaluation."""
    if split == "train":
        generator = torch.Generator().manual_seed(config.get("seed", 42))
        return RandomSampler(dataset, generator=generator)
    return SequentialSampler(dataset)


def create_dataloader(dataset: Dataset, config: dict, split: str) -> DataLoader:
    """Build a DataLoader for a single split."""
    workers = config.get("num_workers", 4)
    return DataLoader(
        dataset,
        batch_size=config.get("batch_size", 1),  # SDXL at 1024 px is memory hungry
        sampler=create_sampler(dataset, config, split),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=split == "train",
        generator=torch.Generator().manual_seed(config.get("seed", 42)),  # worker seeds
    )


def create_dataloaders(datasets: dict[str, Dataset], config: dict) -> dict[str, DataLoader]:
    """Create loaders for train, validation and test."""
    return {split: create_dataloader(ds, config, split) for split, ds in datasets.items()}


if __name__ == "__main__":  # smoke test: python -m <package>.sampling path/to/edges2shoes
    import sys

    from .dataset import Edges2ShoesDataset
    from .preprocessing import get_transforms, load_samples, split_dataset

    config = {"batch_size": 2}
    splits = split_dataset(load_samples(sys.argv[1]), config)
    datasets = {k: Edges2ShoesDataset(v, get_transforms(config, k)) for k, v in splits.items()}
    for name, loader in create_dataloaders(datasets, config).items():
        batch = next(iter(loader))
        print(name, len(loader.dataset), tuple(batch["pixel_values"].shape), batch["time_ids"][0].tolist())
