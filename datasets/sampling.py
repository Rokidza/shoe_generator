"""Sampling strategies and DataLoader construction."""

from torch.utils.data import Dataset, DataLoader, Sampler


def create_sampler(dataset: Dataset, config: dict, split: str) -> Sampler | None:
    """Return a custom sampler or None for standard sampling."""
    # TODO: Define train sampling and deterministic evaluation sampling.
    raise NotImplementedError


def create_dataloader(dataset: Dataset, config: dict, split: str) -> DataLoader:
    """Build a DataLoader for a single split."""
    # TODO: Set batch size, workers, sampler and shuffle behavior.
    # TODO: Do not drop evaluation samples or shuffle when a sampler is set.
    raise NotImplementedError


def create_dataloaders(datasets: dict[str, Dataset], config: dict) -> dict[str, DataLoader]:
    """Create loaders for train, validation and test."""
    # TODO: Create a loader for every supplied dataset split.
    raise NotImplementedError
