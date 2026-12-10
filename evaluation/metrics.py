"""Quantitative metrics for generated and reference shoe photographs."""

from torch import Tensor


def compute_mae(predictions: Tensor, targets: Tensor) -> float:
    # TODO: Convert to agreed evaluation range and compute mean absolute error.
    raise NotImplementedError


def compute_ssim(predictions: Tensor, targets: Tensor) -> float:
    # TODO: Compute SSIM using the correct data range and channel settings.
    raise NotImplementedError


def compute_lpips(predictions: Tensor, targets: Tensor) -> float:
    # TODO: Initialize/reuse a pretrained LPIPS network and normalize its inputs.
    raise NotImplementedError


def compute_metrics(predictions: Tensor, targets: Tensor) -> dict[str, float]:
    # TODO: Return scalar MAE, SSIM and LPIPS values with consistent naming.
    raise NotImplementedError
