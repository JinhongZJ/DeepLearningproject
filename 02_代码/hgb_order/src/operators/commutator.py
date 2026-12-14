"""Commutator features and exact/stochastic CSE estimators."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, Tuple

import torch

from .sparse import frobenius_sq, matmul, to_dense_small


Pair = Tuple[int, int]


def ordered_apply(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply ABx; B is therefore applied first."""
    return matmul(a, matmul(b, x))


def commutator_apply(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return ordered_apply(a, b, x) - ordered_apply(b, a, x)


def anticommutator_apply(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return ordered_apply(a, b, x) + ordered_apply(b, a, x)


def dense_commutator(a: torch.Tensor, b: torch.Tensor, max_n: int = 4096) -> torch.Tensor:
    a_dense, b_dense = to_dense_small(a, max_n), to_dense_small(b, max_n)
    return a_dense @ b_dense - b_dense @ a_dense


def exact_cse(a: torch.Tensor, b: torch.Tensor, max_n: int = 4096) -> torch.Tensor:
    """Exact ||AB-BA||_F^2 for small matrices only."""
    return dense_commutator(a, b, max_n=max_n).square().sum()


def commutator_spectrum(a: torch.Tensor, b: torch.Tensor, max_n: int = 4096) -> torch.Tensor:
    c = dense_commutator(a, b, max_n=max_n)
    return torch.linalg.eigvalsh(c.mT @ c)


def hutchinson_cse(
    a: torch.Tensor,
    b: torch.Tensor,
    num_probes: int = 16,
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Estimate ||[A,B]||_F^2 using Rademacher probes."""
    if num_probes < 1:
        raise ValueError("num_probes must be positive")
    generator = torch.Generator(device=a.device.type)
    generator.manual_seed(seed)
    z = torch.empty(
        (a.size(0), num_probes), dtype=a.dtype, device=a.device
    ).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
    cz = commutator_apply(a, b, z)
    return cz.square().sum() / num_probes


def normalized_cse(
    energy: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    """Return kappa = ||[A,B]||_F / (||A||_F ||B||_F + eps)."""
    denominator = torch.sqrt(frobenius_sq(a) * frobenius_sq(b)) + eps
    return torch.sqrt(energy.clamp_min(0)) / denominator


def feature_weighted_cse(
    a: torch.Tensor,
    b: torch.Tensor,
    features: torch.Tensor,
    eps: float = 1e-12,
    *,
    propagation_normalized: bool = False,
) -> torch.Tensor:
    """Feature-weighted CSE for observed (generally anisotropic) signals."""
    numerator = commutator_apply(a, b, features).square().sum()
    if propagation_normalized:
        denominator = (
            matmul(a, features).square().sum() + matmul(b, features).square().sum() + eps
        )
    else:
        denominator = features.square().sum() + eps
    return numerator / denominator


def pairwise_cse(
    shifts: Iterable[torch.Tensor],
    *,
    estimator: str = "hutchinson",
    num_probes: int = 16,
    normalized: bool = False,
    seed: int = 0,
) -> Dict[Pair, float]:
    shifts = list(shifts)
    result: Dict[Pair, float] = {}
    for pair_index, (r, s) in enumerate(combinations(range(len(shifts)), 2)):
        if estimator == "exact":
            energy = exact_cse(shifts[r], shifts[s])
        elif estimator == "hutchinson":
            energy = hutchinson_cse(
                shifts[r], shifts[s], num_probes=num_probes, seed=seed + pair_index
            )
        else:
            raise ValueError("estimator must be 'exact' or 'hutchinson'")
        value = normalized_cse(energy, shifts[r], shifts[s]) if normalized else energy
        result[(r, s)] = float(value.detach().cpu())
    return result
