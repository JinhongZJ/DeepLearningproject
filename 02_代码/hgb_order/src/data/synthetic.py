"""Synthetic relation-shift generators used by tests and experiments."""

from __future__ import annotations

from typing import List, Tuple

import torch


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    # CUDA generators are necessary when tensors are sampled directly on CUDA.
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator


def row_normalize(shift: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Row-normalize a dense or COO sparse nonnegative shift."""
    if shift.layout == torch.strided:
        degree = shift.sum(dim=1, keepdim=True)
        return shift / degree.clamp_min(eps)
    shift = shift.coalesce()
    indices, values = shift.indices(), shift.values()
    degree = torch.zeros(shift.size(0), dtype=values.dtype, device=values.device)
    degree.scatter_add_(0, indices[0], values)
    values = values / degree[indices[0]].clamp_min(eps)
    return torch.sparse_coo_tensor(indices, values, shift.shape, device=shift.device).coalesce()


def random_graph_shift(
    n: int,
    density: float = 0.08,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    self_loops: bool = True,
    symmetric: bool = False,
) -> torch.Tensor:
    """Generate a sparse, row-normalized graph shift without dense adjacency."""
    device = torch.device(device)
    generator = _make_generator(seed, device)
    count = max(n, int(round(density * n * n)))
    row = torch.randint(n, (count,), generator=generator, device=device)
    col = torch.randint(n, (count,), generator=generator, device=device)
    if symmetric:
        row, col = torch.cat((row, col)), torch.cat((col, row))
    if self_loops:
        diagonal = torch.arange(n, device=device)
        row, col = torch.cat((row, diagonal)), torch.cat((col, diagonal))
    indices = torch.stack((row, col))
    values = torch.ones(indices.size(1), dtype=dtype, device=device)
    shift = torch.sparse_coo_tensor(indices, values, (n, n), device=device).coalesce()
    # Duplicate sampled edges should not change their graph weight.
    shift = torch.sparse_coo_tensor(
        shift.indices(), torch.ones_like(shift.values()), shift.shape, device=device
    ).coalesce()
    return row_normalize(shift)


def random_relation_shifts(
    n: int,
    relations: int,
    density: float = 0.08,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> List[torch.Tensor]:
    return [
        random_graph_shift(n, density, seed=seed + 104729 * r, dtype=dtype, device=device)
        for r in range(relations)
    ]


def controlled_pair(
    n: int,
    alpha: float,
    density: float = 0.08,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return A, B_alpha, B_tilde with [A,B_alpha]=alpha[A,B_tilde]."""
    a = random_graph_shift(n, density, seed=seed, dtype=dtype, device=device)
    b_tilde = random_graph_shift(n, density, seed=seed + 1, dtype=dtype, device=device)
    b_alpha = ((1.0 - alpha) * a + alpha * b_tilde).coalesce()
    return a, b_alpha, b_tilde

