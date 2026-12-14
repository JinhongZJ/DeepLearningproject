"""Sparse-safe linear algebra helpers."""

from __future__ import annotations

import torch


def is_sparse(tensor: torch.Tensor) -> bool:
    return tensor.layout != torch.strided


def matmul(shift: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """Apply a 2-D shift to dense features without materializing products."""
    if features.layout != torch.strided:
        raise TypeError("features must be dense")
    if shift.layout == torch.strided:
        return shift @ features
    return torch.sparse.mm(shift, features)


def frobenius_sq(shift: torch.Tensor) -> torch.Tensor:
    if shift.layout == torch.strided:
        return shift.square().sum()
    return shift.coalesce().values().square().sum()


def to_dense_small(shift: torch.Tensor, max_n: int = 4096) -> torch.Tensor:
    if shift.size(0) > max_n or shift.size(1) > max_n:
        raise ValueError(f"dense conversion is restricted to matrices no larger than {max_n}")
    return shift if shift.layout == torch.strided else shift.to_dense()


def spectral_normalize(shift: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Exactly rescale a small shift to spectral norm <= 1."""
    dense = to_dense_small(shift)
    norm = torch.linalg.matrix_norm(dense, ord=2)
    scale = norm.clamp_min(torch.as_tensor(eps, dtype=norm.dtype, device=norm.device))
    if float(norm) <= 1.0:
        return shift
    return shift / scale

