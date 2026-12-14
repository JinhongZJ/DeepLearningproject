"""Relation matrices use S[destination,source]; the rightmost shift acts first."""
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
def ordered_apply(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply ABx; B is therefore applied first."""
    return matmul(a, matmul(b, x))

def commutator_apply(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return ordered_apply(a, b, x) - ordered_apply(b, a, x)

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
