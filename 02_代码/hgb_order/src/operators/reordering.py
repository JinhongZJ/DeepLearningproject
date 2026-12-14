"""Word propagation and Theorem-2 reordering bounds."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from .commutator import dense_commutator
from .sparse import matmul, to_dense_small


Swap = Tuple[int, int]
SwapStep = Tuple[int, int, int]


def word_apply(shifts: Sequence[torch.Tensor], word: Sequence[int], x: torch.Tensor) -> torch.Tensor:
    """Apply T_w=S[r_K]...S[r_1] by visiting the word left-to-right."""
    out = x
    for relation in word:
        out = matmul(shifts[relation], out)
    return out


def word_operator(shifts: Sequence[torch.Tensor], word: Sequence[int]) -> torch.Tensor:
    n = shifts[0].size(0)
    identity = torch.eye(n, dtype=shifts[0].dtype, device=shifts[0].device)
    return word_apply(shifts, word, identity)


def adjacent_swap_steps(source: Sequence[int], target: Sequence[int]) -> List[SwapStep]:
    """Return ``(position,left_label,right_label)`` for a valid swap path."""
    if sorted(source) != sorted(target):
        raise ValueError("source and target must contain the same relation multiset")
    current = list(source)
    swaps: List[SwapStep] = []
    for destination, wanted in enumerate(target):
        position = next(i for i in range(destination, len(current)) if current[i] == wanted)
        while position > destination:
            left, right = current[position - 1], current[position]
            swaps.append((position - 1, left, right))
            current[position - 1], current[position] = right, left
            position -= 1
    assert current == list(target)
    return swaps


def adjacent_swap_sequence(source: Sequence[int], target: Sequence[int]) -> List[Swap]:
    """Construct a valid adjacent-swap label path, including repeated labels."""
    return [(left, right) for _, left, right in adjacent_swap_steps(source, target)]


def transported_commutator_terms(
    shifts: Sequence[torch.Tensor], source: Sequence[int], target: Sequence[int]
) -> List[torch.Tensor]:
    """Terms whose exact sum equals ``T_source - T_target``.

    If the current word contains adjacent labels ``a,b`` from left to right, its
    operator contains ``S_b S_a``. Swapping them therefore contributes the
    transported commutator ``P [S_b,S_a] Q`` to the telescoping difference.
    This routine is for small theorem-validation graphs and returns dense terms.
    """
    n = shifts[0].size(0)
    identity = torch.eye(n, dtype=shifts[0].dtype, device=shifts[0].device)
    current = list(source)
    terms: List[torch.Tensor] = []
    for position, left, right in adjacent_swap_steps(source, target):
        prefix = current[:position]
        suffix = current[position + 2 :]
        q = word_operator(shifts, prefix) if prefix else identity
        p = word_operator(shifts, suffix) if suffix else identity
        commutator = dense_commutator(shifts[right], shifts[left])
        terms.append(p @ commutator @ q)
        current[position], current[position + 1] = current[position + 1], current[position]
    assert current == list(target)
    return terms


def transported_commutator_sum(
    shifts: Sequence[torch.Tensor], source: Sequence[int], target: Sequence[int]
) -> torch.Tensor:
    terms = transported_commutator_terms(shifts, source, target)
    if terms:
        return torch.stack(terms).sum(dim=0)
    n = shifts[0].size(0)
    return torch.zeros((n, n), dtype=shifts[0].dtype, device=shifts[0].device)


def reorder_bound(
    shifts: Sequence[torch.Tensor],
    source: Sequence[int],
    target: Sequence[int],
    *,
    x_norm: float | torch.Tensor = 1.0,
    norm: str = "fro",
) -> torch.Tensor:
    """Bound ||T_w x-T_pi(w)x|| using a constructed adjacent-swap path."""
    total = torch.zeros((), dtype=shifts[0].dtype, device=shifts[0].device)
    for _, a, b in adjacent_swap_steps(source, target):
        commutator = dense_commutator(shifts[a], shifts[b])
        if norm == "fro":
            total = total + torch.linalg.matrix_norm(commutator, ord="fro")
        elif norm == "spectral":
            total = total + torch.linalg.matrix_norm(commutator, ord=2)
        else:
            raise ValueError("norm must be 'fro' or 'spectral'")
    return total * torch.as_tensor(x_norm, dtype=total.dtype, device=total.device)
