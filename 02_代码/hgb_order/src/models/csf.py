"""Sparse second-order commutator spectral filters."""

from __future__ import annotations

import math
import random
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.operators.commutator import anticommutator_apply, commutator_apply, ordered_apply
from src.operators.sparse import matmul


Pair = Tuple[int, int]


def select_pairs(
    scores: Mapping[Pair, float],
    count: int,
    policy: str = "top_cse",
    *,
    seed: int = 0,
) -> List[Pair]:
    pairs = list(scores)
    count = min(max(0, count), len(pairs))
    if policy == "top_cse":
        return sorted(pairs, key=scores.__getitem__, reverse=True)[:count]
    if policy == "bottom_cse":
        return sorted(pairs, key=scores.__getitem__)[:count]
    if policy == "random":
        return random.Random(seed).sample(pairs, count)
    if policy == "all":
        return pairs
    raise ValueError(f"unknown pair policy: {policy}")


class CSFLayer(nn.Module):
    """A memory-conscious CSF layer that never forms S_r S_s.

    ``basis='structured'`` uses symmetric and/or commutator branches.
    ``basis='ordered'`` uses both ordered products and is algebraically equivalent
    to full structured branches when both are enabled.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int,
        *,
        pairs: Sequence[Pair] | None = None,
        symmetric_pairs: Sequence[Pair] | None = None,
        commutator_pairs: Sequence[Pair] | None = None,
        include_first_order: bool = True,
        include_symmetric: bool = True,
        include_commutator: bool = True,
        basis: str = "structured",
        bias: bool = True,
        checkpoint_pairs: bool = False,
    ) -> None:
        super().__init__()
        if basis not in {"structured", "ordered"}:
            raise ValueError("basis must be 'structured' or 'ordered'")
        self.num_relations = num_relations
        all_pairs = list(combinations(range(num_relations), 2))
        self.pairs = list(pairs) if pairs is not None else all_pairs
        self.symmetric_pairs = (
            list(symmetric_pairs) if symmetric_pairs is not None else list(self.pairs)
        )
        self.commutator_pairs = (
            list(commutator_pairs) if commutator_pairs is not None else list(self.pairs)
        )
        self.include_first_order = include_first_order
        self.include_symmetric = include_symmetric
        self.include_commutator = include_commutator
        self.basis = basis
        self.checkpoint_pairs = checkpoint_pairs

        shape = (num_relations, in_channels, out_channels)
        self.first_weight = nn.Parameter(torch.empty(shape)) if include_first_order else None
        pair_shape = (len(self.pairs), in_channels, out_channels)
        if basis == "ordered":
            self.forward_weight = nn.Parameter(torch.empty(pair_shape))
            self.reverse_weight = nn.Parameter(torch.empty(pair_shape))
            self.symmetric_weight = self.commutator_weight = None
        else:
            symmetric_shape = (len(self.symmetric_pairs), in_channels, out_channels)
            commutator_shape = (len(self.commutator_pairs), in_channels, out_channels)
            self.symmetric_weight = nn.Parameter(torch.empty(symmetric_shape)) if include_symmetric else None
            self.commutator_weight = nn.Parameter(torch.empty(commutator_shape)) if include_commutator else None
            self.forward_weight = self.reverse_weight = None
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in (
            self.first_weight,
            self.symmetric_weight,
            self.commutator_weight,
            self.forward_weight,
            self.reverse_weight,
        ):
            if parameter is not None:
                nn.init.xavier_uniform_(parameter)

    def _pair_features(self, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor):
        ab = ordered_apply(a, b, x)
        ba = ordered_apply(b, a, x)
        return ab, ba

    def forward(self, x: torch.Tensor, shifts: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(shifts) != self.num_relations:
            raise ValueError("number of shifts does not match num_relations")
        out = x.new_zeros((x.size(0), self.bias.numel() if self.bias is not None else self._out_channels()))
        if self.first_weight is not None:
            for relation, shift in enumerate(shifts):
                out = out + matmul(shift, x) @ self.first_weight[relation]

        if self.basis == "ordered":
            active_pairs = self.pairs
        else:
            active_pairs = list(dict.fromkeys(self.symmetric_pairs + self.commutator_pairs))
        symmetric_index = {pair: index for index, pair in enumerate(self.symmetric_pairs)}
        commutator_index = {pair: index for index, pair in enumerate(self.commutator_pairs)}
        ordered_index = {pair: index for index, pair in enumerate(self.pairs)}
        for r, s in active_pairs:
            if self.checkpoint_pairs and self.training and x.requires_grad:
                ab, ba = checkpoint(self._pair_features, shifts[r], shifts[s], x, use_reentrant=False)
            else:
                ab, ba = self._pair_features(shifts[r], shifts[s], x)
            if self.basis == "ordered":
                index = ordered_index[(r, s)]
                out = out + ab @ self.forward_weight[index] + ba @ self.reverse_weight[index]
            else:
                if self.symmetric_weight is not None and (r, s) in symmetric_index:
                    out = out + (0.5 * (ab + ba)) @ self.symmetric_weight[symmetric_index[(r, s)]]
                if self.commutator_weight is not None and (r, s) in commutator_index:
                    out = out + (0.5 * (ab - ba)) @ self.commutator_weight[commutator_index[(r, s)]]
        return out + self.bias if self.bias is not None else out

    def _out_channels(self) -> int:
        for parameter in (self.first_weight, self.symmetric_weight, self.commutator_weight,
                          self.forward_weight, self.reverse_weight):
            if parameter is not None:
                return parameter.size(-1)
        raise RuntimeError("layer has no active branch")


class CSFClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        *,
        pairs: Sequence[Pair] | None = None,
        dropout: float = 0.5,
        num_layers: int = 1,
        **layer_kwargs,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.filters = nn.ModuleList()
        for layer_index in range(num_layers):
            self.filters.append(CSFLayer(
                in_channels if layer_index == 0 else hidden_channels,
                hidden_channels,
                num_relations,
                pairs=pairs,
                **layer_kwargs,
            ))
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    @property
    def filter(self) -> CSFLayer:
        """Backwards-compatible access to the first filtering layer."""
        return self.filters[0]

    def forward(self, x: torch.Tensor, shifts: Sequence[torch.Tensor]) -> torch.Tensor:
        hidden = x
        for layer in self.filters:
            hidden = torch.relu(layer(hidden, shifts))
            hidden = torch.dropout(hidden, self.dropout, self.training)
        return self.classifier(hidden)


class AdaptiveOrderLayer(nn.Module):
    """Second-order layer that spends two orders only on selected relation pairs.

    Every unordered pair keeps a symmetric coefficient.  A selected high-CSE
    pair evaluates both ``S_r S_s X`` and ``S_s S_r X`` and also receives a
    commutator coefficient.  An unselected pair evaluates only the canonical
    order ``S_r S_s X`` (where ``r < s``), which approximates its symmetric
    feature.  Thus a layer with ``M`` pairs and ``K`` selected pairs evaluates
    exactly ``M + K`` ordered pair products instead of ``2M``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int,
        *,
        two_order_pairs: Sequence[Pair] | None = None,
        include_first_order: bool = True,
        bias: bool = True,
        checkpoint_pairs: bool = False,
        canonical_order: str = "rs",
        canonical_order_pairs: Sequence[Pair] | None = None,
        schema_order_pairs: Mapping[Pair, Pair] | None = None,
    ) -> None:
        super().__init__()
        if canonical_order not in {"rs", "sr"}:
            raise ValueError("canonical_order must be 'rs' or 'sr'")
        self.num_relations = num_relations
        all_pairs = list(combinations(range(num_relations), 2))
        if schema_order_pairs is None:
            self.schema_order_pairs = {pair: pair for pair in all_pairs}
            self.pairs = all_pairs
        else:
            self.schema_order_pairs = {
                tuple(pair): tuple(order) for pair, order in schema_order_pairs.items()
            }
            invalid_schema = [
                (pair, order) for pair, order in self.schema_order_pairs.items()
                if pair not in all_pairs
                or sorted(order) != sorted(pair)
                or len(order) != 2
            ]
            if invalid_schema:
                raise ValueError(f"invalid schema order mapping: {invalid_schema}")
            self.pairs = [pair for pair in all_pairs if pair in self.schema_order_pairs]
        selected = self.pairs if two_order_pairs is None else list(two_order_pairs)
        if len(set(selected)) != len(selected):
            raise ValueError("two_order_pairs contains duplicates")
        invalid = [pair for pair in selected if pair not in self.pairs]
        if invalid:
            raise ValueError(f"invalid canonical relation pairs: {invalid}")
        selected_set = set(selected)
        self.two_order_pairs = [pair for pair in self.pairs if pair in selected_set]
        self._two_order_index = {
            pair: index for index, pair in enumerate(self.two_order_pairs)
        }
        self.include_first_order = include_first_order
        self.checkpoint_pairs = checkpoint_pairs
        self.canonical_order = canonical_order
        # Optional explicit subset for orientation sensitivity audits.  If it
        # is omitted, preserve the historical behavior: ``rs``/``sr`` applies
        # to every pair.  An explicit empty list therefore means that selected
        # pairs keep the rs orientation while only the requested unselected
        # pairs are reversed.
        self.canonical_order_pairs = (
            set(self.pairs) if canonical_order == "sr" and canonical_order_pairs is None
            else set(canonical_order_pairs or [])
        )

        first_shape = (num_relations, in_channels, out_channels)
        self.first_weight = (
            nn.Parameter(torch.empty(first_shape)) if include_first_order else None
        )
        self.symmetric_weight = nn.Parameter(
            torch.empty(len(self.pairs), in_channels, out_channels)
        )
        self.commutator_weight = nn.Parameter(
            torch.empty(len(self.two_order_pairs), in_channels, out_channels)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    @property
    def ordered_pair_propagations(self) -> int:
        """Number of ordered pair products evaluated in one forward pass."""
        return len(self.pairs) + len(self.two_order_pairs)

    @property
    def pair_sparse_matmuls(self) -> int:
        """Sparse matrix multiplications used by pair products per forward."""
        return 2 * self.ordered_pair_propagations

    def reset_parameters(self) -> None:
        for parameter in (
            self.first_weight,
            self.symmetric_weight,
            self.commutator_weight,
        ):
            if parameter is not None:
                nn.init.xavier_uniform_(parameter)

    def _ordered_feature(
        self, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        return ordered_apply(a, b, x)

    def forward(self, x: torch.Tensor, shifts: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(shifts) != self.num_relations:
            raise ValueError("number of shifts does not match num_relations")
        out_channels = self.symmetric_weight.size(-1)
        out = x.new_zeros((x.size(0), out_channels))
        if self.first_weight is not None:
            for relation, shift in enumerate(shifts):
                out = out + matmul(shift, x) @ self.first_weight[relation]

        for pair_index, (r, s) in enumerate(self.pairs):
            base_order = self.schema_order_pairs[(r, s)]
            requested_order = (
                (base_order[1], base_order[0])
                if (r, s) in self.canonical_order_pairs and base_order == (r, s)
                else base_order
            )
            if self.checkpoint_pairs and self.training and x.requires_grad:
                ab = checkpoint(
                    self._ordered_feature, shifts[requested_order[0]], shifts[requested_order[1]], x,
                    use_reentrant=False,
                )
            else:
                ab = ordered_apply(shifts[requested_order[0]], shifts[requested_order[1]], x)
            if (r, s) in self._two_order_index:
                if self.checkpoint_pairs and self.training and x.requires_grad:
                    ba = checkpoint(
                        self._ordered_feature, shifts[requested_order[1]], shifts[requested_order[0]], x,
                        use_reentrant=False,
                    )
                else:
                    ba = ordered_apply(shifts[requested_order[1]], shifts[requested_order[0]], x)
                out = out + (0.5 * (ab + ba)) @ self.symmetric_weight[pair_index]
                out = out + (0.5 * (ab - ba)) @ self.commutator_weight[
                    self._two_order_index[(r, s)]
                ]
            else:
                out = out + ab @ self.symmetric_weight[pair_index]
        return out + self.bias if self.bias is not None else out


class AdaptiveOrderClassifier(nn.Module):
    """Classifier composed of adaptive one-/two-order filtering layers."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        *,
        two_order_pairs: Sequence[Pair] | None = None,
        dropout: float = 0.5,
        num_layers: int = 1,
        canonical_order: str = "rs",
        canonical_order_pairs: Sequence[Pair] | None = None,
        **layer_kwargs,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.filters = nn.ModuleList([
            AdaptiveOrderLayer(
                in_channels if layer_index == 0 else hidden_channels,
                hidden_channels,
                num_relations,
                two_order_pairs=two_order_pairs,
                canonical_order=canonical_order,
                canonical_order_pairs=canonical_order_pairs,
                **layer_kwargs,
            )
            for layer_index in range(num_layers)
        ])
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    @property
    def filter(self) -> AdaptiveOrderLayer:
        return self.filters[0]

    @property
    def ordered_pair_propagations(self) -> int:
        return sum(layer.ordered_pair_propagations for layer in self.filters)

    @property
    def pair_sparse_matmuls(self) -> int:
        return sum(layer.pair_sparse_matmuls for layer in self.filters)

    def forward(self, x: torch.Tensor, shifts: Sequence[torch.Tensor]) -> torch.Tensor:
        hidden = x
        for layer in self.filters:
            hidden = torch.relu(layer(hidden, shifts))
            hidden = torch.dropout(hidden, self.dropout, self.training)
        return self.classifier(hidden)


class RGCNLayer(nn.Module):
    """Full-batch relational GCN layer on the same normalized shifts as CSF."""

    def __init__(self, in_channels: int, out_channels: int, num_relations: int) -> None:
        super().__init__()
        self.relation_weight = nn.Parameter(torch.empty(num_relations, in_channels, out_channels))
        self.root_weight = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.xavier_uniform_(self.relation_weight)
        nn.init.xavier_uniform_(self.root_weight)

    def forward(self, x: torch.Tensor, shifts: Sequence[torch.Tensor]) -> torch.Tensor:
        out = x @ self.root_weight
        for relation, shift in enumerate(shifts):
            out = out + matmul(shift, x) @ self.relation_weight[relation]
        return out + self.bias


class RGCNClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        *,
        dropout: float = 0.5,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        channels = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.layers = nn.ModuleList([
            RGCNLayer(channels[index], channels[index + 1], num_relations)
            for index in range(num_layers)
        ])
        self.dropout = dropout

    def forward(self, x: torch.Tensor, shifts: Sequence[torch.Tensor]) -> torch.Tensor:
        hidden = x
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, shifts)
            if index + 1 < len(self.layers):
                hidden = torch.relu(hidden)
                hidden = torch.dropout(hidden, self.dropout, self.training)
        return hidden
