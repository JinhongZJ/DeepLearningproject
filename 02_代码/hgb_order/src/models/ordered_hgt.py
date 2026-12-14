"""An ordered-pair adapter built from the published PyG HGTConv backbone.

This is intentionally a small feasibility adapter, not a replacement for the
vanilla HGT baseline.  Each directed edge type is exposed as an operator S_r;
ordered pairs compose these operators and the selected support controls whether
the reverse composition is evaluated.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
from torch_geometric.nn import HGTConv


EdgeType = Tuple[str, str, str]
Pair = Tuple[int, int]


class OrderedHGTClassifier(nn.Module):
    """HGTConv-backed classifier with an explicit ordered-pair interface."""

    def __init__(
        self,
        in_channels: Dict[str, int],
        hidden_channels: int,
        out_channels: int,
        metadata: Tuple[List[str], List[EdgeType]],
        edge_types: Sequence[EdgeType],
        target_node_type: str,
        *,
        heads: int = 2,
        selected_pairs: Sequence[Pair] | None = None,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if hidden_channels % heads:
            raise ValueError("hidden_channels must be divisible by heads")
        self.target_node_type = target_node_type
        self.edge_types = list(edge_types)
        self.pairs = list(combinations(range(len(self.edge_types)), 2))
        selected = set(selected_pairs or [])
        if not selected.issubset(set(self.pairs)):
            raise ValueError("selected_pairs must be unordered relation-index pairs")
        self.selected_pairs = [pair for pair in self.pairs if pair in selected]
        self.selected_set = set(self.selected_pairs)
        self.input_projection = nn.ModuleDict({
            node_type: nn.Linear(channels, hidden_channels)
            for node_type, channels in in_channels.items()
        })
        hidden_dict = {node_type: hidden_channels for node_type in metadata[0]}
        self.conv = HGTConv(hidden_dict, hidden_channels, metadata, heads=heads)
        self.first_weight = nn.Parameter(torch.empty(len(self.edge_types), hidden_channels, out_channels))
        self.symmetric_weight = nn.Parameter(torch.empty(len(self.pairs), hidden_channels, out_channels))
        self.commutator_weight = nn.Parameter(torch.empty(len(self.selected_pairs), hidden_channels, out_channels))
        self.classifier_bias = nn.Parameter(torch.zeros(out_channels))
        self.dropout = dropout
        self._selected_index = {pair: index for index, pair in enumerate(self.selected_pairs)}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.input_projection.values():
            layer.reset_parameters()
        nn.init.xavier_uniform_(self.first_weight)
        nn.init.xavier_uniform_(self.symmetric_weight)
        if self.commutator_weight.numel():
            nn.init.xavier_uniform_(self.commutator_weight)
        nn.init.zeros_(self.classifier_bias)

    @property
    def ordered_pair_propagations(self) -> int:
        return len(self.edge_types) + len(self.pairs) + len(self.selected_pairs)

    def _apply_relation(
        self,
        state: Dict[str, torch.Tensor],
        relation_index: int,
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        edge_type = self.edge_types[relation_index]
        updated_raw = self.conv(state, {edge_type: edge_index_dict[edge_type]})
        updated = dict(state)
        target_type = edge_type[2]
        if updated_raw.get(target_type) is not None:
            updated[target_type] = torch.relu(updated_raw[target_type])
        return updated

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> torch.Tensor:
        state = {
            node_type: torch.relu(self.input_projection[node_type](features))
            for node_type, features in x_dict.items()
        }
        first = [self._apply_relation(state, r, edge_index_dict) for r in range(len(self.edge_types))]
        output = self.classifier_bias.expand(state[self.target_node_type].size(0), -1)
        for r, branch in enumerate(first):
            output = output + branch[self.target_node_type] @ self.first_weight[r]
        for pair_index, (r, s) in enumerate(self.pairs):
            rs = self._apply_relation(first[r], s, edge_index_dict)[self.target_node_type]
            if (r, s) in self.selected_set:
                sr = self._apply_relation(first[s], r, edge_index_dict)[self.target_node_type]
                output = output + 0.5 * (rs + sr) @ self.symmetric_weight[pair_index]
                comm_index = self._selected_index[(r, s)]
                output = output + 0.5 * (rs - sr) @ self.commutator_weight[comm_index]
            else:
                output = output + rs @ self.symmetric_weight[pair_index]
        return torch.dropout(output, self.dropout, self.training)
