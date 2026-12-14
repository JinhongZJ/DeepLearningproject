"""Full-batch HGT baseline on PyG heterogeneous edge dictionaries."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn
from torch_geometric.nn import HGTConv


EdgeType = Tuple[str, str, str]


class HGTClassifier(nn.Module):
    """A compact spatial heterogeneous transformer baseline."""

    def __init__(
        self,
        in_channels: Dict[str, int],
        hidden_channels: int,
        out_channels: int,
        metadata: Tuple[List[str], List[EdgeType]],
        target_node_type: str,
        *,
        heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if hidden_channels % heads:
            raise ValueError("hidden_channels must be divisible by heads")
        self.input_projection = nn.ModuleDict({
            node_type: nn.Linear(channels, hidden_channels)
            for node_type, channels in in_channels.items()
        })
        hidden_dict = {node_type: hidden_channels for node_type in metadata[0]}
        self.convs = nn.ModuleList([
            HGTConv(hidden_dict, hidden_channels, metadata, heads=heads)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.target_node_type = target_node_type
        self.dropout = dropout

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[EdgeType, torch.Tensor],
    ) -> torch.Tensor:
        hidden = {
            node_type: torch.relu(self.input_projection[node_type](features))
            for node_type, features in x_dict.items()
        }
        for conv in self.convs:
            updated = conv(hidden, edge_index_dict)
            hidden = {
                node_type: torch.dropout(
                    torch.relu(updated[node_type]), self.dropout, self.training
                )
                for node_type in hidden
                if updated.get(node_type) is not None
            }
        return self.classifier(hidden[self.target_node_type])
