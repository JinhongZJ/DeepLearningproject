"""Course subset of the existing AdaptiveOrder layer: one hidden layer only.

Selected pairs use (Y+Z)/2 and (Y-Z)/2 with separate learned weights.
Others keep Y. This is equivalent to independent Y/Z weights on selected
pairs; first-order relation terms are shared by full and budget models.
"""
from itertools import combinations
import torch
from torch import nn
from ..graph.operators import matmul, ordered_apply


class BudgetOrderLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_relations, selected_pairs):
        super().__init__()
        self.pairs = list(combinations(range(n_relations), 2))
        chosen = set(selected_pairs)
        if not chosen.issubset(self.pairs) or len(chosen) != len(selected_pairs):
            raise ValueError('Invalid or duplicate relation pairs')
        self.selected = [pair for pair in self.pairs if pair in chosen]
        self.selected_index = {pair: i for i, pair in enumerate(self.selected)}
        self.first_weight = nn.Parameter(torch.empty(n_relations, input_dim, hidden_dim))
        self.symmetric_weight = nn.Parameter(torch.empty(len(self.pairs), input_dim, hidden_dim))
        self.commutator_weight = nn.Parameter(torch.empty(len(self.selected), input_dim, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        for parameter in (self.first_weight, self.symmetric_weight, self.commutator_weight):
            if parameter.numel():
                nn.init.xavier_uniform_(parameter)

    @property
    def ordered_terms(self):
        return len(self.pairs) + len(self.selected)

    def forward(self, x, shifts):
        if len(shifts) != len(self.first_weight):
            raise ValueError('Relation count differs from model configuration')
        out = x.new_zeros((len(x), self.bias.numel()))
        for i, shift in enumerate(shifts):
            out = out + matmul(shift, x) @ self.first_weight[i]
        for i, pair in enumerate(self.pairs):
            r, s = pair
            y = ordered_apply(shifts[r], shifts[s], x)
            if pair in self.selected_index:
                z = ordered_apply(shifts[s], shifts[r], x)
                out = out + (0.5 * (y + z)) @ self.symmetric_weight[i]
                out = out + (0.5 * (y - z)) @ self.commutator_weight[self.selected_index[pair]]
            else:
                out = out + y @ self.symmetric_weight[i]
        return out + self.bias


class BudgetOrderClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes, n_relations, selected_pairs, dropout=0.5):
        super().__init__()
        self.filter = BudgetOrderLayer(input_dim, hidden_dim, n_relations, selected_pairs)
        self.classifier = nn.Linear(hidden_dim, n_classes)
        self.dropout = dropout

    def forward(self, x, shifts):
        hidden = torch.relu(self.filter(x, shifts))
        return self.classifier(torch.dropout(hidden, self.dropout, self.training))


def copy_matched_initialization(model, full_reference):
    """Copy shared weights, mapping selected pair weights to the same full pair."""
    with torch.no_grad():
        for name in ('first_weight', 'symmetric_weight', 'bias'):
            getattr(model.filter, name).copy_(getattr(full_reference.filter, name))
        for i, pair in enumerate(model.filter.selected):
            j = full_reference.filter.selected_index[pair]
            model.filter.commutator_weight[i].copy_(full_reference.filter.commutator_weight[j])
        model.classifier.load_state_dict(full_reference.classifier.state_dict())
