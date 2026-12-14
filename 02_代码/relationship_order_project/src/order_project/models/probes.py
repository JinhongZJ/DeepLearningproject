import torch
from torch import nn


class LinearProbe(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.classifier = nn.Linear(in_dim, n_classes)
    def forward(self, x):
        return self.classifier(x)


class STCProbe(nn.Module):
    """Separate-Then-Compress: learned linear bottleneck then classifier."""
    def __init__(self, in_dim, bottleneck_dim, n_classes):
        super().__init__()
        self.compress = nn.Linear(in_dim, bottleneck_dim, bias=False)
        self.classifier = nn.Linear(bottleneck_dim, n_classes)
    def forward(self, x):
        return self.classifier(self.compress(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
