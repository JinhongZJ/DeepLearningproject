"""Compact deterministic full-batch trainer for HGB-scale experiments."""

from __future__ import annotations

import copy
import time
from typing import Dict, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    if labels.ndim > 1:
        prediction = (logits > 0).detach().cpu().numpy().astype(np.int64)
        target = labels.detach().cpu().numpy().astype(np.int64)
    else:
        prediction = logits.argmax(dim=-1).detach().cpu().numpy()
        target = labels.detach().cpu().numpy()
    return {
        "accuracy": float(accuracy_score(target, prediction)),
        "macro_f1": float(f1_score(target, prediction, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(target, prediction, average="micro", zero_division=0)),
    }


def train_full_batch(
    model: torch.nn.Module,
    x: torch.Tensor | Mapping[str, torch.Tensor],
    shifts: Sequence[torch.Tensor] | Mapping,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor | None,
    *,
    lr: float = 5e-3,
    weight_decay: float = 5e-4,
    max_epochs: int = 300,
    patience: int = 30,
    min_epochs: int = 0,
    evaluate_test: bool = True,
) -> Dict[str, float]:
    if min_epochs < 0 or min_epochs > max_epochs:
        raise ValueError("min_epochs must lie between 0 and max_epochs")
    reference = x if isinstance(x, torch.Tensor) else next(iter(x.values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if labels.ndim > 1:
        positive = labels[train_mask].sum(dim=0)
        negative = train_mask.sum() - positive
        pos_weight = negative / positive.clamp_min(1.0)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    best_score, best_state, stale = -float("inf"), None, 0
    epoch_times = []
    if reference.is_cuda:
        torch.cuda.reset_peak_memory_stats(reference.device)
    for epoch in range(max_epochs):
        start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, shifts)
        loss = criterion(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()
        if reference.is_cuda:
            torch.cuda.synchronize(reference.device)
        epoch_times.append(time.perf_counter() - start)

        model.eval()
        with torch.no_grad():
            val = classification_metrics(model(x, shifts)[val_mask], labels[val_mask])["macro_f1"]
        if val > best_score + 1e-12:
            best_score, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience and epoch + 1 >= min_epochs:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    metrics: Dict[str, float] = {}
    if evaluate_test:
        if test_mask is None:
            raise ValueError("test_mask is required when evaluate_test=True")
        model.eval()
        with torch.no_grad():
            metrics = classification_metrics(model(x, shifts)[test_mask], labels[test_mask])
    metrics.update({
        "best_val_macro_f1": best_score,
        "epochs": epoch + 1,
        "seconds_per_epoch": float(np.mean(epoch_times)),
        "peak_vram_gb": (
            float(torch.cuda.max_memory_allocated(reference.device) / 1024**3)
            if reference.is_cuda else 0.0
        ),
    })
    return metrics
