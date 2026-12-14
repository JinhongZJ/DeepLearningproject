"""Macro/Micro-F1 for multiclass or multilabel tasks and five-seed summaries."""
from __future__ import annotations
from typing import Dict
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
def summarize(rows):
    names = sorted(set(r["model"] for r in rows))
    out = {}
    for name in names:
        v = np.array([r["test_macro_f1"] for r in rows if r["model"] == name])
        out[name] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v)>1 else 0.0, "n": int(len(v))}
    return out
