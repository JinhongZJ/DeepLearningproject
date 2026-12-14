"""Sparse HGB node classification with CSE pair-budget policies."""

from __future__ import annotations

import argparse
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
import torch

from src.data.hgb import load_hgb
from src.models.csf import CSFClassifier, RGCNClassifier, select_pairs
from src.operators.commutator import feature_weighted_cse, normalized_cse, pairwise_cse
from src.train import train_full_batch
from src.utils import environment_metadata, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ACM", "DBLP", "IMDB", "Freebase"], default="ACM")
    parser.add_argument("--data-root", type=Path, default=Path("data/HGB"))
    parser.add_argument("--output", type=Path, default=Path("results/hgb"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", choices=["csf", "rgcn"], default="csf")
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--layers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pair-policy", choices=["top_cse", "bottom_cse", "random", "all"], default="top_cse")
    parser.add_argument("--pair-score", choices=["raw", "fw"], default="raw")
    parser.add_argument("--pair-fraction", type=float, default=0.5)
    parser.add_argument("--cse-probes", type=int, default=16)
    parser.add_argument("--basis", choices=["structured", "ordered"], default="structured")
    parser.add_argument("--no-first-order", action="store_true")
    parser.add_argument("--no-symmetric", action="store_true")
    parser.add_argument("--no-commutator", action="store_true")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)
    features, shifts, labels, train_mask, val_mask, test_mask, metadata = load_hgb(
        args.dataset, args.data_root, feature_dim=args.feature_dim, seed=args.data_seed
    )
    all_pairs = list(combinations(range(len(shifts)), 2))
    raw_energies = pairwise_cse(
        shifts, estimator="hutchinson", num_probes=args.cse_probes,
        normalized=False, seed=args.seed,
    ) if args.model == "csf" else {}
    raw_scores = {
        pair: float(normalized_cse(torch.as_tensor(energy), shifts[pair[0]], shifts[pair[1]]))
        for pair, energy in raw_energies.items()
    }
    fw_scores = {
        pair: float(feature_weighted_cse(shifts[pair[0]], shifts[pair[1]], features))
        for pair in all_pairs
    } if args.model == "csf" else {}
    ranking_scores = raw_scores if args.pair_score == "raw" else fw_scores
    pair_count = round(args.pair_fraction * len(ranking_scores))
    pairs = select_pairs(ranking_scores, pair_count, args.pair_policy, seed=args.seed)
    device = torch.device(args.device)
    features, labels = features.to(device), labels.to(device)
    shifts = [shift.to(device) for shift in shifts]
    train_mask, val_mask, test_mask = train_mask.to(device), val_mask.to(device), test_mask.to(device)
    classes = labels.size(1) if labels.ndim > 1 else int(labels[labels >= 0].max().item() + 1)
    if args.model == "rgcn":
        model = RGCNClassifier(
            features.size(1), args.hidden_dim, classes, len(shifts),
            dropout=args.dropout, num_layers=args.layers,
        ).to(device)
    else:
        layer_options = {
            "basis": args.basis,
            "include_first_order": not args.no_first_order,
            "include_symmetric": not args.no_symmetric,
            "include_commutator": not args.no_commutator,
        }
        if args.basis == "structured":
            layer_options.update({"symmetric_pairs": all_pairs, "commutator_pairs": pairs})
            ordered_pairs = None
        else:
            ordered_pairs = pairs
        model = CSFClassifier(
            features.size(1), args.hidden_dim, classes, len(shifts), pairs=ordered_pairs,
            dropout=args.dropout, num_layers=args.layers, **layer_options,
        ).to(device)
    metrics = train_full_batch(
        model, features, shifts, labels, train_mask, val_mask, test_mask,
        lr=args.lr, weight_decay=args.weight_decay,
        max_epochs=args.max_epochs, patience=args.patience,
    )
    branch_tag = (
        f"f{int(not args.no_first_order)}s{int(not args.no_symmetric)}c{int(not args.no_commutator)}"
    )
    if args.model == "rgcn":
        run_name = f"rgcn_l{args.layers}_h{args.hidden_dim}_seed{args.seed}"
    else:
        run_name = (
            f"{args.basis}_{branch_tag}_l{args.layers}_h{args.hidden_dim}_"
            f"{args.pair_policy}_{args.pair_score}_{args.pair_fraction:g}_seed{args.seed}"
        )
    run_dir = args.output / args.dataset.lower() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "csf":
        pair_csv = run_dir / "pair_cse.csv"
        pd.DataFrame([
            {"relation_a": r, "relation_b": s, "raw_cse_energy": raw_energies[(r, s)],
             "normalized_cse": raw_scores[(r, s)], "fw_cse": fw_scores[(r, s)],
             "selected": (r, s) in pairs, "ranking_score": args.pair_score}
            for r, s in all_pairs
        ]).to_csv(pair_csv, index=False)
        subprocess.run(
            [sys.executable, "-m", "experiments.plot_results", "cse", str(pair_csv)], check=True
        )
    result = {
        "metrics": metrics, "dataset": metadata, "selected_pairs": pairs,
        "pair_count": len(pairs), "pair_fraction": args.pair_fraction,
        "selection_scope": (
            "none" if args.model == "rgcn" else
            "commutator branch only" if args.basis == "structured" else "ordered pairs"
        ),
        "arguments": vars(args) | {"data_root": str(args.data_root), "output": str(args.output)},
        "environment": environment_metadata(),
    }
    save_json(result, run_dir / "result.json")
    print(pd.DataFrame([metrics]).to_string(index=False))


if __name__ == "__main__":
    main()
