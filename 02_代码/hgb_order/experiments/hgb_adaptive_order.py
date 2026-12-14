"""Evaluate CSE-guided adaptive one-/two-order processing on HGB datasets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import pandas as pd
import torch

from src.data.hgb import load_hgb
from src.models import AdaptiveOrderClassifier, select_pairs
from src.operators.commutator import (
    feature_weighted_cse,
    normalized_cse,
    pairwise_cse,
)
from src.train import train_full_batch
from src.utils import environment_metadata, save_json, seed_everything


def _copy_matched_initialization(
    model: AdaptiveOrderClassifier,
    reference: AdaptiveOrderClassifier,
) -> None:
    """Copy each retained parameter from a full model with the requested seed."""
    with torch.no_grad():
        for layer, reference_layer in zip(model.filters, reference.filters):
            if layer.first_weight is not None:
                layer.first_weight.copy_(reference_layer.first_weight)
            layer.symmetric_weight.copy_(reference_layer.symmetric_weight)
            if layer.bias is not None:
                layer.bias.copy_(reference_layer.bias)
            reference_index = {
                pair: index for index, pair in enumerate(reference_layer.two_order_pairs)
            }
            for index, pair in enumerate(layer.two_order_pairs):
                layer.commutator_weight[index].copy_(
                    reference_layer.commutator_weight[reference_index[pair]]
                )
        model.classifier.load_state_dict(reference.classifier.state_dict())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ACM", "DBLP", "IMDB"], default="ACM")
    parser.add_argument("--data-root", type=Path, default=Path("data/HGB"))
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument(
        "--budget-values", type=int, nargs="+", default=None,
        help="explicit integer pair budgets; may include K=0",
    )
    parser.add_argument("--budget-fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--include-raw", action="store_true",
                        help="also evaluate top normalized raw-CSE pairs")
    parser.add_argument("--cse-probes", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0, help="fixed model/training seed")
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--validation-only", action="store_true",
        help="never evaluate the test mask; write validation metrics for budget selection",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f"results/{args.dataset.lower()}_adaptive_order")
    if args.budget_values is None and any(
        fraction <= 0 or fraction > 1 for fraction in args.budget_fractions
    ):
        raise ValueError("budget fractions must lie in (0, 1]")

    seed_everything(args.seed)
    features, shifts, labels, train_mask, val_mask, test_mask, metadata = load_hgb(
        args.dataset, args.data_root, feature_dim=args.feature_dim, seed=args.data_seed
    )
    all_pairs = list(combinations(range(len(shifts)), 2))
    pair_count = len(all_pairs)
    if args.budget_values is not None:
        if any(value < 0 or value > pair_count for value in args.budget_values):
            raise ValueError(f"budget values must lie in [0, {pair_count}]")
        budgets = sorted(set(args.budget_values))
    else:
        budgets = sorted({min(pair_count, max(1, round(fraction * pair_count)))
                          for fraction in args.budget_fractions})
    fw_scores = {
        pair: float(feature_weighted_cse(shifts[pair[0]], shifts[pair[1]], features))
        for pair in all_pairs
    }
    raw_scores = {}
    if args.include_raw:
        raw_energies = pairwise_cse(
            shifts, estimator="hutchinson", num_probes=args.cse_probes,
            seed=args.data_seed,
        )
        raw_scores = {
            pair: float(normalized_cse(
                torch.as_tensor(energy), shifts[pair[0]], shifts[pair[1]]
            ))
            for pair, energy in raw_energies.items()
        }

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"relation_a": r, "relation_b": s, "fw_cse": fw_scores[(r, s)],
         "normalized_raw_cse": raw_scores.get((r, s), float("nan"))}
        for r, s in all_pairs
    ]).to_csv(args.output / "pair_scores.csv", index=False)

    specifications = []
    for budget in budgets:
        if budget == pair_count:
            specifications.append(("full", budget, 0, all_pairs))
        else:
            specifications.append((
                "top_fw", budget, 0, select_pairs(fw_scores, budget, "top_cse")
            ))
            if args.include_raw:
                specifications.append((
                    "top_raw", budget, 0,
                    select_pairs(raw_scores, budget, "top_cse"),
                ))
            specifications.extend([
                (
                    "random", budget, repeat,
                    select_pairs(fw_scores, budget, "random", seed=repeat),
                )
                for repeat in range(args.random_repeats)
            ])

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    features, labels = features.to(device), labels.to(device)
    shifts = [shift.to(device) for shift in shifts]
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    if not args.validation_only:
        test_mask = test_mask.to(device)
    classes = labels.size(1) if labels.ndim > 1 else int(labels[labels >= 0].max().item() + 1)

    # This reference makes every shared parameter bitwise identical across
    # budgets and preserves the conventional meaning of ``--seed`` for full.
    seed_everything(args.seed)
    reference_model = AdaptiveOrderClassifier(
        features.size(1), args.hidden_dim, classes, len(shifts),
        two_order_pairs=all_pairs, dropout=args.dropout,
        num_layers=args.num_layers,
    )

    rows = []
    full_ordered_products = 2 * pair_count * args.num_layers
    for run_index, (strategy, budget, repeat, selected) in enumerate(specifications):
        seed_everything(args.seed)
        model = AdaptiveOrderClassifier(
            features.size(1), args.hidden_dim, classes, len(shifts),
            two_order_pairs=selected, dropout=args.dropout,
            num_layers=args.num_layers,
        )
        _copy_matched_initialization(model, reference_model)
        model = model.to(device)
        # Reset training/dropout RNG after budget-dependent parameter allocation.
        seed_everything(args.seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_start = time.perf_counter()
        metrics = train_full_batch(
            model, features, shifts, labels, train_mask, val_mask,
            None if args.validation_only else test_mask,
            lr=args.lr, max_epochs=args.max_epochs, patience=args.patience,
            evaluate_test=not args.validation_only,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_seconds = time.perf_counter() - wall_start
        ordered_products = model.ordered_pair_propagations
        pair_sparse_matmuls = model.pair_sparse_matmuls
        forward_calls = 2 * int(metrics["epochs"]) + 1
        row = {
            "strategy": strategy,
            "budget": budget,
            "pair_fraction": budget / pair_count,
            "repeat": repeat,
            "training_seed": args.seed,
            "data_seed": args.data_seed,
            "selected_pairs": json.dumps(selected),
            "ordered_products_per_forward": ordered_products,
            "full_ordered_products_per_forward": full_ordered_products,
            "ordered_product_ratio": ordered_products / full_ordered_products,
            "theoretical_pair_reduction": 1.0 - ordered_products / full_ordered_products,
            "pair_sparse_matmuls_per_forward": pair_sparse_matmuls,
            "total_sparse_matmuls_per_forward": (
                pair_sparse_matmuls + len(shifts) * args.num_layers
            ),
            "observed_forward_calls": forward_calls,
            "observed_ordered_products": forward_calls * ordered_products,
            "wall_seconds": wall_seconds,
            "test_evaluation": not args.validation_only,
            "macro_f1": metrics.get("macro_f1", float("nan")),
            "micro_f1": metrics.get("micro_f1", float("nan")),
            "accuracy": metrics.get("accuracy", float("nan")),
            **metrics,
        }
        rows.append(row)
        run_dir = args.output / "runs" / f"{strategy}_k{budget}_repeat{repeat}"
        run_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(run_dir / "metrics.csv", index=False)
        save_json({
            "config": vars(args) | {
                "output": str(args.output), "data_root": str(args.data_root)
            },
            "strategy": strategy,
            "budget": budget,
            "repeat": repeat,
            "selected_pairs": selected,
            "metrics": row,
            "dataset": metadata,
            "environment": environment_metadata(),
        }, run_dir / "result.json")
        print(
            f"[{run_index + 1}/{len(specifications)}] {strategy} K={budget}/{pair_count} "
            f"orders={ordered_products}/{full_ordered_products} "
            f"val_macro_f1={metrics['best_val_macro_f1']:.4f} "
            + (f"test_macro_f1={metrics['macro_f1']:.4f} "
               if "macro_f1" in metrics else "")
            + f"sec/epoch={metrics['seconds_per_epoch']:.4f}",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    full_seconds_per_epoch = float(
        frame.loc[frame.strategy == "full", "seconds_per_epoch"].mean()
    )
    frame["measured_epoch_reduction_vs_full"] = (
        1.0 - frame.seconds_per_epoch / full_seconds_per_epoch
    )
    frame.to_csv(args.output / ("validation_runs.csv" if args.validation_only else "runs.csv"), index=False)
    aggregate = frame.groupby(
        ["strategy", "budget", "pair_fraction", "ordered_products_per_forward",
         "ordered_product_ratio", "theoretical_pair_reduction"],
        as_index=False,
    ).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        micro_f1_mean=("micro_f1", "mean"),
        seconds_per_epoch_mean=("seconds_per_epoch", "mean"),
        wall_seconds_mean=("wall_seconds", "mean"),
        measured_epoch_reduction_vs_full_mean=("measured_epoch_reduction_vs_full", "mean"),
        peak_vram_gb_mean=("peak_vram_gb", "mean"),
        runs=("best_val_macro_f1", "count"),
    )
    aggregate.to_csv(
        args.output / ("validation_aggregate.csv" if args.validation_only else "aggregate.csv"),
        index=False,
    )
    save_json({
        "config": vars(args) | {
            "output": str(args.output), "data_root": str(args.data_root)
        },
        "dataset": metadata,
        "environment": environment_metadata(),
        "pair_count": pair_count,
        "budgets": budgets,
        "validation_only": args.validation_only,
        "test_evaluation": not args.validation_only,
    }, args.output / "metadata.json")
    if not args.validation_only:
        subprocess.run([
            sys.executable, "-m", "experiments.plot_results", "adaptive",
            str(args.output / "runs.csv"),
        ], check=True)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
