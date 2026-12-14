import argparse, csv, json, os
import numpy as np
import matplotlib.pyplot as plt
from src.data import make_common_state_toy, save_npz
from src.geometry import pair_geometry
from src.experiment import run_architecture_suite


def write_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def summarize(rows):
    names = sorted(set(r["model"] for r in rows))
    out = {}
    for name in names:
        v = np.array([r["test_macro_f1"] for r in rows if r["model"] == name])
        out[name] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v)>1 else 0.0, "n": int(len(v))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/toy.json")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    all_rows, all_geom = [], []
    for seed in cfg["seeds"]:
        data = make_common_state_toy(cfg, int(seed))
        if seed == cfg["seeds"][0]:
            save_npz(os.path.join(args.out, "toy_example_responses.npz"), data)
        for g in pair_geometry(data["Y"], data["Z"]):
            all_geom.append({"seed": seed, **g})
        all_rows.extend(run_architecture_suite(data, cfg, int(seed)))
        print(f"finished seed={seed}")
    write_csv(os.path.join(args.out, "toy_results.csv"), all_rows)
    write_csv(os.path.join(args.out, "toy_geometry.csv"), all_geom)
    summary = summarize(all_rows)
    with open(os.path.join(args.out, "toy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    names = list(summary)
    means = [summary[n]["mean"] for n in names]
    stds = [summary[n]["std"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(np.arange(len(names)), means, yerr=stds, capsize=3)
    ax.set_xticks(np.arange(len(names)), names, rotation=28, ha="right")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("Toy feasibility: preserve order before learned compression")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "toy_macro_f1.png"), dpi=180)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()
