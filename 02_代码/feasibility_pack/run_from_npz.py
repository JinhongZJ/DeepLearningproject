import argparse, csv, json, os
import numpy as np
from src.data import load_response_npz
from src.geometry import pair_geometry
from src.experiment import run_architecture_suite


def write_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description="Run the feasibility architecture suite on precomputed ordered responses.")
    ap.add_argument("npz", help="NPZ with Y,Z,y,train_idx,val_idx,test_idx")
    ap.add_argument("--config", default="configs/toy.json")
    ap.add_argument("--out", default="outputs/real_npz")
    ap.add_argument("--seed", type=int, default=0)
    args=ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    cfg=json.load(open(args.config,"r",encoding="utf-8"))
    data=load_response_npz(args.npz)
    rows=run_architecture_suite(data,cfg,args.seed)
    geom=pair_geometry(data["Y"],data["Z"])
    write_csv(os.path.join(args.out,"architecture_results.csv"),rows)
    write_csv(os.path.join(args.out,"pair_geometry.csv"),geom)
    print("Wrote",args.out)
    for r in rows:
        print(f"{r['model']:22s} test_macro_f1={r['test_macro_f1']:.4f} params={r['trainable_params']}")

if __name__=="__main__": main()
