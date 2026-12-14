import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Validate a real ordered-response NPZ before the STC smoke test.")
    ap.add_argument("npz")
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=False)
    required = ["Y", "Z", "y", "train_idx", "val_idx", "test_idx"]
    missing = [k for k in required if k not in z]
    if missing:
        raise SystemExit(f"FAIL: missing keys {missing}")
    Y, Z, y = z["Y"], z["Z"], z["y"]
    if Y.ndim != 3 or Z.shape != Y.shape:
        raise SystemExit(f"FAIL: Y/Z must have identical [P,N,d] shape, got {Y.shape} and {Z.shape}")
    P, N, d = Y.shape
    if y.shape[0] != N:
        raise SystemExit(f"FAIL: y has {y.shape[0]} rows but Y/Z have N={N}")
    all_idx=[]
    for key in ["train_idx","val_idx","test_idx"]:
        idx=np.asarray(z[key])
        if idx.ndim != 1:
            raise SystemExit(f"FAIL: {key} must be 1-D")
        if len(idx) and (idx.min() < 0 or idx.max() >= N):
            raise SystemExit(f"FAIL: {key} contains out-of-range indices")
        all_idx.append(idx)
    sets=[set(map(int,a.tolist())) for a in all_idx]
    if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:
        raise SystemExit("FAIL: train/val/test splits overlap")
    print("PASS")
    print(f"pairs={P}, nodes={N}, feature_dim={d}, classes={len(np.unique(y))}")
    print(f"train={len(all_idx[0])}, val={len(all_idx[1])}, test={len(all_idx[2])}")
    print(f"Y finite={np.isfinite(Y).all()}, Z finite={np.isfinite(Z).all()}")

if __name__ == "__main__":
    main()
