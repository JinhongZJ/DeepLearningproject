import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split


def random_row_stochastic_shift(n, k, rng):
    rows = np.repeat(np.arange(n), k)
    cols = rng.integers(0, n, size=n * k)
    vals = rng.random(n * k) + 0.1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    rs = np.asarray(A.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    return sp.diags(1.0 / rs) @ A


def make_common_state_toy(cfg, seed):
    rng = np.random.default_rng(seed)
    n = int(cfg["n_nodes"])
    d = int(cfg["feature_dim"])
    R = int(cfg["n_relations"])
    k = int(cfg["neighbors_per_relation"])
    C = int(cfg["n_classes"])

    X = rng.normal(size=(n, d)).astype(np.float32)
    K = [random_row_stochastic_shift(n, k, rng) for _ in range(R)]

    pairs, Y, Z = [], [], []
    for r in range(R):
        for s in range(r + 1, R):
            y_rs = K[r] @ (K[s] @ X)
            z_sr = K[s] @ (K[r] @ X)
            pairs.append((r, s))
            Y.append(np.asarray(y_rs, dtype=np.float32))
            Z.append(np.asarray(z_sr, dtype=np.float32))
    Y = np.stack(Y, axis=0)  # [P,N,d]
    Z = np.stack(Z, axis=0)
    P = Y.shape[0]

    # Mechanism-oriented target: different order responses receive genuinely
    # different task weights. This is a smoke test, not publication evidence.
    Wy = rng.normal(size=(P, d, C)).astype(np.float32)
    Wz = (-0.7 * Wy + 0.7 * rng.normal(size=(P, d, C))).astype(np.float32)
    logits = np.zeros((n, C), dtype=np.float32)
    for i in range(P):
        logits += Y[i] @ Wy[i] + Z[i] @ Wz[i]
    logits += float(cfg["noise_std"]) * rng.normal(size=logits.shape).astype(np.float32)
    labels = logits.argmax(axis=1).astype(np.int64)

    idx = np.arange(n)
    test_frac = float(cfg["test_frac"])
    val_frac = float(cfg["val_frac"])
    train_frac = float(cfg["train_frac"])
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1")
    trainval, test = train_test_split(
        idx, test_size=test_frac, stratify=labels, random_state=seed
    )
    val_within_trainval = val_frac / (train_frac + val_frac)
    train, val = train_test_split(
        trainval,
        test_size=val_within_trainval,
        stratify=labels[trainval],
        random_state=seed,
    )
    return {
        "Y": Y,
        "Z": Z,
        "labels": labels,
        "train_idx": train.astype(np.int64),
        "val_idx": val.astype(np.int64),
        "test_idx": test.astype(np.int64),
        "pairs": np.asarray(pairs, dtype=np.int64),
    }


def save_npz(path, data):
    np.savez_compressed(
        path,
        Y=data["Y"], Z=data["Z"], y=data["labels"],
        train_idx=data["train_idx"], val_idx=data["val_idx"], test_idx=data["test_idx"],
        pairs=data.get("pairs", np.empty((0, 2), dtype=np.int64)),
    )


def load_response_npz(path):
    z = np.load(path, allow_pickle=False)
    required = ["Y", "Z", "y", "train_idx", "val_idx", "test_idx"]
    miss = [k for k in required if k not in z]
    if miss:
        raise ValueError(f"NPZ missing keys: {miss}")
    Y, Z = z["Y"], z["Z"]
    if Y.shape != Z.shape or Y.ndim != 3:
        raise ValueError("Y and Z must both have shape [n_pairs, n_nodes, feature_dim]")
    return {
        "Y": Y.astype(np.float32),
        "Z": Z.astype(np.float32),
        "labels": z["y"].astype(np.int64),
        "train_idx": z["train_idx"].astype(np.int64),
        "val_idx": z["val_idx"].astype(np.int64),
        "test_idx": z["test_idx"].astype(np.int64),
        "pairs": z["pairs"] if "pairs" in z else None,
    }
