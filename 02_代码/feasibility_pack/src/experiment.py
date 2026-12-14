import zlib
import numpy as np
from .models import LinearProbe, STCProbe, count_params
from .train import fit_model, seed_everything


def flatten_pairs(A):
    # [P,N,d] -> [N,P*d]
    return A.transpose(1, 0, 2).reshape(A.shape[1], -1)


def make_features(data, seed):
    Y, Z = data["Y"], data["Z"]
    yflat, zflat = flatten_pairs(Y), flatten_pairs(Z)
    additive = flatten_pairs(Y + Z)
    nested = np.concatenate([yflat, zflat], axis=1)
    dup_canonical = np.concatenate([yflat, yflat], axis=1)
    dup_additive = np.concatenate([additive, additive], axis=1)

    rng = np.random.default_rng(seed + 100003)
    Zsh = np.empty_like(Z)
    # Node-shuffled reverse is the default smoke-test negative control. It keeps
    # marginal reverse-response statistics but destroys sample correspondence.
    for p in range(Z.shape[0]):
        Zsh[p] = Z[p, rng.permutation(Z.shape[1])]
    shuffled = np.concatenate([yflat, flatten_pairs(Zsh)], axis=1)

    return {
        "canonical": yflat,
        "additive": additive,
        "nested": nested,
        "stc": nested,
        "dup_canonical_stc": dup_canonical,
        "dup_additive_stc": dup_additive,
        "node_shuffled_stc": shuffled,
    }


def _model_seed(base_seed, model_name):
    # Stable across Python processes (unlike built-in hash()).
    offset = zlib.crc32(model_name.encode("utf-8")) % 1_000_000
    return int(base_seed) * 1_000_003 + int(offset)


def run_architecture_suite(data, cfg, seed):
    F = make_features(data, seed)
    y = data["labels"]
    tr, va, te = data["train_idx"], data["val_idx"], data["test_idx"]
    n_classes = int(y.max()) + 1
    additive_dim = F["additive"].shape[1]
    results = []
    for name, x in F.items():
        # IMPORTANT: seed *before* model construction. This is the determinism fix.
        model_seed = _model_seed(seed, name)
        seed_everything(model_seed, deterministic=bool(cfg.get("deterministic", True)))
        if name in ("stc", "dup_canonical_stc", "dup_additive_stc", "node_shuffled_stc"):
            model = STCProbe(x.shape[1], additive_dim, n_classes)
            final_width = additive_dim
        else:
            model = LinearProbe(x.shape[1], n_classes)
            final_width = x.shape[1]
        fit = fit_model(model, x[tr], y[tr], x[va], y[va], x[te], y[te], cfg, model_seed)
        results.append({
            "seed": seed,
            "model_seed": model_seed,
            "model": name,
            "input_dim": int(x.shape[1]),
            "final_repr_width": int(final_width),
            "trainable_params": int(count_params(model)),
            **fit,
        })
    return results
