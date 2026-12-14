"""Build and train each synthetic control with the original model-specific seeds."""
import zlib
from .models.probes import LinearProbe, STCProbe, count_params
from .training.loop import fit_model, seed_everything
from .representations import make_features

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
