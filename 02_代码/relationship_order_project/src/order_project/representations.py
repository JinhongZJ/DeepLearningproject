"""Seven representations/controls used in the report; [pair,node,feature] input."""
import numpy as np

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
