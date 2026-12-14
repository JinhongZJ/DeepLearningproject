"""Response archive IO with shape and split validation."""
import numpy as np

def save_npz(path, data):
    np.savez_compressed(
        path,
        Y=data["Y"], Z=data["Z"], y=data["labels"],
        train_idx=data["train_idx"], val_idx=data["val_idx"], test_idx=data["test_idx"],
        pairs=data.get("pairs", np.empty((0, 2), dtype=np.int64)),
    )


def validate_responses(data):
    y, z, labels = data['Y'], data['Z'], data['labels']
    if y.ndim != 3 or y.shape != z.shape or min(y.shape) < 1:
        raise ValueError('Y/Z must have equal, non-empty [pair,node,feature] shapes')
    n = y.shape[1]
    if labels.shape != (n,) or np.any(labels < 0):
        raise ValueError('Expected one nonnegative integer label per node')
    if not np.isfinite(y).all() or not np.isfinite(z).all():
        raise ValueError('Responses contain NaN or infinity')
    groups = []
    for key in ('train_idx', 'val_idx', 'test_idx'):
        idx = data[key]
        if idx.ndim != 1 or idx.size == 0 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f'{key} must be a nonempty integer vector')
        if np.any(idx < 0) or np.any(idx >= n) or np.unique(idx).size != idx.size:
            raise ValueError(f'{key} contains invalid or repeated indices')
        groups.append(idx)
    combined = np.concatenate(groups)
    if np.unique(combined).size != combined.size:
        raise ValueError('Training, validation and test nodes overlap')
    return data


def load_response_npz(path):
    with np.load(path, allow_pickle=False) as z:
        required = ['Y', 'Z', 'y', 'train_idx', 'val_idx', 'test_idx']
        if any(k not in z for k in required):
            raise ValueError('Missing response or split fields')
        for key in ('y', 'train_idx', 'val_idx', 'test_idx'):
            if not np.issubdtype(z[key].dtype, np.integer):
                raise ValueError(f'{key} must be stored as integers')
        data = {'Y': z['Y'].astype(np.float32), 'Z': z['Z'].astype(np.float32),
                'labels': z['y'].astype(np.int64),
                **{k: z[k].astype(np.int64) for k in required[3:]},
                'pairs': z['pairs'].copy() if 'pairs' in z else None}
    return validate_responses(data)
