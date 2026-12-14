"""Save config, per-run metrics, and environment alongside each new experiment."""
import csv
import json
import platform
import sys
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty result table')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment():
    import numpy, scipy, sklearn, torch
    return {'python': sys.version, 'platform': platform.platform(), 'numpy': numpy.__version__,
            'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
            'torch': torch.__version__, 'cuda_available': torch.cuda.is_available()}


def new_run_directory(path, config):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError('Use an empty output directory; historical results must not be overwritten')
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / 'config.json', config)
    write_json(path / 'environment.json', environment())
    return path
