"""Verify the historical report tables using only the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def verify(history):
    synthetic = history / 'synthetic'
    with (synthetic / 'toy_results.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((synthetic / 'toy_summary.json').read_text(encoding='utf-8-sig'))
    if len(rows) != 35 or len(summary) != 7:
        raise ValueError('Expected seven models and five seeds each')
    for model, values in summary.items():
        group = [r for r in rows if r['model'] == model]
        if sorted(int(r['seed']) for r in group) != list(range(5)):
            raise ValueError(f'Wrong or repeated seeds for {model}')
        scores = [float(r['test_macro_f1']) for r in group]
        if not math.isclose(statistics.mean(scores), values['mean'], abs_tol=1e-12):
            raise ValueError(f'Mean mismatch: {model}')
        if not math.isclose(statistics.stdev(scores), values['std'], abs_tol=1e-12):
            raise ValueError(f'Sample standard deviation mismatch: {model}')
    expected = {'ACM': (0.8665,0.0014,0.8648,0.0029,14,28),
                'IMDB': (0.6247,0.0003,0.6247,0.0003,4,15),
                'DBLP': (0.8357,0.0027,0.8346,0.0035,4,15)}
    with (history / 'hgb/summary.csv').open(encoding='utf-8-sig') as f:
        real = list(csv.DictReader(f))
    if len(real) != 3 or {r['dataset'] for r in real} != set(expected):
        raise ValueError('Expected exactly ACM/IMDB/DBLP')
    for row in real:
        got = tuple(float(row[k]) for k in ('full_macro_f1','full_sd','adaptive_macro_f1','adaptive_sd','K','M'))
        if got != expected[row['dataset']]:
            raise ValueError(f'Report number mismatch: {row["dataset"]}')
        if int(row['nominal_full_terms']) != 2 * int(row['M']):
            raise ValueError('Full term count mismatch')
        if int(row['nominal_adaptive_terms']) != int(row['M']) + int(row['K']):
            raise ValueError('Budget term count mismatch')
    provenance = json.loads((history / 'provenance.json').read_text(encoding='utf-8'))
    for record in provenance['files']:
        content = (synthetic / record['file']).read_bytes()
        if hashlib.sha256(content).hexdigest() != record['sha256'] or not record['archive_matches']:
            raise ValueError(f'Historical file integrity mismatch: {record["file"]}')
    return {'synthetic_rows':len(rows), 'models':len(summary), 'seeds_per_model':5,
            'real_graph_datasets':len(real), 'historical_files_matched':len(provenance['files']), 'status':'passed'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=ROOT / 'results/history')
    args = parser.parse_args()
    print(json.dumps(verify(args.history), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
