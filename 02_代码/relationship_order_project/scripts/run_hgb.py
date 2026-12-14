"""Report scope only: full versus budget representations on ACM/IMDB/DBLP."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from order_project.data.hgb import load_hgb
from order_project.graph.selection import rank_pairs, select_budget
from order_project.models.budget import BudgetOrderClassifier, copy_matched_initialization
from order_project.training.loop import seed_everything, choose_device
from order_project.training.graph import train_full_batch
from order_project.utils.io import new_run_directory, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--phase', choices=['select', 'test'], required=True)
    parser.add_argument('--selection', type=Path, help='Frozen selection.json from validation phase')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if not config['seeds']:
        parser.error('At least one seed is required')
    protocol = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    frozen = None
    if args.phase == 'test':
        if args.selection is None:
            parser.error('--phase test requires --selection; test data cannot choose K')
        frozen = json.loads(args.selection.read_text(encoding='utf-8'))
        if frozen['protocol_sha256'] != protocol:
            parser.error('Configuration differs from the validation selection')
    x, shifts, y, train, val, test, metadata = load_hgb(
        config['dataset'], args.data_root, feature_dim=config['feature_dim'], seed=config['data_seed'])
    ranked, scores = rank_pairs(shifts, x)
    mask_hash = hashlib.sha256(b''.join(mask.numpy().tobytes() for mask in (train, val, test))).hexdigest()
    if frozen and frozen['mask_sha256'] != mask_hash:
        parser.error('Dataset splits differ from validation selection')
    if frozen and frozen['metadata'] != metadata:
        parser.error('Dataset metadata differs from validation selection')
    output = new_run_directory(args.output, {**config, 'phase': args.phase, 'data_root': str(args.data_root)})
    write_json(output / 'dataset.json', metadata)
    write_csv(output / 'pair_scores.csv', [
        {'relation_r': r, 'relation_s': s, 'score': scores[(r, s)]} for r, s in ranked])
    device = choose_device(config['device'])
    x, y = x.to(device), y.to(device)
    shifts = [shift.to(device) for shift in shifts]
    train, val, test = train.to(device), val.to(device), test.to(device)
    n_classes = y.shape[1] if y.ndim > 1 else int(y[y >= 0].max()) + 1
    pair_count = len(ranked)
    if args.phase == 'select':
        candidates = sorted(set(config['budget_candidates'] + [pair_count]))
        specs = [('validation', k) for k in candidates]
    else:
        specs = [('full', pair_count), ('budget', int(frozen['budget']))]
    rows = []
    for seed in config['seeds']:
        seed_everything(seed)
        reference = BudgetOrderClassifier(x.shape[1], config['hidden_dim'], n_classes,
                                          len(shifts), ranked, config['dropout'])
        for strategy, budget in specs:
            selected = select_budget(ranked, budget)
            model = BudgetOrderClassifier(x.shape[1], config['hidden_dim'], n_classes,
                                          len(shifts), selected, config['dropout'])
            copy_matched_initialization(model, reference)
            model = model.to(device)
            seed_everything(seed)
            metrics = train_full_batch(model, x, shifts, y, train, val,
                test if args.phase == 'test' else None,
                lr=config['lr'], weight_decay=config['weight_decay'],
                max_epochs=config['max_epochs'], patience=config['patience'],
                evaluate_test=args.phase == 'test')
            rows.append({'seed': seed, 'strategy': strategy, 'budget': budget,
                         'pair_count': pair_count, 'nominal_terms': pair_count + budget, **metrics})
            print(f'{config["dataset"]} seed={seed} {strategy} K={budget}', flush=True)
    write_csv(output / 'runs.csv', rows)
    if args.phase == 'select':
        means = {k: statistics.mean(r['best_val_macro_f1'] for r in rows if r['budget'] == k)
                 for k in candidates}
        chosen = min(candidates, key=lambda k: (-means[k], k))
        write_json(output / 'selection.json', {'budget': chosen, 'selected_pairs': select_budget(ranked, chosen),
                   'protocol_sha256': protocol, 'mask_sha256': mask_hash, 'metadata': metadata,
                   'validation_means': means, 'test_evaluated': False})
    else:
        summary = []
        for strategy, k in specs:
            values = [r['macro_f1'] for r in rows if r['strategy'] == strategy]
            summary.append({'strategy': strategy, 'budget': k, 'macro_f1_mean': statistics.mean(values),
                            'macro_f1_std': statistics.stdev(values) if len(values) > 1 else 0.0,
                            'n': len(values)})
        write_csv(output / 'summary.csv', summary)
        write_json(output / 'selection_used.json', frozen)


if __name__ == '__main__':
    main()
