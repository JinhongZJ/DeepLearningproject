"""Run the report's seven synthetic controls with the original random seeds."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from order_project.data.synthetic import make_common_state_toy
from order_project.data.io import save_npz, validate_responses
from order_project.experiment import run_architecture_suite
from order_project.evaluation.metrics import summarize
from order_project.utils.io import new_run_directory, write_json, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/toy.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--responses', type=Path, help='Optional archived NPZ instead of generating responses')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if not config['seeds']:
        parser.error('At least one seed is required')
    output = new_run_directory(args.output, {**config, 'response_source': str(args.responses) if args.responses else 'generated'})
    rows = []
    for seed in config['seeds']:
        if args.responses:
            from order_project.data.io import load_response_npz
            data = load_response_npz(args.responses)
        else:
            data = validate_responses(make_common_state_toy(config, int(seed)))
        # Every seed has its own original split and response archive.
        save_npz(output / f'responses_seed{seed}.npz', data)
        rows.extend(run_architecture_suite(data, config, int(seed)))
        print(f'finished seed={seed}', flush=True)
    write_csv(output / 'toy_results.csv', rows)
    summary = summarize(rows)
    write_json(output / 'toy_summary.json', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(summary)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(names, [summary[n]['mean'] for n in names],
           yerr=[summary[n]['std'] for n in names], capsize=3)
    ax.tick_params(axis='x', rotation=28)
    ax.set_ylabel('Test Macro-F1')
    fig.tight_layout()
    fig.savefig(output / 'toy_macro_f1.png', dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
