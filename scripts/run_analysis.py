"""Run from the repository root: python -m scripts.run_analysis --session 3"""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .behavior import select_pairs
from .data import load_session
from .pac import InvalidTrial, analyze_trial, fit_projection, paired_contrast
from .plots import save_figures


CONDITIONS = ('wheel', 'track')
SHIFTS = 1000
RESAMPLES = 10000


def analyze(lfp, pairs, qc, fs, seed):
    """Fit once, then retain a lap only when both estimates are usable."""
    pc = fit_projection(lfp, [(p.wheel, p.track) for p in pairs])
    results = {name: [] for name in CONDITIONS}
    rows, retained, excluded = [], [], []
    for pair in pairs:
        row = {'lap': pair.lap, 'window_s': (pair.wheel.stop - pair.wheel.start) / fs}
        trial = {}
        for i, name in enumerate(CONDITIONS):
            window = getattr(pair, name)
            # Independent streams keep later laps reproducible after exclusions.
            rng = np.random.default_rng([seed, pair.lap, i])
            try:
                trial[name] = analyze_trial(lfp[window] @ pc, fs, rng, SHIFTS)
            except InvalidTrial as exc:
                excluded.append({'lap': pair.lap, 'condition': name, 'reason': str(exc)})
                break
            row[f'{name}_start'] = window.start
            row[f'{name}_stop'] = window.stop
            row[f'{name}_speed_mm_s'] = float(qc[f'{name}_speed'][window].mean())
            for key in ('mi', 'null_mean', 'corrected_mi'):
                row[f'{name}_{key}'] = trial[name][key]
        else:
            for name in CONDITIONS:
                results[name].append(trial[name])
            row['difference'] = row['track_corrected_mi'] - row['wheel_corrected_mi']
            rows.append(row)
            retained.append(pair)

    if len(rows) < 2:
        raise ValueError(f'Need at least two usable pairs; kept {len(rows)}. Rejected: {excluded}')
    curves = {name: {key: np.stack([trial[key] for trial in trials]) for key in trials[0]}
              for name, trials in results.items()}
    contrast = paired_contrast(curves['wheel']['corrected_mi'], curves['track']['corrected_mi'],
                               np.random.default_rng(seed), RESAMPLES)
    summary = {
        'n_pairs': len(rows), 'excluded_after_pac': excluded,
        'seconds_per_condition_after_trim': sum(r['window_s'] - 2 * round(fs / 2) / fs for r in rows),
        'means': {name: {key: float(curves[name][key].mean())
                         for key in ('mi', 'null_mean', 'corrected_mi')} for name in CONDITIONS},
        'track_minus_wheel': contrast,
    }
    return summary, rows, retained, curves


def run(session, fs, cache_dir, output_dir, seed):
    print(f'Loading rec{session:02d} at {fs} Hz. First use downloads several GB.', flush=True)
    lfp, mat, metadata = load_session(session, fs, cache_dir)
    pairs, qc, counts = select_pairs(mat, len(lfp), fs)
    print(f'LFP {lfp.shape}; {len(pairs)} candidate pairs from {counts["laps"]} laps.', flush=True)
    summary, rows, retained, curves = analyze(lfp, pairs, qc, fs, seed)
    summary.update(
        source=metadata, selection=counts,
        parameters={'seed': seed, 'shifts_per_trial': SHIFTS, 'bootstrap_draws': RESAMPLES,
                    'theta_hz': 8, 'gamma_hz': [30, 80], 'bins': 18, 'edge_s': 0.5,
                    'min_window_s': 2, 'min_speed_mm_s': 50, 'wavelet': 'cmor1.5-1.0'},
        environment={'python': platform.python_version(), **{
            name: version(name) for name in ('numpy', 'scipy', 'PyWavelets', 'matplotlib', 'requests')}},
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_figures(output_dir, retained, curves, qc, summary)
    with (output_dir / 'pairs.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Wrote {len(rows)} pairs, summary and figures to {output_dir}')
    print(json.dumps(summary['track_minus_wheel'], indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=int, choices=range(1, 5), default=3)
    parser.add_argument('--fs', type=int, choices=(250, 625), default=250, help='Output Hz')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cache-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, help='Default: outputs/recXX')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    dest = args.output_dir or Path('outputs') / f'rec{args.session:02d}'
    run(args.session, args.fs, args.cache_dir, dest, args.seed)


if __name__ == '__main__':
    main()
