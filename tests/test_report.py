"""Cross-check the published analysis without downloading the raw recording."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.pac import paired_contrast


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'results' / 'rec03'


def test_published_contrast_from_lap_data():
    summary = json.loads((REPORT / 'summary.json').read_text(encoding='utf-8'))
    with (REPORT / 'pairs.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r['lap'] for r in rows}) == summary['n_pairs']
    fs = summary['source']['fs']
    for row in rows:
        assert int(row['wheel_stop']) <= int(row['track_start'])
        for name in ('wheel', 'track'):
            length = int(row[f'{name}_stop']) - int(row[f'{name}_start'])
            assert length == round(fs * float(row['window_s']))

    def corrected(name):
        return np.array([float(r[f'{name}_mi']) - float(r[f'{name}_null_mean']) for r in rows])

    params = summary['parameters']
    actual = paired_contrast(corrected('wheel'), corrected('track'),
                             np.random.default_rng(params['seed']), params['bootstrap_draws'])
    reported = summary['track_minus_wheel']
    for key in ('mean_difference', 'median_difference', 'ci95', 'p_value', 'dz'):
        assert actual[key] == pytest.approx(reported[key])
