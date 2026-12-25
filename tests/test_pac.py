"""Synthetic checks for projection, PAC and paired inference."""

import json

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal

from scripts.pac import InvalidTrial, _pac, _tort, analyze_trial, fit_projection, paired_contrast


def test_projection_matches_pooled_covariance():
    lfp = default_rng(1).integers(-200, 200, size=(100, 4), dtype=np.int16)
    lfp[:, 0] += 20000  # Large DC bias should not dominate the direction.
    lfp[:20, 2] -= 500
    lfp[80:, 1] *= 100  # Outside the selected windows.
    lfp.flags.writeable = False
    windows = [slice(0, 10), slice(10, 20), slice(20, 50), slice(50, 80)]
    expected = np.linalg.eigh(np.cov(lfp[:80].T))[1][:, -1]
    expected *= np.sign(expected[np.argmax(abs(expected))])
    assert_allclose(fit_projection(lfp, windows), expected)
    assert_allclose(fit_projection(lfp, list(zip(windows[::2], windows[1::2]))), expected)


def test_projection_rejects_flat_or_unbalanced_input():
    with pytest.raises(ValueError):
        fit_projection(np.full((100, 2), 0.1), [slice(0, 50), slice(50, 100)])
    for windows in ([], [slice(0, 4)], [slice(0, 4), slice(4, 10)]):
        with pytest.raises(ValueError):
            fit_projection(np.arange(20).reshape(10, 2), windows)


def test_tort_uniform_one_bin_and_half_bins():
    means = np.ones((3, 18))
    means[1, 1:] = 0
    means[2, 9:] = 0
    mi, hist = _tort(means)
    assert_allclose(mi, [0, 1, np.log(2) / np.log(18)], atol=1e-15)
    assert_allclose(hist.sum(axis=1), 1)


def test_fft_null_matches_direct_shifts_with_unequal_occupancy():
    rng = default_rng(16)
    bins = rng.integers(18, size=1001)
    phase = (bins + 0.5) * (2 * np.pi / 18) - np.pi
    amp = rng.random(len(phase))
    shifts = [105, 372, 890, 105]
    mi, hist, null = _pac(phase, amp, shifts)
    for k, estimate in zip([0, *shifts], [mi, *null]):
        rolled = np.roll(amp, k)
        p = np.array([rolled[bins == i].mean() for i in range(18)])
        p /= p.sum()
        if k == 0:
            assert_allclose(hist, p)
        assert estimate == pytest.approx(1 + p @ np.log(p) / np.log(18))


def test_invalid_phase_bins_and_amplitudes():
    with pytest.raises(InvalidTrial):
        _tort(np.ones(17))
    phase = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    for angles, amp in [(phase * 0, phase**2), (phase, phase), (phase, phase * 0)]:
        with pytest.raises(InvalidTrial):
            _pac(angles, amp, [60])


def test_synthetic_pac_and_power():
    fs = 500
    t = np.arange(5 * fs) / fs
    # A slowly changing theta frequency lets circular shifts disrupt PAC.
    theta = np.cos(2 * np.pi * (7 * t + 0.2 * t**2))
    gamma = np.cos(2 * np.pi * 55 * t)
    coupled = analyze_trial(theta + (1 + 0.9 * theta) * gamma, fs, default_rng(7))
    control = analyze_trial(theta + gamma, fs, default_rng(7))
    short = analyze_trial(theta[:2 * fs], fs, default_rng(7), n_surrogates=20)
    assert coupled['corrected_mi'] > control['corrected_mi'] + 0.005
    assert coupled['mi'] > np.percentile(coupled['null'], 95)
    for result, n in [(coupled, 1000), (control, 1000), (short, 20)]:
        assert 0 <= result['mi'] <= 1
        assert result['hist'].shape == (18,)
        assert np.all(result['hist'] >= 0)
        assert_allclose(result['hist'].sum(), 1)
        assert result['null'].shape == (n,)
        assert np.all((0 <= result['null']) & (result['null'] <= 1))
        assert result['null_mean'] == pytest.approx(result['null'].mean())
        assert result['corrected_mi'] == pytest.approx(result['mi'] - result['null_mean'])
        assert_array_equal(result['freqs'], np.arange(4, 91))
        assert result['power'].shape == result['freqs'].shape
        assert np.all(result['power'] >= 0)
        assert result['freqs'][result['power'].argmax()] in (7, 8, 9)


@pytest.mark.parametrize('x,fs', [
    (np.ones(1000), 500), (np.arange(999), 500), (np.arange(1000), 180),
    (np.arange(1000), '500'),
    (np.ones((1000, 2)), 500), (np.r_[np.nan, np.arange(1000)], 500),
])
def test_invalid_trial(x, fs):
    with pytest.raises(InvalidTrial):
        analyze_trial(x, fs, default_rng(0))


def test_paired_contrast_seeded():
    wheel = np.array([0.4, 0.1, 0.25, 0.01])
    diff = np.array([0.01, 0.03, 0.04, 0.12])
    out = paired_contrast(wheel, wheel + diff, default_rng(3))
    assert out == paired_contrast(wheel, wheel + diff, default_rng(3))
    json.dumps(out, allow_nan=False)
    assert out['mean_difference'] == pytest.approx(diff.mean())
    assert out['median_difference'] == pytest.approx(np.median(diff))
    assert out['dz'] == pytest.approx(diff.mean() / diff.std(ddof=1))
    assert out['ci95'] == pytest.approx([0.02, 0.0975], abs=0.006)
    assert out['exact'] and out['permutations'] == 16
    assert out['p_value'] == 2 / 16


def test_paired_constant_difference_and_plus_one():
    out = paired_contrast(np.zeros(32), np.ones(32), default_rng(0), n_draws=99)
    assert out['p_value'] == 1 / 100
    assert out['ci95'] == [1, 1]
    assert out['dz'] is None
    assert paired_contrast([0], [0], default_rng(0))['p_value'] == 1


@pytest.mark.parametrize('wheel,track', [([], []), ([1], [1, 2]), ([np.inf], [1]), ([[1]], [[1]])])
def test_invalid_pairs(wheel, track):
    with pytest.raises(ValueError):
        paired_contrast(wheel, track, default_rng(1))
