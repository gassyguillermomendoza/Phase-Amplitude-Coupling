"""Fixed spatial projection, trial-wise theta–gamma PAC and paired inference."""

import numpy as np
import pywt
from scipy.fft import irfft, rfft
from scipy.special import xlogy


class InvalidTrial(ValueError):
    """A trial cannot support a reliable PAC estimate."""


def fit_projection(lfp, windows):
    """Fit pooled PC1 to (wheel, track) slice pairs, also accepted flattened.

    Each sample has equal weight; matching lengths balance conditions even
    when laps differ in duration. Only one window is copied from the memmap.
    """
    if lfp.ndim != 2 or not lfp.shape[1] or lfp.dtype.kind not in 'iuf' or not windows:
        raise ValueError('Expected time-by-channel LFP and nonempty window pairs')
    if isinstance(windows[0], slice):
        if len(windows) % 2:
            raise ValueError('Expected paired windows')
        windows = zip(windows[::2], windows[1::2])

    n = 0
    mean = np.zeros(lfp.shape[1])
    scatter = np.zeros((mean.size, mean.size))
    for wheel, track in windows:
        pair = (wheel, track)
        if not all(isinstance(s, slice) and s.step in (None, 1) for s in pair):
            raise ValueError('Expected contiguous slices')
        a, b = (lfp[s] for s in pair)
        if not len(a) or len(a) != len(b):
            raise ValueError('Paired windows must have equal, positive lengths')
        for view in (a, b):
            block = view.astype(float)
            if not np.isfinite(block).all():
                raise ValueError('Nonfinite LFP')
            if n == 0:
                origin = block[0].copy()
            block -= origin  # Keep even non-integer constant channels exactly flat.
            # Merge centered scatter matrices, retaining between-window variance.
            m = len(block)
            center = block.mean(axis=0)
            block -= center
            delta = center - mean
            scatter += block.T @ block + np.outer(delta, delta) * (n * m / (n + m))
            mean += delta * (m / (n + m))
            n += m

    values, vectors = np.linalg.eigh(scatter)
    if values[-1] <= 0:
        raise ValueError('Flat LFP has no principal direction')
    pc = vectors[:, -1]
    return pc if pc[np.argmax(abs(pc))] > 0 else -pc


_BINS = 18
_FREQS = np.arange(4., 91.)


def _tort(means):
    """Normalize bin means and compute KL(P || uniform) / log(18) by row."""
    if means.ndim not in (1, 2) or means.shape[-1] != _BINS or not means.size:
        raise InvalidTrial('Expected 18 bin means per histogram')
    total = means.sum(axis=-1, keepdims=True)
    if np.any(means < 0) or not np.isfinite(total).all() or np.any(total <= 0):
        raise InvalidTrial('Expected nonnegative bin means with positive total')
    hist = means / total
    mi = xlogy(hist, _BINS * hist).sum(axis=-1) / np.log(_BINS)
    return np.clip(mi, 0., 1.), hist


def _pac(phase, amplitude, shifts):
    """Observed and circular-shift MI using a shared phase partition."""
    if (phase.ndim != 1 or phase.shape != amplitude.shape or not np.isfinite(phase).all()
            or not np.isfinite(amplitude).all() or np.any(amplitude < 0)):
        raise InvalidTrial('Expected finite phase and nonnegative finite amplitude')
    bins = np.floor((phase + np.pi) * (_BINS / (2 * np.pi))).astype(int) % _BINS
    counts = np.bincount(bins, minlength=_BINS)
    if counts.min() < 5:
        raise InvalidTrial('Need at least five samples per phase bin')

    lags = np.r_[0, shifts]
    means = np.empty((len(lags), _BINS))
    spectrum = rfft(amplitude).conj()
    for i, count in enumerate(counts):
        # Correlation at k sums roll(amplitude, k) over phase bin i.
        sums = irfft(rfft(bins == i) * spectrum, n=len(bins))
        means[:, i] = sums[lags] / count
    mi, hist = _tort(means.clip(min=0))  # remove FFT roundoff at zero
    return float(mi[0]), hist[0].copy(), mi[1:]


def _check_draws(n):
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError('Draw count must be a positive integer')


def analyze_trial(x, fs, rng, n_surrogates=1000):
    """Estimate 8 Hz phase to mean 30–80 Hz magnitude coupling on one trial.

    Power and PAC use the same Morlet coefficients after trimming 0.5 s
    per edge. Draw shifts with replacement at least 0.25 s from zero in
    either direction. Pass a seeded NumPy Generator for reproducibility.
    """
    _check_draws(n_surrogates)
    x = np.asarray(x)
    if (not np.isscalar(fs) or np.asarray(fs).dtype.kind not in 'iuf' or not np.isfinite(fs)
            or fs <= 2 * _FREQS[-1]):
        raise InvalidTrial('Sampling rate must exceed 180 Hz')
    if (x.ndim != 1 or x.dtype.kind not in 'iuf' or x.size < 2 * fs
            or not np.isfinite(x).all() or x.max() == x.min()):
        raise InvalidTrial('Need a finite, nonconstant real vector of at least 2 s')

    edge = round(0.5 * fs)
    coeffs, _ = pywt.cwt(x - x.mean(dtype=float), fs / _FREQS, 'cmor1.5-1.0',
                         sampling_period=1 / fs, method='fft')
    core = coeffs[:, edge:-edge]
    phase = np.angle(core[_FREQS == 8][0])
    magnitude = np.abs(core)
    amplitude = magnitude[(_FREQS >= 30) & (_FREQS <= 80)].mean(axis=0)
    power = np.square(magnitude).mean(axis=1)
    if not np.isfinite(power).all():
        raise InvalidTrial('Nonfinite wavelet power')

    guard = int(np.ceil(0.25 * fs))
    shifts = rng.integers(guard, len(phase) - guard + 1, size=n_surrogates)
    mi, hist, null = _pac(phase, amplitude, shifts)
    null_mean = float(null.mean())
    return {'mi': mi, 'null_mean': null_mean, 'corrected_mi': mi - null_mean,
            'hist': hist, 'freqs': _FREQS.copy(), 'power': power, 'null': null}


def paired_contrast(wheel, track, rng, n_draws=10000):
    """Bootstrap lap differences and sign-flip their mean (two-sided)."""
    _check_draws(n_draws)
    wheel, track = np.asarray(wheel), np.asarray(track)
    if (wheel.ndim != 1 or not wheel.size or wheel.shape != track.shape
            or any(x.dtype.kind not in 'iuf' or not np.isfinite(x).all() for x in (wheel, track))):
        raise ValueError('Expected matching nonempty finite MI vectors')
    diff = track.astype(float) - wheel.astype(float)
    mean = diff.mean()
    shape = (n_draws, len(diff))
    boot = rng.choice(diff, size=shape).mean(axis=1)
    exact = 2 ** len(diff) <= n_draws
    if exact:
        # Enumerate each possible within-lap label swap once.
        indices = np.arange(2 ** len(diff))[:, None]
        signs = 1 - 2 * ((indices >> np.arange(len(diff))) & 1)
    else:
        signs = rng.choice([-1., 1.], size=shape)
    flipped = (signs * diff).mean(axis=1)
    extreme = np.count_nonzero(abs(flipped) >= abs(mean))
    return {
        'mean_difference': float(mean),
        'ci95': np.percentile(boot, [2.5, 97.5]).tolist(),
        'p_value': float(extreme / len(flipped) if exact else (extreme + 1) / (n_draws + 1)),
        'exact': exact, 'permutations': len(flipped),
        'median_difference': float(np.median(diff)),
        'dz': float(mean / diff.std(ddof=1)) if np.ptp(diff) else None,
    }
