"""Same-lap wheel/arm trials for the Figshare three-arm maze recordings."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import maximum_filter1d


NATIVE_FS = 1250
MIN_SECONDS = 2
MAX_PAIRS = 100


@dataclass(frozen=True)
class Pair:
    lap: int
    wheel: slice
    track: slice


def _vector(struct, name, *, cells=False):
    if name not in struct.dtype.names:
        raise ValueError(f"Missing behavior field {name}")
    a = struct[name]
    if a.dtype.kind not in ('O' if cells else 'iuf') or a.squeeze().ndim > 1:
        raise ValueError(f"Expected a {'cell' if cells else 'numeric'} vector for {name}")
    return a.ravel()


def _wheel_mask(laps, size, counts):
    # Preserve cell boundaries: a missing endpoint must never shift later pairs.
    events = []
    malformed = repeated = 0
    for direction in ('CW', 'CCW'):
        starts = _vector(laps, 'WhlLfpIndStart' + direction, cells=True)
        ends = _vector(laps, 'WhlLfpIndEnd' + direction, cells=True)
        if starts.size != ends.size:
            raise ValueError(f"Mismatched {direction} wheel start/end cell counts")
        before = len(events)
        for a, b in zip(starts, ends):
            if not a.size and not b.size:
                continue
            if any(v.dtype.kind not in 'iuf' or v.squeeze().ndim > 1 for v in (a, b)):
                malformed += max(a.size, b.size)
                continue
            # rec03 often records several onsets and just one end in a cell.
            # Take the last onset to avoid spanning a stop or an earlier lap.
            if a.size > 1 and b.size == 1 and np.all(np.diff(a.ravel().astype(float)) >= 0):
                repeated += a.size - 1
                a = a.ravel()[-1:]
            if a.size != b.size:
                malformed += max(a.size, b.size)
                continue
            for start, end in zip(a.ravel(), b.ravel()):
                if not (1 <= start <= end <= size and start == int(start) and end == int(end)):
                    malformed += 1
                    continue
                # MATLAB one-based inclusive -> zero-based half-open.
                events.append((int(start) - 1, int(end)))
        counts[f'wheel_events_{direction}'] = len(events) - before

    mask = np.zeros(size, dtype=bool)
    overlaps = last_end = 0
    for start, end in sorted(events):
        overlaps += start < last_end
        last_end = max(last_end, end)
        mask[start:end] = True  # union includes short bouts for track exclusion
    counts.update(malformed_wheel_events=malformed, overlapping_wheel_events=overlaps,
                  superseded_wheel_starts=repeated)
    return mask


def _speed(x, y):
    """Net displacement over 100 ms (boxcar-smoothed velocity), in mm/s."""
    width = NATIVE_FS // 10
    dx = x[width:] - x[:-width]
    dy = y[width:] - y[:-width]
    speed = np.pad(np.hypot(dx, dy) * 10, (width // 2, width - width // 2), mode='edge')
    # Don't infer movement across even a sub-decimation tracking dropout.
    bad = ~np.isfinite(x) | ~np.isfinite(y)
    speed[maximum_filter1d(bad, width + 1, origin=-1)] = np.nan
    return speed


def _runs(mask, lap, step, counts, label):
    """Split on native gaps/lap changes, then select output ticks inside each run."""
    connected = mask[:-1] & mask[1:] & (lap[:-1] == lap[1:])
    starts = np.flatnonzero(mask & ~np.r_[False, connected])
    stops = np.flatnonzero(mask & ~np.r_[connected, False]) + 1
    keep = stops - starts >= MIN_SECONDS * NATIVE_FS
    counts[f'short_{label}_runs'] = int((~keep).sum())
    by_lap = {}
    for start, stop in zip(starts[keep], stops[keep]):
        a, b = (int(i) + step - 1 for i in (start, stop))
        by_lap.setdefault(int(lap[start]), []).append(range(a // step, b // step))
    return by_lap


def select_pairs(mat_path: Path, n_samples: int, fs: int) -> tuple[list[Pair], dict[str, np.ndarray], dict]:
    """Return centered, duration-matched pairs, full-length QC and exclusion counts.

    Assume integer decimation from sample zero, with the final partial block
    retained or dropped. Positive integer Track.lapID values identify laps;
    wheel cells are annotations, not lap numbers. Require movement >=50 mm/s
    during both conditions. Return at least 2 s including the edges that the
    wavelet analysis will discard. Keep the first 100 pairs.
    """
    if fs <= 0 or NATIVE_FS % fs or n_samples <= 0:
        raise ValueError('Expected positive n_samples and fs dividing 1250 Hz')
    step = NATIVE_FS // fs
    mat = loadmat(mat_path, variable_names=['Track', 'Laps'])
    for key in ('Track', 'Laps'):
        if key not in mat or mat[key].size != 1 or not mat[key].dtype.names:
            raise ValueError(f'Expected scalar MATLAB struct {key}')
    track, laps = mat['Track'][0, 0], mat['Laps'][0, 0]
    lap = _vector(track, 'lapID')
    size = lap.size
    if size < MIN_SECONDS * NATIVE_FS or n_samples not in (size // step, -(-size // step)):
        raise ValueError(f'Invalid Track.lapID length {size} at 1250 Hz for {n_samples} samples at {fs} Hz')

    def series(struct, name):
        v = _vector(struct, name)
        if v.size != size:
            raise ValueError(f'{name} length {v.size} differs from Track.lapID length {size}')
        return v.astype(float, copy=False)

    section = series(track, 'mazeSect')
    speed = _speed(series(track, 'xMM'), series(track, 'yMM'))
    wheel_speed = np.fmax(abs(series(laps, 'WhlSpeedCW')), abs(series(laps, 'WhlSpeedCCW')))
    valid = np.isfinite(lap) & (lap > 0) & (lap == np.floor(lap))
    ids = np.unique(lap[valid])
    counts = dict(raw_samples=size, laps=len(ids))
    wheel = _wheel_mask(laps, size, counts)
    arm = np.isin(section, [4, 5, 6]) & np.isfinite(speed) & (speed >= 50) & ~wheel
    rotating = np.isin(section, [2, 3]) & np.isfinite(wheel_speed) & (wheel_speed >= 50)
    wheels = _runs(valid & wheel & rotating, lap, step, counts, 'wheel')
    tracks = _runs(valid & arm, lap, step, counts, 'track')

    pairs = []
    for number in wheels.keys() & tracks.keys():
        ordered = ((w, t) for w in wheels[number] for t in tracks[number] if w.stop <= t.start)
        # Maximize usable duration first, then prefer longer source bouts.
        best = max(ordered, key=lambda p: (min(map(len, p)), *map(len, p)), default=None)
        if best is None:
            continue
        duration = min(map(len, best))

        def center(run):
            start = run.start + (len(run) - duration) // 2
            return slice(start, start + duration)

        pairs.append(Pair(number, center(best[0]), center(best[1])))

    pairs.sort(key=lambda p: p.wheel.start)
    counts.update(no_wheel=len(ids) - len(wheels), no_track=len(wheels.keys() - tracks.keys()),
                  wrong_order=len(wheels.keys() & tracks.keys()) - len(pairs),
                  over_limit=max(0, len(pairs) - MAX_PAIRS))
    pairs = pairs[:MAX_PAIRS]
    counts.update(pairs=len(pairs), excluded_laps=len(ids) - len(pairs))
    if not pairs:
        raise ValueError(f'No eligible same-lap wheel then track pairs: {counts}')
    qc = {name: v[::step][:n_samples].copy() for name, v in (
        ('wheel_speed', wheel_speed), ('track_speed', speed), ('maze_section', section), ('lap_id', lap)
    )}
    return pairs, qc, counts
