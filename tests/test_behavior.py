import json

import numpy as np
import pytest
from scipy.io import savemat

from scripts.behavior import Pair, select_pairs


RAW, FS = 1250, 250


def _cells(*values):
    result = np.empty((1, len(values)), dtype=object)
    for i, v in enumerate(values):
        result[0, i] = np.asarray(v)
    return result


def _session(ids, seconds=6):
    lap = np.repeat(ids, seconds * RAW)
    n = len(lap)
    track = dict(lapID=lap[:, None], mazeSect=np.full(n, 4),
                 xMM=np.zeros(n), yMM=np.arange(n) / 10)  # 125 mm/s
    laps = {}
    for d in ('CW', 'CCW'):
        laps['WhlSpeed' + d] = np.zeros(n)
        laps['WhlLfpIndStart' + d] = _cells([])
        laps['WhlLfpIndEnd' + d] = _cells([])
    track['mazeSect'].reshape(-1, seconds * RAW)[:, :2 * RAW] = 2
    laps['WhlSpeedCW'].reshape(-1, seconds * RAW)[:, :2 * RAW] = 80
    return track, laps


def _select(tmp_path, track, laps, n=None):
    path = tmp_path / 'behavior.mat'
    savemat(path, dict(Track=track, Laps=laps))
    return select_pairs(path, n if n is not None else track['lapID'].size // 5, FS)


def test_missing_laps_both_directions_and_inclusive_endpoints(tmp_path):
    track, laps = _session([13, 23, 33])
    laps.update(WhlLfpIndStartCW=_cells(1, []), WhlLfpIndEndCW=_cells(2500, []),
                WhlLfpIndStartCCW=_cells(15002), WhlLfpIndEndCCW=_cells(17501))
    laps['WhlSpeedCW'][:2500] = 80
    laps['WhlSpeedCCW'][15001:17501] = -120
    track['mazeSect'][15000:20000] = 7
    track['mazeSect'][15001:17501] = 3
    track['mazeSect'][20000:] = 6
    pairs, qc, counts = _select(tmp_path, track, laps)
    # Exactly 2 s qualifies. The second event begins between output ticks and
    # ends on one; the last tick is part of the event, not its exclusive stop.
    assert pairs == [Pair(13, slice(0, 500), slice(750, 1250)),
                     Pair(33, slice(3001, 3501), slice(4000, 4500))]
    assert counts['pairs'] == 2 and counts['excluded_laps'] == counts['no_wheel'] == 1
    json.dumps(counts, allow_nan=False)
    assert set(qc) == {'wheel_speed', 'track_speed', 'maze_section', 'lap_id'}
    assert all(v.shape == (4500,) for v in qc.values())
    np.testing.assert_allclose(qc['track_speed'], 125)
    for p, speed in zip(pairs, [80, 120]):
        assert np.all(qc['wheel_speed'][p.wheel] == speed)
        assert np.all(qc['lap_id'][p.wheel] == p.lap)
        assert np.all(qc['lap_id'][p.track] == p.lap)


def test_longest_ordered_runs_and_overlap_union(tmp_path):
    track, laps = _session([5], seconds=20)
    # Wheel union: [0,2), [3,8), [14,20). The longest wheel has no later arm.
    laps.update(WhlLfpIndStartCW=_cells([1, 3751, 17501]),
                WhlLfpIndEndCW=_cells([2500, 7500, 25000]),
                WhlLfpIndStartCCW=_cells([3751, 6251]), WhlLfpIndEndCCW=_cells([7500, 10000]))
    track['mazeSect'][10*RAW:11*RAW] = 9  # arm [8,10) or [11,14)
    for window in [slice(3*RAW, 8*RAW), slice(14*RAW, None)]:
        track['mazeSect'][window] = 2
        laps['WhlSpeedCW'][window] = 100
    pairs, _, counts = _select(tmp_path, track, laps)
    assert pairs == [Pair(5, slice(1000, 1750), slice(2750, 3500))]
    assert counts['overlapping_wheel_events'] == 2


def test_reject_bad_events_without_shifting_cells(tmp_path):
    track, laps = _session([1])
    laps.update(WhlLfpIndStartCW=_cells([0, 1.5, 8, 4, np.nan], [3, 1], 1),
                WhlLfpIndEndCW=_cells([3000, 3000, 7, 7501, 4], 4000, 2500))
    pairs, _, counts = _select(tmp_path, track, laps)
    assert pairs[0].wheel == slice(0, 500)
    assert counts['malformed_wheel_events'] == 7
    assert counts['wheel_events_CW'] == 1


def test_repeated_onsets_keep_final_run_only(tmp_path):
    track, laps = _session([1, 2])
    laps.update(WhlLfpIndStartCW=_cells([1, 1251], [3751, 7501]),
                WhlLfpIndEndCW=_cells(2500, 10000))
    pairs, _, counts = _select(tmp_path, track, laps)
    assert pairs == [Pair(2, slice(1500, 2000), slice(2250, 2750))]
    assert counts['superseded_wheel_starts'] == 2


def test_exclusions_and_native_gaps(tmp_path):
    track, laps = _session([8, 7, 6, 5, 4, 3], seconds=5)
    laps.update(WhlLfpIndStartCW=_cells([1, 6251, 12501, 22501, 25001, 31251]),
                WhlLfpIndEndCW=_cells([2500, 8750, 15000, 25000, 27499, 33750]))
    track['mazeSect'][2500:6250] = 8  # reward
    track['yMM'][8750:12500] = 0  # stationary
    track['yMM'][16876] = np.nan  # between ticks: splits arm into two short runs
    track['mazeSect'][18750:22500] = 4
    track['mazeSect'][22500:25000] = 2
    laps['WhlSpeedCW'][22500:25000] = 100
    # Lap 5 has track before wheel only; lap 4 wheel is one raw sample short.
    track['mazeSect'][33750:] = 5
    pairs, _, counts = _select(tmp_path, track, laps)
    assert [p.lap for p in pairs] == [3]
    assert counts['no_track'] == 3
    assert counts['wrong_order'] == counts['no_wheel'] == 1
    assert counts['excluded_laps'] == 5


def test_never_borrow_another_laps_arm(tmp_path):
    track, laps = _session([4, 6], seconds=3)
    laps.update(WhlLfpIndStartCW=_cells(1), WhlLfpIndEndCW=_cells(2500))
    with pytest.raises(ValueError, match='No eligible same-lap'):
        _select(tmp_path, track, laps)


def test_alignment_errors(tmp_path):
    track, laps = _session([1])
    with pytest.raises(ValueError, match='1250 Hz'):
        _select(tmp_path, track, laps, n=1600)
    track['xMM'] = track['xMM'][:-1]
    with pytest.raises(ValueError, match='xMM length'):
        _select(tmp_path, track, laps)


def test_chronological_limit(tmp_path):
    track, laps = _session(np.arange(101, 0, -1), seconds=4)
    starts = np.arange(101) * 4 * RAW
    laps.update(WhlLfpIndStartCW=_cells(starts + 1), WhlLfpIndEndCW=_cells(starts + 2500))
    pairs, _, counts = _select(tmp_path, track, laps)
    assert [p.lap for p in pairs] == list(range(101, 1, -1))
    assert counts['over_limit'] == counts['excluded_laps'] == 1
