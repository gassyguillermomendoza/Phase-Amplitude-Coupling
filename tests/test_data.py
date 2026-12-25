"""Offline downloader, preprocessing, and cache tests using miniature recordings."""

import hashlib
import json
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import requests
from scipy.signal import decimate

from scripts import data


@pytest.fixture(autouse=True)
def get(monkeypatch):
    mock = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(data.requests, "get", mock)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    return mock


def _response(*chunks):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = iter(chunks)
    return response


def _source(payload):
    return data._Source(42, len(payload), hashlib.md5(payload).hexdigest())


def test_download_retries_and_verifies_local_bytes(tmp_path, get):
    target = tmp_path / "rec03.lfp"
    target.write_bytes(b"bad!")  # Same size as the expected file.
    interrupted = _response()
    interrupted.iter_content.side_effect = requests.ReadTimeout()
    get.side_effect = [interrupted, _response(b"go", b"od")]
    data._download(_source(b"good"), target)
    assert target.read_bytes() == b"good"
    assert get.call_args.kwargs["stream"] is True
    assert get.call_args.kwargs["timeout"]
    data._download(_source(b"good"), target)
    assert get.call_count == 2
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("payload, error", [(b"abc", "bytes"), (b"abcd", "MD5")])
def test_failed_verification_never_replaces_existing_file(tmp_path, get, payload, error):
    target = tmp_path / "rec03.lfp"
    target.write_bytes(b"old")
    get.side_effect = lambda *args, **kwargs: _response(payload)
    with pytest.raises(OSError, match=error):
        data._download(_source(b"good"), target)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("session, channels, keep", [(1, 385, 255), (2, 385, 255),
                                                     (3, 256, 192), (4, 256, 192)])
def test_session_matches_scipy_and_reuses_mmap(tmp_path, monkeypatch, session, channels, keep):
    raw = np.random.default_rng(1).integers(-500, 500, (503, channels), dtype="<i2")
    lfp = tmp_path / f"rec{session:02d}.lfp"
    raw.tofile(lfp)
    mat = tmp_path / f"rec{session:02d}_BehavElectrDataLFP.mat"
    mat.write_bytes(b"unparsed")
    sources = _source(raw.tobytes()), _source(b"unparsed")
    monkeypatch.setitem(data._SOURCES, session, sources)

    result, path, info = data.load_session(session, 250, tmp_path)
    assert isinstance(result, np.memmap) and not result.flags.writeable
    assert result.dtype == np.float32 and result.shape == (101, keep)
    expected = decimate(raw[:, :keep], 5, axis=0).astype(np.float32)
    np.testing.assert_allclose(result, expected, atol=1e-6)
    assert path == mat
    assert json.loads(json.dumps(info))["shape"] == [101, keep]
    assert info["init_fs"] == 1250 and info["fs"] == 250
    assert sources[0].md5 in info["cache_path"]
    assert data.load_session(session, 125, tmp_path)[0].shape == (51, keep)

    monkeypatch.setattr(data, "decimate", Mock(side_effect=AssertionError("cache miss")))
    cached, _, _ = data.load_session(session, 250, tmp_path)
    np.testing.assert_array_equal(cached, result)


def test_rec03_pinned_size_at_250_hz():
    lfp, _ = data._SOURCES[3]
    assert lfp.size == 990200 * 5 * 256 * 2


@pytest.mark.parametrize("session, fs", [(0, 250), (5, 250), (3, 0), (3, -250), (3, 200)])
def test_invalid_parameters_before_download(tmp_path, session, fs):
    with pytest.raises(ValueError):
        data.load_session(session, fs, tmp_path)


@pytest.mark.parametrize("size", [0, 511, 513])
def test_reject_incomplete_frames(tmp_path, size):
    raw = tmp_path / "invalid.lfp"
    raw.write_bytes(bytes(size))
    with pytest.raises(ValueError, match="shape"):
        data._cached_lfp(raw, tmp_path / "cache.npy", 256, 192, 5)
