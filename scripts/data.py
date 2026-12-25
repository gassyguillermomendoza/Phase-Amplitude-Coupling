"""Verified Figshare v4 recordings and read-only, time-by-channel LFP caches.

Data: Agarwal et al., https://doi.org/10.6084/m9.figshare.24757638.v4
Independent implementation of the channel selection and SciPy decimation in
Agarwal & Toker's TIMBRE get_LFP:
https://github.com/beatLaboratory/TIMBRE/blob/afa94b0449b4847bdc8ea1323aeb0c4fcd552056/get_data.py
"""

import hashlib
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import requests
from scipy.signal import decimate


class _Source(NamedTuple):
    file_id: int
    size: int
    md5: str


# Pinned from https://api.figshare.com/v2/articles/24757638/versions/4
# Each pair is (raw LFP, full-rate behavior MAT), not the 25 Hz dataXX.mat.
_SOURCES = {
    1: (_Source(43595130, 5501650000, "6e83a0e6f95333339312f81c0ce084cc"),
        _Source(43615302, 352035462, "4cac3902feec88f87cad819acea0d6e5")),
    2: (_Source(43596576, 3653168750, "176c5a48c82b15ec910556af67209855"),
        _Source(43496781, 226225182, "c43dc93e57e32efda09b143b0c0e3c4c")),
    3: (_Source(43585293, 2534912000, "c3896946b8670f473dab75095f5d6db0"),
        _Source(43496784, 509275105, "0ab1906d6fa86d3722e98ae5c3480f45")),
    4: (_Source(43584906, 2347776000, "62fc8ed2c4412cf16084d9e93120a547"),
        _Source(43615305, 418594903, "41f289e8878c74a8adbf35697c9f62bb")),
}
_INIT_FS = 1250
_PREPROCESS_VERSION = 1
_BATCH = 4
_RAW_DTYPE = np.dtype("<i2")


@contextmanager
def _atomic_path(target: Path):
    """Publish only completed files; close handles before renaming on Windows."""
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


class _IntegrityError(OSError):
    """Downloaded bytes do not match the pinned Figshare record."""


def _download(source: _Source, target: Path) -> None:
    """Verify existing inputs too. Retry complete streams, including read failures."""
    if target.is_file() and target.stat().st_size == source.size:
        with target.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() == source.md5:
                return

    url = f"https://ndownloader.figshare.com/files/{source.file_id}"
    for attempt in range(3):
        try:
            with _atomic_path(target) as temp:
                digest = hashlib.md5()
                with requests.get(url, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with temp.open("wb") as f:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            f.write(chunk)
                            digest.update(chunk)
                if temp.stat().st_size != source.size:
                    raise _IntegrityError(f"{target.name}: expected {source.size} bytes")
                if digest.hexdigest() != source.md5:
                    raise _IntegrityError(f"{target.name}: MD5 mismatch")
            return
        except (requests.RequestException, _IntegrityError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _cached_lfp(raw: Path, cache: Path, channels: int, keep: int, factor: int) -> np.memmap:
    """Filter full traces in small batches, avoiding time-block edge artifacts."""
    samples, remainder = divmod(raw.stat().st_size, channels * _RAW_DTYPE.itemsize)
    if remainder or not samples or not 0 < keep <= channels:
        raise ValueError(f"Invalid LFP shape for {channels} channels: {raw}")
    shape = ((samples + factor - 1) // factor, keep)
    if cache.is_file():
        try:
            result = np.load(cache, mmap_mode="r", allow_pickle=False)
            if result.shape == shape and result.dtype == np.float32:
                return result
            del result
        except (ValueError, EOFError):
            pass  # Rebuild a truncated or invalid .npy.

    traces = np.memmap(raw, dtype=_RAW_DTYPE, mode="r", shape=(samples, channels))
    with _atomic_path(cache) as temp:
        # Column-major storage keeps each output trace contiguous on disk.
        out = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.float32, shape=shape, fortran_order=True
        )
        try:
            for start in range(0, keep, _BATCH):
                cols = slice(start, min(start + _BATCH, keep))
                out[:, cols] = decimate(traces[:, cols], factor, axis=0, zero_phase=True)
            out.flush()
        finally:
            del out
    return np.load(cache, mmap_mode="r", allow_pickle=False)


def load_session(
    session: int = 3, fs: int = 250, cache_dir: Path = Path("data")
) -> tuple[np.memmap, Path, dict]:
    """Return float32 LFP, unparsed 1250 Hz behavior MAT path, and JSON metadata.

    Sessions are numbered 1–4. The output rate must divide 1250 Hz exactly.
    Both inputs are checked against Figshare even on an offline cache hit.
    """
    if type(session) is not int or session not in _SOURCES:
        raise ValueError("session must be an integer from 1 to 4")
    if type(fs) is not int or fs <= 0 or _INIT_FS % fs:
        raise ValueError(f"fs must be a positive integer divisor of {_INIT_FS} Hz")

    lfp, behavior = _SOURCES[session]
    channels, keep = (385, 255) if session <= 2 else (256, 192)
    name = f"rec{session:02d}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = cache_dir / f"{name}.lfp"
    mat = cache_dir / f"{name}_BehavElectrDataLFP.mat"
    _download(behavior, mat)
    _download(lfp, raw)
    cache = cache_dir / f"{name}_{lfp.md5}_{_INIT_FS}to{fs}Hz_v{_PREPROCESS_VERSION}.npy"
    data = _cached_lfp(raw, cache, channels, keep, _INIT_FS // fs)
    metadata = {
        "session": session, "doi": "10.6084/m9.figshare.24757638.v4",
        "init_fs": _INIT_FS, "fs": fs, "raw_channels": channels, "kept_channels": keep,
        "shape": list(data.shape), "dtype": str(data.dtype),
        "preprocessing_version": _PREPROCESS_VERSION, "cache_path": str(cache),
        "lfp": {"path": str(raw), **lfp._asdict()},
        "behavior": {"path": str(mat), **behavior._asdict()},
    }
    return data, mat, metadata
