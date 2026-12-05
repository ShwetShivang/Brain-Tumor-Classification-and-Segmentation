"""Exact and near-duplicate detection for 2D MRI slice datasets.

Images are fingerprinted with SHA-256 of the file bytes and a 64-bit difference
hash (dHash) of the grayscale image. Two images are near-duplicates when their
dHashes differ in at most ``radius`` bits.

Union-find grouping chains matches transitively, so a loose radius merges
unrelated slices into giant groups. On Nickparvar Training, radius 4 merges 1,494
images into one group; radius 2 keeps the largest group at 113 images. Radius 2 is
the default for that reason.

Fingerprints are cached by path, size and modification time in
``data/processed/fingerprints.json``, so repeated dataset construction is cheap.
"""
import hashlib
import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/fingerprints.json"
DEFAULT_RADIUS = 2
_lock = Lock()


def dhash(image):
    """64-bit dHash of an RGB or grayscale uint8 image."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int(np.packbits(bits).view(">u8")[0])


def popcount(values):
    """Number of set bits in each uint64."""
    values = np.ascontiguousarray(values, dtype=np.uint64)
    return np.unpackbits(values.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def _fingerprint_bytes(data):
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not decode image for fingerprinting.")
    return hashlib.sha256(data).hexdigest(), dhash(gray)


def fingerprints(paths, cache_path=CACHE):
    """Return (sha256 list, uint64 dHash array) for ``paths``, using an on-disk cache."""
    cache_path = Path(cache_path) if cache_path else None
    with _lock:
        cache = {}
        if cache_path and cache_path.is_file():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf8"))
            except (OSError, ValueError):
                cache = {}
        shas, hashes, dirty = [], [], False
        for path in paths:
            path = Path(path)
            stat = path.stat()
            key = path.resolve().as_posix()
            entry = cache.get(key)
            if not entry or entry[0] != stat.st_size or entry[1] != stat.st_mtime_ns:
                sha, value = _fingerprint_bytes(path.read_bytes())
                entry = cache[key] = [stat.st_size, stat.st_mtime_ns, sha, f"{value:016x}"]
                dirty = True
            shas.append(entry[2])
            hashes.append(int(entry[3], 16))
        if dirty and cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache), encoding="utf8")
    return shas, np.array(hashes, dtype=np.uint64)


def group_duplicates(shas, hashes, radius=DEFAULT_RADIUS):
    """Union-find groups of exact (SHA-256) or near (dHash within ``radius``) duplicates."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    parent = list(range(len(shas)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_by_sha = {}
    for i, sha in enumerate(shas):
        if sha in first_by_sha:
            parent[find(i)] = find(first_by_sha[sha])
        else:
            first_by_sha[sha] = i
    for i in range(len(shas) - 1):
        for j in (np.nonzero(popcount(hashes[i + 1:] ^ hashes[i]) <= radius)[0] + i + 1).tolist():
            parent[find(j)] = find(i)
    groups = {}
    for i in range(len(shas)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def nearest_distance(query_hashes, reference_hashes):
    """Smallest Hamming distance from each query dHash to any reference dHash."""
    reference = np.asarray(reference_hashes, dtype=np.uint64)
    if not len(reference):
        return np.full(len(query_hashes), 64)
    return np.array([int(popcount(reference ^ np.uint64(h)).min()) for h in query_hashes])
