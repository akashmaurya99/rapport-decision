"""Text similarity primitives: word n-grams, MinHash signatures, banding.

Small, explicit helpers used by ``scripts/v2/near_dup.py`` (near-duplicate
detection) and ``scripts/v2/decontaminate.py`` (benchmark overlap). Kept out of
``src/v2/distill.py`` so the corpus builder and the analysis tools can evolve
independently.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"\w+")
_UINT64 = np.uint64


def words(text: str) -> list[str]:
    return _WORD.findall(str(text).lower())


def word_ngrams(text: str, size: int = 13) -> set[int]:
    """Hashed word n-grams (64-bit). Empty when the text is shorter than ``size``."""
    tokens = words(text)
    if len(tokens) < size:
        return set()
    out: set[int] = set()
    for start in range(len(tokens) - size + 1):
        chunk = " ".join(tokens[start : start + size])
        out.add(int.from_bytes(hashlib.blake2b(chunk.encode(), digest_size=8).digest(), "big"))
    return out


def shingle_hashes(text: str, size: int = 5, limit: int = 256) -> np.ndarray:
    """Bottom-k sketch of the hashed word 5-grams.

    Sampling by position (``values[::step]``) is wrong for near-duplicate
    detection: two variants of a long document have different lengths, so they
    sample different windows and their estimated Jaccard collapses. Keeping the
    ``limit`` smallest hashes is sample-independent: near-identical documents
    share almost all of their bottom-k values.
    """
    tokens = words(text)
    if len(tokens) < size:
        return np.zeros(0, dtype=_UINT64)
    grams = [
        hashlib.blake2b(" ".join(tokens[i : i + size]).encode(), digest_size=8).digest()
        for i in range(len(tokens) - size + 1)
    ]
    values = np.frombuffer(b"".join(grams), dtype=">u8").astype(_UINT64)
    if values.size > limit:
        values = np.partition(values, limit - 1)[:limit]
    return values


def params(num_hashes: int, seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """Universal-hashing parameters: ``(h * a + b) mod 2**64``."""
    rng = np.random.default_rng(seed)
    a = (rng.integers(1, 2**32, size=num_hashes, dtype=np.uint64) * 2 + 1).astype(_UINT64)
    b = rng.integers(0, 2**32, size=num_hashes, dtype=_UINT64)
    return a, b


def minhash(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """MinHash signature of one document (length ``len(a)``)."""
    if values.size == 0:
        return np.zeros(len(a), dtype=_UINT64)
    mixed = values[:, None] * a[None, :] + b[None, :]
    return mixed.min(axis=0)


def signatures(texts, num_hashes: int = 64, seed: int = 13, shingle: int = 5, limit: int = 256):
    """Signature matrix ``[n_docs, num_hashes]`` for an iterable of texts."""
    a, b = params(num_hashes, seed)
    out = np.zeros((len(texts), num_hashes), dtype=_UINT64)
    for index, text in enumerate(texts):
        out[index] = minhash(shingle_hashes(text, shingle, limit), a, b)
    return out


def band_keys(signatures_matrix: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """One uint64 key per (document, band). Equal keys are candidates."""
    if bands * rows > signatures_matrix.shape[1]:
        raise ValueError("bands * rows must not exceed the signature length")
    count = signatures_matrix.shape[0]
    keys = np.zeros((count, bands), dtype=_UINT64)
    for band in range(bands):
        block = signatures_matrix[:, band * rows : (band + 1) * rows]
        key = block[:, 0].copy()
        for column in range(1, rows):
            key = key * _UINT64(0x100000001B3) + block[:, column]
        keys[:, band] = key
    return keys


def candidate_pairs(
    signatures_matrix: np.ndarray, bands: int = 16, rows: int = 4, max_pairs: int = 200_000
):
    """Pairs that collide in at least one band, with their estimated Jaccard."""
    keys = band_keys(signatures_matrix, bands, rows)
    found: set[tuple[int, int]] = set()
    for band in range(bands):
        column = keys[:, band]
        order = np.argsort(column, kind="stable")
        sorted_keys = column[order]
        start = 0
        while start < len(order) and len(found) < max_pairs:
            end = start + 1
            while end < len(order) and sorted_keys[end] == sorted_keys[start]:
                end += 1
            if end - start > 1:
                group = order[start:end]
                for left in range(len(group)):
                    for right in range(left + 1, len(group)):
                        found.add((int(group[left]), int(group[right])))
                        if len(found) >= max_pairs:
                            break
                    if len(found) >= max_pairs:
                        break
            start = end
    if not found:
        return []
    pairs = np.asarray(sorted(found), dtype=np.int64)
    equal = signatures_matrix[pairs[:, 0]] == signatures_matrix[pairs[:, 1]]
    return [(int(i), int(j), float(equal[row].mean())) for row, (i, j) in enumerate(pairs)]


def band_buckets(signatures_matrix: np.ndarray, bands: int = 16, rows: int = 4) -> list[np.ndarray]:
    """Documents that collide in at least one band (the LSH candidate buckets).

    Enumerating *pairs* inside a bucket is quadratic: a corpus with a 300-row
    template group produces 45k pairs and the cap then silently truncates the
    search. Clustering only needs the bucket, so the pair explosion is avoided.
    """
    keys = band_keys(signatures_matrix, bands, rows)
    buckets: list[np.ndarray] = []
    for band in range(bands):
        column = keys[:, band]
        order = np.argsort(column, kind="stable")
        sorted_keys = column[order]
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and sorted_keys[end] == sorted_keys[start]:
                end += 1
            if end - start > 1:
                buckets.append(order[start:end].astype(np.int64))
            start = end
    return buckets


def cluster_documents(signatures_matrix: np.ndarray, bands: int = 16, rows: int = 4) -> list[int]:
    """Union-find cluster label per document, built from band buckets."""
    count = signatures_matrix.shape[0]
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for bucket in band_buckets(signatures_matrix, bands, rows):
        root = find(int(bucket[0]))
        for member in bucket[1:]:
            other = find(int(member))
            if other != root:
                parent[max(root, other)] = min(root, other)
                root = min(root, other)
    return [find(node) for node in range(count)]


def document_groups(
    texts,
    *,
    num_hashes: int = 64,
    seed: int = 13,
    shingle: int = 5,
    bands: int = 16,
    rows: int = 4,
) -> tuple[list[list[int]], int]:
    """Partition documents into near-duplicate groups.

    Returns ``(groups, too_short)``. Shingled documents are clustered with band
    LSH (the S-curve threshold is ``(1/bands)**(1/rows)``, about 0.5 here);
    documents shorter than one shingle are grouped by exact normalised text.
    """
    count = len(texts)
    a, b = params(num_hashes, seed)
    signatures_matrix = np.zeros((count, num_hashes), dtype=_UINT64)
    shingled = np.zeros(count, dtype=bool)
    for index, text in enumerate(texts):
        values = shingle_hashes(text, shingle)
        if values.size:
            signatures_matrix[index] = minhash(values, a, b)
            shingled[index] = True
    groups: list[list[int]] = []
    indices = np.flatnonzero(shingled)
    if indices.size:
        roots = cluster_documents(signatures_matrix[indices], bands, rows)
        buckets: dict[int, list[int]] = {}
        for local, root in enumerate(roots):
            buckets.setdefault(int(indices[root]), []).append(int(indices[local]))
        groups.extend(buckets.values())
    short_text: dict[str, list[int]] = {}
    for index in np.flatnonzero(~shingled):
        key = " ".join(words(texts[int(index)]))
        short_text.setdefault(key, []).append(int(index))
    groups.extend(short_text.values())
    groups.sort(key=lambda group: group[0])
    return groups, int((~shingled).sum())


def clusters(pairs, count: int) -> dict[int, int]:
    """Union-find over candidate pairs; returns ``root -> first member`` id map."""
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right, _ in pairs:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)
    return {node: find(node) for node in range(count)}
