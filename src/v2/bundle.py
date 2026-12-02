"""Bundle integrity helpers for RAPPORT v2.

A bundle is only deployable if its weights, tokenizer, config, calibration and
policy are the exact files that were evaluated. ``save_bundle`` writes a
``SHA256SUMS`` manifest; ``from_bundle`` refuses a tampered or incomplete
bundle.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

CHECKSUM_FILE = "SHA256SUMS"
EXCLUDE = {CHECKSUM_FILE}


def sha256_file(path: str | os.PathLike[str], chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksums(directory: str | os.PathLike[str]) -> Path:
    root = Path(directory)
    lines: list[str] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name in EXCLUDE:
            continue
        lines.append(f"{sha256_file(path)}  {path.name}")
    target = root / CHECKSUM_FILE
    target.write_text("\n".join(lines) + "\n")
    return target


def verify_checksums(directory: str | os.PathLike[str]) -> dict[str, str]:
    """Verify every entry; return the parsed manifest.

    Raises ``ValueError`` on a missing file or a digest mismatch.
    """
    root = Path(directory)
    manifest = root / CHECKSUM_FILE
    if not manifest.is_file():
        raise ValueError(f"bundle has no {CHECKSUM_FILE}: {root}")
    entries: dict[str, str] = {}
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        path = root / name
        if not path.is_file():
            raise ValueError(f"bundle file missing: {name}")
        actual = sha256_file(path)
        if actual != digest:
            raise ValueError(f"checksum mismatch for {name}")
        entries[name] = digest
    return entries


def has_checksums(directory: str | os.PathLike[str]) -> bool:
    return (Path(directory) / CHECKSUM_FILE).is_file()
