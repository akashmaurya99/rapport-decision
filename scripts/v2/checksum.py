"""Write the SHA256SUMS manifest for a bundle."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.bundle import write_checksums  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    args = parser.parse_args()
    path = write_checksums(args.bundle)
    print(f"[checksum] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
