"""Write SHA-256 checksums for every file under the given paths.

Usage:
    python scripts/compute_checksums.py checkpoints results --out SHA256SUMS.txt
Verify later with:
    sha256sum -c SHA256SUMS.txt
"""

import argparse
import hashlib
import os


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="SHA256SUMS.txt")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        if os.path.isfile(p):
            files.append(p)
        for root, _, names in os.walk(p):
            files.extend(os.path.join(root, n) for n in names)
    files = sorted(f for f in set(files) if os.path.abspath(f) != os.path.abspath(args.out))

    with open(args.out, "w") as f:
        for path in files:
            f.write(f"{sha256(path)}  {path}\n")
    print(f"Wrote {len(files)} checksums to {args.out}")


if __name__ == "__main__":
    main()
