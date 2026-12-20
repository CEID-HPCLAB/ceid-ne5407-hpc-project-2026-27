#!/usr/bin/env python3
"""Compare two k-means results written with -o. COMPLETE. Standard library only.

    python3 tools/compare.py results/seq_1M results/acc_1M --d 28

Prints the largest absolute and relative difference between the centroids
and the fraction of points with the same label, and exits with status 1 if
the results disagree by more than the tolerances (README, Section 17, X1).
"""

import argparse
import array
import math
import os
import sys


def load(path, typecode):
    a = array.array(typecode)
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", help="prefix of the reference run, e.g. results/seq")
    ap.add_argument("candidate", help="prefix of the run to check")
    ap.add_argument("--d", type=int, required=True, help="dimensions")
    ap.add_argument("--rtol", type=float, default=1e-3,
                    help="max relative centroid difference (default 1e-3)")
    ap.add_argument("--min-agree", type=float, default=0.999,
                    help="min fraction of equal labels (default 0.999)")
    a = ap.parse_args()

    ca = load(a.reference + ".centroids", "f")
    cb = load(a.candidate + ".centroids", "f")
    if len(ca) != len(cb) or len(ca) % a.d:
        sys.exit(f"centroid files differ in size: {len(ca)} vs {len(cb)} floats")
    k = len(ca) // a.d
    max_abs = max(abs(x - y) for x, y in zip(ca, cb))
    scale = max(1e-12, max(abs(x) for x in ca))
    max_rel = max_abs / scale
    nan = any(math.isnan(x) for x in cb)

    la = load(a.reference + ".labels", "i")
    lb = load(a.candidate + ".labels", "i")
    if len(la) != len(lb):
        sys.exit(f"label files differ in size: {len(la)} vs {len(lb)}")
    agree = sum(1 for x, y in zip(la, lb) if x == y) / len(la)

    ok = (not nan) and max_rel <= a.rtol and agree >= a.min_agree
    print(f"k = {k}, d = {a.d}, n = {len(la)}")
    print(f"centroids: max |diff| = {max_abs:.3e}, relative to max |c| = {max_rel:.3e}"
          f"{'  (NaN present!)' if nan else ''}")
    print(f"labels:    {100 * agree:.4f}% equal")
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
