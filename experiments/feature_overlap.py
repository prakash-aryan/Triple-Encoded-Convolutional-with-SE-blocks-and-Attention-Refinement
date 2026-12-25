import glob
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

REPO = os.environ.get("TECSAR_REPO", os.path.dirname(HERE))
ROOT = os.path.join(REPO, "datasets")

SETS = {
    "N-BaIoT":      dict(glob=f"{ROOT}/nbaiot/**/*.csv",   label=None),
    "UNSW-NB15":    dict(glob=f"{ROOT}/unsw*/**/*.csv",    label="attack_cat"),
    "TON_IoT":      dict(glob=f"{ROOT}/ton*/**/*.csv",     label="type"),
    "CIC-IoT-2023": dict(glob=f"{ROOT}/ciciot2023/*.csv",  label="label"),
}


def canon(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def main():
    cols, labels = {}, {}
    for name, spec in SETS.items():
        files = sorted(glob.glob(spec["glob"], recursive=True))
        if not files:
            print(f"  {name}: no files found at {spec['glob']}")
            continue
        head = pd.read_csv(files[0], nrows=0)
        raw = list(head.columns)
        cols[name] = {canon(c) for c in raw}
        print(f"  {name}: {len(files)} file(s), {len(raw)} columns")

        lab = spec["label"]
        if lab:
            match = [c for c in raw if canon(c) == canon(lab)]
            if match:
                s = pd.read_csv(files[0], usecols=match, nrows=400_000)
                labels[name] = sorted(s[match[0]].astype(str).str.strip().unique())

    names = [n for n in SETS if n in cols]
    print("\nFEATURE NAME OVERLAP (exact match after normalisation)\n")
    print(f"{'':16s}" + "".join(f"{n:>15s}" for n in names))
    for a in names:
        row = f"{a:16s}"
        for b in names:
            inter = len(cols[a] & cols[b])
            row += f"{inter:>15d}" if a != b else f"{'-':>15s}"
        print(row)

    print("\nas a fraction of the smaller of the two column sets\n")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = cols[a] & cols[b]
            frac = len(inter) / min(len(cols[a]), len(cols[b]))
            shown = sorted(inter)[:8]
            print(f"  {a:14s} vs {b:14s}: {len(inter):3d} shared "
                  f"({frac:5.1%} of the smaller set){'  e.g. ' + ', '.join(shown) if shown else ''}")

    print("\nATTACK CLASS VOCABULARIES\n")
    for n, v in labels.items():
        print(f"  {n:14s} {len(v):3d} classes: {', '.join(v[:8])}"
              f"{' ...' if len(v) > 8 else ''}")
    ns = list(labels)
    print("\n  label-name overlap between taxonomies:")
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            sa = {canon(x) for x in labels[a]}
            sb = {canon(x) for x in labels[b]}
            print(f"    {a:14s} vs {b:14s}: {len(sa & sb)} shared label names")


if __name__ == "__main__":
    main()
