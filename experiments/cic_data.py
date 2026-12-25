import glob
import os

import numpy as np
import pandas as pd

REPO = os.environ.get(
    "TECSAR_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
CIC_DIR = os.path.join(REPO, "datasets", "ciciot2023")
LABEL_COL = "Label"


def load_cic(max_rows=0, seed=42, chunk=500_000, verbose=True):
    files = sorted(glob.glob(os.path.join(CIC_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"no CSVs under {CIC_DIR}")
    if verbose:
        print(f"  CIC-IoT-2023: {len(files)} files "
              f"({', '.join(os.path.basename(f) for f in files)})")

    parts, labels = [], []
    feat = None
    for f in files:
        for ch in pd.read_csv(f, chunksize=chunk):
            if feat is None:
                feat = [c for c in ch.columns
                        if c != LABEL_COL and ch[c].dtype.kind in "ifu"]
            parts.append(ch[feat].to_numpy(dtype=np.float64))
            labels.append(ch[LABEL_COL].to_numpy())
    X = np.concatenate(parts)
    raw = np.concatenate(labels)
    del parts, labels

    if max_rows and max_rows < len(X):
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(X), max_rows, replace=False)
        X, raw = X[keep], raw[keep]
        if verbose:
            print(f"  label-blind subsample: {max_rows:,} of rows")

    class_names = sorted(set(raw.tolist()))
    lut = {c: i for i, c in enumerate(class_names)}
    y = np.fromiter((lut[v] for v in raw), dtype=np.int64, count=len(raw))

    n_bad = int((~np.isfinite(X)).sum())
    if verbose:
        print(f"  {len(X):,} rows | {len(feat)} features | "
              f"{len(class_names)} classes | {n_bad} non-finite cells")
        cnt = np.bincount(y, minlength=len(class_names))
        order = np.argsort(-cnt)
        print(f"  most common: {class_names[order[0]]} "
              f"({cnt[order[0]] / len(y):.3%}), "
              f"rarest: {class_names[order[-1]]} "
              f"({cnt[order[-1]]} rows, {cnt[order[-1]] / len(y):.4%})")
    return X, y, class_names, feat


def sanitise(Xtr, *others):
    finite = np.where(np.isfinite(Xtr), Xtr, np.nan)
    lo = np.nanmin(finite, axis=0)
    hi = np.nanmax(finite, axis=0)
    med = np.nanmedian(finite, axis=0)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    hi = np.where(np.isfinite(hi), hi, 0.0)
    med = np.where(np.isfinite(med), med, 0.0)

    out = []
    for A in (Xtr,) + others:
        A = A.copy()
        pos = np.isposinf(A)
        neg = np.isneginf(A)
        A[pos] = np.broadcast_to(hi, A.shape)[pos]
        A[neg] = np.broadcast_to(lo, A.shape)[neg]
        nan = np.isnan(A)
        A[nan] = np.broadcast_to(med, A.shape)[nan]
        assert np.isfinite(A).all(), "sanitise left non-finite values"
        out.append(A)
    return out if len(out) > 1 else out[0]


if __name__ == "__main__":
    X, y, names, feat = load_cic()
    Xs = sanitise(X)
    print(f"\nsanitised ok: finite={np.isfinite(Xs).all()}")
    print(f"classes ({len(names)}): {names}")
