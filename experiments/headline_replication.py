import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

REPO = os.environ.get(
    "TECSAR_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
CSV = os.path.join(REPO, "combined_data.csv")

BASE = ["MI_dir_L5_weight", "HH_L5_weight", "HpHp_L5_weight",
        "MI_dir_L5_variance", "HH_L5_std", "HH_jit_L5_weight",
        "HH_jit_L5_variance", "HH_L5_magnitude", "HH_L5_radius",
        "HH_L5_covariance", "HH_L5_pcc"]
RATIO_SRC = ["MI_dir_L3_weight", "HH_L3_weight"]
FEATURE_ORDER = ["MI_dir_L5_weight", "HH_L5_weight", "HpHp_L5_weight",
                 "MI_L5_L3_ratio", "HH_L5_L3_ratio", "MI_dir_L5_variance",
                 "HH_L5_std", "HH_jit_L5_weight", "HH_jit_L5_variance",
                 "HH_L5_magnitude", "HH_L5_radius", "HH_L5_covariance",
                 "HH_L5_pcc"]


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_headline_features(chunk=1_000_000):
    cols = sorted(set(BASE + RATIO_SRC)) + ["source_device"]
    print(f"Reading {len(cols)} columns from the full {os.path.getsize(CSV)/1e9:.1f} GB file...")
    parts, labels, n = [], [], 0
    t0 = time.time()
    for ch in pd.read_csv(CSV, usecols=cols, chunksize=chunk):
        sd = ch["source_device"].astype(str).str.lower()
        y = np.full(len(ch), 3, dtype=np.int64)
        y[sd.str.contains("gafgyt")] = 2
        y[sd.str.contains("mirai")] = 1
        y[sd.str.contains("benign")] = 0
        labels.append(y)

        d = ch.copy()
        d["MI_L5_L3_ratio"] = d["MI_dir_L5_weight"] / d["MI_dir_L3_weight"]
        d["HH_L5_L3_ratio"] = d["HH_L5_weight"] / d["HH_L3_weight"]
        parts.append(d[FEATURE_ORDER].values.astype(np.float32))
        n += len(ch)
        print(f"  {n:,} rows...", end="\r")

    X = np.concatenate(parts)
    y = np.concatenate(labels)
    print(f"\n  loaded {len(X):,} rows x {X.shape[1]} features in {time.time()-t0:.0f}s")

    n_other = int((y == 3).sum())
    print(f"  class counts: benign {int((y==0).sum()):,}  mirai {int((y==1).sum()):,}  "
          f"gafgyt {int((y==2).sum()):,}  unmatched {n_other:,}")
    assert n_other == 0, "some rows matched no family; label mapping is wrong"

    bad = ~np.isfinite(X)
    if bad.any():
        print(f"  non-finite cells from ratio division: {int(bad.sum()):,} "
              f"({100*bad.any(1).mean():.3f}% of rows) -> set to 0.0 in BOTH arms")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def build_model(n_feat):
    import ast
    src = open(os.path.join(REPO, "proposed_model.py")).read()
    tree = ast.parse(src)
    want = {"SEBlock", "MultiHeadAttentionWithSE", "EnhancedTECSAR", "FocalLoss"}
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in want]
    assert {n.name for n in nodes} == want, "missing classes in proposed_model.py"
    ns = {"torch": torch, "nn": nn, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "proposed_model.py", "exec"), ns)
    m = ns["EnhancedTECSAR"](input_features=n_feat)
    return m, ns["FocalLoss"]()


def make_scaler(prep):
    return (StandardScaler() if prep == "standard"
            else QuantileTransformer(output_distribution="normal",
                                     n_quantiles=1000, random_state=42,
                                     subsample=200_000))


def run(prep, X, y, dev, epochs, seed, log, fit_order="train_only"):
    set_seed(seed)
    if fit_order == "scale_then_split":
        Xs = make_scaler(prep).fit_transform(X).astype(np.float32)
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=42)
        Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, random_state=42)
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, random_state=42)
        scaler = make_scaler(prep)
        Xtr = scaler.fit_transform(Xtr).astype(np.float32)
        Xva = scaler.transform(Xva).astype(np.float32)
        Xte = scaler.transform(Xte).astype(np.float32)
    span = np.percentile(Xtr, 99, axis=0) - np.percentile(Xtr, 1, axis=0)
    log(f"  [{prep}] crushed columns (1-99 span < 1e-3): "
        f"{int((span < 1e-3).sum())} of {Xtr.shape[1]}")

    def dl(a, b, sh):
        return DataLoader(TensorDataset(torch.from_numpy(a), torch.from_numpy(b)),
                          batch_size=2048, shuffle=sh, num_workers=8,
                          pin_memory=True, persistent_workers=True)

    tr, va, te = dl(Xtr, ytr, True), dl(Xva, yva, False), dl(Xte, yte, False)

    model, focal = build_model(X.shape[1])
    model = model.to(dev)
    aux_crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max",
                                                       factor=0.5, patience=5)
    gscaler = torch.amp.GradScaler("cuda")

    best_va, best_state, patience = 0.0, None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                main_out, aux_out = model(xb)
                loss = focal(main_out, yb) + 0.3 * sum(aux_crit(a, yb) for a in aux_out)
            gscaler.scale(loss).backward()
            gscaler.step(opt); gscaler.update()

        model.eval(); c = t = 0
        with torch.no_grad():
            for xb, yb in va:
                o = model(xb.to(dev))
                o = o[0] if isinstance(o, tuple) else o
                c += (o.argmax(1).cpu() == yb).sum().item(); t += len(yb)
        va_acc = 100.0 * c / t
        sched.step(va_acc)
        if va_acc > best_va:
            best_va, patience = va_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        log(f"  [{prep}] epoch {ep+1}/{epochs} val {va_acc:.4f}%  best {best_va:.4f}%")
        if patience >= 10:
            log(f"  [{prep}] early stop at epoch {ep+1}")
            break

    model.load_state_dict(best_state)
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for xb, yb in te:
            o = model(xb.to(dev))
            o = o[0] if isinstance(o, tuple) else o
            P.append(o.argmax(1).cpu().numpy()); Y.append(yb.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    return dict(prep=prep, seed=seed, fit_order=fit_order,
                accuracy=float(accuracy_score(Y, P)),
                precision=float(precision_score(Y, P, average="weighted", zero_division=0)),
                recall=float(recall_score(Y, P, average="weighted", zero_division=0)),
                f1=float(f1_score(Y, P, average="weighted", zero_division=0)),
                best_val=best_va / 100, train_s=time.time() - t0,
                crushed=int((span < 1e-3).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--fit-orders", nargs="*",
                    default=["scale_then_split", "train_only"],
                    help="scale_then_split fits the scaler before the split, train_only after it")
    ap.add_argument("--out", default="headline_replication.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda m: print(m, flush=True)
    print("=" * 78)
    print("Three-class pipeline: 13 features, 3 classes, full dataset")
    print("=" * 78)

    X, y = load_headline_features()
    rows = []
    for seed in a.seeds:
        for order in a.fit_orders:
            for prep in ("standard", "quantile"):
                r = run(prep, X, y, dev, a.epochs, seed, log, fit_order=order)
                rows.append(r)
                log(f"\n  == {prep}/{order} seed {seed}: accuracy {r['accuracy']:.5f} "
                    f"f1 {r['f1']:.5f} ({r['train_s']:.0f}s) ==\n")
            pd.DataFrame(rows).to_csv(a.out.replace(".json", ".csv"), index=False)
            json.dump(rows, open(a.out, "w"), indent=1)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("RESULT: three-class pipeline, full dataset, preprocessing varied")
    print("=" * 78)
    print(df.groupby(["fit_order", "prep"])[["accuracy", "f1", "crushed"]]
          .agg(["mean", "std"]).round(5).to_string())
    print(f"\n  accuracy reported in the article for this pipeline: 0.9988")
    for order in df.fit_order.unique():
        g = df[df.fit_order == order]
        if len(g.prep.unique()) == 2:
            d = (g[g.prep == "quantile"].accuracy.mean()
                 - g[g.prep == "standard"].accuracy.mean())
            print(f"  [{order}] quantile minus standard: {d:+.5f}")


if __name__ == "__main__":
    main()
