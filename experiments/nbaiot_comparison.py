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

try:
    torch.backends.mha.set_fastpath_enabled(False)
except Exception:
    pass
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import (LabelEncoder, QuantileTransformer,
                                   StandardScaler)
from torch.utils.data import DataLoader, TensorDataset

REPO = os.environ.get(
    "TECSAR_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
CSV = os.path.join(REPO, "combined_data.csv")
SEED = 42


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_all_devices(max_rows, chunk=500_000):
    npz = os.environ.get("TECSAR_NPZ")
    if npz and os.path.exists(npz):
        d = np.load(npz, allow_pickle=False)
        X, L, cols = d["X"], d["L"], list(d["cols"])
        if max_rows and max_rows < len(X):
            k = np.random.default_rng(SEED).choice(len(X), max_rows, replace=False)
            X, L = X[k], L[k]
        devs = sorted(set(np.char.partition(L.astype("U24"), ".")[:, 0].tolist()),
                      key=int)
        print(f"  loaded {len(X):,} rows from {npz}; devices {devs}")
        assert len(devs) == 9, f"expected all 9 devices, got {devs}"
        return X, L, cols
    rng = np.random.default_rng(SEED)
    header = pd.read_csv(CSV, nrows=1)
    assert header.columns[-1] == "source_device"
    res, lab, pri = [], [], []
    n = 0
    t0 = time.time()
    for ch in pd.read_csv(CSV, chunksize=chunk):
        res.append(ch.iloc[:, :-1].values.astype(np.float32))
        lab.append(ch["source_device"].astype(str).str.lower().values.astype(object))
        pri.append(rng.random(len(ch)))
        n += len(ch)
        P = np.concatenate(pri)
        if len(P) > max_rows:
            X, L = np.concatenate(res), np.concatenate(lab)
            k = np.argpartition(P, max_rows)[:max_rows]
            res, lab, pri = [X[k]], [L[k]], [P[k]]
    X, L = np.concatenate(res), np.concatenate(lab)
    devs = sorted({s.split(".")[0] for s in L}, key=int)
    print(f"  scanned {n:,} rows, sampled {len(X):,} in {time.time()-t0:.0f}s")
    print(f"  devices represented: {devs}")
    assert len(devs) == 9, f"expected all 9 devices, got {devs}"
    return X, L, list(header.columns[:-1])


def make_labels(L, task):
    if task == "3class":
        y = np.full(len(L), -1, dtype=np.int64)
        y[np.char.find(L.astype(str), "benign") >= 0] = 0
        y[np.char.find(L.astype(str), "mirai") >= 0] = 1
        y[np.char.find(L.astype(str), "gafgyt") >= 0] = 2
        assert (y >= 0).all()
        return y, ["benign", "mirai", "gafgyt"]
    parts = np.char.partition(np.asarray(L, dtype="U24"), ".")
    stripped = np.where(parts[:, 1] == ".", parts[:, 2], parts[:, 0])
    le = LabelEncoder()
    return le.fit_transform(stripped).astype(np.int64), list(le.classes_)


def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p),
                balanced_accuracy=balanced_accuracy_score(y, p),
                precision=precision_score(y, p, average="weighted", zero_division=0),
                recall=recall_score(y, p, average="weighted", zero_division=0),
                f1_weighted=f1_score(y, p, average="weighted", zero_division=0),
                f1_macro=f1_score(y, p, average="macro", zero_division=0))


def train_torch(model, name, Xtr, ytr, Xva, yva, Xte, dev, epochs, bs, lr):
    tr = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=bs, shuffle=True, num_workers=8, pin_memory=True,
                    persistent_workers=True)
    va = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
                    batch_size=4096, num_workers=4, pin_memory=True,
                    persistent_workers=True)
    model = model.to(dev)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                       patience=3)
    best, best_state, patience = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad()
            o = model(xb)
            loss = crit(o[0], yb) + 0.3 * sum(crit(a, yb) for a in o[1]) \
                if isinstance(o, tuple) else crit(o, yb)
            loss.backward(); opt.step()
        model.eval(); c = t = 0
        with torch.no_grad():
            for xb, yb in va:
                o = model(xb.to(dev))
                o = o[0] if isinstance(o, tuple) else o
                c += (o.argmax(1).cpu() == yb).sum().item(); t += len(yb)
        acc = c / t
        sched.step(acc)
        if acc > best:
            best, patience = acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 8:
                break
    model.load_state_dict(best_state)
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xte), 4096):
            o = model(torch.from_numpy(Xte[i:i + 4096]).to(dev))
            o = o[0] if isinstance(o, tuple) else o
            P.append(o.argmax(1).cpu().numpy())
    return np.concatenate(P), sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_200_000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--tasks", nargs="*", default=["3class", "11class"])
    ap.add_argument("--preps", nargs="*", default=["quantile", "standard"])
    ap.add_argument("--out", default="nbaiot_comparison.json")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print("N-BaIoT comparison: all 9 devices, both tasks, both preprocessings")
    print("=" * 78)
    X, L, feat_names = load_all_devices(a.rows)

    sys.path.insert(0, REPO)
    import importlib.util
    spec = importlib.util.spec_from_file_location("sota_ref",
                                                  os.path.join(REPO, "sota_comparison.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["sota_ref"] = ref
    spec.loader.exec_module(ref)

    rows = []
    for task in a.tasks:
        y, class_names = make_labels(L, task)
        n_cls = len(class_names)
        print(f"\n{'='*78}\nTASK {task}: {n_cls} classes {class_names}\n{'='*78}")
        Xtr0, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.3,
                                                 random_state=SEED, stratify=y)
        Xva0, Xte0, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5,
                                                random_state=SEED, stratify=ytmp)
        for prep in a.preps:
            sc = (QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                      random_state=SEED, subsample=200_000)
                  if prep == "quantile" else StandardScaler())
            Xtr = sc.fit_transform(Xtr0).astype(np.float32)
            Xva = sc.transform(Xva0).astype(np.float32)
            Xte = sc.transform(Xte0).astype(np.float32)
            span = np.percentile(Xtr, 99, axis=0) - np.percentile(Xtr, 1, axis=0)
            print(f"\n--- preprocessing={prep} | crushed columns "
                  f"{int((span < 1e-3).sum())} of {Xtr.shape[1]} ---")

            for seed in a.seeds:
                nets = {
                    "TECSAR (linear projection)":     lambda: ref.EnhancedTECSAR(Xtr.shape[1], n_cls),
                    "Transformer-IDS":   lambda: ref.TransformerIDS(Xtr.shape[1], n_cls),
                    "ResNet-1D":         lambda: ref.ResNet1D(Xtr.shape[1], n_cls),
                    "TCN":               lambda: ref.TCN(Xtr.shape[1], n_cls),
                    "BiLSTM-Attention":  lambda: ref.BiLSTMAttention(Xtr.shape[1], n_cls),
                    "Inception-1D":      lambda: ref.Inception1D(Xtr.shape[1], n_cls),
                }
                for name, build in nets.items():
                    set_seed(seed)
                    t0 = time.time()
                    pred, nparam = train_torch(build(), name, Xtr, ytr, Xva, yva,
                                               Xte, dev, a.epochs, a.bs, a.lr)
                    r = dict(task=task, prep=prep, seed=seed, model=name,
                             params=nparam, train_s=time.time() - t0, **metrics(yte, pred))
                    rows.append(r)
                    print(f"  s{seed} {name:<18} acc {r['accuracy']:.5f} "
                          f"bacc {r['balanced_accuracy']:.5f} f1m {r['f1_macro']:.5f} "
                          f"({r['train_s']:.0f}s)")

                set_seed(seed)
                t0 = time.time()
                g = HistGradientBoostingClassifier(max_iter=200, random_state=seed,
                                                   early_stopping=False)
                g.fit(Xtr0 if prep == "quantile" else Xtr, ytr)
                pg = g.predict(Xte0 if prep == "quantile" else Xte)
                rows.append(dict(task=task, prep=prep, seed=seed,
                                 model="HistGradientBoosting", params=0,
                                 train_s=time.time() - t0, **metrics(yte, pg)))
                print(f"  s{seed} {'HistGradBoosting':<18} "
                      f"acc {rows[-1]['accuracy']:.5f} bacc {rows[-1]['balanced_accuracy']:.5f}")

                set_seed(seed)
                t0 = time.time()
                m = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=60,
                                  early_stopping=True, n_iter_no_change=8,
                                  random_state=seed)
                m.fit(Xtr, ytr)
                pm = m.predict(Xte)
                rows.append(dict(task=task, prep=prep, seed=seed, model="MLP (2-layer)",
                                 params=0, train_s=time.time() - t0, **metrics(yte, pm)))
                print(f"  s{seed} {'MLP 2-layer':<18} "
                      f"acc {rows[-1]['accuracy']:.5f} bacc {rows[-1]['balanced_accuracy']:.5f}")

                pd.DataFrame(rows).to_csv(a.out.replace(".json", ".csv"), index=False)
                json.dump(rows, open(a.out, "w"), indent=1)

    df = pd.DataFrame(rows)
    print(f"\n{'='*78}\nCOMPARISON TABLE\n{'='*78}")
    for task in df.task.unique():
        for prep in df.prep.unique():
            g = df[(df.task == task) & (df.prep == prep)]
            if not len(g):
                continue
            print(f"\n### task={task}  preprocessing={prep}")
            agg = g.groupby("model")[["accuracy", "balanced_accuracy", "f1_macro",
                                      "precision", "recall"]].agg(["mean", "std"])
            print(agg.round(5).to_string())
    print(f"\nwrote {a.out.replace('.json', '.csv')}")


if __name__ == "__main__":
    main()
