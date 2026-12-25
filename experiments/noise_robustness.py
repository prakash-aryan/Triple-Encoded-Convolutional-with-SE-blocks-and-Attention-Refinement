import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import balanced_accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.environ.get(
    "TECSAR_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEED = 42
CFG = {
    "TECSAR (linear projection)":    (0.003,  1e-5),
    "TECSAR-Tokenized": (0.001,  1e-5),
    "Inception-1D":     (0.001,  1e-5),
    "BiLSTM-Attention": (0.001,  1e-5),
    "ResNet-1D":        (0.003,  1e-5),
    "Transformer-IDS":  (0.0003, 1e-5),
    "TCN":              (0.001,  1e-5),
}
SIGMAS = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def predict(model, X, dev, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            o = model(X[i:i + bs])
            if isinstance(o, (tuple, list)):
                o = o[0]
            out.append(o.argmax(1).cpu())
    return torch.cat(out).numpy()


def train(build, Xtr_g, ytr_g, Xva_g, yva, dev, lr, wd, epochs, bs, seed):
    set_seed(seed)
    model = build().to(dev)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max",
                                                       factor=0.5, patience=3)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    n = len(ytr_g)
    best, state, pat = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            o = model(Xtr_g[idx])
            loss = crit(o[0], ytr_g[idx]) if isinstance(o, (tuple, list)) \
                else crit(o, ytr_g[idx])
            loss.backward()
            opt.step()
        va = balanced_accuracy_score(yva, predict(model, Xva_g, dev))
        sched.step(va)
        if va > best:
            best, pat = va, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 8:
                break
    model.load_state_dict(state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2_170_176)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--models", nargs="*", default=list(CFG))
    ap.add_argument("--out", default="noise_robustness.csv")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import cic_data
    X, y, class_names, feat = cic_data.load_cic(a.rows, seed=SEED)
    n_cls = len(class_names)

    Xtr0, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.3,
                                             random_state=SEED, stratify=y)
    Xva0, Xte0, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5,
                                            random_state=SEED, stratify=ytmp)
    Xtr0, Xva0, Xte0 = cic_data.sanitise(Xtr0, Xva0, Xte0)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                             random_state=SEED, subsample=200_000)
    Xtr = qt.fit_transform(Xtr0).astype(np.float32)
    Xva = qt.transform(Xva0).astype(np.float32)
    Xte = qt.transform(Xte0).astype(np.float32)
    print(f"{n_cls} classes | train {len(Xtr):,} val {len(Xva):,} "
          f"test {len(Xte):,} | {Xtr.shape[1]} features", flush=True)

    Xtr_g = torch.as_tensor(Xtr, device=dev)
    ytr_g = torch.as_tensor(ytr, device=dev, dtype=torch.long)
    Xva_g = torch.as_tensor(Xva, device=dev)
    Xte_g = torch.as_tensor(Xte, device=dev)

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sota_ref", os.path.join(REPO, "sota_comparison.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["sota_ref"] = ref
    spec.loader.exec_module(ref)
    import tecsar_tokenized
    nets = {
        "TECSAR (linear projection)":    lambda: ref.EnhancedTECSAR(Xtr.shape[1], n_cls),
        "TECSAR-Tokenized": lambda: tecsar_tokenized.TokenizedTECSAR(
            ref, Xtr.shape[1], n_cls),
        "Inception-1D":     lambda: ref.Inception1D(Xtr.shape[1], n_cls),
        "BiLSTM-Attention": lambda: ref.BiLSTMAttention(Xtr.shape[1], n_cls),
        "ResNet-1D":        lambda: ref.ResNet1D(Xtr.shape[1], n_cls),
        "Transformer-IDS":  lambda: ref.TransformerIDS(Xtr.shape[1], n_cls),
        "TCN":              lambda: ref.TCN(Xtr.shape[1], n_cls),
    }

    rows = []
    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        rows = prev.to_dict("records")
        done = {(r["model"], r["seed"]) for r in rows}
        print(f"resuming: {len(done)} (model, seed) pairs already done", flush=True)

    for name in a.models:
        lr, wd = CFG[name]
        for sd in a.seeds:
            if (name, sd) in done:
                continue
            t0 = time.time()
            model, va = train(nets[name], Xtr_g, ytr_g, Xva_g, yva, dev,
                              lr, wd, a.epochs, a.bs, sd)
            npar = sum(p.numel() for p in model.parameters())
            train_s = time.time() - t0
            for sig in SIGMAS:
                if sig == 0.0:
                    Xn = Xte_g
                else:
                    gg = torch.Generator(device=dev)
                    gg.manual_seed(1000 * sd + int(sig * 100))
                    Xn = Xte_g + torch.randn(Xte_g.shape, device=dev,
                                             generator=gg) * sig
                pred = predict(model, Xn, dev)
                rows.append(dict(
                    model=name, seed=sd, sigma=sig, params=npar,
                    val_bacc=va, train_s=round(train_s, 1),
                    accuracy=float((pred == yte).mean()),
                    balanced_accuracy=balanced_accuracy_score(yte, pred),
                    f1_macro=f1_score(yte, pred, average="macro",
                                      zero_division=0),
                ))
            pd.DataFrame(rows).to_csv(a.out, index=False)
            cl = [r for r in rows if r["model"] == name and r["seed"] == sd
                  and r["sigma"] == 0.0][0]
            hi = [r for r in rows if r["model"] == name and r["seed"] == sd
                  and r["sigma"] == 1.0][0]
            print(f"{name:18s} seed {sd} | {train_s:6.0f}s | "
                  f"clean {cl['balanced_accuracy']:.5f} -> "
                  f"sigma=1.0 {hi['balanced_accuracy']:.5f}", flush=True)
            del model
            torch.cuda.empty_cache()

    print("done ->", a.out, flush=True)


if __name__ == "__main__":
    main()
