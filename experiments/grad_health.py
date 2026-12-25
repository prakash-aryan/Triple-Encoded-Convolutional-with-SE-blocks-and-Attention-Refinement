import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbaiot_comparison import REPO, SEED, load_all_devices, set_seed
from headline_replication import BASE, FEATURE_ORDER, build_model


def headline_13(X, cols):
    ix = {c: i for i, c in enumerate(cols)}
    mi5, mi3 = X[:, ix["MI_dir_L5_weight"]], X[:, ix["MI_dir_L3_weight"]]
    hh5, hh3 = X[:, ix["HH_L5_weight"]], X[:, ix["HH_L3_weight"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        r1, r2 = mi5 / mi3, hh5 / hh3
    cache = {"MI_L5_L3_ratio": r1, "HH_L5_L3_ratio": r2}
    out = [cache[c] if c in cache else X[:, ix[c]] for c in FEATURE_ORDER]
    A = np.nan_to_num(np.stack(out, 1), nan=0.0, posinf=1e10, neginf=-1e10)
    return A.astype(np.float32)


def three_class(L):
    s = L.astype(str)
    y = np.ones(len(s), dtype=np.int64)
    y[np.char.find(s, "benign") >= 0] = 0
    y[np.char.find(s, "mirai") >= 0] = 2
    return y


def train_reference(Xtr, ytr, Xva, yva, dev, epochs, seed):
    set_seed(seed)
    model, crit = build_model(Xtr.shape[1])
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5,
                                                     patience=5)
    aux_crit = nn.CrossEntropyLoss()
    tr = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=2048, shuffle=True, drop_last=False)
    best, patience, state = -1.0, 0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            o = model(xb)
            if isinstance(o, tuple):
                main, aux = o
                loss = crit(main, yb) + 0.3 * sum(aux_crit(a, yb) for a in aux)
            else:
                loss = crit(o, yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            P = []
            for i in range(0, len(Xva), 8192):
                o = model(torch.from_numpy(Xva[i:i + 8192]).to(dev))
                o = o[0] if isinstance(o, tuple) else o
                P.append(o.argmax(1).cpu().numpy())
            acc = float((np.concatenate(P) == yva).mean())
        sch.step(acc)
        if acc > best:
            best, patience = acc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        print(f"    epoch {ep+1}/{epochs} val {acc:.5f} best {best:.5f}",
              flush=True)
        if patience >= 10:
            print(f"    early stop at epoch {ep+1}", flush=True)
            break
    if state:
        model.load_state_dict(state)
    return model, best


def input_grad_norms(model, X, dev, n=20_000, bs=512):
    model.eval()
    out = []
    for i in range(0, min(n, len(X)), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(dev).requires_grad_(True)
        o = model(xb)
        o = o[0] if isinstance(o, tuple) else o
        g, = torch.autograd.grad(o.gather(1, o.argmax(1, keepdim=True)).sum(), xb)
        out.append(g.norm(dim=1).detach().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def _acc(model, X, y, dev, bs=4096):
    correct = 0
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs], device=dev)
        correct += int((model(xb).argmax(1).cpu().numpy() == y[i:i + bs]).sum())
    return correct / len(X)


def fgsm_sweep(model, X, y, dev, epsilons, n=20_000, bs=1024):
    model.eval()
    k = min(n, len(X))
    Xs, ys = X[:k], y[:k]
    out = {0.0: _acc(model, Xs, ys, dev)}
    for eps in epsilons:
        correct = 0
        for i in range(0, k, bs):
            xb = torch.as_tensor(Xs[i:i + bs], device=dev).clone().requires_grad_(True)
            yb = torch.as_tensor(ys[i:i + bs], device=dev)
            loss = nn.functional.cross_entropy(model(xb), yb)
            g, = torch.autograd.grad(loss, xb)
            adv = xb.detach() + eps * g.sign()
            with torch.no_grad():
                correct += int((model(adv).argmax(1) == yb).sum())
        out[eps] = correct / k
    return out


def ig_completeness(model, X, dev, steps=256, n=2_000, bs=256):
    model.eval()
    res, den = [], []
    for i in range(0, min(n, len(X)), bs):
        x = torch.from_numpy(X[i:i + bs]).to(dev)
        base = torch.zeros_like(x)
        with torch.no_grad():
            o1 = model(x); o1 = o1[0] if isinstance(o1, tuple) else o1
            o0 = model(base); o0 = o0[0] if isinstance(o0, tuple) else o0
            tgt = o1.argmax(1, keepdim=True)
            delta = (o1.gather(1, tgt) - o0.gather(1, tgt)).squeeze(1)
        total = torch.zeros_like(x)
        for s in range(steps):
            xi = (base + ((s + 0.5) / steps) * (x - base)).requires_grad_(True)
            o = model(xi); o = o[0] if isinstance(o, tuple) else o
            g, = torch.autograd.grad(o.gather(1, tgt).sum(), xi)
            total += g.detach()
        attr = (total / steps) * (x - base)
        res.append((attr.sum(1) - delta).abs().cpu().numpy())
        den.append(delta.abs().cpu().numpy())
    return np.concatenate(res), np.concatenate(den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=7_100_000)
    ap.add_argument("--steps", type=int, nargs="*", default=[64, 256, 1024])
    ap.add_argument("--eps", type=float, nargs="*",
                    default=[0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5],
                    help="FGSM budgets, from below 0.01 up to 0.5.")
    ap.add_argument("--out", default="grad_health.json")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X115, L, cols = load_all_devices(a.rows)
    X = headline_13(X115, cols)
    y = three_class(L)
    print(f"  13 features, class counts {np.bincount(y).tolist()}", flush=True)

    Xtr0, Xte0, ytr, yte = train_test_split(X, y, test_size=0.2,
                                            random_state=42, stratify=y)
    Xtr0, Xva0, ytr, yva = train_test_split(Xtr0, ytr, test_size=0.2,
                                            random_state=42, stratify=ytr)
    rows = []
    for prep in ("standard", "quantile"):
        sc = (StandardScaler() if prep == "standard" else
              QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                  random_state=42, subsample=200_000))
        Xtr = sc.fit_transform(Xtr0).astype(np.float32)
        Xva = sc.transform(Xva0).astype(np.float32)
        Xte = sc.transform(Xte0).astype(np.float32)
        print(f"\n[{prep}] training the proposed_model.py configuration", flush=True)
        t0 = time.time()
        m, best = train_reference(Xtr, ytr, Xva, yva, dev, a.epochs, a.seed)

        gn = input_grad_norms(m, Xte, dev)
        rec = dict(prep=prep, seed=a.seed, val_acc=best,
                   train_s=time.time() - t0,
                   grad_mean=float(gn.mean()), grad_median=float(np.median(gn)),
                   frac_below_1em6=float((gn < 1e-6).mean()),
                   frac_below_1em9=float((gn < 1e-9).mean()))
        print(f"[{prep}] val {best:.5f}  grad median {rec['grad_median']:.3e}  "
              f"{100*rec['frac_below_1em6']:.1f}% below 1e-6", flush=True)

        rec["clean_acc_full"] = _acc(m, Xte, yte, dev)
        sweep = fgsm_sweep(m, Xte, yte, dev, a.eps)
        clean = sweep[0.0]
        rec["clean_acc"] = clean
        prev = clean
        inversions = []
        for eps in a.eps:
            rec[f"fgsm_{eps}"] = sweep[eps]
            if sweep[eps] > prev + 1e-4:
                inversions.append(eps)
            prev = sweep[eps]
        rec["fgsm_inversions"] = ",".join(str(e) for e in inversions)
        print(f"[{prep}] clean {clean:.4f} | FGSM " +
              "  ".join(f"eps={e}:{sweep[e]:.4f}" for e in a.eps), flush=True)
        print(f"[{prep}] monotonicity violations: "
              f"{inversions if inversions else 'none'}", flush=True)
        for st in a.steps:
            r, dn = ig_completeness(m, Xte, dev, steps=st)
            ok = dn > 1e-6
            rec[f"ig_relerr_median_{st}"] = float(np.median(r[ok] / dn[ok]))
            rec[f"ig_relerr_p90_{st}"] = float(np.percentile(r[ok] / dn[ok], 90))
            rec[f"ig_frac_flat_{st}"] = float((~ok).mean())
            print(f"[{prep}] IG completeness, {st:>5} steps: "
                  f"median relerr {rec[f'ig_relerr_median_{st}']:.4f}  "
                  f"p90 {rec[f'ig_relerr_p90_{st}']:.4f}  "
                  f"flat {100*rec[f'ig_frac_flat_{st}']:.1f}%", flush=True)
        rows.append(rec)
        pd.DataFrame(rows).to_csv(a.out.replace(".json", ".csv"), index=False)

    json.dump(rows, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
