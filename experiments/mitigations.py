import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import (DataLoader, TensorDataset, WeightedRandomSampler)

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deployment_experiments import (REPO, SEED, Wrap, build_tecsar, evaluate,
                                  load, set_seed)


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is None
                             else torch.as_tensor(alpha, dtype=torch.float32))

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce.clamp(max=20))
        loss = (1 - pt) ** self.gamma * ce
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[target]
        return loss.mean()


def make_imbalanced(Xtr, ytr, benign_frac, rng):
    ben = np.flatnonzero(ytr == 0)
    atk = np.flatnonzero(ytr != 0)
    n_atk = max(20, int(len(ben) * (1 - benign_frac) / benign_frac))
    sel = np.concatenate([ben, rng.choice(atk, min(n_atk, len(atk)), replace=False)])
    rng.shuffle(sel)
    return sel


def train(model, Xtr, ytr, Xva, yva, dev, loss_fn, sampler=None, epochs=25,
          bs=2048, lr=1e-3, adv_eps=0.0, adv_loss="margin"):
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    dl = DataLoader(ds, batch_size=bs, sampler=sampler, shuffle=sampler is None,
                    num_workers=6, pin_memory=True, persistent_workers=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, state, pat = -1, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            if adv_eps > 0:
                delta = (torch.rand_like(xb) * 2 - 1) * adv_eps
                delta.requires_grad_(True)
                for _ in range(7):
                    o = model(xb + delta)
                    o = o[0] if isinstance(o, tuple) else o
                    if adv_loss == "margin":
                        true_lg = o.gather(1, yb[:, None]).squeeze(1)
                        other = o.masked_fill(
                            F.one_hot(yb, o.shape[1]).bool(), float("-inf")).max(1).values
                        obj = (other - true_lg).mean()
                    else:
                        obj = F.cross_entropy(o, yb)
                    g = torch.autograd.grad(obj, delta)[0]
                    gn = g.flatten(1).norm(dim=1).clamp(min=1e-12).view(-1, *([1] * (g.dim() - 1)))
                    step = adv_eps / 4 * (g / gn) * np.sqrt(g[0].numel())
                    delta = (delta + step).clamp(-adv_eps, adv_eps).detach()
                    delta.requires_grad_(True)
                xb = (xb + delta.detach())
            opt.zero_grad()
            o = model(xb)
            main, aux = (o if isinstance(o, tuple) else (o, []))
            loss = loss_fn(main, yb) + 0.3 * sum(F.cross_entropy(a, yb) for a in aux)
            loss.backward(); opt.step()
        m = evaluate(model, Xva, yva, dev)["balanced_accuracy"]
        if m > best:
            best, pat = m, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 6:
                break
    model.load_state_dict(state)
    return model


def fix_imbalance(Xtr, ytr, Xva, yva, Xte, yte, dev, fracs=(0.99, 0.999), seeds=(0, 1)):
    print("\n" + "=" * 74)
    print("class imbalance")
    print("=" * 74)
    rows = []
    for frac in fracs:
        for name in ("focal-scalar", "class-weighted",
                     "balanced-sampler", "combined"):
            accs = []
            for sd in seeds:
                rng = np.random.default_rng(SEED + sd)
                sel = make_imbalanced(Xtr, ytr, frac, rng)
                Xs, ys = Xtr[sel], ytr[sel]
                cnt = np.bincount(ys, minlength=3).astype(np.float64)
                inv = np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1), 0.0)
                inv = inv / inv.sum() * len(inv)

                alpha = None if name in ("focal-scalar", "balanced-sampler") \
                    else inv
                sampler = None
                if name in ("balanced-sampler", "combined"):
                    w = inv[ys]
                    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                                    num_samples=len(ys), replacement=True)
                set_seed(sd)
                m, _ = build_tecsar(Xtr.shape[1], 3, dev)
                lf = FocalLoss(alpha, 2.0).to(dev)
                m = train(m, Xs, ys, Xva, yva, dev, lf, sampler=sampler)
                e = evaluate(m, Xte, yte, dev)
                accs.append(e["balanced_accuracy"])
            rows.append(dict(fix="imbalance", benign_frac=frac, method=name,
                             bacc_mean=float(np.mean(accs)),
                             bacc_std=float(np.std(accs))))
            print(f"  benign {100*frac:.1f}%  {name:<26} bacc "
                  f"{np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    return rows


def fix_adversarial(Xtr, ytr, Xva, yva, Xte, yte, dev, eps=0.05, n=4000):
    print("\n" + "=" * 74)
    print("PGD adversarial training")
    print("=" * 74)
    import torchattacks
    rows = []
    for tag, ae, al in (("standard training", 0.0, "margin"),
                        (f"PGD-AT-CE eps={eps}", eps, "ce"),
                        (f"PGD-AT-margin eps={eps}", eps, "margin")):
        set_seed(0)
        m, _ = build_tecsar(Xtr.shape[1], 3, dev)
        t0 = time.time()
        m = train(m, Xtr, ytr, Xva, yva, dev, FocalLoss(None, 2.0).to(dev),
                  epochs=15, adv_eps=ae, adv_loss=al)
        clean = evaluate(m, Xte, yte, dev)
        w = Wrap(m).to(dev).eval()
        idx = np.random.default_rng(SEED).choice(len(Xte), min(n, len(Xte)),
                                                 replace=False)
        X = torch.from_numpy(Xte[idx]).to(dev)
        Y = torch.from_numpy(yte[idx]).to(dev)

        Xg = X.clone().requires_grad_(True)
        g = torch.autograd.grad(F.cross_entropy(w(Xg), Y), Xg)[0]
        gn = g.flatten(1).norm(dim=1)

        r = dict(fix="adversarial", training=tag, clean=clean["accuracy"],
                 grad_norm_median=float(gn.median()),
                 frac_grad_below_1e6=float((gn < 1e-6).float().mean()),
                 secs=time.time() - t0)
        probes = [("PGD", torchattacks.PGD(w, eps=eps, alpha=eps / 4, steps=20)),
                  ("DeepFool", torchattacks.DeepFool(w, steps=20)),
                  ("CW", torchattacks.CW(w, c=1, kappa=0, steps=50, lr=0.01))]
        try:
            probes.append(("APGD", torchattacks.APGD(w, eps=eps, steps=30)))
        except Exception:
            pass
        for aname, atk in probes:
            try:
                adv = atk(X, Y)
                r[aname] = float((w(adv).argmax(1) == Y).float().mean())
            except Exception as e:
                r[aname] = float("nan")
                print(f"    {aname} not applicable: {type(e).__name__}")
        r["worst_case"] = float(np.nanmin([r[k] for k in
                                           ("PGD", "DeepFool", "CW", "APGD")
                                           if k in r]))
        rows.append(r)
        print(f"  {tag:<20} clean {r['clean']:.4f}  PGD {r['PGD']:.4f}  "
              f"DeepFool {r['DeepFool']:.4f}  CW {r['CW']:.4f}")
        print(f"  {'':<20} grad-norm median {r['grad_norm_median']:.3e}  "
              f"frac<1e-6 {r['frac_grad_below_1e6']:.3f}")
    for a2 in rows[1:]:
        b = rows[0]
        print(f"\n  Change from {a2['training']}:")
        print(f"    clean          {a2['clean'] - b['clean']:+.4f}")
        for k in ("PGD", "DeepFool", "CW", "APGD"):
            if k in b and k in a2:
                print(f"    {k:<14} {a2[k] - b[k]:+.4f}   ({b[k]:.4f} -> {a2[k]:.4f})")
        print(f"    WORST CASE     {a2['worst_case'] - b['worst_case']:+.4f}   "
              f"({b['worst_case']:.4f} -> {a2['worst_case']:.4f})")
        print(f"    grad-norm med  {b['grad_norm_median']:.2e} -> "
              f"{a2['grad_norm_median']:.2e}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600_000)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--only", nargs="*", default=["imbalance", "adversarial"])
    ap.add_argument("--out", default="mitigations.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 74)
    print("Mitigations for the two fixable negatives")
    print("=" * 74)
    X, y, feat = load(a.rows)
    Xtr0, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.3, random_state=SEED,
                                             stratify=y)
    Xva0, Xte0, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5,
                                            random_state=SEED, stratify=ytmp)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                             random_state=SEED, subsample=200_000)
    Xtr = qt.fit_transform(Xtr0).astype(np.float32)
    Xva = qt.transform(Xva0).astype(np.float32)
    Xte = qt.transform(Xte0).astype(np.float32)

    rows = []
    if "imbalance" in a.only:
        rows += fix_imbalance(Xtr, ytr, Xva, yva, Xte, yte, dev)
        pd.DataFrame(rows).to_csv(a.out.replace(".json", "_imbalance.csv"), index=False)
    if "adversarial" in a.only:
        rows += fix_adversarial(Xtr, ytr, Xva, yva, Xte, yte, dev, eps=a.eps)
    pd.DataFrame(rows).to_csv(a.out.replace(".json", ".csv"), index=False)
    json.dump(rows, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out.replace('.json', '.csv')}")


if __name__ == "__main__":
    main()
