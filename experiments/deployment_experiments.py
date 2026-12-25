import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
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


def load(max_rows, chunk=500_000):
    rng = np.random.default_rng(SEED)
    header = pd.read_csv(CSV, nrows=1)
    res, lab, pri = [], [], []
    for ch in pd.read_csv(CSV, chunksize=chunk):
        res.append(ch.iloc[:, :-1].values.astype(np.float32))
        lab.append(ch["source_device"].astype(str).str.lower().values.astype(object))
        pri.append(rng.random(len(ch)))
        P = np.concatenate(pri)
        if len(P) > max_rows:
            X, L = np.concatenate(res), np.concatenate(lab)
            k = np.argpartition(P, max_rows)[:max_rows]
            res, lab, pri = [X[k]], [L[k]], [P[k]]
    X, L = np.concatenate(res), np.concatenate(lab)
    y = np.full(len(L), -1, dtype=np.int64)
    Ls = L.astype(str)
    y[np.char.find(Ls, "benign") >= 0] = 0
    y[np.char.find(Ls, "mirai") >= 0] = 1
    y[np.char.find(Ls, "gafgyt") >= 0] = 2
    assert (y >= 0).all()
    devs = sorted({s.split(".")[0] for s in Ls}, key=int)
    print(f"  {len(X):,} rows, devices {devs}, classes "
          f"{[int((y==c).sum()) for c in (0,1,2)]}")
    return X, y, list(header.columns[:-1])


def build_tecsar(n_feat, n_cls, dev):
    import ast
    src = open(os.path.join(REPO, "sota_comparison.py")).read()
    tree = ast.parse(src)
    want = {"SEBlock", "MultiHeadAttentionWithSE", "EnhancedTECSAR"}
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in want]
    ns = {"torch": torch, "nn": nn, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "sota", "exec"), ns)
    return ns["EnhancedTECSAR"](n_feat, n_cls).to(dev), ns


def fit(model, Xtr, ytr, Xva, yva, dev, epochs=20, bs=2048, lr=1e-3):
    tr = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=bs, shuffle=True, num_workers=8, pin_memory=True,
                    persistent_workers=True)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, state, pat = -1, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad()
            o = model(xb)
            loss = crit(o[0], yb) + 0.3 * sum(crit(a, yb) for a in o[1]) \
                if isinstance(o, tuple) else crit(o, yb)
            loss.backward(); opt.step()
        acc = evaluate(model, Xva, yva, dev)["accuracy"]
        if acc > best:
            best, pat = acc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 6:
                break
    model.load_state_dict(state)
    return model


@torch.no_grad()
def evaluate(model, X, y, dev, bs=4096):
    model.eval(); P = []
    for i in range(0, len(X), bs):
        o = model(torch.from_numpy(X[i:i + bs]).to(dev))
        o = o[0] if isinstance(o, tuple) else o
        P.append(o.argmax(1).cpu().numpy())
    p = np.concatenate(P)
    return dict(accuracy=accuracy_score(y, p),
                balanced_accuracy=balanced_accuracy_score(y, p),
                f1_macro=f1_score(y, p, average="macro", zero_division=0))


class Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(x)
        return o[0] if isinstance(o, tuple) else o


def exp_adversarial(model, Xte, yte, dev, out, n=6000):
    import torchattacks
    w = Wrap(model).to(dev).eval()
    idx = np.random.default_rng(SEED).choice(len(Xte), min(n, len(Xte)), replace=False)
    X = torch.from_numpy(Xte[idx]).to(dev)
    Y = torch.from_numpy(yte[idx]).to(dev)
    clean = (w(X).argmax(1) == Y).float().mean().item()
    print(f"\n  clean accuracy on the attack subset: {clean:.4f}")

    rows = []
    atks = [
        ("FGSM eps=0.01", torchattacks.FGSM(w, eps=0.01)),
        ("FGSM eps=0.05", torchattacks.FGSM(w, eps=0.05)),
        ("FGSM eps=0.10", torchattacks.FGSM(w, eps=0.10)),
        ("PGD eps=0.01", torchattacks.PGD(w, eps=0.01, alpha=0.002, steps=20)),
        ("PGD eps=0.05", torchattacks.PGD(w, eps=0.05, alpha=0.01, steps=20)),
        ("PGD-10restart eps=0.01",
         torchattacks.PGD(w, eps=0.01, alpha=0.002, steps=20, random_start=True)),
        ("DeepFool", torchattacks.DeepFool(w, steps=20)),
        ("CW (L2)", torchattacks.CW(w, c=1, kappa=0, steps=50, lr=0.01)),
        ("AutoAttack-lite (APGD)", torchattacks.APGD(w, eps=0.05, steps=20)),
        ("Square (black-box)", torchattacks.Square(w, eps=0.05, n_queries=500)),
    ]
    for name, atk in atks:
        t0 = time.time()
        try:
            adv = atk(X, Y)
            acc = (w(adv).argmax(1) == Y).float().mean().item()
            l2 = (adv - X).flatten(1).norm(dim=1).mean().item()
            rows.append(dict(experiment="adversarial", attack=name, accuracy=acc,
                             drop=clean - acc, mean_l2=l2, secs=time.time() - t0))
            print(f"  {name:<24} acc {acc:.4f}  drop {clean-acc:+.4f}  "
                  f"L2 {l2:.4f}  ({time.time()-t0:.0f}s)")
        except Exception as e:
            print(f"  {name:<24} FAILED: {type(e).__name__}: {e}")

    print("\n  gradient-masking diagnostics:")
    Xg = X.clone().requires_grad_(True)
    loss = F.cross_entropy(w(Xg), Y)
    g = torch.autograd.grad(loss, Xg)[0]
    gn = g.flatten(1).norm(dim=1)
    print(f"    input-gradient L2 norm: mean {gn.mean():.4e} "
          f"median {gn.median():.4e} frac<1e-6 {(gn < 1e-6).float().mean():.3f}")
    rows.append(dict(experiment="adversarial", attack="grad_norm_mean",
                     accuracy=float(gn.mean()), drop=float((gn < 1e-6).float().mean()),
                     mean_l2=float(gn.median()), secs=0))

    pgd05 = [r for r in rows if r["attack"] == "PGD eps=0.05"]
    sq = [r for r in rows if r["attack"].startswith("Square")]
    if pgd05 and sq:
        verdict = ("MASKING INDICATED: black-box beats white-box at equal eps"
                   if sq[0]["accuracy"] < pgd05[0]["accuracy"]
                   else "no masking indicated by the black-box comparison")
        print(f"    white-box PGD {pgd05[0]['accuracy']:.4f} vs "
              f"black-box Square {sq[0]['accuracy']:.4f} -> {verdict}")
    json.dump(rows, open(out, "w"), indent=1)
    return rows


def exp_imbalance(Xtr, ytr, Xva, yva, Xte, yte, feat, dev, ratios=(0.99, 0.999)):
    print("\n" + "=" * 70)
    print("extreme class imbalance")
    print("=" * 70)
    rng = np.random.default_rng(SEED)
    rows = []
    for r in ratios:
        ben = np.flatnonzero(ytr == 0)
        atk = np.flatnonzero(ytr != 0)
        n_atk = max(10, int(len(ben) * (1 - r) / r))
        sel = np.concatenate([ben, rng.choice(atk, min(n_atk, len(atk)), replace=False)])
        rng.shuffle(sel)
        frac = (ytr[sel] == 0).mean()
        set_seed(0)
        m, _ = build_tecsar(Xtr.shape[1], 3, dev)
        m = fit(m, Xtr[sel], ytr[sel], Xva, yva, dev)
        e = evaluate(m, Xte, yte, dev)
        rows.append(dict(experiment="imbalance", benign_frac=float(frac),
                         n_train=len(sel), **e))
        print(f"  benign {100*frac:.1f}%  n={len(sel):,}  acc {e['accuracy']:.4f}  "
              f"bacc {e['balanced_accuracy']:.4f}  f1m {e['f1_macro']:.4f}")
    return rows


def exp_compression(model, Xte, yte, dev):
    print("\n" + "=" * 70)
    print("pruning and INT8 quantisation")
    print("=" * 70)
    import torch.nn.utils.prune as prune
    rows = []
    base = evaluate(model, Xte, yte, dev)
    n_par = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    rows.append(dict(experiment="compression", variant="dense fp32",
                     sparsity=0.0, size_mb=size_mb, params=n_par, **base))
    print(f"  dense fp32        acc {base['accuracy']:.4f}  {size_mb:.2f} MB  {n_par:,} params")

    for amount in (0.5, 0.7, 0.9):
        m = copy.deepcopy(model)
        mods = [(mm, "weight") for mm in m.modules()
                if isinstance(mm, (nn.Linear, nn.Conv1d))]
        prune.global_unstructured(mods, pruning_method=prune.L1Unstructured,
                                  amount=amount)
        for mm, nme in mods:
            prune.remove(mm, nme)
        e = evaluate(m, Xte, yte, dev)
        nz = sum(int((p != 0).sum()) for p in m.parameters())
        rows.append(dict(experiment="compression", variant=f"pruned {int(amount*100)}%",
                         sparsity=amount, size_mb=nz * 4 / 1e6, params=nz, **e))
        print(f"  pruned {int(amount*100):>2}%        acc {e['accuracy']:.4f}  "
              f"{nz*4/1e6:.2f} MB  {nz:,} nonzero")

    mc = copy.deepcopy(model).cpu().eval()
    q = torch.quantization.quantize_dynamic(mc, {nn.Linear}, dtype=torch.qint8)
    e = evaluate(q, Xte, yte, torch.device("cpu"))
    qsize = sum(p.numel() * p.element_size() for p in q.parameters()) / 1e6
    rows.append(dict(experiment="compression", variant="INT8 dynamic (Linear)",
                     sparsity=0.0, size_mb=qsize, params=0, **e))
    print(f"  INT8 dynamic      acc {e['accuracy']:.4f}  {qsize:.2f} MB (Linear layers)")
    return rows


def exp_encrypted(Xtr, ytr, Xva, yva, Xte, yte, feat, dev):
    print("\n" + "=" * 70)
    print("encrypted traffic")
    print("=" * 70)
    size_like = [i for i, n in enumerate(feat)
                 if any(k in n for k in ("magnitude", "radius", "variance",
                                         "std", "covariance", "weight"))]
    print(f"  size/volume-derived features affected by TLS padding: "
          f"{len(size_like)} of {len(feat)}")
    set_seed(0)
    m, _ = build_tecsar(Xtr.shape[1], 3, dev)
    m = fit(m, Xtr, ytr, Xva, yva, dev)
    rows = [dict(experiment="encrypted", variant="cleartext", **evaluate(m, Xte, yte, dev))]
    print(f"  cleartext                  acc {rows[0]['accuracy']:.4f}")
    rng = np.random.default_rng(SEED)
    for blk, ovh in ((16, 29), (32, 29)):
        Xp = Xte.copy()
        s = Xp[:, size_like]
        step = blk / 1500.0
        Xp[:, size_like] = np.ceil(s / step) * step + ovh / 1500.0
        e = evaluate(m, Xp, yte, dev)
        rows.append(dict(experiment="encrypted",
                         variant=f"TLS sim blk={blk} ovh={ovh}", **e))
        print(f"  TLS sim blk={blk:<3} ovh={ovh}     acc {e['accuracy']:.4f}  "
              f"bacc {e['balanced_accuracy']:.4f}")
    return rows


def exp_se_stages(Xtr, ytr, Xva, yva, Xte, yte, dev, seeds=(0, 1, 2)):
    print("\n" + "=" * 70)
    print("single-stage vs multi-stage SE")
    print("=" * 70)
    rows = []
    for n_se in (0, 1, 2, 3):
        accs = []
        for sd in seeds:
            set_seed(sd)
            m, ns = build_tecsar(Xtr.shape[1], 3, dev)
            for bi, blk in enumerate(m.conv_blocks):
                if bi >= n_se:
                    for j, sub in enumerate(blk):
                        if type(sub).__name__ == "SEBlock":
                            blk[j] = nn.Identity()
            m = fit(m, Xtr, ytr, Xva, yva, dev)
            accs.append(evaluate(m, Xte, yte, dev)["balanced_accuracy"])
        rows.append(dict(experiment="se_stages", n_se_stages=n_se,
                         bacc_mean=float(np.mean(accs)), bacc_std=float(np.std(accs))))
        print(f"  SE in first {n_se} of 3 blocks: bacc {np.mean(accs):.5f} "
              f"+/- {np.std(accs):.5f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=800_000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--only", nargs="*",
                    default=["adversarial", "imbalance", "compression",
                             "encrypted", "se_stages"])
    ap.add_argument("--out", default="deployment_experiments.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print("Deployment experiment suite (9 devices, quantile prep)")
    print("=" * 78)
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
    print(f"  train {len(Xtr):,} val {len(Xva):,} test {len(Xte):,}")

    all_rows = []
    base_model = None
    if {"adversarial", "compression"} & set(a.only):
        print("\n  training the base model for adversarial/compression...")
        set_seed(0)
        base_model, _ = build_tecsar(Xtr.shape[1], 3, dev)
        base_model = fit(base_model, Xtr, ytr, Xva, yva, dev, epochs=a.epochs)
        print(f"  base model: {evaluate(base_model, Xte, yte, dev)}")

    if "adversarial" in a.only:
        print("\n" + "=" * 70 + "\nadversarial\n" + "=" * 70)
        all_rows += exp_adversarial(base_model, Xte, yte, dev,
                                    a.out.replace(".json", "_adv.json"))
    if "se_stages" in a.only:
        all_rows += exp_se_stages(Xtr, ytr, Xva, yva, Xte, yte, dev)
    if "imbalance" in a.only:
        all_rows += exp_imbalance(Xtr, ytr, Xva, yva, Xte, yte, feat, dev)
    if "encrypted" in a.only:
        all_rows += exp_encrypted(Xtr, ytr, Xva, yva, Xte, yte, feat, dev)
    if "compression" in a.only:
        all_rows += exp_compression(base_model, Xte, yte, dev)

    pd.DataFrame(all_rows).to_csv(a.out.replace(".json", ".csv"), index=False)
    json.dump(all_rows, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out.replace('.json', '.csv')}")


if __name__ == "__main__":
    main()
