import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xdom_data

K = 128
SEED = 42


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Encoder(nn.Module):
    def __init__(self, n_in, k=K):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, k), nn.LayerNorm(k),
        )

    def forward(self, x):
        return self.net(x)


class SEGate(nn.Module):
    def __init__(self, k, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(k, k // r), nn.ReLU(),
                                nn.Linear(k // r, k), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class Trunk(nn.Module):
    def __init__(self, k=K, blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                lin=nn.Sequential(nn.Linear(k, k), nn.LayerNorm(k), nn.ReLU(),
                                  nn.Dropout(0.1)),
                se=SEGate(k),
            )) for _ in range(blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = x + b["se"](b["lin"](x))
        return x


class Head(nn.Module):
    def __init__(self, k=K):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


def moment_loss(a, b):
    if len(a) < 2 or len(b) < 2:
        return a.sum() * 0.0
    mean = (a.mean(0) - b.mean(0)).pow(2).mean()
    ca = torch.cov(a.T)
    cb = torch.cov(b.T)
    cov = (ca - cb).pow(2).mean()
    return mean + cov


def batches(n, bs, rng):
    if n == 0:
        return
    idx = rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def to_t(x, dev):
    return torch.as_tensor(x, device=dev)


def evaluate(enc, trunk, head, X, y, dev, bs=8192):
    enc.eval(); trunk.eval(); head.eval()
    ps, prob = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            o = head(trunk(enc(to_t(X[i:i + bs], dev))))
            prob.append(torch.softmax(o, 1)[:, 1].cpu().numpy())
            ps.append(o.argmax(1).cpu().numpy())
    p = np.concatenate(ps); pr = np.concatenate(prob)
    rec = [float((p[y == c] == c).mean()) if (y == c).any() else float("nan")
           for c in (0, 1)]
    return dict(acc=float(accuracy_score(y, p)),
                bacc=float(balanced_accuracy_score(y, p)),
                f1=float(f1_score(y, p, average="binary", zero_division=0)),
                auc=float(roc_auc_score(y, pr)) if len(np.unique(y)) > 1 else float("nan"),
                recall_benign=rec[0], recall_attack=rec[1],
                pred_attack_rate=float(p.mean()))


def train_source(data, sources, dev, epochs, bs, lr, align_w, log):
    encs = {s: Encoder(data[s]["dim"]).to(dev) for s in sources}
    trunk, head = Trunk().to(dev), Head().to(dev)
    params = [p for e in encs.values() for p in e.parameters()] \
        + list(trunk.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)

    Xs = {s: data[s]["Xtr"] for s in sources}
    ys = {s: data[s]["ytr"] for s in sources}
    steps = min(len(Xs[s]) for s in sources) // bs

    for ep in range(epochs):
        for e in encs.values():
            e.train()
        trunk.train(); head.train()
        gens = {s: batches(len(Xs[s]), bs, rng) for s in sources}
        tot_c = tot_a = 0.0
        for _ in range(steps):
            lat, loss_c = {}, 0.0
            for s in sources:
                try:
                    b = next(gens[s])
                except StopIteration:
                    gens[s] = batches(len(Xs[s]), bs, rng); b = next(gens[s])
                z = encs[s](to_t(Xs[s][b], dev))
                lat[s] = z
                loss_c = loss_c + F.cross_entropy(head(trunk(z)), to_t(ys[s][b], dev))
            loss_a = 0.0
            keys = list(lat)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    loss_a = loss_a + moment_loss(lat[keys[i]], lat[keys[j]])
            loss = loss_c / len(sources) + align_w * loss_a
            opt.zero_grad(); loss.backward(); opt.step()
            tot_c += float(loss_c) / len(sources); tot_a += float(loss_a)
        log(f"    src epoch {ep + 1}/{epochs} ce {tot_c / steps:.4f} align {tot_a / steps:.4f}")
    return encs, trunk, head


def adapt_zero(data, tgt, encs, trunk, head, dev, epochs, bs, lr, ent_w, log):
    for p in trunk.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(False)
    trunk.eval(); head.eval()
    for e in encs.values():
        e.eval()

    enc_t = Encoder(data[tgt]["dim"]).to(dev)
    opt = torch.optim.AdamW(enc_t.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    Xt = data[tgt]["Xtr"]
    src_lat_src = {s: data[s]["Xtr"] for s in encs}

    for ep in range(epochs):
        enc_t.train()
        tot_m = tot_e = 0.0
        n = 0
        for b in batches(len(Xt), bs, rng):
            zt = enc_t(to_t(Xt[b], dev))
            with torch.no_grad():
                zs = torch.cat([encs[s](to_t(
                    src_lat_src[s][rng.choice(len(src_lat_src[s]), min(bs, len(src_lat_src[s])),
                                              replace=False)], dev)) for s in encs])
            lm = moment_loss(zt, zs)
            p = torch.softmax(head(trunk(zt)), 1)
            ent = -(p * torch.log(p + 1e-8)).sum(1).mean()
            loss = lm + ent_w * ent
            opt.zero_grad(); loss.backward(); opt.step()
            tot_m += float(lm); tot_e += float(ent); n += 1
        log(f"    zero epoch {ep + 1}/{epochs} moment {tot_m / n:.4f} entropy {tot_e / n:.4f}")
    return enc_t


def pick_kshot(y, k, seed):
    rng = np.random.default_rng(seed)
    want = {0: k // 2, 1: k - k // 2}
    pools = {c: np.where(y == c)[0] for c in (0, 1)}
    take = {c: min(want[c], len(pools[c])) for c in (0, 1)}
    short = k - sum(take.values())
    for c in (0, 1):
        extra = min(short, len(pools[c]) - take[c])
        take[c] += extra
        short -= extra
    if short:
        raise ValueError(f"cannot draw {k} labelled samples, only {k - short} available")
    return np.concatenate([rng.choice(pools[c], take[c], replace=False) for c in (0, 1)])


def refine_kshot(data, tgt, enc_t, trunk, head, dev, k, epochs, lr, log, seed,
                 full=False):
    X, y = data[tgt]["Xtr"], data[tgt]["ytr"]
    sel = pick_kshot(y, k, seed)
    enc = Encoder(data[tgt]["dim"]).to(dev)
    enc.load_state_dict(enc_t.state_dict())
    import copy
    tr2 = copy.deepcopy(trunk) if full else trunk
    hd2 = copy.deepcopy(head) if full else head
    ps = list(enc.parameters())
    if full:
        for m in (tr2, hd2):
            for q in m.parameters():
                q.requires_grad_(True)
            ps += list(m.parameters())
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    xb, yb = to_t(X[sel], dev), to_t(y[sel], dev)
    for ep in range(epochs):
        enc.train()
        tr2.train() if full else tr2.eval()
        hd2.train() if full else hd2.eval()
        opt.zero_grad()
        loss = F.cross_entropy(hd2(tr2(enc(xb))), yb)
        loss.backward(); opt.step()
    log(f"    {k}-shot refine ({'full' if full else 'encoder-only'}) "
        f"ce {float(loss):.4f} on exactly {len(sel)} samples")
    return enc, tr2, hd2


def train_scratch(data, tgt, dev, k, epochs, lr, seed, log, frozen_trunk=False):
    set_seed(seed)
    X, y = data[tgt]["Xtr"], data[tgt]["ytr"]
    sel = pick_kshot(y, k, seed)
    enc, trunk, head = Encoder(data[tgt]["dim"]).to(dev), Trunk().to(dev), Head().to(dev)
    ps = list(enc.parameters())
    if not frozen_trunk:
        ps += list(trunk.parameters()) + list(head.parameters())
    else:
        for m in (trunk, head):
            for q in m.parameters():
                q.requires_grad_(False)
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    xb, yb = to_t(X[sel], dev), to_t(y[sel], dev)
    for _ in range(epochs):
        enc.train()
        trunk.train() if not frozen_trunk else trunk.eval()
        head.train() if not frozen_trunk else head.eval()
        opt.zero_grad()
        F.cross_entropy(head(trunk(enc(xb))), yb).backward()
        opt.step()
    return enc, trunk, head


def naive_column_alignment(data, tgt, encs, trunk, head, dev, log):
    src = max(encs, key=lambda s: data[s]["dim"])
    n_src = data[src]["dim"]
    Xte = data[tgt]["Xte"]
    Z = np.zeros((len(Xte), n_src), dtype=np.float32)
    m = min(n_src, Xte.shape[1])
    Z[:, :m] = Xte[:, :m]
    log(f"    naive: feeding {tgt} (dim {Xte.shape[1]}) into {src} encoder "
        f"(dim {n_src}), {m} columns positionally aligned, "
        f"{max(0, n_src - m)} zero-padded")
    return evaluate(encs[src], trunk, head, Z, data[tgt]["yte"], dev)


def source_centroids(encs, trunk, data, dev, bs=8192, cap=40_000):
    sums = {0: None, 1: None}
    counts = {0: 0, 1: 0}
    trunk.eval()
    rng = np.random.default_rng(SEED)
    for s, enc in encs.items():
        enc.eval()
        n = len(data[s]["Xtr"])
        idx = rng.choice(n, min(cap, n), replace=False)
        X, y = data[s]["Xtr"][idx], data[s]["ytr"][idx]
        with torch.no_grad():
            for i in range(0, len(X), bs):
                z = trunk(enc(to_t(X[i:i + bs], dev)))
                yb = y[i:i + bs]
                for c in (0, 1):
                    m = yb == c
                    if not m.any():
                        continue
                    v = z[to_t(m.astype(np.uint8), dev).bool()].sum(0)
                    sums[c] = v if sums[c] is None else sums[c] + v
                    counts[c] += int(m.sum())
    assert counts[0] and counts[1], "source centroids need both classes"
    return {c: (sums[c] / counts[c]) for c in (0, 1)}, counts


def eval_centroid(enc_t, trunk, cents, X, y, dev, bs=8192):
    enc_t.eval(); trunk.eval()
    ps, sc = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            z = trunk(enc_t(to_t(X[i:i + bs], dev)))
            d0 = (z - cents[0]).pow(2).sum(1)
            d1 = (z - cents[1]).pow(2).sum(1)
            ps.append((d1 < d0).long().cpu().numpy())
            sc.append((d0 - d1).cpu().numpy())
    p = np.concatenate(ps); score = np.concatenate(sc)
    rec = [float((p[y == c] == c).mean()) if (y == c).any() else float("nan")
           for c in (0, 1)]
    return dict(acc=float(accuracy_score(y, p)),
                bacc=float(balanced_accuracy_score(y, p)),
                f1=float(f1_score(y, p, average="binary", zero_division=0)),
                auc=float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan"),
                recall_benign=rec[0], recall_attack=rec[1],
                pred_attack_rate=float(p.mean()))


def eval_polarity_fixed(enc_t, trunk, head, data, tgt, dev, n_label, seed):
    X, y = data[tgt]["Xtr"], data[tgt]["ytr"]
    sel = pick_kshot(y, n_label, seed)
    enc_t.eval(); trunk.eval(); head.eval()
    with torch.no_grad():
        pr = torch.softmax(head(trunk(enc_t(to_t(X[sel], dev)))), 1)[:, 1].cpu().numpy()
    flip = bool(np.mean(pr[y[sel] == 1]) < np.mean(pr[y[sel] == 0])) \
        if (y[sel] == 1).any() and (y[sel] == 0).any() else False

    Xte, yte = data[tgt]["Xte"], data[tgt]["yte"]
    ps, sc = [], []
    with torch.no_grad():
        for i in range(0, len(Xte), 8192):
            q = torch.softmax(head(trunk(enc_t(to_t(Xte[i:i + 8192], dev)))), 1)[:, 1]
            q = 1.0 - q if flip else q
            sc.append(q.cpu().numpy()); ps.append((q > 0.5).long().cpu().numpy())
    p = np.concatenate(ps); score = np.concatenate(sc)
    rec = [float((p[yte == c] == c).mean()) if (yte == c).any() else float("nan")
           for c in (0, 1)]
    return dict(acc=float(accuracy_score(yte, p)),
                bacc=float(balanced_accuracy_score(yte, p)),
                f1=float(f1_score(yte, p, average="binary", zero_division=0)),
                auc=float(roc_auc_score(yte, score)) if len(np.unique(yte)) > 1 else float("nan"),
                recall_benign=rec[0], recall_attack=rec[1],
                pred_attack_rate=float(p.mean())), flip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--src-epochs", type=int, default=8)
    ap.add_argument("--zero-epochs", type=int, default=6)
    ap.add_argument("--shot-epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--align-w", type=float, default=1.0)
    ap.add_argument("--ent-w", type=float, default=0.1)
    ap.add_argument("--shots", type=int, nargs="*", default=[10, 100, 1000])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--out", default="xdom_results.json")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {dev}\n")
    data = xdom_data.load_all(max_rows=a.rows)
    domains = list(data)

    def log(m):
        print(m, flush=True)

    rows = []
    for tgt in domains:
        sources = [d for d in domains if d != tgt]
        print(f"\n{'=' * 78}\nTARGET {tgt}  (sources: {', '.join(sources)})\n{'=' * 78}")
        for seed in a.seeds:
            set_seed(seed)
            t0 = time.time()
            encs, trunk, head = train_source(data, sources, dev, a.src_epochs,
                                             a.bs, a.lr, a.align_w, log)

            for s in sources:
                m = evaluate(encs[s], trunk, head, data[s]["Xte"], data[s]["yte"], dev)
                rows.append(dict(target=tgt, seed=seed, protocol=f"source-indomain:{s}", **m))
                log(f"    in-domain {s}: acc {m['acc']:.4f} f1 {m['f1']:.4f}")

            m = naive_column_alignment(data, tgt, encs, trunk, head, dev, log)
            rows.append(dict(target=tgt, seed=seed, protocol="naive-column", **m))
            log(f"  naive-column   acc {m['acc']:.4f} f1 {m['f1']:.4f} "
                f"rec_b {m['recall_benign']:.3f} rec_a {m['recall_attack']:.3f}")

            enc_t = adapt_zero(data, tgt, encs, trunk, head, dev,
                               a.zero_epochs, a.bs, a.lr, a.ent_w, log)
            m = evaluate(enc_t, trunk, head, data[tgt]["Xte"], data[tgt]["yte"], dev)
            rows.append(dict(target=tgt, seed=seed, protocol="zero-label", **m))
            log(f"  zero-label     acc {m['acc']:.4f} bacc {m['bacc']:.4f} f1 {m['f1']:.4f} "
                f"rec_b {m['recall_benign']:.3f} rec_a {m['recall_attack']:.3f} "
                f"auc {m['auc']:.4f}")

            cents, ccnt = source_centroids(encs, trunk, data, dev)
            m = eval_centroid(enc_t, trunk, cents, data[tgt]["Xte"], data[tgt]["yte"], dev)
            rows.append(dict(target=tgt, seed=seed, protocol="zero-label-centroid", **m))
            log(f"  zero-label-centroid       acc {m['acc']:.4f} bacc {m['bacc']:.4f} "
                f"auc {m['auc']:.4f} (source centroids from {ccnt[0]:,} benign / "
                f"{ccnt[1]:,} attack)")

            for nl in (2, 10):
                m, flip = eval_polarity_fixed(data=data, tgt=tgt, enc_t=enc_t, trunk=trunk,
                                              head=head, dev=dev, n_label=nl, seed=seed)
                rows.append(dict(target=tgt, seed=seed, protocol=f"zero-label-polarity{nl}", **m))
                log(f"  zero-label-polarity{nl:<2}     acc {m['acc']:.4f} bacc {m['bacc']:.4f} "
                    f"auc {m['auc']:.4f} (flipped={flip})")

            for k in a.shots:
                arms = [
                    (f"transfer-{k}shot-enc",
                     lambda: refine_kshot(data, tgt, enc_t, trunk, head, dev, k,
                                          a.shot_epochs, a.lr, log, seed, full=False)),
                    (f"transfer-{k}shot-full",
                     lambda: refine_kshot(data, tgt, enc_t, trunk, head, dev, k,
                                          a.shot_epochs, a.lr, log, seed, full=True)),
                    (f"scratch-{k}shot-full",
                     lambda: train_scratch(data, tgt, dev, k, a.shot_epochs, a.lr,
                                           seed, log, frozen_trunk=False)),
                    (f"scratch-{k}shot-frozen",
                     lambda: train_scratch(data, tgt, dev, k, a.shot_epochs, a.lr,
                                           seed, log, frozen_trunk=True)),
                ]
                for pname, fn in arms:
                    e2, t2, h2 = fn()
                    m = evaluate(e2, t2, h2, data[tgt]["Xte"], data[tgt]["yte"], dev)
                    rows.append(dict(target=tgt, seed=seed, protocol=pname, **m))
                    log(f"  {pname:<26} acc {m['acc']:.4f} bacc {m['bacc']:.4f} "
                        f"f1 {m['f1']:.4f} auc {m['auc']:.4f}")

            log(f"  seed {seed} done in {time.time() - t0:.0f}s")
            with open(a.out, "w") as f:
                json.dump(rows, f, indent=1)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(a.out.replace(".json", ".csv"), index=False)
    piv = (df[~df.protocol.str.startswith("source-indomain")]
           .groupby(["target", "protocol"])[["acc", "bacc", "auc"]]
           .agg(["mean", "std"]).round(4))
    print(f"\n{'=' * 78}\nRESULT by target domain and protocol\n{'=' * 78}")
    print(piv.to_string())
    print(f"\nwrote {a.out} and {a.out.replace('.json', '.csv')}")


if __name__ == "__main__":
    main()
