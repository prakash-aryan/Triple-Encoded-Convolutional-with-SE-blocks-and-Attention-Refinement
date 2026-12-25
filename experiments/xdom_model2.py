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
from xdom_model import batches, pick_kshot, to_t

K = 128
SEED = 42
N_CLS = 2


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LinearEncoder(nn.Module):
    def __init__(self, n_in, k=K):
        super().__init__()
        self.lin = nn.Linear(n_in, k)
        self.norm = nn.LayerNorm(k)

    def forward(self, x):
        return self.norm(self.lin(x))


class SEGate(nn.Module):
    def __init__(self, k, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(k, k // r), nn.ReLU(),
                                nn.Linear(k // r, k), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class Trunk(nn.Module):
    def __init__(self, k=K, blocks=5, hidden=256):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                mlp=nn.Sequential(nn.Linear(k, hidden), nn.LayerNorm(hidden),
                                  nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, k), nn.LayerNorm(k)),
                se=SEGate(k),
            )) for _ in range(blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = x + b["se"](b["mlp"](x))
        return x


class Prototypes(nn.Module):
    def __init__(self, k=K, scale=1.0, margin=None, n_cls=2):
        super().__init__()
        self.n_cls = n_cls
        self.p = nn.Parameter(torch.randn(n_cls, k) * 0.5)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(scale))))
        self.margin = float(k) / 4.0 if margin is None else float(margin)

    def logits(self, z):
        d = torch.cdist(z, self.p).pow(2)
        return -d * torch.exp(self.log_scale.clamp(-4.0, 2.0))

    def separation(self):
        d = torch.cdist(self.p, self.p).pow(2)
        d = d + torch.eye(self.n_cls, device=d.device) * 1e9
        return d.min()

    def collapse_penalty(self):
        return F.relu(self.margin - self.separation()) / self.margin

TRUNK_FACTORY = Trunk


def moments(z):
    return z.mean(0), torch.cov(z.T)


def align_pair(a, b):
    if len(a) < 2 or len(b) < 2:
        return a.sum() * 0.0
    ma, ca = moments(a)
    mb, cb = moments(b)
    return (ma - mb).pow(2).mean() + (ca - cb).pow(2).mean()


def _safe_auc(y, s):
    try:
        u = np.unique(y)
        if len(u) < 2:
            return float("nan")
        if s.ndim == 1:
            return float(roc_auc_score(y, s))
        return float(roc_auc_score(y, s, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def evaluate(enc, trunk, proto, X, y, dev, bs=8192):
    enc.eval(); trunk.eval(); proto.eval()
    ps, sc = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lg = proto.logits(trunk(enc(to_t(X[i:i + bs], dev))))
            pr = torch.softmax(lg, 1)
            sc.append((pr[:, 1] if pr.shape[1] == 2 else pr).cpu().numpy())
            ps.append(lg.argmax(1).cpu().numpy())
    p = np.concatenate(ps); s = np.concatenate(sc)
    rec = [float((p[y == c] == c).mean()) if (y == c).any() else float("nan")
           for c in range(max(2, N_CLS))]
    return dict(acc=float(accuracy_score(y, p)),
                bacc=float(balanced_accuracy_score(y, p)),
                f1=float(f1_score(y, p, average="macro", zero_division=0)),
                auc=_safe_auc(y, s),
                recall_benign=rec[0], recall_attack=rec[1],
                per_class_recall=";".join(f"{v:.4f}" for v in rec),
                pred_attack_rate=float(p.mean()))


def train_source(data, sources, dev, epochs, bs, lr, align_w, proto_w, log,
                 dom_per_step=None):
    encs = {s: LinearEncoder(data[s]["dim"]).to(dev) for s in sources}
    trunk, proto = TRUNK_FACTORY().to(dev), Prototypes(n_cls=N_CLS).to(dev)
    params = [p for e in encs.values() for p in e.parameters()] \
        + list(trunk.parameters()) + list(proto.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    Xs = {s: data[s]["Xtr"] for s in sources}
    ys = {s: data[s]["ytr"] for s in sources}
    steps = max(1, min(len(Xs[s]) for s in sources) // bs)
    k_dom = len(sources) if not dom_per_step else min(dom_per_step, len(sources))
    if k_dom < len(sources):
        log(f"    sampling {k_dom} of {len(sources)} source domains per step")

    for ep in range(epochs):
        for e in encs.values():
            e.train()
        trunk.train(); proto.train()
        gens = {s: batches(len(Xs[s]), bs, rng) for s in sources}
        agg = dict(ce=0.0, al=0.0, pr=0.0)
        for _ in range(steps):
            per_class = {c: [] for c in range(N_CLS)}
            loss_ce = 0.0
            step_doms = (sources if k_dom == len(sources)
                         else list(rng.choice(sources, k_dom, replace=False)))
            for s in step_doms:
                try:
                    b = next(gens[s])
                except StopIteration:
                    gens[s] = batches(len(Xs[s]), bs, rng); b = next(gens[s])
                z = trunk(encs[s](to_t(Xs[s][b], dev)))
                yb = to_t(ys[s][b], dev)
                loss_ce = loss_ce + F.cross_entropy(proto.logits(z), yb)
                for c in range(N_CLS):
                    m = yb == c
                    if m.sum() > 1:
                        per_class[c].append(z[m])

            loss_al, n_pairs = 0.0, 0
            for c in range(N_CLS):
                L = per_class[c]
                for i in range(len(L)):
                    for j in range(i + 1, len(L)):
                        loss_al = loss_al + align_pair(L[i], L[j])
                        n_pairs += 1
            if n_pairs:
                loss_al = loss_al / n_pairs

            loss_pr = proto.collapse_penalty()

            loss = loss_ce / len(sources) + align_w * loss_al + proto_w * loss_pr
            opt.zero_grad(); loss.backward(); opt.step()
            agg["ce"] += float(loss_ce) / len(sources)
            agg["al"] += float(loss_al); agg["pr"] += float(loss_pr)
        log(f"    src ep {ep + 1}/{epochs} ce {agg['ce'] / steps:.4f} "
            f"align {agg['al'] / steps:.4f} sep {float(proto.separation()):.2f}")
    return encs, trunk, proto


def adapt_zero_once(data, tgt, encs, trunk, proto, dev, epochs, bs, lr, ent_w,
                    log, div_w, init_seed):
    torch.manual_seed(init_seed)
    enc_t, obj = _adapt_core(data, tgt, encs, trunk, proto, dev, epochs, bs, lr,
                             ent_w, log, div_w)
    return enc_t, obj


def adapt_zero(data, tgt, encs, trunk, proto, dev, epochs, bs, lr, ent_w, log,
               div_w=1.0, restarts=1, seed=0):
    best, best_obj = None, float("inf")
    for r in range(restarts):
        enc_t, obj = adapt_zero_once(data, tgt, encs, trunk, proto, dev, epochs,
                                     bs, lr, ent_w, log, div_w,
                                     init_seed=seed * 100 + r)
        log(f"    restart {r + 1}/{restarts}: unsupervised objective {obj:.5f}"
            + ("  <- best so far" if obj < best_obj else ""))
        if obj < best_obj:
            best, best_obj = enc_t, obj
    return best


def _adapt_core(data, tgt, encs, trunk, proto, dev, epochs, bs, lr, ent_w, log,
                div_w=1.0):
    for m in (trunk, proto):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
    for e in encs.values():
        e.eval()

    enc_t = LinearEncoder(data[tgt]["dim"]).to(dev)
    opt = torch.optim.AdamW(enc_t.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    Xt = data[tgt]["Xtr"]
    src = {s: data[s]["Xtr"] for s in encs}

    for ep in range(epochs):
        enc_t.train()
        tot = dict(m=0.0, e=0.0, d=0.0); n = 0
        for b in batches(len(Xt), bs, rng):
            zt = trunk(enc_t(to_t(Xt[b], dev)))
            with torch.no_grad():
                zs = torch.cat([trunk(encs[s](to_t(
                    src[s][rng.choice(len(src[s]), min(bs, len(src[s])), replace=False)],
                    dev))) for s in encs])
            lm = align_pair(zt, zs)
            p = torch.softmax(proto.logits(zt), 1)
            ent = -(p * torch.log(p + 1e-8)).sum(1).mean()
            pbar = p.mean(0)
            div = -(pbar * torch.log(pbar + 1e-8)).sum()
            loss = lm + ent_w * ent - div_w * div
            opt.zero_grad(); loss.backward(); opt.step()
            tot["m"] += float(lm); tot["e"] += float(ent); tot["d"] += float(div); n += 1
        log(f"    zero ep {ep + 1}/{epochs} moment {tot['m'] / n:.4f} "
            f"ent {tot['e'] / n:.4f} div {tot['d'] / n:.4f}")
    final_obj = (tot["m"] + ent_w * tot["e"] - div_w * tot["d"]) / max(n, 1)
    return enc_t, final_obj


def polarity_probe(data, tgt, enc_t, trunk, proto, dev, n_label, seed):
    X, y = data[tgt]["Xtr"], data[tgt]["ytr"]
    sel = pick_kshot(y, n_label, seed)
    enc_t.eval(); trunk.eval(); proto.eval()
    with torch.no_grad():
        pr = torch.softmax(proto.logits(trunk(enc_t(to_t(X[sel], dev)))), 1)[:, 1].cpu().numpy()
    ys = y[sel]
    if not ((ys == 1).any() and (ys == 0).any()):
        return None, False
    flip = bool(pr[ys == 1].mean() < pr[ys == 0].mean())
    Xte, yte = data[tgt]["Xte"], data[tgt]["yte"]
    ps, sc = [], []
    with torch.no_grad():
        for i in range(0, len(Xte), 8192):
            q = torch.softmax(proto.logits(trunk(enc_t(to_t(Xte[i:i + 8192], dev)))), 1)[:, 1]
            q = 1.0 - q if flip else q
            sc.append(q.cpu().numpy()); ps.append((q > 0.5).long().cpu().numpy())
    p = np.concatenate(ps); s = np.concatenate(sc)
    rec = [float((p[yte == c] == c).mean()) if (yte == c).any() else float("nan")
           for c in (0, 1)]
    return dict(acc=float(accuracy_score(yte, p)),
                bacc=float(balanced_accuracy_score(yte, p)),
                f1=float(f1_score(yte, p, average="binary", zero_division=0)),
                auc=float(roc_auc_score(yte, s)) if len(np.unique(yte)) > 1 else float("nan"),
                recall_benign=rec[0], recall_attack=rec[1],
                per_class_recall=";".join(f"{v:.4f}" for v in rec),
                pred_attack_rate=float(p.mean())), flip


def fit_k(data, tgt, dev, k, epochs, lr, seed, log, init=None, trunk=None,
          proto=None, train_trunk=False):
    import copy
    X, y = data[tgt]["Xtr"], data[tgt]["ytr"]
    sel = pick_kshot(y, k, seed)
    enc = LinearEncoder(data[tgt]["dim"]).to(dev)
    if init is not None:
        enc.load_state_dict(init.state_dict())
    tr = copy.deepcopy(trunk) if trunk is not None else TRUNK_FACTORY().to(dev)
    pc = copy.deepcopy(proto) if proto is not None else Prototypes(n_cls=N_CLS).to(dev)
    ps = list(enc.parameters())
    if train_trunk:
        for m in (tr, pc):
            for q in m.parameters():
                q.requires_grad_(True)
            ps += list(m.parameters())
    else:
        for m in (tr, pc):
            for q in m.parameters():
                q.requires_grad_(False)
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    xb, yb = to_t(X[sel], dev), to_t(y[sel], dev)
    for _ in range(epochs):
        enc.train()
        tr.train() if train_trunk else tr.eval()
        opt.zero_grad()
        F.cross_entropy(pc.logits(tr(enc(xb))), yb).backward()
        opt.step()
    return enc, tr, pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--src-epochs", type=int, default=10)
    ap.add_argument("--zero-epochs", type=int, default=6)
    ap.add_argument("--shot-epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--align-w", type=float, default=1.0)
    ap.add_argument("--proto-w", type=float, default=1.0)
    ap.add_argument("--ent-w", type=float, default=1.0)
    ap.add_argument("--div-w", type=float, default=1.0)
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--skip-zero", action="store_true",
                    help="skip unsupervised adaptation")
    ap.add_argument("--shots", type=int, nargs="*", default=[2, 5, 10, 25, 100])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--roster", default="4", choices=["4", "12"],
                    help="12 splits N-BaIoT into its 9 devices, giving 12 domains "
                         "so a domain-level bootstrap has power")
    ap.add_argument("--dom-per-step", type=int, default=4,
                    help="source domains sampled per optimisation step")
    ap.add_argument("--label-mode", default="binary",
                    choices=["binary", "taxonomy"],
                    help="taxonomy = shared 5-class attack taxonomy, a much "
                         "harder task where transfer has room to show")
    ap.add_argument("--out", default="xdom2_results.json")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {dev}\n")
    data = xdom_data.load_all(max_rows=a.rows, label_mode=a.label_mode,
                              roster=a.roster)
    domains = list(data)
    global N_CLS
    N_CLS = int(max(int(v["ytr"].max()) for v in data.values())) + 1
    print(f"  classes in shared label space: {N_CLS}")
    log = lambda m: print(m, flush=True)
    rows = []

    for tgt in domains:
        sources = [d for d in domains if d != tgt]
        print(f"\n{'=' * 78}\nTARGET {tgt}  (sources: {', '.join(sources)})\n{'=' * 78}")
        for seed in a.seeds:
            set_seed(seed)
            t0 = time.time()
            encs, trunk, proto = train_source(data, sources, dev, a.src_epochs,
                                              a.bs, a.lr, a.align_w, a.proto_w, log,
                                              dom_per_step=a.dom_per_step)
            ind = []
            for s in sources:
                m = evaluate(encs[s], trunk, proto, data[s]["Xte"], data[s]["yte"], dev)
                rows.append(dict(target=tgt, seed=seed, protocol=f"src-indomain:{s}", **m))
                ind.append(m["bacc"])
            log(f"    in-domain bacc over {len(ind)} sources: "
                f"mean {np.mean(ind):.4f} min {np.min(ind):.4f} max {np.max(ind):.4f}")

            enc_t = None
            if not a.skip_zero:
                enc_t = adapt_zero(data, tgt, encs, trunk, proto, dev,
                                   a.zero_epochs, a.bs, a.lr, a.ent_w, log,
                                   div_w=a.div_w, restarts=a.restarts, seed=seed)
                m = evaluate(enc_t, trunk, proto, data[tgt]["Xte"], data[tgt]["yte"], dev)
                rows.append(dict(target=tgt, seed=seed, protocol="zero-label", **m))
                log(f"  zero-label            acc {m['acc']:.4f} bacc {m['bacc']:.4f} "
                    f"auc {m['auc']:.4f} rec_b {m['recall_benign']:.3f} "
                    f"rec_a {m['recall_attack']:.3f}")

                for nl in (2, 10):
                    r = polarity_probe(data, tgt, enc_t, trunk, proto, dev, nl, seed)
                    if r[0] is not None:
                        rows.append(dict(target=tgt, seed=seed,
                                         protocol=f"zero+polarity{nl}", **r[0]))
                        log(f"  zero+polarity{nl:<2}       acc {r[0]['acc']:.4f} "
                            f"bacc {r[0]['bacc']:.4f} auc {r[0]['auc']:.4f} flip={r[1]}")

            for k in a.shots:
                arms_all = [
                    (f"transfer-{k}shot-enc", dict(init=enc_t, trunk=trunk, proto=proto)),
                    (f"transfer-{k}shot-full", dict(init=enc_t, trunk=trunk, proto=proto,
                                                    train_trunk=True)),
                    (f"sharedpre-{k}shot", dict(trunk=trunk, proto=proto)),
                    (f"trunkpre-{k}shot", dict(trunk=trunk)),
                    (f"protopre-{k}shot", dict(proto=proto)),
                    (f"scratch-{k}shot-full", dict(train_trunk=True)),
                    (f"scratch-{k}shot-frozen", dict()),
                ]
                if a.skip_zero:
                    arms_all = [x for x in arms_all if not x[0].startswith("transfer-")]
                for pname, kw in arms_all:
                    set_seed(seed * 1000 + k)
                    e2, t2, p2 = fit_k(data, tgt, dev, k, a.shot_epochs, a.lr,
                                       seed, log, **kw)
                    m = evaluate(e2, t2, p2, data[tgt]["Xte"], data[tgt]["yte"], dev)
                    rows.append(dict(target=tgt, seed=seed, protocol=pname, **m))
                    log(f"  {pname:<24} acc {m['acc']:.4f} bacc {m['bacc']:.4f} "
                        f"auc {m['auc']:.4f}")
            log(f"  seed {seed} done in {time.time() - t0:.0f}s")
            with open(a.out, "w") as f:
                json.dump(rows, f, indent=1)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(a.out.replace(".json", ".csv"), index=False)
    piv = (df[~df.protocol.str.startswith("src-indomain")]
           .groupby(["target", "protocol"])[["bacc", "auc"]].agg(["mean", "std"]).round(4))
    print(f"\n{'=' * 78}\nRESULT by target and protocol\n{'=' * 78}")
    print(piv.to_string())


if __name__ == "__main__":
    main()
