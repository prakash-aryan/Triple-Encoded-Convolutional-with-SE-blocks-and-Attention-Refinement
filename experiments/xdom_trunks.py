import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xdom_data
import xdom_model2 as M2
from xdom_model2 import (K, LinearEncoder, Prototypes, SEGate, evaluate, fit_k,
                         set_seed, train_source)


class SEResidualTrunk(nn.Module):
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


class PlainResidualTrunk(nn.Module):
    def __init__(self, k=K, blocks=5, hidden=272):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(k, hidden), nn.LayerNorm(hidden),
                          nn.ReLU(), nn.Dropout(0.1),
                          nn.Linear(hidden, k), nn.LayerNorm(k))
            for _ in range(blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return x


class MultiBranchTrunk(nn.Module):
    def __init__(self, k=K, blocks=5, widths=(43, 86, 143)):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            br = nn.ModuleList([
                nn.Sequential(nn.Linear(k, w), nn.LayerNorm(w), nn.ReLU())
                for w in widths])
            self.blocks.append(nn.ModuleDict(dict(
                br=br,
                proj=nn.Sequential(nn.Linear(sum(widths), k), nn.LayerNorm(k)),
            )))

    def forward(self, x):
        for b in self.blocks:
            h = torch.cat([br(x) for br in b["br"]], dim=-1)
            x = x + b["proj"](h)
        return x


class PlainMLPTrunk(nn.Module):
    def __init__(self, k=K, blocks=5, hidden=272):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(k, hidden), nn.LayerNorm(hidden),
                          nn.ReLU(), nn.Dropout(0.1),
                          nn.Linear(hidden, k), nn.LayerNorm(k))
            for _ in range(blocks)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


class IdentityTrunk(nn.Module):
    def forward(self, x):
        return x

MOTIFS = {
    "se_residual": SEResidualTrunk,
    "plain_residual": PlainResidualTrunk,
    "multibranch": MultiBranchTrunk,
    "plain_mlp": PlainMLPTrunk,
    "identity": IdentityTrunk,
}


def n_params(cls):
    return sum(p.numel() for p in cls().parameters())


def assert_matched(tol=0.01):
    ref = n_params(SEResidualTrunk)
    print(f"parameter budget (se_residual): {ref:,}")
    bad = []
    for name, cls in MOTIFS.items():
        p = n_params(cls)
        if name == "identity":
            print(f"  {name:16s} {p:>9,}   (floor, unparameterised)")
            continue
        off = (p - ref) / ref
        flag = "ok" if abs(off) <= tol else "MISMATCH"
        print(f"  {name:16s} {p:>9,}   {off:+.2%}  {flag}")
        if abs(off) > tol:
            bad.append((name, p, off))
    if bad:
        raise SystemExit(
            "aborting: unmatched parameter counts would confound motif with "
            f"capacity: {bad}")
    print()


def run_motif(motif, data, domains, dev, a, rows, out):
    M2.TRUNK_FACTORY = MOTIFS[motif]
    log = lambda m: print(m, flush=True)

    for tgt in domains:
        sources = [d for d in domains if d != tgt]
        for seed in a.seeds:
            done = any(r["motif"] == motif and r["target"] == tgt
                       and r["seed"] == seed for r in rows)
            if done:
                log(f"  [{motif}] {tgt} seed {seed} already present, skipping")
                continue

            set_seed(seed)
            t0 = time.time()
            encs, trunk, proto = train_source(
                data, sources, dev, a.src_epochs, a.bs, a.lr,
                a.align_w, a.proto_w, log, dom_per_step=a.dom_per_step)

            for k in a.shots:
                arms = [
                    (f"sharedpre-{k}shot", dict(trunk=trunk, proto=proto)),
                    (f"scratch-{k}shot-frozen", dict()),
                    (f"scratch-{k}shot-full", dict(train_trunk=True)),
                ]
                for pname, kw in arms:
                    set_seed(seed * 1000 + k)
                    e2, t2, p2 = fit_k(data, tgt, dev, k, a.shot_epochs, a.lr,
                                       seed, log, **kw)
                    m = evaluate(e2, t2, p2, data[tgt]["Xte"],
                                 data[tgt]["yte"], dev)
                    rows.append(dict(motif=motif, target=tgt, seed=seed,
                                     protocol=pname, shot=k, **m))
                    log(f"  [{motif}] {tgt} s{seed} {pname:<22} "
                        f"bacc {m['bacc']:.4f} auc {m['auc']:.4f}")

            with open(out, "w") as f:
                json.dump(rows, f)
            log(f"  [{motif}] {tgt} seed {seed} done in {time.time() - t0:.0f}s "
                f"({len(rows)} rows written)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--src-epochs", type=int, default=10)
    ap.add_argument("--shot-epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--align-w", type=float, default=1.0)
    ap.add_argument("--proto-w", type=float, default=1.0)
    ap.add_argument("--dom-per-step", type=int, default=4)
    ap.add_argument("--shots", type=int, nargs="*", default=[5, 25])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--motifs", nargs="*", default=list(MOTIFS))
    ap.add_argument("--roster", default="12", choices=["4", "12"])
    ap.add_argument("--label-mode", default="binary",
                    choices=["binary", "taxonomy"])
    ap.add_argument("--out", default="xdom_trunks.json")
    a = ap.parse_args()

    assert_matched()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {dev}")
    data = xdom_data.load_all(max_rows=a.rows, label_mode=a.label_mode,
                              roster=a.roster)
    domains = list(data)
    M2.N_CLS = int(max(int(v["ytr"].max()) for v in data.values())) + 1
    print(f"domains: {len(domains)}   classes: {M2.N_CLS}")
    print(f"motifs: {', '.join(a.motifs)}")
    print(f"shots: {a.shots}   seeds: {a.seeds}\n")

    rows = []
    if os.path.exists(a.out):
        with open(a.out) as f:
            rows = json.load(f)
        print(f"resuming from {a.out} with {len(rows)} existing rows\n")

    for motif in a.motifs:
        print(f"\n{'=' * 78}\nMOTIF {motif}  "
              f"({n_params(MOTIFS[motif]):,} trunk params)\n{'=' * 78}")
        run_motif(motif, data, domains, dev, a, rows, a.out)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(a.out.replace(".json", ".csv"), index=False)
    print(f"\nwrote {a.out.replace('.json', '.csv')}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
