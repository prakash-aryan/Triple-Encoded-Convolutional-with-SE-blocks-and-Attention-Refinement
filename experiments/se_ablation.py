import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cic_data
import tecsar_tokenized
from nbaiot_comparison import REPO, SEED, metrics, set_seed
from fastgpu import GPUData, gpu_predict, suggest_batch, train_many

SELECTED_LR, SELECTED_WD = 1e-3, 1e-5


class _NoAttn(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def build_variant(ref, n_feat, n_cls, n_se=3, attention=True):
    m = tecsar_tokenized.TokenizedTECSAR(ref, n_feat, n_cls)
    n_stages = len(m.conv_blocks)
    for i in range(n_stages):
        if i >= n_se:
            seq = m.conv_blocks[i]
            se_idx = [j for j, mod in enumerate(seq)
                      if type(mod).__name__ == "SEBlock"]
            assert len(se_idx) == 1, f"expected one SEBlock, found {len(se_idx)}"
            seq[se_idx[0]] = nn.Identity()
            assert hasattr(m.attention_blocks[i], "se")
            m.attention_blocks[i].se = nn.Identity()
    if not attention:
        m.attention_blocks = nn.ModuleList(
            [_NoAttn() for _ in range(n_stages)])
    return m

VARIANTS = {
    "se3 (full)":  dict(n_se=3, attention=True),
    "se2":         dict(n_se=2, attention=True),
    "se1":         dict(n_se=1, attention=True),
    "se0":         dict(n_se=0, attention=True),
    "se3_noattn":  dict(n_se=3, attention=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--out", default="se_ablation.csv")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, class_names, feat = cic_data.load_cic(0, seed=SEED)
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
    n_cls = len(class_names)
    print(f"  train {len(Xtr):,} val {len(Xva):,} test {len(Xte):,} | "
          f"{n_cls} classes", flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sota_ref", os.path.join(REPO, "sota_comparison.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["sota_ref"] = ref
    spec.loader.exec_module(ref)

    names = a.variants
    print(f"\nvariants and parameter counts (lr={SELECTED_LR}, wd={SELECTED_WD} "
          f"fixed for all):")
    npars = {}
    for n in names:
        m = build_variant(ref, Xtr.shape[1], n_cls, **VARIANTS[n])
        npars[n] = sum(p.numel() for p in m.parameters())
        del m
    ref_np = npars.get("se3 (full)", max(npars.values()))
    for n in names:
        print(f"  {n:14s} {npars[n]:>10,}  ({100*(npars[n]-ref_np)/ref_np:+.1f}%)")

    free_gb = (torch.cuda.mem_get_info()[0] / 1e9) if dev.type == "cuda" else 0
    gtr = GPUData(Xtr, ytr, dev)
    Xva_g = torch.as_tensor(Xva, device=dev)
    Xte_g = torch.as_tensor(Xte, device=dev)
    bs = suggest_batch(len(ytr), free_gb)
    print(f"  batch {bs:,}\n", flush=True)

    rows = []
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
        print(f"  resuming with {len(rows)} existing rows")

    for seed in a.seeds:
        if any(r["seed"] == seed for r in rows):
            print(f"--- seed {seed}: already done, skipping ---")
            continue
        print(f"\n{'='*78}\nSEED {seed}: {len(names)} variants CONCURRENTLY\n{'='*78}",
              flush=True)
        t0 = time.time()
        set_seed(seed)
        builds = [(lambda n=n: build_variant(ref, Xtr.shape[1], n_cls,
                                             **VARIANTS[n])) for n in names]
        cfgs = [(SELECTED_LR, SELECTED_WD)] * len(names)

        def score(m, _y=yva, _X=Xva_g):
            return balanced_accuracy_score(_y, gpu_predict(m, _X).cpu().numpy())

        models, vals = train_many(builds, cfgs, gtr, Xva_g, yva, dev,
                                  a.epochs, bs, seed=seed, score_fn=score)
        for n, m, va in zip(names, models, vals):
            pred = gpu_predict(m, Xte_g).cpu().numpy()
            rec = dict(variant=n, seed=seed, val_bacc=va, params=npars[n],
                       **metrics(yte, pred))
            rows.append(rec)
            print(f"  {n:14s} val {va:.5f}  test bacc "
                  f"{rec['balanced_accuracy']:.5f}  macroF1 "
                  f"{rec['f1_macro']:.5f}", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        del models
        torch.cuda.empty_cache()
        print(f"  seed {seed} done in {time.time()-t0:.0f}s", flush=True)

    D = pd.DataFrame(rows)
    g = D.groupby("variant").agg(
        bacc=("balanced_accuracy", "mean"), sd=("balanced_accuracy", "std"),
        f1m=("f1_macro", "mean"), params=("params", "first"),
        n=("seed", "count")).sort_values("bacc", ascending=False)
    print(f"\n{'='*78}\nSE / ATTENTION ABLATION on the tokenised architecture\n{'='*78}")
    print(g.round(5).to_string())

    if "se3 (full)" in g.index:
        base = D[D.variant == "se3 (full)"].balanced_accuracy.values
        print(f"\npaired against se3 (full), per seed:")
        for n in g.index:
            if n == "se3 (full)":
                continue
            o = D[D.variant == n].balanced_accuracy.values
            k = min(len(base), len(o))
            d = base[:k] - o[:k]
            print(f"  removing -> {n:14s} costs {d.mean():+.5f} "
                  f"(per seed {', '.join(f'{x:+.5f}' for x in d)})")


if __name__ == "__main__":
    main()
