import argparse
import itertools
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
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbaiot_comparison import (REPO, SEED, load_all_devices, make_labels,
                                  metrics, set_seed)
from fastgpu import GPUData, gpu_predict, suggest_batch, train_many

GRID = list(itertools.product(
    (3e-4, 1e-3, 3e-3),
    (1e-5, 1e-4),
))


def train_eval(build, gtr, Xva_g, yva_np, Xte_g, dev, lr, wd, epochs, bs, seed,
               return_model=False):
    set_seed(seed)
    model = build().to(dev)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                       patience=3)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    best, state, pat = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in gtr.epoch(bs, generator=g):
            opt.zero_grad(set_to_none=True)
            o = model(xb)
            loss = crit(o[0], yb) + 0.3 * sum(crit(a, yb) for a in o[1]) \
                if isinstance(o, tuple) else crit(o, yb)
            loss.backward(); opt.step()
        acc = balanced_accuracy_score(yva_np, gpu_predict(model, Xva_g).cpu().numpy())
        sched.step(acc)
        if acc > best:
            best, pat = acc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 6:
                break
    model.load_state_dict(state)
    out = (best, gpu_predict(model, Xte_g).cpu().numpy(),
           sum(p.numel() for p in model.parameters()))
    return out + (model,) if return_model else out


@torch.no_grad()
def predict(model, X, dev, bs=4096):
    model.eval(); P = []
    for i in range(0, len(X), bs):
        o = model(torch.from_numpy(X[i:i + bs]).to(dev))
        o = o[0] if isinstance(o, tuple) else o
        P.append(o.argmax(1).cpu().numpy())
    return np.concatenate(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_200_000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--task", default="11class")
    ap.add_argument("--dataset", default="nbaiot", choices=["nbaiot", "cic"],
                    help="nbaiot = N-BaIoT, cic = CIC-IoT-2023 with 34 classes")
    ap.add_argument("--final-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--search-rows", type=int, default=0,
                    help="rows for the search phase; 0 = same as --rows")
    ap.add_argument("--out", default="equal_budget_tuning.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 78)
    _task = a.task if a.dataset == "nbaiot" else "34class"
    print(f"Equal-budget tuning | dataset={a.dataset} | task={_task} | "
          f"{len(GRID)} configs per model")
    print(f"grid (identical for every model): lr x wd = {GRID}")
    print("=" * 78)

    if a.dataset == "cic":
        import cic_data
        X, y, class_names, feat = cic_data.load_cic(a.rows, seed=SEED)
    else:
        X, L, feat = load_all_devices(a.rows)
        y, class_names = make_labels(L, a.task)
    n_cls = len(class_names)
    Xtr0, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.3, random_state=SEED,
                                             stratify=y)
    Xva0, Xte0, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5,
                                            random_state=SEED, stratify=ytmp)
    if a.dataset == "cic":
        Xtr0, Xva0, Xte0 = cic_data.sanitise(Xtr0, Xva0, Xte0)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                             random_state=SEED, subsample=200_000)
    Xtr = qt.fit_transform(Xtr0).astype(np.float32)
    Xva = qt.transform(Xva0).astype(np.float32)
    Xte = qt.transform(Xte0).astype(np.float32)
    print(f"  {n_cls} classes | train {len(Xtr):,} val {len(Xva):,} test {len(Xte):,}")

    free_gb = (torch.cuda.mem_get_info()[0] / 1e9) if dev.type == "cuda" else 0
    gtr_full = GPUData(Xtr, ytr, dev)
    if a.search_rows and a.search_rows < len(ytr):
        k = np.random.default_rng(SEED).choice(len(ytr), a.search_rows, replace=False)
        gtr_search = GPUData(Xtr[k], ytr[k], dev)
        print(f"  search phase uses {a.search_rows:,} of {len(ytr):,} train rows; "
              f"final runs use all of them")
    else:
        gtr_search = gtr_full
    gtr = gtr_full
    Xva_g = torch.as_tensor(Xva, device=dev)
    Xte_g = torch.as_tensor(Xte, device=dev)
    bs = suggest_batch(len(ytr), free_gb)
    used = gtr.gbytes() + (Xva_g.numel() + Xte_g.numel()) * 4 / 1e9
    print(f"  VRAM: {free_gb:.1f} GB free before load, {used:.2f} GB now resident, "
          f"batch size {bs:,}")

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

    search, finals = [], []
    done_models = set()
    sfile = a.out.replace(".json", "_search.csv")
    ffile = a.out.replace(".json", "_final.csv")
    if os.path.exists(ffile):
        prev = pd.read_csv(ffile)
        finals = prev.to_dict("records")
        done_models = set(prev.model.unique())
        if os.path.exists(sfile):
            search = pd.read_csv(sfile).to_dict("records")
        print(f"  RESUMING: {len(done_models)} model(s) already complete "
              f"-> {sorted(done_models)}")

    for name, build in nets.items():
        if name in done_models:
            print(f"\n--- {name}: already complete, skipping ---")
            continue
        print(f"\n--- {name}: searching {len(GRID)} configs CONCURRENTLY ---")
        t0 = time.time()
        set_seed(0)

        def score(m, _yva=yva, _X=Xva_g):
            return balanced_accuracy_score(_yva, gpu_predict(m, _X).cpu().numpy())

        _, vals = train_many([build] * len(GRID), GRID, gtr_search, Xva_g, yva,
                             dev, a.epochs, bs, seed=0, score_fn=score)
        el = time.time() - t0
        best_i = int(np.argmax(vals))
        for (lr, wd), va in zip(GRID, vals):
            search.append(dict(model=name, lr=lr, wd=wd, val_bacc=va,
                               secs=el / len(GRID)))
            print(f"    lr={lr:<7} wd={wd:<7} val_bacc {va:.5f}"
                  f"{'  <- best' if (lr, wd) == GRID[best_i] else ''}")
        best_cfg, best_va = GRID[best_i], vals[best_i]
        print(f"  selected lr={best_cfg[0]}, wd={best_cfg[1]} (val {best_va:.5f}) "
              f"| all {len(GRID)} configs in {el:.0f}s")

        for sd in a.final_seeds:
            _, pred, npar = train_eval(build, gtr_full, Xva_g, yva, Xte_g, dev,
                                       best_cfg[0], best_cfg[1], a.epochs, bs, sd)
            finals.append(dict(model=name, seed=sd, lr=best_cfg[0], wd=best_cfg[1],
                               params=npar, **metrics(yte, pred)))
            print(f"    seed {sd}: test bacc {finals[-1]['balanced_accuracy']:.5f}")
        pd.DataFrame(search).to_csv(a.out.replace(".json", "_search.csv"), index=False)
        pd.DataFrame(finals).to_csv(a.out.replace(".json", "_final.csv"), index=False)

    df = pd.DataFrame(finals)
    agg = df.groupby("model")[["accuracy", "balanced_accuracy", "f1_macro"]] \
            .agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.sort_values("balanced_accuracy_mean", ascending=False)
    print(f"\n{'='*78}\nEQUAL-BUDGET RESULT (task={a.task}, tuned per model, "
          f"{len(a.final_seeds)} seeds)\n{'='*78}")
    print(f"{'model':<22}{'acc':>10}{'bacc':>10}{'sd':>10}{'f1macro':>10}{'cfg':>18}")
    cfg = df.groupby("model")[["lr", "wd"]].first()
    for m, r in agg.iterrows():
        c = cfg.loc[m]
        print(f"{m:<22}{r['accuracy_mean']:>10.5f}{r['balanced_accuracy_mean']:>10.5f}"
              f"{r['balanced_accuracy_std']:>10.5f}{r['f1_macro_mean']:>10.5f}"
              f"{f'lr={c.lr} wd={c.wd}':>18}")
    json.dump(dict(search=search, finals=finals), open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out.replace('.json','_final.csv')}")


if __name__ == "__main__":
    main()
