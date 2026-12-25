import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cic_data
import tecsar_tokenized
from nbaiot_comparison import REPO, SEED, metrics, set_seed
from fastgpu import GPUData, gpu_predict, suggest_batch, train_many

MODELS = ["TECSAR-Tokenized", "TECSAR (linear projection)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="*",
                    default=[3, 4, 5, 6, 7, 8, 9])
    ap.add_argument("--group", type=int, default=3,
                    help="seeds per concurrent group; each group holds "
                         "group*2 models in VRAM at once")
    ap.add_argument("--final-csv", default="cic_equal_budget_final.csv")
    ap.add_argument("--out", default="seed_extend.csv")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = pd.read_csv(a.final_csv).groupby("model")[["lr", "wd"]].first()
    print("configurations, as selected by each model's own search:")
    for m in MODELS:
        print(f"  {m:20s} lr={cfg.loc[m,'lr']}  wd={cfg.loc[m,'wd']}")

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

    builders = {
        "TECSAR-Tokenized": lambda: tecsar_tokenized.TokenizedTECSAR(
            ref, Xtr.shape[1], n_cls),
        "TECSAR (linear projection)": lambda: ref.EnhancedTECSAR(Xtr.shape[1], n_cls),
    }

    gtr = GPUData(Xtr, ytr, dev)
    Xva_g = torch.as_tensor(Xva, device=dev)
    Xte_g = torch.as_tensor(Xte, device=dev)
    free_gb = (torch.cuda.mem_get_info()[0] / 1e9) if dev.type == "cuda" else 0
    bs = suggest_batch(len(ytr), free_gb)
    print(f"  batch {bs:,}\n", flush=True)

    rows = []
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
        print(f"  resuming with {len(rows)} rows on disk")
    done = {(r["model"], r["seed"]) for r in rows}

    groups = [a.seeds[i:i + a.group] for i in range(0, len(a.seeds), a.group)]
    for gi, seeds in enumerate(groups):
        todo = [(m, s) for s in seeds for m in MODELS if (m, s) not in done]
        if not todo:
            print(f"--- group {gi+1} ({seeds}): already complete ---")
            continue
        print(f"\n{'='*78}\nGROUP {gi+1}/{len(groups)}  seeds {seeds}  "
              f"{len(todo)} models CONCURRENTLY\n{'='*78}", flush=True)
        t0 = time.time()
        set_seed(seeds[0])
        builds = [(lambda m=m: builders[m]()) for m, _ in todo]
        cfgs = [(float(cfg.loc[m, "lr"]), float(cfg.loc[m, "wd"]))
                for m, _ in todo]

        def score(mod, _y=yva, _X=Xva_g):
            return balanced_accuracy_score(_y, gpu_predict(mod, _X).cpu().numpy())

        models, vals = train_many(builds, cfgs, gtr, Xva_g, yva, dev,
                                  a.epochs, bs, seed=seeds[0], score_fn=score)
        for (m, s), mod, va in zip(todo, models, vals):
            pred = gpu_predict(mod, Xte_g).cpu().numpy()
            rows.append(dict(model=m, seed=s, val_bacc=va,
                             params=sum(p.numel() for p in mod.parameters()),
                             **metrics(yte, pred)))
            print(f"  {m:20s} seed {s}  val {va:.5f}  test bacc "
                  f"{rows[-1]['balanced_accuracy']:.5f}", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        del models
        torch.cuda.empty_cache()
        print(f"  group done in {time.time()-t0:.0f}s "
              f"({len(rows)} rows written)", flush=True)

    orig = pd.read_csv(a.final_csv)
    orig = orig[orig.model.isin(MODELS)][["model", "seed", "balanced_accuracy",
                                          "f1_macro"]]
    ext = pd.DataFrame(rows)[["model", "seed", "balanced_accuracy", "f1_macro"]]
    allr = pd.concat([orig, ext]).drop_duplicates(["model", "seed"])
    print(f"\n{'='*78}\nCOMBINED: {allr.seed.nunique()} seeds per model\n{'='*78}")
    print(allr.groupby("model").agg(
        bacc=("balanced_accuracy", "mean"), sd=("balanced_accuracy", "std"),
        f1m=("f1_macro", "mean"), n=("seed", "count")).round(5).to_string())

    from scipy.stats import ttest_rel, wilcoxon
    p = allr.pivot(index="seed", columns="model", values="balanced_accuracy").dropna()
    tk, pb = p["TECSAR-Tokenized"].values, p["TECSAR (linear projection)"].values
    d = tk - pb
    print(f"\npaired over {len(d)} seeds:")
    print(f"  mean delta {d.mean():+.5f}  sd {d.std(ddof=1):.5f}  "
          f"wins {int((d>0).sum())}/{len(d)}")
    print(f"  paired t-test      p = {ttest_rel(tk, pb).pvalue:.5f}")
    if len(d) >= 6:
        print(f"  Wilcoxon signed   p = {wilcoxon(tk, pb).pvalue:.5f}")
    print(f"  sign-test floor at n={len(d)}: {2/2**len(d):.5f}")


if __name__ == "__main__":
    main()
