import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cic_data
import tecsar_tokenized
from nbaiot_comparison import REPO, SEED, metrics, set_seed
from equal_budget_tuning import train_eval
from fastgpu import GPUData, gpu_predict, suggest_batch

SELECTED_LR, SELECTED_WD = 1e-3, 1e-5


class AttentionCapture:
    def __init__(self, model):
        self.model = model
        self.inputs = {}
        self.handles = []
        for i, blk in enumerate(model.attention_blocks):
            self.handles.append(
                blk.register_forward_pre_hook(self._mk(i)))
            self.handles.append(
                blk.register_forward_hook(self._mk_out(i)))
        self.outputs = {}

    def _mk(self, i):
        def hook(mod, args):
            self.inputs[i] = args[0].detach()
        return hook

    def _mk_out(self, i):
        def hook(mod, args, out):
            self.outputs[i] = out.detach()
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()

    def scores(self, i):
        blk = self.model.attention_blocks[i]
        x = self.inputs[i]
        B, F, d = x.shape
        H, dk = blk.num_heads, blk.d_k
        Q = blk.W_q(x).view(B, F, H, dk).transpose(1, 2)
        K = blk.W_k(x).view(B, F, H, dk).transpose(1, 2)
        s = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(dk)
        return torch.softmax(s, dim=-1)

    def verify(self, i, tol=1e-4):
        blk = self.model.attention_blocks[i]
        x = self.inputs[i]
        B, F, d = x.shape
        H, dk = blk.num_heads, blk.d_k
        A = self.scores(i)
        V = blk.W_v(x).view(B, F, H, dk).transpose(1, 2)
        ctx = torch.matmul(A, V).transpose(1, 2).contiguous().view(B, F, d)
        out = blk.W_o(ctx)
        out = blk.se(out.transpose(1, 2)).transpose(1, 2)
        out = blk.layer_norm(out + x)
        err = float((out - self.outputs[i]).abs().max())
        return err, err < tol


def integrated_gradients(model, X, dev, steps=1024, n=2000, bs=64, target=None):
    model.eval()
    k = min(n, len(X))
    Xs = torch.as_tensor(X[:k], device=dev)
    attrs = torch.zeros_like(Xs)
    resid, dfs = [], []

    for i in range(0, k, bs):
        xb = Xs[i:i + bs]
        base = torch.zeros_like(xb)
        with torch.no_grad():
            fx = model(xb)
            fb = model(base)
            fx = fx[0] if isinstance(fx, tuple) else fx
            fb = fb[0] if isinstance(fb, tuple) else fb
            tgt = fx.argmax(1) if target is None else \
                torch.full((len(xb),), target, device=dev, dtype=torch.long)
            df = (fx.gather(1, tgt[:, None]) - fb.gather(1, tgt[:, None])).squeeze(1)
        total = torch.zeros_like(xb)
        for s in range(steps):
            alpha = (s + 0.5) / steps
            z = (base + alpha * (xb - base)).requires_grad_(True)
            o = model(z)
            o = o[0] if isinstance(o, tuple) else o
            sel = o.gather(1, tgt[:, None]).sum()
            g, = torch.autograd.grad(sel, z)
            total += g
        ig = (xb - base) * total / steps
        attrs[i:i + bs] = ig
        resid.append((ig.sum(1) - df).abs().detach().cpu().numpy())
        dfs.append(df.abs().detach().cpu().numpy())

    resid = np.concatenate(resid)
    dfs = np.concatenate(dfs)
    ok = dfs > 1e-6
    return (attrs.detach().cpu().numpy(),
            float(np.median(resid[ok] / dfs[ok])),
            float(np.percentile(resid[ok] / dfs[ok], 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ig-steps", type=int, default=1024)
    ap.add_argument("--ig-n", type=int, default=2000)
    ap.add_argument("--attn-n", type=int, default=4096)
    ap.add_argument("--out", default="interpret_tokenized.npz")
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
    print(f"  {len(feat)} features, {n_cls} classes, test {len(Xte):,}", flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sota_ref", os.path.join(REPO, "sota_comparison.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["sota_ref"] = ref
    spec.loader.exec_module(ref)

    gtr = GPUData(Xtr, ytr, dev)
    Xva_g = torch.as_tensor(Xva, device=dev)
    Xte_g = torch.as_tensor(Xte, device=dev)
    free_gb = (torch.cuda.mem_get_info()[0] / 1e9) if dev.type == "cuda" else 0
    bs = suggest_batch(len(ytr), free_gb)

    print(f"\ntraining TokenizedTECSAR (lr={SELECTED_LR}, wd={SELECTED_WD}, "
          f"seed {a.seed})", flush=True)
    set_seed(a.seed)
    build = lambda: tecsar_tokenized.TokenizedTECSAR(ref, Xtr.shape[1], n_cls)
    _, pred, npar, model = train_eval(build, gtr, Xva_g, yva, Xte_g, dev,
                                      SELECTED_LR, SELECTED_WD, a.epochs, bs,
                                      a.seed, return_model=True)
    m = metrics(yte, pred)
    print(f"  params {npar:,}  test bacc {m['balanced_accuracy']:.5f}  "
          f"macroF1 {m['f1_macro']:.5f}", flush=True)
    model.eval()

    print(f"\ncapturing real attention on {a.attn_n:,} test rows", flush=True)
    cap = AttentionCapture(model)
    n_stage = len(model.attention_blocks)
    F = Xtr.shape[1]
    heads = model.attention_blocks[0].num_heads
    acc = np.zeros((n_stage, heads, F, F), dtype=np.float64)
    seen = 0
    rare = [c for c in range(n_cls) if (yte == c).sum() < 1000]
    acc_rare = np.zeros_like(acc)
    seen_rare = 0

    with torch.no_grad():
        for i in range(0, min(a.attn_n, len(Xte)), 256):
            xb = Xte_g[i:i + 256]
            yb = yte[i:i + 256]
            model(xb)
            for s in range(n_stage):
                if i == 0:
                    err, ok = cap.verify(s)
                    print(f"    stage {s}: attention reconstruction max err "
                          f"{err:.2e}  {'OK' if ok else 'MISMATCH'}", flush=True)
                    assert ok, "captured attention does not reproduce the block output"
                A = cap.scores(s).double().cpu().numpy()
                acc[s] += A.sum(0)
                mask = np.isin(yb, rare)
                if mask.any():
                    acc_rare[s] += A[mask].sum(0)
            seen += len(xb)
            seen_rare += int(np.isin(yb, rare).sum())
    cap.remove()
    attn = acc / seen
    attn_rare = acc_rare / max(seen_rare, 1)
    print(f"  averaged over {seen:,} rows ({seen_rare:,} rare-class rows)")
    rs = attn.sum(-1)
    print(f"  row-sum check: min {rs.min():.6f} max {rs.max():.6f} (must be 1.0)")
    assert abs(rs.min() - 1) < 1e-4 and abs(rs.max() - 1) < 1e-4

    print(f"\nIntegratedGradients at {a.ig_steps} steps on {a.ig_n:,} rows",
          flush=True)
    ig, rel_med, rel_p90 = integrated_gradients(model, Xte, dev,
                                                steps=a.ig_steps, n=a.ig_n)
    print(f"  completeness residual: median {rel_med:.4f}  p90 {rel_p90:.4f}")

    imp = np.abs(ig).mean(0)
    order = np.argsort(-imp)
    print(f"\n  top 10 features by mean |IG|:")
    for j in order[:10]:
        print(f"    {feat[j]:32s} {imp[j]:.6f}")

    np.savez_compressed(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), a.out),
        attn=attn, attn_rare=attn_rare, ig=ig, ig_importance=imp,
        features=np.array(feat), class_names=np.array(class_names),
        rare_classes=np.array([class_names[c] for c in rare]),
        ig_steps=a.ig_steps, ig_rel_median=rel_med, ig_rel_p90=rel_p90,
        test_bacc=m["balanced_accuracy"], test_f1_macro=m["f1_macro"])
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
