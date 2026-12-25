import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N_FEAT, N_CLS = 39, 34
WARMUP, ITERS = 60, 300


def load_ref():
    import importlib.util
    repo = os.environ.get(
        "TECSAR_REPO",
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location(
        "sota_ref", os.path.join(repo, "sota_comparison.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["sota_ref"] = ref
    spec.loader.exec_module(ref)
    return ref


@torch.no_grad()
def measure(model, bs, threads, iters=None, warmup=None):
    torch.set_num_threads(threads)
    model.eval()
    if iters is None:
        iters = ITERS if bs == 1 else 20
    if warmup is None:
        warmup = WARMUP if bs == 1 else 3
    x = torch.randn(bs, N_FEAT)
    for _ in range(warmup):
        model(x)
    s = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        s.append((time.perf_counter() - t0) * 1e3)
    s.sort()
    return s[len(s) // 2], s[min(int(len(s) * 0.99), len(s) - 1)]


def main():
    load1 = os.getloadavg()[0]
    print(f"load average (1 min): {load1:.2f} on {os.cpu_count()} cores")
    if load1 > 4.0:
        print("  WARNING: load is high enough that these timings are unreliable.")
    ref = load_ref()
    import se_ablation
    import tecsar_tokenized

    builders = {
        "linear projection (len 1)":
            lambda: ref.EnhancedTECSAR(N_FEAT, N_CLS),
        "tokenized (3 attn stages)":
            lambda: tecsar_tokenized.TokenizedTECSAR(ref, N_FEAT, N_CLS),
        "tokenized, no attention":
            lambda: se_ablation.build_variant(ref, N_FEAT, N_CLS,
                                              n_se=3, attention=False),
    }

    rows = []
    for name, b in builders.items():
        m = b()
        p = sum(q.numel() for q in m.parameters())
        e1, p99_1 = measure(m, 1, 1)
        eb, p99_b = measure(m, 1024, os.cpu_count())
        rows.append((name, p, e1, p99_1, eb, 1000 * eb / 1024))
        del m
    print()
    print(f"{'variant':28s}{'params':>11}{'bs1 ms':>9}{'p99':>8}"
          f"{'bs1024 ms':>11}{'us/sample':>11}")
    for n, p, e1, q1, eb, us in rows:
        print(f"{n:28s}{p:>11,}{e1:>9.3f}{q1:>8.3f}{eb:>11.2f}{us:>11.2f}")

    base = rows[0]
    print()
    for n, p, e1, q1, eb, us in rows[1:]:
        print(f"{n:28s} vs linear projection: batch-1 {e1/base[2]:.2f}x, "
              f"batched {eb/base[4]:.2f}x, params {p/base[1]:.2f}x")
    print("\nbatch 1 / 1 thread is the edge case; batch 1024 / all cores the "
          "gateway case.")


if __name__ == "__main__":
    main()
