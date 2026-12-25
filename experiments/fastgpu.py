import numpy as np
import torch


class GPUData:
    def __init__(self, X, y, dev):
        self.X = torch.as_tensor(X, device=dev)
        self.y = torch.as_tensor(y, device=dev)
        self.n = len(y)
        self.dev = dev

    def epoch(self, bs, generator=None):
        idx = torch.randperm(self.n, device=self.dev, generator=generator)
        for i in range(0, self.n, bs):
            b = idx[i:i + bs]
            yield self.X[b], self.y[b]

    def gbytes(self):
        return (self.X.numel() * self.X.element_size()
                + self.y.numel() * self.y.element_size()) / 1e9


@torch.no_grad()
def gpu_predict(model, X, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        o = model(X[i:i + bs])
        o = o[0] if isinstance(o, tuple) else o
        out.append(o.argmax(1))
    return torch.cat(out)


def suggest_batch(n_train, free_gb, min_steps_per_epoch=100, cap=4096):
    by_steps = max(1024, n_train // min_steps_per_epoch)
    bs = 8192 if free_gb > 15 else 4096
    return int(min(bs, cap, by_steps))


def train_many(builds, cfgs, gtr, Xva_g, yva_np, dev, epochs, bs, seed,
               score_fn, log=print, patience=6):
    models = [b().to(dev) for b in builds]
    opts = [torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
            for m, (lr, wd) in zip(models, cfgs)]
    scheds = [torch.optim.lr_scheduler.ReduceLROnPlateau(o, mode="max",
                                                         factor=0.5, patience=3)
              for o in opts]
    crit = torch.nn.CrossEntropyLoss()
    best = [-1.0] * len(models)
    states = [None] * len(models)
    pat = [0] * len(models)
    alive = [True] * len(models)
    g = torch.Generator(device=dev); g.manual_seed(seed)

    import time as _t
    n_steps = max(1, (gtr.n + bs - 1) // bs)
    for ep in range(epochs):
        for m, a in zip(models, alive):
            if a:
                m.train()
        _t0 = _t.time()
        for _si, (xb, yb) in enumerate(gtr.epoch(bs, generator=g)):
            if _si and _si % 100 == 0:
                log(f"      ep{ep+1} step {_si}/{n_steps} "
                    f"{(_t.time()-_t0)/_si:.3f}s/step alive {sum(alive)}")
            for i, (m, o) in enumerate(zip(models, opts)):
                if not alive[i]:
                    continue
                o.zero_grad(set_to_none=True)
                out = m(xb)
                loss = crit(out[0], yb) + 0.3 * sum(crit(a, yb) for a in out[1]) \
                    if isinstance(out, tuple) else crit(out, yb)
                loss.backward(); o.step()
        _tv = _t.time()
        for i, m in enumerate(models):
            if not alive[i]:
                continue
            acc = score_fn(m)
            scheds[i].step(acc)
            if acc > best[i]:
                best[i] = acc
                states[i] = {k: v.detach().clone() for k, v in m.state_dict().items()}
                pat[i] = 0
            else:
                pat[i] += 1
                if pat[i] >= patience:
                    alive[i] = False
        if not any(alive):
            break
        log(f"    epoch {ep+1}/{epochs} alive {sum(alive)}/{len(models)} "
            f"best {max(best):.5f} | train {_tv-_t0:.0f}s val {_t.time()-_tv:.0f}s")
    for m, st in zip(models, states):
        if st:
            m.load_state_dict(st)
    return models, best
