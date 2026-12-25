import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

REPO = os.environ.get(
    "TECSAR_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
D = os.path.join(REPO, "datasets")
SEED = 42

DROP_ALWAYS = {"id", "src_ip", "dst_ip", "ts", "timestamp",
               "label", "type", "attack", "attack_cat", "Label"}
DROP_CATEGORICAL = {"dns_query", "ssl_subject", "ssl_issuer", "http_uri",
                    "http_user_agent", "http_referrer", "weird_name",
                    "weird_addl", "ssl_cipher", "http_orig_mime_types",
                    "http_resp_mime_types"}
MAX_CAT_LEVELS = 12

TAXONOMY = {
    "benign": {
        "toniot": ["normal"],
        "unsw":   ["Normal"],
        "cic":    ["BENIGN"],
        "nbaiot": ["benign"],
    },
    "flood": {
        "toniot": ["ddos", "dos"],
        "unsw":   ["DoS"],
        "cic":    ["DDOS-ACK_FRAGMENTATION", "DDOS-HTTP_FLOOD", "DDOS-ICMP_FLOOD",
                   "DDOS-ICMP_FRAGMENTATION", "DDOS-PSHACK_FLOOD", "DDOS-RSTFINFLOOD",
                   "DDOS-SLOWLORIS", "DDOS-SYNONYMOUSIP_FLOOD", "DDOS-SYN_FLOOD",
                   "DDOS-TCP_FLOOD", "DDOS-UDP_FLOOD", "DDOS-UDP_FRAGMENTATION",
                   "DOS-HTTP_FLOOD", "DOS-SYN_FLOOD", "DOS-TCP_FLOOD", "DOS-UDP_FLOOD"],
        "nbaiot": ["gafgyt.tcp", "gafgyt.udp", "gafgyt.junk", "gafgyt.combo",
                   "mirai.ack", "mirai.syn", "mirai.udp", "mirai.udpplain"],
    },
    "recon": {
        "toniot": ["scanning"],
        "unsw":   ["Reconnaissance"],
        "cic":    ["RECON-HOSTDISCOVERY", "RECON-OSSCAN", "RECON-PINGSWEEP",
                   "RECON-PORTSCAN", "VULNERABILITYSCAN"],
        "nbaiot": ["gafgyt.scan", "mirai.scan"],
    },
    "backdoor": {
        "toniot": ["backdoor"],
        "unsw":   ["Backdoor"],
        "cic":    ["BACKDOOR_MALWARE"],
    },
    "injection": {
        "toniot": ["injection", "xss"],
        "unsw":   ["Exploits", "Shellcode"],
        "cic":    ["SQLINJECTION", "COMMANDINJECTION", "XSS", "UPLOADING_ATTACK",
                   "BROWSERHIJACKING"],
    },
}
TAX_CLASSES = list(TAXONOMY)


def taxonomy_labels(domain, raw):
    lut = {}
    for ci, cls in enumerate(TAX_CLASSES):
        for lab in TAXONOMY[cls].get(domain, []):
            lut[lab] = ci
    out = np.full(len(raw), -1, dtype=np.int64)
    for i, r in enumerate(raw):
        out[i] = lut.get(r, -1)
    return out


def _label_free_sample(n, max_rows, rng):
    idx = np.arange(n)
    if not max_rows or n <= max_rows:
        return idx
    return rng.choice(idx, max_rows, replace=False)


def _encode(df_tr, df_te, name):
    cols = [c for c in df_tr.columns if c not in DROP_ALWAYS]
    num = [c for c in cols if df_tr[c].dtype.kind in "ifu"]
    cat = [c for c in cols
           if (df_tr[c].dtype == object or str(df_tr[c].dtype) in ("string", "category"))
           and c not in DROP_CATEGORICAL
           and df_tr[c].nunique() <= MAX_CAT_LEVELS]

    Xtr_n = df_tr[num].values.astype(np.float64)
    Xte_n = df_te[num].values.astype(np.float64)

    finite = np.where(np.isfinite(Xtr_n), Xtr_n, np.nan)
    lo = np.nanmin(finite, axis=0)
    hi = np.nanmax(finite, axis=0)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    hi = np.where(np.isfinite(hi), hi, 0.0)
    n_inf = int((~np.isfinite(Xtr_n)).sum() + (~np.isfinite(Xte_n)).sum())
    Xtr_n = np.clip(np.nan_to_num(Xtr_n, nan=0.0, posinf=np.inf, neginf=-np.inf), lo, hi)
    Xte_n = np.clip(np.nan_to_num(Xte_n, nan=0.0, posinf=np.inf, neginf=-np.inf), lo, hi)

    names = list(num)
    blocks_tr, blocks_te = [Xtr_n.astype(np.float32)], [Xte_n.astype(np.float32)]
    for c in cat:
        levels = sorted(df_tr[c].astype(str).unique())
        tr = df_tr[c].astype(str).values
        te = df_te[c].astype(str).values
        blocks_tr.append(np.stack([(tr == lv) for lv in levels], 1).astype(np.float32))
        blocks_te.append(np.stack([(te == lv) for lv in levels], 1).astype(np.float32))
        names += [f"cat:{c}={lv}" for lv in levels]

    Xtr = np.hstack(blocks_tr)
    Xte = np.hstack(blocks_te)
    n_cat = Xtr.shape[1] - len(num)
    print(f"  {name:<8} {len(Xtr):>7,} train / {len(Xte):>7,} test | "
          f"{len(num):>3} numeric + {n_cat:>3} one-hot = {Xtr.shape[1]:>3} feats | "
          f"non-finite clipped: {n_inf:,}")
    return Xtr, Xte, names


def _cap_per_class(y, cap, rng):
    sel = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        take = min(cap, len(idx))
        sel.append(rng.choice(idx, take, replace=False) if take < len(idx) else idx)
    out = np.concatenate(sel)
    rng.shuffle(out)
    return out


def _apply_label_mode(df, raw, domain, mode, binary_y, max_rows=None, rng=None):
    if mode == "binary":
        return df, binary_y
    y = taxonomy_labels(domain, raw)
    keep = y >= 0
    n_drop = int((~keep).sum())
    if n_drop:
        dropped = sorted(set(np.asarray(raw)[~keep]))
        print(f"      {domain}: dropped {n_drop:,} rows with no taxonomy class "
              f"({len(dropped)} labels, e.g. {dropped[:4]})")
    df = df.iloc[np.flatnonzero(keep)].reset_index(drop=True)
    y = y[keep]
    if max_rows and rng is not None:
        cap = max(1, max_rows // len(TAX_CLASSES))
        sel = _cap_per_class(y, cap, rng)
        df, y = df.iloc[sel].reset_index(drop=True), y[sel]
        cnt = {TAX_CLASSES[i]: int((y == i).sum()) for i in np.unique(y)}
        print(f"      {domain}: class-capped at {cap:,}/class -> {cnt}")
    return df, y


def _split_frame(df, y, name, max_rows, rng, test_frac=0.3):
    sel = _label_free_sample(len(y), max_rows, rng)
    df, y = df.iloc[sel].reset_index(drop=True), y[sel]
    tr, te = train_test_split(np.arange(len(y)), test_size=test_frac,
                              random_state=SEED)
    Xtr, Xte, names = _encode(df.iloc[tr], df.iloc[te], name)
    return Xtr, y[tr], Xte, y[te], names


def load_nbaiot(max_rows=200_000, chunk=500_000, label_mode="binary"):
    rng = np.random.default_rng(SEED)
    path = os.path.join(REPO, "combined_data.csv")
    header = pd.read_csv(path, nrows=1)
    assert header.columns[-1] == "source_device", \
        f"expected last column 'source_device', got {header.columns[-1]!r}"
    res, raw_res, pri = [], [], []
    for ch in pd.read_csv(path, chunksize=chunk):
        sd = ch["source_device"].astype(str).str.lower()
        assert sd.str.contains("benign|mirai|gafgyt").all(), "unrecognised source_device"
        res.append(ch.iloc[:, :-1].values.astype(np.float32))
        raw_res.append(sd.str.split(".", n=1).str[-1].values.astype(object))
        pri.append(rng.random(len(ch)))
        P = np.concatenate(pri)
        if len(P) > max_rows:
            Xc, Rc = np.concatenate(res), np.concatenate(raw_res)
            k = np.argpartition(P, max_rows)[:max_rows]
            res, raw_res, pri = [Xc[k]], [Rc[k]], [P[k]]
    X, raw = np.concatenate(res), np.concatenate(raw_res)
    df = pd.DataFrame(X, columns=list(header.columns[:-1]))
    binary = np.where(pd.Series(raw).str.contains("benign"), 0, 1).astype(np.int64)
    df, y = _apply_label_mode(df, raw, "nbaiot", label_mode, binary,
                              max_rows=max_rows, rng=rng)
    return _split_frame(df, y, "nbaiot", None, rng)


def load_unsw(max_rows=200_000, label_mode="binary"):
    rng = np.random.default_rng(SEED)
    tr = pd.read_csv(f"{D}/unsw/UNSW_NB15_training-set.csv")
    te = pd.read_csv(f"{D}/unsw/UNSW_NB15_testing-set.csv")
    for part, d in (("train", tr), ("test", te)):
        y = d["label"].values
        agree = ((d["attack_cat"].astype(str).str.strip() == "Normal") == (y == 0)).mean()
        assert agree > 0.999, f"unsw {part}: label disagrees with attack_cat ({agree:.4f})"
    if label_mode == "taxonomy":
        for i, d in enumerate((tr, te)):
            raw = d["attack_cat"].astype(str).str.strip().values.astype(object)
            yy = taxonomy_labels("unsw", raw)
            keep = yy >= 0
            if i == 0:
                tr = tr.iloc[np.flatnonzero(keep)].reset_index(drop=True); tr_y = yy[keep]
            else:
                te = te.iloc[np.flatnonzero(keep)].reset_index(drop=True); te_y = yy[keep]
        cap_tr = max(1, int(max_rows * 0.7) // len(TAX_CLASSES))
        cap_te = max(1, int(max_rows * 0.3) // len(TAX_CLASSES))
        s_tr, s_te = _cap_per_class(tr_y, cap_tr, rng), _cap_per_class(te_y, cap_te, rng)
        tr, tr_y = tr.iloc[s_tr].reset_index(drop=True), tr_y[s_tr]
        te, te_y = te.iloc[s_te].reset_index(drop=True), te_y[s_te]
        print(f"      unsw: taxonomy + class cap -> {len(tr_y):,} train / {len(te_y):,} test")
    else:
        tr_y = tr["label"].values.astype(np.int64)
        te_y = te["label"].values.astype(np.int64)
    if label_mode != "taxonomy":
        itr = _label_free_sample(len(tr), int(max_rows * 0.7), rng)
        ite = _label_free_sample(len(te), int(max_rows * 0.3), rng)
        tr, te = tr.iloc[itr].reset_index(drop=True), te.iloc[ite].reset_index(drop=True)
        tr_y, te_y = tr_y[itr], te_y[ite]
    Xtr, Xte, names = _encode(tr, te, "unsw")
    return Xtr, tr_y, Xte, te_y, names


def load_toniot(max_rows=200_000, label_mode="binary"):
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(f"{D}/toniot/train_test_network.csv", low_memory=False)
    y = df["label"].values.astype(np.int64)
    raw = df["type"].astype(str).str.strip().values.astype(object)
    agree = ((raw == "normal") == (y == 0)).mean()
    assert agree > 0.999, f"toniot: label disagrees with type ({agree:.4f})"
    df, y = _apply_label_mode(df, raw, "toniot", label_mode, y,
                              max_rows=max_rows, rng=rng)
    return _split_frame(df, y, "toniot",
                        None if label_mode == "taxonomy" else max_rows, rng)


def load_cic(max_rows=200_000, label_mode="binary"):
    rng = np.random.default_rng(SEED)
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/ciciot2023/*.csv"))],
                   ignore_index=True)
    lab = df["Label"].astype(str).str.strip().str.upper()
    assert lab.notna().all() and (lab != "").all(), "cic: missing Label values"
    observed = sorted(lab.unique())
    benign = [l for l in observed if l == "BENIGN"]
    assert benign, f"cic: no exact 'BENIGN' label among {observed[:5]}"
    suspicious = [l for l in observed if "BENIGN" in l and l != "BENIGN"]
    assert not suspicious, f"cic: labels containing BENIGN but not equal to it: {suspicious}"
    print(f"      cic labels: {len(observed)} distinct, benign='BENIGN', "
          f"attack examples {observed[:3]}")
    y = (lab != "BENIGN").astype(np.int64).values
    df, y = _apply_label_mode(df, lab.values.astype(object), "cic", label_mode, y,
                              max_rows=max_rows, rng=rng)
    return _split_frame(df, y, "cic",
                        None if label_mode == "taxonomy" else max_rows, rng)

_NB_DEVICE_CACHE = {}


def _scan_nbaiot_by_device(max_rows, chunk=500_000):
    if max_rows in _NB_DEVICE_CACHE:
        return _NB_DEVICE_CACHE[max_rows]
    path = os.path.join(REPO, "combined_data.csv")
    header = pd.read_csv(path, nrows=1)
    cols = list(header.columns[:-1])
    res = {i: [] for i in range(1, 10)}
    raw = {i: [] for i in range(1, 10)}
    pri = {i: [] for i in range(1, 10)}
    rngs = {i: np.random.default_rng(SEED + i) for i in range(1, 10)}
    print(f"  one-pass scan of combined_data.csv, partitioning 9 devices...")
    t0 = time.time()
    for ch in pd.read_csv(path, chunksize=chunk):
        sd = ch["source_device"].astype(str).str.lower()
        dev = sd.str.split(".").str[0].values
        feats = ch.iloc[:, :-1].values.astype(np.float32)
        atk = sd.str.split(".", n=1).str[-1].values.astype(object)
        for i in range(1, 10):
            m = dev == str(i)
            if not m.any():
                continue
            res[i].append(feats[m]); raw[i].append(atk[m])
            pri[i].append(rngs[i].random(int(m.sum())))
            P = np.concatenate(pri[i])
            if len(P) > max_rows:
                Xc, Rc = np.concatenate(res[i]), np.concatenate(raw[i])
                k = np.argpartition(P, max_rows)[:max_rows]
                res[i], raw[i], pri[i] = [Xc[k]], [Rc[k]], [P[k]]
    out = {i: (np.concatenate(res[i]), np.concatenate(raw[i]), cols)
           for i in range(1, 10) if res[i]}
    print(f"  scan done in {time.time() - t0:.0f}s; devices: {sorted(out)}")
    _NB_DEVICE_CACHE[max_rows] = out
    return out


def load_nbaiot_device(dev_id, max_rows=200_000, chunk=500_000, label_mode="binary"):
    rng = np.random.default_rng(SEED + int(dev_id))
    cache = _scan_nbaiot_by_device(max_rows, chunk)
    X, raw, cols = cache[int(dev_id)]
    df = pd.DataFrame(X, columns=cols)
    binary = np.where(pd.Series(raw).str.contains("benign"), 0, 1).astype(np.int64)
    df, y = _apply_label_mode(df, raw, "nbaiot", label_mode, binary,
                              max_rows=max_rows if label_mode == "taxonomy" else None,
                              rng=rng)
    return _split_frame(df, y, f"nb{dev_id}",
                        None if label_mode == "taxonomy" else max_rows, rng)

LOADERS = {"nbaiot": load_nbaiot, "unsw": load_unsw,
           "toniot": load_toniot, "cic": load_cic}

LOADERS_12 = {f"nb{i}": (lambda mr, label_mode="binary", i=i:
                         load_nbaiot_device(i, mr, label_mode=label_mode))
              for i in range(1, 10)}
LOADERS_12.update({"unsw": load_unsw, "toniot": load_toniot, "cic": load_cic})


def load_all(max_rows=200_000, label_mode="binary", roster="4"):
    loaders = LOADERS_12 if str(roster) == "12" else LOADERS
    print(f"Loading {len(loaders)} domains (label_mode={label_mode}, roster={roster}):")
    out = {}
    for name, fn in loaders.items():
        Xtr, ytr, Xte, yte, names = fn(max_rows, label_mode=label_mode)
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                 random_state=SEED, subsample=200_000)
        out[name] = dict(Xtr=qt.fit_transform(Xtr).astype(np.float32),
                         Xte=qt.transform(Xte).astype(np.float32),
                         ytr=ytr, yte=yte, names=names, dim=Xtr.shape[1])
    print("\nFeature spaces (deliberately disjoint, no shared vocabulary):")
    for k, v in out.items():
        cls = sorted(set(v["ytr"].tolist()))
        print(f"  {k:<8} dim={v['dim']:>4}  train {len(v['ytr']):>7,}  "
              f"test {len(v['yte']):>7,}  classes present {cls}")
    return out


if __name__ == "__main__":
    d = load_all(max_rows=int(os.environ.get("XD_ROWS", 60_000)))
    print("\nSanity checks:")
    ok = True
    for k, v in d.items():
        try:
            assert set(np.unique(v["ytr"])) == {0, 1}, "train not binary/two-class"
            assert set(np.unique(v["yte"])) == {0, 1}, "test not binary/two-class"
            assert np.isfinite(v["Xtr"]).all(), "non-finite in train"
            assert np.isfinite(v["Xte"]).all(), "non-finite in test"
            assert v["Xtr"].shape[1] == v["Xte"].shape[1] == v["dim"], "dim mismatch"
            assert len(v["names"]) == v["dim"], "names/dim mismatch"
            span = np.percentile(v["Xtr"], 99, axis=0) - np.percentile(v["Xtr"], 1, axis=0)
            print(f"  {k:<8} PASS | crushed cols {(span < 1e-3).sum():>3}/{v['dim']}")
        except AssertionError as e:
            ok = False
            print(f"  {k:<8} FAIL | {e}")
    print("\nAll domains OK" if ok else "\nFAILURES ABOVE, do not proceed")
