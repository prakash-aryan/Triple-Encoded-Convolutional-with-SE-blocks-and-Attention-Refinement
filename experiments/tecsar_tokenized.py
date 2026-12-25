import torch
import torch.nn as nn


class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_model=256):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.empty(n_features, d_model))
        bound = 1.0 / (n_features ** 0.5)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class TokenizedTECSAR(nn.Module):
    def __init__(self, ref, n_features, num_classes, d_model=256):
        super().__init__()
        base = ref.EnhancedTECSAR(n_features, num_classes)

        self.tokenizer = FeatureTokenizer(n_features, d_model)
        self.token_norm = nn.LayerNorm(d_model)

        self.conv_blocks = base.conv_blocks
        self.attention_blocks = base.attention_blocks
        self.global_avg_pool = base.global_avg_pool
        self.global_max_pool = base.global_max_pool
        self.classifier = base.classifier
        self.aux_classifier = base.aux_classifier

    def forward(self, x):
        x = self.token_norm(self.tokenizer(x)).transpose(1, 2)

        aux_outputs = []
        for conv, attn in zip(self.conv_blocks, self.attention_blocks):
            x = conv(x)
            x_attn = x.transpose(1, 2)
            x_attn = attn(x_attn)
            x = x + x_attn.transpose(1, 2)
            aux_outputs.append(self.aux_classifier(x.mean(2)))

        avg_pooled = self.global_avg_pool(x).squeeze(2)
        max_pooled = self.global_max_pool(x).squeeze(2)
        x = torch.cat([avg_pooled, max_pooled], dim=1)

        main_output = self.classifier(x)
        if self.training:
            return main_output, aux_outputs
        return main_output


def selftest(ref, n_features=39, num_classes=34, batch=8):
    out = {}
    m = TokenizedTECSAR(ref, n_features, num_classes).eval()
    x = torch.randn(batch, n_features)

    seq = {}
    h = m.conv_blocks[0].register_forward_hook(
        lambda mod, i, o: seq.update(length=o.shape[-1]))
    with torch.no_grad():
        m(x)
    h.remove()
    out["conv_seq_len"] = seq["length"]

    feats = {}
    def grab(mod, i, o):
        feats["z"] = o
    h = m.conv_blocks[-1].register_forward_hook(grab)
    with torch.no_grad():
        m(x)
    h.remove()
    z = feats["z"]
    a = m.global_avg_pool(z).squeeze(2)
    b = m.global_max_pool(z).squeeze(2)
    out["pool_max_abs_diff"] = float((a - b).abs().max())

    out["attention_tokens"] = int(z.shape[-1])

    base = ref.EnhancedTECSAR(n_features, num_classes).eval()
    bseq = {}
    h = base.conv_blocks[0].register_forward_hook(
        lambda mod, i, o: bseq.update(length=o.shape[-1]))
    with torch.no_grad():
        base(x)
    h.remove()
    out["linear_conv_seq_len"] = bseq["length"]
    out["params_tokenized"] = sum(p.numel() for p in m.parameters())
    out["params_linear"] = sum(p.numel() for p in base.parameters())
    return out


if __name__ == "__main__":
    import importlib.util
    import os
    import sys

    REPO = os.environ.get(
        "TECSAR_REPO",
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    spec = importlib.util.spec_from_file_location(
        "sota_ref", os.path.join(REPO, "sota_comparison.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["sota_ref"] = ref
    spec.loader.exec_module(ref)

    for nf, nc, tag in ((39, 34, "CIC-IoT-2023"), (115, 11, "N-BaIoT")):
        r = selftest(ref, nf, nc)
        print(f"\n{tag}: {nf} features, {nc} classes")
        print(f"  conv sequence length  linear {r['linear_conv_seq_len']} "
              f"-> tokenized {r['conv_seq_len']}")
        print(f"  attention tokens                 {r['attention_tokens']} "
              f"(linear: 1)")
        print(f"  avg vs max pool max|diff         {r['pool_max_abs_diff']:.6f} "
              f"(linear: exactly 0)")
        print(f"  parameters            linear {r['params_linear']:,} "
              f"-> tokenized {r['params_tokenized']:,}")
        assert r["conv_seq_len"] == nf, "sequence axis is not of length F"
        assert r["linear_conv_seq_len"] == 1, "linear-projection variant is not of length 1"
        assert r["pool_max_abs_diff"] > 1e-6, "average and maximum pooling coincide"
    print("\nall assertions passed")
