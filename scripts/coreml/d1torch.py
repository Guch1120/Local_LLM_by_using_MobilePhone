"""LiquidAI d1-2B (lfm3, decision mode) rebuilt in PyTorch from its GGUF, the way llama.cpp b12719 evaluates it.

Layers: short convolution (causal, kernel 7) or attention. Full attention layers read the prompt both ways; sliding
window layers (window 256) stay causal. Attention has per-head q/k RMS norms, a sigmoid gate per head, and NEOX rope;
full layers rotate only the first half of the pairs (rope_freqs 1e30 for the rest). Every block has post norms.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gguf

EPS = 1e-5


def load(path):
    reader = gguf.GGUFReader(path)
    meta = {}
    for field in reader.fields.values():
        if field.name.startswith("lfm3."):
            parts = [field.parts[i] for i in field.data]
            vals = [p.tobytes().decode() if p.dtype == np.uint8 else p.tolist() for p in parts]
            vals = [v[0] if isinstance(v, list) and len(v) == 1 else v for v in vals]
            meta[field.name[5:]] = vals[0] if len(vals) == 1 else vals
    tensors = {}
    for t in reader.tensors:
        w = gguf.quants.dequantize(t.data, t.tensor_type)
        tensors[t.name] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32).reshape(
            [int(x) for x in reversed(t.shape.tolist())]).squeeze())
    return meta, tensors


class RMSNorm(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * self.weight


def linear(w):
    m = nn.Linear(w.shape[1], w.shape[0], bias=False)
    m.weight = nn.Parameter(w, requires_grad=False)
    return m


class ShortConv(nn.Module):
    def __init__(self, t, i):
        super().__init__()
        self.in_proj = linear(t[f"blk.{i}.shortconv.in_proj.weight"])
        self.out_proj = linear(t[f"blk.{i}.shortconv.out_proj.weight"])
        w = t[f"blk.{i}.shortconv.conv.weight"]  # (channels, kernel)
        self.conv = nn.Conv1d(w.shape[0], w.shape[0], w.shape[1], groups=w.shape[0], bias=False)
        self.conv.weight = nn.Parameter(w.unsqueeze(1), requires_grad=False)
        self.pad = w.shape[1] - 1

    def forward(self, x, ctx):  # x (S, D)
        b, c, xx = self.in_proj(x).chunk(3, dim=-1)
        bx = (b * xx).t().unsqueeze(0)  # (1, D, S)
        y = self.conv(F.pad(bx, (self.pad, 0)))[0].t()
        return self.out_proj(c * y)


class Attention(nn.Module):
    def __init__(self, t, i, swa, meta):
        super().__init__()
        p = f"blk.{i}."
        self.q, self.k, self.v = (linear(t[p + n]) for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))
        self.o = linear(t[p + "attn_output.weight"])
        self.gate = linear(t[p + "attn_gate.weight"])
        self.q_norm = RMSNorm(t[p + "attn_q_norm.weight"])
        self.k_norm = RMSNorm(t[p + "attn_k_norm.weight"])
        self.heads, self.kv_heads, self.dim = meta["attention.head_count"], 4, meta["attention.key_length"]
        self.swa = swa

    def forward(self, x, ctx):
        s = x.shape[0]
        q = self.q_norm(self.q(x).view(s, self.heads, self.dim))
        k = self.k_norm(self.k(x).view(s, self.kv_heads, self.dim))
        v = self.v(x).view(s, self.kv_heads, self.dim)
        cos, sin = ctx["rope_swa" if self.swa else "rope_full"]
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        rep = self.heads // self.kv_heads
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = torch.einsum("qhd,khd->hqk", q, k) / self.dim ** 0.5 + ctx["mask_swa" if self.swa else "mask_full"]
        out = torch.einsum("hqk,khd->qhd", att.softmax(-1), v)
        out = out * torch.sigmoid(self.gate(x)).unsqueeze(-1)
        return self.o(out.reshape(s, -1))


def rope(x, cos, sin):  # NEOX: pairs (i, i + dim/2); x (S, H, dim), cos/sin (S, 1, dim/2)
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def rope_tables(pos, base, factors, dim=128):
    inv = base ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim) / factors.double()
    ang = pos.double()[:, None] * inv[None]
    return ang.cos().float().unsqueeze(1), ang.sin().float().unsqueeze(1)


class Block(nn.Module):
    def __init__(self, t, i, meta):
        super().__init__()
        p = f"blk.{i}."
        conv = meta["attention.head_count_kv"][i] == 0
        self.mix = ShortConv(t, i) if conv else Attention(t, i, meta["attention.sliding_window_pattern"][i], meta)
        self.norm = RMSNorm(t[p + "attn_norm.weight"])
        self.post = RMSNorm(t[p + "post_attention_norm.weight"])
        self.ffn_norm = RMSNorm(t[p + "ffn_norm.weight"])
        self.ffn_post = RMSNorm(t[p + "post_ffw_norm.weight"])
        self.up, self.gate, self.down = (linear(t[p + n]) for n in ("ffn_up.weight", "ffn_gate.weight", "ffn_down.weight"))

    def forward(self, x, ctx):
        x = x + self.post(self.mix(self.norm(x), ctx))
        h = self.ffn_norm(x)
        return x + self.ffn_post(self.down(F.silu(self.gate(h)) * self.up(h)))


class D1(nn.Module):
    def __init__(self, meta, t):
        super().__init__()
        self.meta = meta
        self.embed = t["token_embd.weight"]
        self.rope_freqs = t["rope_freqs.weight"]
        self.blocks = nn.ModuleList(Block(t, i, meta) for i in range(meta["block_count"]))
        self.norm = RMSNorm(t["output_norm.weight"])

    def context(self, n, window=256):
        pos = torch.arange(n)
        d = pos[:, None] - pos[None]
        neg = torch.tensor(float("-inf"))
        return {
            "rope_full": rope_tables(pos, self.meta["rope.freq_base"], self.rope_freqs),
            "rope_swa": rope_tables(pos, self.meta["rope.freq_base_swa"], torch.ones(64)),
            "mask_full": torch.zeros(n, n),
            "mask_swa": torch.where((d >= 0) & (d < window), torch.tensor(0.0), neg),
        }

    def inputs(self, tokens, image):
        rows, j = [], 0
        for tok in tokens:
            if tok >= 0:
                rows.append(self.embed[tok])
            else:
                rows.append(image[j])
                j += 1
        return torch.stack(rows)

    def forward(self, x):
        ctx = self.context(x.shape[0])
        for b in self.blocks:
            x = b(x, ctx)
        return self.norm(x[-1]) @ self.embed.t()
