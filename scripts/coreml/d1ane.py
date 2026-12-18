"""d1-2B laid out for the Apple Neural Engine: activations are (1, C, 1, S), projections are 1x1 convolutions,
attention is split per head (the layout of apple/ml-ane-transformers). The model is cut into chunks of layers.

Inputs of every chunk: maskFull and maskSwa, additive (1, S_key, 1, S_query) masks (0 or -1e4).
First chunk: tokens (1, S) int32, image (1, D, 1, S) and isImage (1, 1, 1, S): the image rows replace the token
embeddings. Other chunks: hidden (1, D, 1, S). Last chunk: also last (1, 1, 1, S), one-hot at the position to score;
it returns the logits of `rows` only (the answer letters and the 1024 evenly spaced logits the app keeps as features).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from d1torch import D1, rope_tables

CALIBRATING = False  # while True, every Norm records the largest value it sees


def conv(w):  # (out, in) -> 1x1 conv
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
    c.weight = nn.Parameter(w[:, :, None, None].clone(), requires_grad=False)
    return c


class Norm(nn.Module):
    """RMS norm over channels that stays inside fp16 on the Neural Engine. The Neural Engine flushes subnormal fp16
    values (below 6e-5) to zero, so squaring small activations loses them, and a sum of large squares overflows. x is
    divided by a scale fixed per site (half the largest value seen on calibration inputs) before squaring."""

    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w.reshape(1, -1, 1, 1).clone())
        self.register_buffer("scale", torch.tensor(1.0))
        self.peak = 0.0

    def calibrate(self):
        self.scale.fill_(max(self.peak / 2, 1e-3))

    def forward(self, x):
        if CALIBRATING:
            self.peak = max(self.peak, x.abs().max().item())
        xs = x / self.scale
        return xs * torch.rsqrt(xs.pow(2).mean(1, keepdim=True) + 1e-5 / self.scale**2) * self.w


class Mix(nn.Module):
    def __init__(self, block, cos_full, sin_full, cos_swa, sin_swa):
        super().__init__()
        m = block.mix
        self.attention = hasattr(m, "q")
        cv = lambda lin: conv(lin.weight.data)
        if self.attention:
            self.q, self.k, self.v, self.o, self.g = cv(m.q), cv(m.k), cv(m.v), cv(m.o), cv(m.gate)
            self.qn, self.kn = Norm(m.q_norm.weight.data), Norm(m.k_norm.weight.data)
            cos, sin = (cos_swa, sin_swa) if m.swa else (cos_full, sin_full)
            self.register_buffer("cos", cos)
            self.register_buffer("sin", sin)
            self.swa, self.heads, self.kv, self.dim = m.swa, m.heads, m.kv_heads, m.dim
        else:
            self.inp, self.out = cv(m.in_proj), cv(m.out_proj)
            w = m.conv.weight.data  # (D, 1, K)
            self.dw = nn.Conv2d(w.shape[0], w.shape[0], (1, w.shape[2]), groups=w.shape[0], bias=False)
            self.dw.weight = nn.Parameter(w[:, :, None, :].clone(), requires_grad=False)
            self.pad = w.shape[2] - 1

    def rope(self, x):  # x (1, dim, 1, S), NEOX pairs (i, i + dim/2)
        h = self.dim // 2
        a, b = x[:, :h], x[:, h:]
        return torch.cat([a * self.cos - b * self.sin, a * self.sin + b * self.cos], 1)

    def forward(self, x, mask_full, mask_swa):
        if not self.attention:
            b, c, xx = self.inp(x).chunk(3, dim=1)
            y = self.dw(F.pad(b * xx, (self.pad, 0, 0, 0)))
            return self.out(c * y)
        mask = mask_swa if self.swa else mask_full
        q, k, v = self.q(x).split(self.dim, 1), self.k(x).split(self.dim, 1), self.v(x).split(self.dim, 1)
        k = [self.rope(self.kn(t)) for t in k]
        gate = torch.sigmoid(self.g(x))
        heads = []
        for h, qh in enumerate(q):
            qh = self.rope(self.qn(qh))
            kh, vh = k[h * self.kv // self.heads], v[h * self.kv // self.heads]
            w = torch.einsum("bchq,bckh->bkhq", qh, kh.transpose(2, 3)) * (self.dim ** -0.5) + mask
            w = w.softmax(1)
            heads.append(torch.einsum("bkhq,bchk->bchq", w, vh) * gate[:, h:h + 1])
        return self.o(torch.cat(heads, 1))


class Layer(nn.Module):
    def __init__(self, block, *rope):
        super().__init__()
        self.mix = Mix(block, *rope)
        for name in ("norm", "post", "ffn_norm", "ffn_post"):
            setattr(self, name, Norm(getattr(block, name).weight.data))
        self.up, self.gate, self.down = conv(block.up.weight.data), conv(block.gate.weight.data), conv(block.down.weight.data)

    def forward(self, x, mf, ms):
        x = x + self.post(self.mix(self.norm(x), mf, ms))
        h = self.ffn_norm(x)
        return x + self.ffn_post(self.down(F.silu(self.gate(h)) * self.up(h)))


class Chunk(nn.Module):
    def __init__(self, d1: D1, first, last, length, rows=None):
        super().__init__()
        pos = torch.arange(length)
        to4 = lambda cs: tuple(t[:, 0].t()[None, :, None, :].contiguous() for t in cs)  # (S,1,64) -> (1,64,1,S)
        rope = to4(rope_tables(pos, d1.meta["rope.freq_base"], d1.rope_freqs)) + \
            to4(rope_tables(pos, d1.meta["rope.freq_base_swa"], torch.ones(64)))
        self.layers = nn.ModuleList(Layer(d1.blocks[i], *rope) for i in range(first, last))
        self.first, self.final = first == 0, last == len(d1.blocks)
        if self.first:
            self.embed = nn.Embedding.from_pretrained(d1.embed.clone())
        if self.final:
            self.onorm = Norm(d1.norm.weight.data)
            self.head = conv(d1.embed[rows].clone())

    def run(self, x, mf, ms, last):
        for layer in self.layers:
            x = layer(x, mf, ms)
        if not self.final:
            return x
        h = (x * last).sum(3, keepdim=True)
        return self.head(self.onorm(h))


class FirstChunk(Chunk):
    def forward(self, tokens, image, is_image, mask_full, mask_swa):
        e = self.embed(tokens).transpose(1, 2).unsqueeze(2)  # (1, D, 1, S)
        return self.run(e * (1 - is_image) + image * is_image, mask_full, mask_swa, None)


class MiddleChunk(Chunk):
    def forward(self, hidden, mask_full, mask_swa):
        return self.run(hidden, mask_full, mask_swa, None)


class LastChunk(Chunk):
    def forward(self, hidden, mask_full, mask_swa, last):
        return self.run(hidden, mask_full, mask_swa, last)


def masks(length, valid, window=256):
    k = torch.arange(length)[:, None]
    q = torch.arange(length)[None, :]
    ok_key = k < valid
    full = torch.where(ok_key, 0.0, -1e4)
    swa = torch.where(ok_key & (k <= q) & (q - k < window), 0.0, -1e4)
    return full[None, :, None, :], swa[None, :, None, :]
