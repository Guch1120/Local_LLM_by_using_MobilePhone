"""The image encoder of LiquidAI d1-2B (mmproj, projector lfm3vl) rebuilt in PyTorch, as llama.cpp b12719 runs it.

Patchify (two 16x16 kernels summed for a still image), RMS norm, 14 layers mixing a gated 3x3 depthwise convolution
block and attention (16 query heads, 8 key/value heads of 64, q/k RMS norms, 2D rope: pairs (i, i+32), the first 16
rotate by the patch row and the next 16 by the column, theta 1e6), each followed by a SiLU-gated FFN. Then a LayerNorm,
2x2 merge of neighbouring patches and a GELU MLP to 2048. The image must already have sides that are multiples of 32
(llama.cpp resizes to that first); pixels are scaled to [-1, 1].

Activations are laid out (1, C, H, W), so the encoder runs as 2D convolutions on the Neural Engine.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gguf

CALIBRATING = False


def load(path):
    reader = gguf.GGUFReader(path)
    tensors = {}
    for t in reader.tensors:
        w = gguf.quants.dequantize(t.data, t.tensor_type)
        tensors[t.name] = torch.from_numpy(np.array(w, dtype=np.float32).reshape(
            [int(x) for x in reversed(t.shape.tolist())]))
    return tensors


def conv(w, b=None):  # (out, in) -> 1x1 conv over (1, C, H, W)
    c = nn.Conv2d(w.shape[-1], w.shape[0], 1, bias=b is not None)
    c.weight = nn.Parameter(w.reshape(w.shape[0], -1)[:, :, None, None].clone(), requires_grad=False)
    if b is not None:
        c.bias = nn.Parameter(b.flatten().clone(), requires_grad=False)
    return c


class Norm(nn.Module):
    """RMS norm over channels (dim 1), with the scale trick of d1ane.Norm for fp16 on the Neural Engine."""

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


class Layer(nn.Module):
    def __init__(self, t, i, height, width):
        super().__init__()
        p = f"v.blk.{i}."
        self.ln1, self.ln2 = Norm(t[p + "ln1.weight"].flatten()), Norm(t[p + "ln2.weight"].flatten())
        self.up, self.gate, self.down = (conv(t[p + n]) for n in ("ffn_up.weight", "ffn_gate.weight", "ffn_down.weight"))
        self.is_conv = p + "conv2d_in_proj.weight" in t
        if self.is_conv:
            self.inp, self.out = conv(t[p + "conv2d_in_proj.weight"]), conv(t[p + "conv2d_out_proj.weight"])
            w = t[p + "conv2d_spatial.weight"]  # (C, 1, 3, 3)
            self.dw = nn.Conv2d(w.shape[0], w.shape[0], 3, padding=1, groups=w.shape[0], bias=False)
            self.dw.weight = nn.Parameter(w.clone(), requires_grad=False)
        else:
            self.q, self.k, self.v, self.o = (conv(t[p + n]) for n in
                                              ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight"))
            self.qn, self.kn = Norm(t[p + "attn_q_norm.weight"].flatten()), Norm(t[p + "attn_k_norm.weight"].flatten())
            self.heads, self.kv, self.dim = 16, 8, 64
            ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            inv = 1e6 ** (-torch.arange(16, dtype=torch.float64) * 2 / 32)
            angle = torch.cat([ys.flatten()[:, None] * inv, xs.flatten()[:, None] * inv], 1)  # (S, 32)
            self.register_buffer("cos", angle.cos().float().t()[None, :, None, :].contiguous())  # (1, 32, 1, S)
            self.register_buffer("sin", angle.sin().float().t()[None, :, None, :].contiguous())

    def rope(self, x):  # x (1, 64, 1, S): pairs (i, i + 32)
        a, b = x[:, :32], x[:, 32:]
        return torch.cat([a * self.cos - b * self.sin, a * self.sin + b * self.cos], 1)

    def mix(self, x):
        if self.is_conv:
            first, middle, third = self.inp(x).chunk(3, dim=1)
            return self.out(middle * self.dw(first * third))
        _, _, h, w = x.shape
        flat = lambda t: t.reshape(1, t.shape[1], 1, h * w)  # noqa: E731
        q, k, v = flat(self.q(x)).split(self.dim, 1), flat(self.k(x)).split(self.dim, 1), flat(self.v(x)).split(self.dim, 1)
        k = [self.rope(self.kn(t)) for t in k]
        heads = []
        for i, qh in enumerate(q):
            qh = self.rope(self.qn(qh))
            kh, vh = k[i * self.kv // self.heads], v[i * self.kv // self.heads]
            att = torch.einsum("bchq,bckh->bkhq", qh, kh.transpose(2, 3)) * (self.dim ** -0.5)
            heads.append(torch.einsum("bkhq,bchk->bchq", att.softmax(1), vh))
        return self.o(torch.cat(heads, 1).reshape(1, -1, h, w))

    def forward(self, x):
        x = x + self.mix(self.ln1(x))
        h = self.ln2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Vision(nn.Module):
    """pixels (1, 3, H, W) in [-1, 1] -> image embeddings (1, 2048, 1, H*W/1024), in the order llama.cpp feeds them."""

    def __init__(self, t, height, width):
        super().__init__()
        self.h, self.w = height // 16, width // 16
        w = t["v.patch_embd.weight"] + t["v.patch_embd.weight.1"]  # a still image fills both temporal slices
        self.patch = nn.Conv2d(3, w.shape[0], 16, stride=16, bias=False)
        self.patch.weight = nn.Parameter(w.clone(), requires_grad=False)
        self.norm = Norm(t["v.embedding_norm.weight"].flatten())
        count = 1 + max(int(n.split(".")[2]) for n in t if n.startswith("v.blk."))
        self.layers = nn.ModuleList(Layer(t, i, self.h, self.w) for i in range(count))
        self.register_buffer("ln_w", t["mm.input_norm.weight"].reshape(1, -1, 1, 1).clone())
        self.register_buffer("ln_b", t["mm.input_norm.bias"].reshape(1, -1, 1, 1).clone())
        self.mm0, self.mm2 = conv(t["mm.0.weight"], t["mm.0.bias"]), conv(t["mm.2.weight"], t["mm.2.bias"])

    def forward(self, pixels):
        x = self.norm(self.patch(pixels))
        for layer in self.layers:
            x = layer(x)
        mean = x.mean(1, keepdim=True)
        centered = x - mean
        x = centered * torch.rsqrt(centered.pow(2).mean(1, keepdim=True) + 1e-6) * self.ln_w + self.ln_b
        # 2x2 merge: each token is [(2y, 2x), (2y, 2x+1), (2y+1, 2x), (2y+1, 2x+1)] concatenated
        c = x.shape[1]
        x = x.reshape(1, c, self.h // 2, 2, self.w // 2, 2).permute(0, 3, 5, 1, 2, 4).reshape(1, 4 * c, self.h // 2, self.w // 2)
        x = self.mm2(F.gelu(self.mm0(x)))
        return x.reshape(1, x.shape[1], 1, -1)


def pixels(image):
    """A PIL image whose sides are multiples of 32 -> (1, 3, H, W) in [-1, 1]."""
    a = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1)
    return a.permute(2, 0, 1)[None]

