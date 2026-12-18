"""Convert LiquidAI d1-2B (GGUF) to Core ML chunks for the Neural Engine.

Usage (Linux works; coremltools converts without a Mac):
    python -m venv --system-site-packages venv && venv/bin/pip install coremltools==9.0 gguf
    venv/bin/python -E scripts/coreml/convert_d1.py d1-2B-Q4_K_M.gguf 192 out/d1-2B-192 [BITS]

LENGTH is the number of positions the chunks take; it must be at least the prompt length in tokens
(183 for the Play tab at 256 px). BITS 8 (default) stores weights as 8-bit integers (iOS 17); BITS 4 stores them
as 4-bit palettes per group of 16 output channels (iOS 18), half the size.
The output folder goes to Application Support/CoreML/<name> on the iPhone (scripts/coreml/push_coreml.py).
"""
import os
import sys
import time

import coremltools as ct
import coremltools.optimize.coreml as cto
import gguf
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1ane import FirstChunk, LastChunk, MiddleChunk, masks  # noqa: E402
from d1torch import D1, load  # noqa: E402

CUT = [0, 6, 12, 18, 24]


def rows_of(path):
    """Token ids whose logits the model returns: the letters A-Z, then 1024 evenly spaced ids (the app's features)."""
    field = gguf.GGUFReader(path).fields["tokenizer.ggml.tokens"]
    vocab = [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data]
    return [vocab.index(chr(c)) for c in range(65, 91)] + [i * len(vocab) // 1024 for i in range(1024)]


def main(path, length, out, bits=8):
    os.makedirs(out, exist_ok=True)
    meta, tensors = load(path)
    d1 = D1(meta, tensors).eval()
    del tensors
    rows = rows_of(path)
    full, sliding = masks(length, length)
    width = meta["embedding_length"]
    f16 = lambda name, shape: ct.TensorType(name=name, shape=shape, dtype=np.float16)  # noqa: E731
    for index, (first, last) in enumerate(zip(CUT[:-1], CUT[1:])):
        start = time.time()
        if first == 0:
            chunk = FirstChunk(d1, first, last, length)
            example = (torch.zeros(1, length, dtype=torch.int32), torch.zeros(1, width, 1, length),
                       torch.zeros(1, 1, 1, length), full, sliding)
            inputs = [ct.TensorType(name="tokens", shape=(1, length), dtype=np.int32),
                      f16("image", (1, width, 1, length)), f16("isImage", (1, 1, 1, length))]
        elif last < CUT[-1]:
            chunk = MiddleChunk(d1, first, last, length)
            example = (torch.zeros(1, width, 1, length), full, sliding)
            inputs = [f16("hidden", (1, width, 1, length))]
        else:
            chunk = LastChunk(d1, first, last, length, rows)
            example = (torch.zeros(1, width, 1, length), full, sliding, torch.zeros(1, 1, 1, length))
            inputs = [f16("hidden", (1, width, 1, length))]
        inputs += [f16("maskFull", (1, length, 1, length)), f16("maskSwa", (1, length, 1, length))]
        if last == CUT[-1]:
            inputs.append(f16("last", (1, 1, 1, length)))
        with torch.no_grad():
            traced = torch.jit.trace(chunk.eval(), example)
        output = ct.TensorType(name="logits" if last == CUT[-1] else "hiddenOut", dtype=np.float16)
        model = ct.convert(traced, inputs=inputs, outputs=[output], convert_to="mlprogram",
                           compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17 if bits == 8 else ct.target.iOS18)
        config = cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=4096) if bits == 8 else \
            cto.OpPalettizerConfig(nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=4096)
        compress = cto.linear_quantize_weights if bits == 8 else cto.palettize_weights
        model = compress(model, cto.OptimizationConfig(global_config=config))
        model.user_defined_metadata.update(
            {"chunk": str(index), "chunks": str(len(CUT) - 1), "length": str(length), "layers": f"{first}-{last}"})
        if last == CUT[-1]:
            model.user_defined_metadata["rows"] = ",".join(map(str, rows))
        model.save(f"{out}/d1-2B-{index}.mlpackage")
        print(f"chunk {index}: layers {first}-{last}, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
