"""Convert LiquidAI d1-2B (GGUF) to Core ML chunks for the Neural Engine.

Usage (Linux works; coremltools converts without a Mac):
    python -m venv --system-site-packages venv && venv/bin/pip install coremltools==9.0 gguf
    venv/bin/python -E scripts/coreml/convert_d1.py d1-2B-Q4_K_M.gguf 192 out/d1-2B-192 CALIBRATION [BITS]

LENGTH is the number of positions the chunks take; it must be at least the prompt length in tokens
(183 for the Play tab at 256 px). BITS 8 (default) stores weights as 8-bit integers (iOS 17); BITS 4 stores them
as 4-bit palettes per group of 16 output channels (iOS 18), half the size.
CALIBRATION is a folder of real prompts as llama.cpp reads them: seqN_tok.bin (int32 token ids, -1 at image
positions) and seqN_emb.bin (float32 image embeddings, 2048 per image position). They set the scale of every RMS
norm (see d1ane.Norm) and are copied into the output as verify/, with ref.bin (llama.cpp's logits) when present.
The output folder goes to Application Support/CoreML/<name> on the iPhone (scripts/coreml/push_coreml.py).
"""
import os
import shutil
import sys
import time

import coremltools as ct
import coremltools.optimize.coreml as cto
import gguf
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1ane  # noqa: E402
from d1ane import FirstChunk, LastChunk, MiddleChunk, Norm, masks  # noqa: E402
from d1torch import D1, load  # noqa: E402

CUT = [0, 6, 12, 18, 24]


def rows_of(path):
    """Token ids whose logits the model returns: the letters A-Z, then 1024 evenly spaced ids (the app's features)."""
    field = gguf.GGUFReader(path).fields["tokenizer.ggml.tokens"]
    vocab = [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data]
    return [vocab.index(chr(c)) for c in range(65, 91)] + [i * len(vocab) // 1024 for i in range(1024)]


def calibration_inputs(folder, d1, length):
    """The first chunk's inputs for each calibration prompt, and its masks."""
    examples = []
    while os.path.exists(f"{folder}/seq{len(examples)}_tok.bin"):
        n = len(examples)
        tok = np.fromfile(f"{folder}/seq{n}_tok.bin", dtype=np.int32)
        emb = np.fromfile(f"{folder}/seq{n}_emb.bin", dtype=np.float32).reshape(-1, d1.embed.shape[1])
        count = len(tok)
        tokens = torch.zeros(1, length, dtype=torch.int32)
        tokens[0, :count] = torch.from_numpy(np.where(tok < 0, 0, tok))
        image = torch.zeros(1, emb.shape[1], 1, length)
        is_image = torch.zeros(1, 1, 1, length)
        positions = np.nonzero(tok < 0)[0]
        image[0, :, 0, positions] = torch.from_numpy(emb).t()
        is_image[0, 0, 0, positions] = 1
        last = torch.zeros(1, 1, 1, length)
        last[0, 0, 0, count - 1] = 1
        examples.append(((tokens, image, is_image), masks(length, count), last))
    return examples


def main(path, length, out, calibration, bits=8):
    os.makedirs(out, exist_ok=True)
    meta, tensors = load(path)
    d1 = D1(meta, tensors).eval()
    del tensors
    rows = rows_of(path)
    full, sliding = masks(length, length)
    examples = calibration_inputs(calibration, d1, length)
    states = [inputs for inputs, _, _ in examples]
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
        d1ane.CALIBRATING = True
        with torch.no_grad():
            for state, (_, (mf, ms), end) in zip(states, examples):
                chunk(*state, mf, ms, *((end,) if last == CUT[-1] else ()))
        d1ane.CALIBRATING = False
        for module in chunk.modules():
            if isinstance(module, Norm):
                module.calibrate()
        with torch.no_grad():
            states = [(chunk(*state, mf, ms, *((end,) if last == CUT[-1] else ())),)
                      for state, (_, (mf, ms), end) in zip(states, examples)]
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
    shutil.copytree(calibration, f"{out}/verify", dirs_exist_ok=True)
    reference = f"{calibration}/ref.bin"
    if os.path.exists(reference):
        ref = np.fromfile(reference, dtype=np.float32).reshape(len(states), -1)
        got = np.stack([state[0].flatten().numpy() for state in states])
        print(f"float32 check against llama.cpp: max difference {np.abs(got - ref).max():.3f}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 8)
