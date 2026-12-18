"""Convert the image encoder of LiquidAI d1-2B (mmproj GGUF) to Core ML for the Neural Engine, for one image size.

Usage:
    venv/bin/python -E scripts/coreml/convert_d1_vision.py mmproj-d1-2B-Q8_0.gguf HEIGHT WIDTH OUT_FOLDER IMAGES...

HEIGHT and WIDTH must be multiples of 32: the app stretches the screen picture to that size, as llama.cpp would
(256 x 334 screenshots of the Play tab become 256 wide and 320 high). IMAGES (a few real screens) set the scale of
every RMS norm (see d1ane.Norm). The result, vision-HEIGHTxWIDTH.mlpackage, goes into the same folder as the language
model chunks from convert_d1.py. Weights stay in fp16.
"""
import os
import sys

import coremltools as ct
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1vision  # noqa: E402
from d1vision import Norm, Vision, load, pixels  # noqa: E402


def main(path, height, width, out, images):
    os.makedirs(out, exist_ok=True)
    model = Vision(load(path), height, width).eval()
    inputs = [pixels(Image.open(name).convert("RGB").resize((width, height), Image.BICUBIC)) for name in images]
    d1vision.CALIBRATING = True
    with torch.no_grad():
        for x in inputs:
            model(x)
    d1vision.CALIBRATING = False
    for module in model.modules():
        if isinstance(module, Norm):
            module.calibrate()
    with torch.no_grad():
        traced = torch.jit.trace(model, inputs[0])
    tokens = height * width // 1024
    converted = ct.convert(
        traced, inputs=[ct.TensorType(name="pixels", shape=(1, 3, height, width), dtype=np.float16)],
        outputs=[ct.TensorType(name="embeddings", dtype=np.float16)], convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17)
    converted.user_defined_metadata.update({"height": str(height), "width": str(width), "tokens": str(tokens)})
    converted.save(f"{out}/vision-{height}x{width}.mlpackage")
    print(f"vision {height}x{width}: {tokens} tokens", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:])
