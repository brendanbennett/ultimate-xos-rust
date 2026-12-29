"""Converts a trained network to the half-precision floats that the web version reads.

Usage: python export_weights.py ../ultimate-xos/best.ot weights.bin
"""

import sys

import torch

# tch numbers its variables in the order the layers are created
LAYERS = [("weight", "bias"), ("weight__3", "bias__2"), ("weight__5", "bias__4"), ("weight__7", "bias__6")]

source, destination = sys.argv[1:]
model = torch.jit.load(source, map_location="cpu")
tensors = dict(model.named_parameters()) | dict(model.named_buffers())
with open(destination, "wb") as file:
    for name in (name for layer in LAYERS for name in layer):
        half = tensors[name].detach().half()
        assert half.isfinite().all(), f"{name} doesn't fit in half precision"
        file.write(half.numpy().astype("<f2").tobytes())
