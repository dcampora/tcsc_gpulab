"""Exercise 1: port the full-prefix engine to CUDA."""

import torch

from exercises import todo
from llm_lab.engine import Engine, load_weights


def build_gpu_engine(device):
    # 1. The notebook supplies the CUDA device. Choose a format for its weights.
    # TODO 1: Replace the placeholder with the PyTorch dtype for FP16.
    dtype = todo("TODO 1: Choose the FP16 dtype.")

    # 2. The loader converts the checkpoint weights and moves them to the GPU.
    weights = load_weights(device, dtype)

    # 3. Build the same engine around those GPU tensors.
    return Engine(weights)
