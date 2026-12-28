"""Exercise 3: store projection weights in INT8."""

import torch
import torch.nn.functional as F

from exercises import todo
from llm_lab.engine import Engine


def quantise_rows(weight):
    # 1. Find the maximum magnitude of each row in FP32. Keeping a column
    # of shape [rows, 1] lets PyTorch apply each scale across a whole row.
    weight = weight.float()
    row_max = weight.abs().amax(dim=1, keepdim=True)

    # 2. Make the largest weight magnitude in each row correspond to 127.
    # TODO 3a: Compute the scale from row_max and 127.
    scales = todo("TODO 3a: Compute the scale for each row.")
    scales = torch.where(row_max == 0, torch.ones_like(scales), scales)

    # 3. Bring the weights into the INT8 range and round before storing them.
    quantised = (weight / scales).round().clamp(-127, 127).to(torch.int8)
    return quantised, scales


class Int8Engine(Engine):
    def __init__(self, engine):
        super().__init__(dict(engine.weights))
        self.quantised = {}
        for name in list(self.weights):
            if name.endswith("_proj.weight"):
                self.quantised[name] = quantise_rows(self.weights.pop(name))

    def linear(self, x, name):
        if name not in self.quantised:
            return super().linear(x, name)
        quantised, scales = self.quantised[name]
        # TODO 3b: Convert the integers to FP32 and multiply by the row scales.
        weight = todo("TODO 3b: Reconstruct the weights in FP32.")
        return F.linear(x, weight.to(x.dtype))

    def weight_bytes(self):
        dense = sum(t.nbytes for t in self.weights.values())
        return dense + sum(q.nbytes + s.nbytes for q, s in self.quantised.values())
