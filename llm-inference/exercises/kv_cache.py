"""Exercise 2: cache keys and values across decode steps."""

import torch

from exercises import todo
from llm_lab.engine import MAX_CONTEXT, check_length, token_tensor


class KVCache:
    def __init__(self, engine, slots):
        # Each layer gets its own K and V buffers in [slot, head, position, dim] order.
        shape = (slots, engine.kv_heads, MAX_CONTEXT, engine.head_dim)
        self.keys = [torch.zeros(shape, device=engine.device, dtype=engine.dtype)
                     for _ in range(engine.config["num_hidden_layers"])]
        self.values = [torch.zeros_like(keys) for keys in self.keys]

    def write_and_read(self, layer, k, v, slot_ids, positions, width):
        # 1. View the buffers as [slot, position, head, dim] to index by slot and position.
        keys = self.keys[layer].transpose(1, 2)
        values = self.values[layer].transpose(1, 2)
        write_slots = slot_ids[:, None]

        # 2. The incoming tensors are [batch, head, new positions, dim].
        # Swap the middle dimensions to match the indexed part of the buffers.
        keys[write_slots, positions] = k.transpose(1, 2)
        # TODO 2a: Save the values using the same layout as the keys above.
        values[write_slots, positions] = todo("TODO 2a: Put the new values in cache order.")

        # 3. Return the requested slots and the prefix needed for this forward step.
        return self.keys[layer][slot_ids, :, :width], self.values[layer][slot_ids, :, :width]


@torch.inference_mode()
def cached_forward(engine, cache, rows, slots, starts, *, all_logits=False):
    batch, steps = len(rows), len(rows[0])
    assert len(slots) == len(starts) == batch and len(set(slots)) == batch
    assert all(len(row) == steps for row in rows) and steps > 0
    assert min(starts) >= 0 and max(starts) + steps <= MAX_CONTEXT
    # Each row has its own starting position in the shared cache.
    ids = token_tensor(rows, engine)
    slot_ids = token_tensor(slots, engine)
    positions = token_tensor(starts, engine)[:, None] + torch.arange(steps, device=engine.device)
    width = max(starts) + steps
    # Attention skips keys after the query's position, including unused cache entries.
    key_positions = torch.arange(width, device=engine.device)
    allowed = key_positions[None, None, None, :] <= positions[:, None, :, None]

    def update(layer, k, v):
        return cache.write_and_read(layer, k, v, slot_ids, positions, width)

    hidden = engine.hidden(ids, positions, allowed, update_kv=update)
    return engine.logits(hidden if all_logits else hidden[:, -1])


@torch.inference_mode()
def cached_greedy(engine, prompt, steps, emit):
    check_length(prompt, steps)
    cache = KVCache(engine, slots=1)

    # 1. Prefill starts at position zero with the whole prompt.
    row, start = list(prompt), 0
    for _ in range(steps):
        # 2. Run this input, then move the cursor past the positions just written.
        logits = cached_forward(engine, cache, [row], [0], [start])
        token = logits.argmax(-1).item()
        start += len(row)
        emit(token)

        # 3. The cache now holds the earlier tokens' keys and values.
        # TODO 2b: Build a one-element list containing the token you just emitted.
        row = todo("TODO 2b: Choose the next input row for cached decode.")


def bind_cached(engine):
    return lambda prompt, steps, emit: cached_greedy(engine, prompt, steps, emit)
