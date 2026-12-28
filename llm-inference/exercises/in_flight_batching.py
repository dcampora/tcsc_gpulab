"""Exercise 4: admit and decode requests with a shared KV cache."""

from dataclasses import dataclass, field
from time import perf_counter, sleep

import torch

from exercises import todo
from exercises.kv_cache import KVCache, cached_forward
from llm_lab.engine import MAX_SLOTS, check_length


@dataclass(frozen=True)
class Request:
    name: str
    at: float
    prompt: list
    steps: int


@dataclass
class Active:
    request: Request
    slot: int
    cursor: int
    output: list = field(default_factory=list)
    ready: list = field(default_factory=list)


def emit_request(state, token, now):
    state.output.append(token)
    state.ready.append(now)


@torch.inference_mode()
def serve_in_flight(engine, requests, capacity):
    # Return {request.name: Active}. Active.ready holds seconds since scheduler start.
    pending = sorted(requests, key=lambda r: r.at)
    assert 1 <= capacity <= MAX_SLOTS
    for request in pending:
        check_length(request.prompt, request.steps)
    start = perf_counter()
    cache = KVCache(engine, slots=capacity)
    free_slots = list(range(capacity))
    active, finished = [], {}

    def retire(state):
        # Save the completed request and return its cache slot to the free list.
        finished[state.request.name] = state
        free_slots.append(state.slot)

    while pending or active:
        # 1. Admit ready requests into free slots in arrival order.
        while pending and free_slots:
            request = pending[0]
            elapsed = perf_counter() - start
            # TODO 4a: Stop admitting requests if this one arrives after elapsed.
            if todo("TODO 4a: Compare the next arrival time with elapsed time."):
                break
            pending.pop(0)
            slot = free_slots.pop(0)

            # Prefill the prompt and emit the first token. The cursor points to
            # the next unwritten cache position after the full prompt.
            state = Active(request, slot, len(request.prompt))
            logits = cached_forward(engine, cache, [request.prompt], [slot], [0])
            emit_request(state, logits.argmax(-1).item(), perf_counter() - start)
            if len(state.output) == request.steps:
                retire(state)
            else:
                active.append(state)

        # 2. If there is no decode work, wait until the next request arrives.
        if not active:
            if pending:
                sleep(max(0, pending[0].at - (perf_counter() - start)))
            continue

        # 3. Decode all active requests in one call, with one token per row.
        # TODO 4b: Make a list of one-element lists. Use each state's last output token.
        rows = todo("TODO 4b: Build the decode batch from the active requests.")
        slots = [state.slot for state in active]
        starts = [state.cursor for state in active]
        tokens = cached_forward(engine, cache, rows, slots, starts).argmax(-1).tolist()
        now = perf_counter() - start

        # 4. Deliver the new tokens and free slots as soon as their requests finish.
        survivors = []
        for state, token in zip(active, tokens):
            emit_request(state, token, now)
            state.cursor += 1
            if len(state.output) == state.request.steps:
                retire(state)
            else:
                survivors.append(state)
        active = survivors
    return finished
