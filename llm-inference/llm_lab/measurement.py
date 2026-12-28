"""Shared timing, correctness helpers and the lab's result display."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

from llm_lab.engine import GIB, greedy, load_assets, token_tensor


@dataclass
class Trial:
    tokens: list
    ttft_ms: float
    decode_tps: float
    extra_gib: float | None


def time_run(engine, run, prompt, steps):
    if steps < 2:
        raise ValueError("Decode TPS requires at least two output tokens.")
    cuda = engine.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(engine.device)
        before = torch.cuda.memory_allocated(engine.device)
        torch.cuda.reset_peak_memory_stats(engine.device)
    tokens, ready = [], []

    def emit(token):
        tokens.append(token)
        ready.append(perf_counter())

    start = perf_counter()
    run(prompt, steps, emit)
    if cuda:
        torch.cuda.synchronize(engine.device)
    assert len(tokens) == steps, (len(tokens), steps)
    extra = (torch.cuda.max_memory_allocated(engine.device) - before) / GIB if cuda else None
    return Trial(tokens, 1000 * (ready[0] - start),
                 (steps - 1) / (ready[-1] - ready[0]), extra)


def benchmark(results, label, engine, run, cases, repeats=3, *, show_input=False):
    for name, prompt, steps in cases:
        time_run(engine, run, prompt, steps)
        trials = [time_run(engine, run, prompt, steps) for _ in range(repeats)]
        trial = trials[0]
        assert all(t.tokens == trial.tokens for t in trials), "Generation changed across repeats."
        ttft = median(t.ttft_ms for t in trials)
        tps = median(t.decode_tps for t in trials)
        extra = max(t.extra_gib for t in trials) if trial.extra_gib is not None else None
        results.append({"engine": label, "case": name, "ttft_ms": ttft, "decode_tps": tps,
                        "extra_gib": extra})
        extra_text = f" | peak extra live CUDA tensors {extra:.3f} GiB" if extra is not None else ""
        print(f"{label} / {name}: {len(prompt)} prompt + {steps} new tokens | "
              f"Latency (TTFT) {ttft:.1f} ms | decode throughput (TPS) {tps:.1f} tokens/s{extra_text}")
        if show_input:
            tokenizer = load_assets().tokenizer
            print(f"Input: {tokenizer.decode(prompt, skip_special_tokens=False)}")
            print(f"Output: {tokenizer.decode(trial.tokens, skip_special_tokens=False).lstrip()}")
        elif name == "short":
            print(f"  Output: {load_assets().tokenizer.decode(trial.tokens, skip_special_tokens=False)!r}")


@torch.inference_mode()
def next_logits(engine, prompt):
    return engine.forward(token_tensor([prompt], engine)).cpu()


def collect(run, prompt, steps):
    generated = []
    run(prompt, steps, generated.append)
    assert len(generated) == steps
    return generated


def bind_greedy(engine):
    return lambda prompt, steps, emit: greedy(engine, prompt, steps, emit)


def serving_metrics(requests, finished):
    states = [finished[r.name] for r in requests]
    waits = [1000 * (s.ready[0] - s.request.at) for s in states]
    request_tps = [(len(s.output) - 1) / (s.ready[-1] - s.ready[0]) for s in states]
    duration = max(s.ready[-1] for s in states) - min(r.at for r in requests)
    return median(waits), float(np.percentile(waits, 95)), median(request_tps), sum(
        len(s.output) for s in states
    ) / duration



def show_results(results, batch_results):
    # One row per engine/workload. Rerunning a benchmark replaces its previous row in this view.
    latest = {(row["engine"], row["case"]): row for row in results}
    print(f"{'Engine':<28} {'Prompt':<10} {'TTFT ms':>10} {'Decode TPS':>12} {'Extra GiB':>10}")
    for row in latest.values():
        extra = "—" if row["extra_gib"] is None else f'{row["extra_gib"]:.3f}'
        print(f'{row["engine"]:<28} {row["case"]:<10} {row["ttft_ms"]:>10.1f} '
              f'{row["decode_tps"]:>12.1f} {extra:>10}')

    if batch_results:
        counts, _, tail_ms, _, served_tps = zip(*batch_results)
        fig, (latency, throughput) = plt.subplots(1, 2, figsize=(8, 2.8), layout="constrained")
        latency.plot(counts, tail_ms, "o-", color="#b15438")
        throughput.plot(counts, served_tps, "o-", color="#24728d")
        latency.set(xticks=counts, xlabel="Active slots allowed", ylabel="TTFT p95 (ms)")
        throughput.set(xticks=counts, xlabel="Active slots allowed", ylabel="Aggregate tokens/s")
        plt.show()
