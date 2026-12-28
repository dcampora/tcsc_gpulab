"""Measure the trade-off between decode latency and total throughput."""

from dataclasses import dataclass
from functools import partial
from statistics import median
from textwrap import fill

import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import LogLocator, ScalarFormatter

from llm_lab.engine import check_length, token_tensor
from llm_lab.measurement import time_run


BATCH_SIZES = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class BatchPoint:
    size: int
    ttft_ms: float
    user_tps: float

    @property
    def tpot_ms(self):
        return 1000 / self.user_tps

    @property
    def total_tps(self):
        return self.size * self.user_tps


@torch.inference_mode()
def batched_greedy(engine, prompt, steps, emit, *, batch_size):
    check_length(prompt, steps)
    prefix = token_tensor([prompt] * batch_size, engine)
    for _ in range(steps):
        next_tokens = engine.forward(prefix).argmax(dim=-1, keepdim=True)
        # One host transfer per step makes every request's new token available together.
        emit(next_tokens.squeeze(-1).tolist())
        prefix = torch.cat((prefix, next_tokens), dim=1)


def _capture_step(step, *, pool, stream):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        step()
    return graph


def _replay_steps(graphs, output, emit):
    for graph in graphs:
        graph.replay()
        emit(output.tolist())


@torch.inference_mode()
def capture_batched_greedy(engine, prompt, steps, *, batch_size,
                           capture_step=_capture_step, replay_steps=_replay_steps):
    """Capture one fixed-shape graph per output step of a batch."""
    check_length(prompt, steps)
    captured_prompt = tuple(prompt)
    prompt_ids = token_tensor([prompt] * batch_size, engine)
    prefix = torch.zeros((batch_size, len(prompt) + steps), device=engine.device, dtype=torch.long)
    output = torch.empty((batch_size,), device=engine.device, dtype=torch.long)
    prefix[:, :len(prompt)].copy_(prompt_ids)
    positions = range(len(prompt), len(prompt) + steps)

    def step(position):
        output.copy_(engine.forward(prefix[:, :position]).argmax(dim=-1))
        prefix[:, position].copy_(output)

    with torch.cuda.device(engine.device):
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for position in positions:
                step(position)
        current.wait_stream(stream)

        # Each run replays the graphs in capture order, so their allocations can share a pool.
        pool = torch.cuda.graph_pool_handle()
        graphs = [capture_step(partial(step, position), pool=pool, stream=stream)
                  for position in positions]

    @torch.inference_mode()
    def replay(ids, count, emit):
        if tuple(ids) != captured_prompt or count != steps:
            raise ValueError("Use the prompt and output length prepared for these CUDA Graphs.")
        prefix[:, :len(captured_prompt)].copy_(prompt_ids)
        replay_steps(graphs, output, emit)

    return replay


def sweep_batch_sizes(label, engine, prompt, steps, *, use_cuda_graphs=False,
                      batch_sizes=BATCH_SIZES, graph_runner=capture_batched_greedy):
    print(f"{label} | {len(prompt)} prompt tokens and {steps} output tokens per request")
    print(f"{'Batch size':>10} {'TTFT (ms)':>12} {'TPOT (ms)':>12} "
          f"{'Tokens/s/user':>15} {'Tokens/s total':>16}")
    results = []
    for size in batch_sizes:
        eager = partial(batched_greedy, engine, batch_size=size)
        run = graph_runner(engine, prompt, steps, batch_size=size) if use_cuda_graphs else eager
        warmup = time_run(engine, run, prompt, steps)
        if use_cuda_graphs:
            reference = time_run(engine, eager, prompt, steps)
            assert warmup.tokens == reference.tokens, f"CUDA Graph output differs at batch size {size}"
        trials = [time_run(engine, run, prompt, steps) for _ in range(3)]
        assert all(trial.tokens == warmup.tokens for trial in trials), size
        assert all(len(batch) == size for batch in warmup.tokens), size
        point = BatchPoint(size, median(t.ttft_ms for t in trials), median(t.decode_tps for t in trials))
        results.append(point)
        print(f"{size:>10} {point.ttft_ms:>12.1f} {point.tpot_ms:>12.1f} "
              f"{point.user_tps:>15.1f} {point.total_tps:>16.1f}")
        del run
    return results


def pareto_frontier(points):
    """Find the non-dominated points for latency and total throughput."""
    return sorted(
        (point for point in points if not any(
            other.user_tps >= point.user_tps and other.total_tps >= point.total_tps
            and (other.user_tps > point.user_tps or other.total_tps > point.total_tps)
            for other in points
        )),
        key=lambda point: point.user_tps,
    )


def _draw_frontier(axis, points, color, label, *, annotate=True):
    frontier = pareto_frontier(points)
    dominated = [point for point in points if point not in frontier]
    if dominated:
        axis.scatter([point.user_tps for point in dominated],
                     [point.total_tps for point in dominated],
                     marker="o", facecolors="white", edgecolors=color, zorder=3)
    axis.plot([point.user_tps for point in frontier], [point.total_tps for point in frontier],
              color=color, marker="o", label=label, zorder=3)
    if annotate:
        for point in points:
            axis.annotate(f"bs={point.size}", (point.user_tps, point.total_tps),
                          xytext=(5, 5), textcoords="offset points", fontsize=8)


def plot_pareto(measurements):
    count = len(measurements)
    rows = 2 if count > 1 else 1
    fig = plt.figure(figsize=(5.2 * count, 3.8 * rows), layout="constrained")
    grid = fig.add_gridspec(rows, count)
    combined = fig.add_subplot(grid[1, :]) if rows == 2 else None
    if combined is not None:
        combined.set(title="CPU and GPU on shared logarithmic axes", xscale="log", yscale="log")
        for coordinate in (combined.xaxis, combined.yaxis):
            coordinate.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            coordinate.set_major_formatter(ScalarFormatter())

    colors = plt.get_cmap("tab10").colors
    for index, (label, points) in enumerate(measurements.items()):
        axis = fig.add_subplot(grid[0, index])
        axis.set_title(fill(label, width=46))
        color = colors[index % len(colors)]
        _draw_frontier(axis, points, color, "Pareto frontier")
        if combined is not None:
            _draw_frontier(combined, points, color, label, annotate=False)

    for axis in fig.axes:
        axis.set(xlabel="TPS/user", ylabel="TPS")
        axis.margins(x=0.15, y=0.15)
        axis.grid(alpha=0.2)
        axis.legend(loc="best", frameon=False)
    plt.show()
