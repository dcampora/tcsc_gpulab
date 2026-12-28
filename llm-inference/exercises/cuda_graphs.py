"""Exercise 6: capture and replay the GPU's work for each token."""

import torch

from exercises import todo
from llm_lab.pareto import capture_batched_greedy


def capture_step(step, *, pool, stream):
    # 1. Allocate an empty graph.
    graph = torch.cuda.CUDAGraph()

    # 2. Enter capture mode, then call step() so its GPU work is recorded.
    # TODO 6a: Use torch.cuda.graph with graph and the supplied pool and stream.
    with todo("TODO 6a: Create the CUDA Graph capture context."):
        step()
    return graph


def replay_steps(graphs, output, emit):
    # 1. Visit the graphs in capture order. Each deals with the next input length.
    for graph in graphs:
        # TODO 6b: Launch this graph using its replay method.
        todo("TODO 6b: Replay the graph for the current step.")

        # 2. Emit the token IDs before the next replay overwrites the buffer.
        emit(output.tolist())


def build_graph_runner(engine, prompt, steps, *, batch_size):
    return capture_batched_greedy(
        engine, prompt, steps, batch_size=batch_size,
        capture_step=capture_step, replay_steps=replay_steps,
    )
