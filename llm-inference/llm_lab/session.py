"""Notebook entry points and exercise checks."""

import os
from statistics import median

import torch

from exercises import cuda_graphs, cuda_port, in_flight_batching, kv_cache, quantisation, speculative_decoding
from llm_lab.engine import GIB, Engine, check_length, encode, load_weights, token_tensor
from llm_lab.measurement import (
    benchmark,
    bind_greedy,
    collect,
    next_logits,
    serving_metrics,
    show_results,
)
from llm_lab.pareto import plot_pareto, sweep_batch_sizes


class Lab:
    def __init__(self):
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.cuda = torch.device("cuda:0") if torch.cuda.is_available() else None
        self.cpu = None
        self.gpu = None
        self.kv_ready = False
        self.int8 = None
        self.results = []
        self.batch_results = []

        self.short_prompt = encode("Madrid is")
        self.long_prompt = encode(
            "In a transformer, causal attention combines values from earlier positions. " * 11
            + "In one sentence, a KV cache"
        )
        self.repeat_prompt = encode(" red blue green;" * 20 + " red blue")
        self.cases = [("short", self.short_prompt, 8), ("long", self.long_prompt, 16)]
        self.spec_cases = [("long", self.long_prompt, 16), ("repeated", self.repeat_prompt, 24)]
        for _, prompt, steps in self.cases + self.spec_cases:
            check_length(prompt, steps)

        if self.cuda is not None:
            props = torch.cuda.get_device_properties(self.cuda)
            free, total = torch.cuda.mem_get_info(self.cuda)
            print(f"{props.name} | compute capability {props.major}.{props.minor} | "
                  f"{free / GIB:.2f} GiB free / {total / GIB:.2f} GiB visible")
            print(f"PyTorch {torch.__version__} | CUDA build {torch.version.cuda}")

    def cpu_demo(self):
        if self.cpu is None:
            self.cpu = Engine(load_weights(torch.device("cpu"), torch.float32))
        stored_weights = sum(t.nbytes for t in self.cpu.weights.values())
        print(f"{stored_weights // 4:,} unique weights | {stored_weights / (2 * GIB):.2f} GiB in FP16")
        demo_cases = [("demo", encode("London is the"), 8)]
        benchmark(self.results, "CPU FP32", self.cpu, bind_greedy(self.cpu), demo_cases,
                  show_input=True)

    def run(self, exercise):
        if self.cuda is None:
            print("Run this exercise with a CUDA-enabled Jupyter kernel.")
            return
        check = {
            "cuda_port": self._cuda_port,
            "kv_cache": self._kv_cache,
            "quantisation": self._quantisation,
            "in_flight_batching": self._in_flight_batching,
            "speculative_decoding": self._speculative_decoding,
            "cuda_graphs": self._cuda_graphs,
        }[exercise]
        try:
            check()
        except NotImplementedError as exc:
            print(f"Finish the TODOs in {exercise}.py and rerun this cell. {exc}")

    def _cuda_port(self):
        if self.cpu is None:
            self.cpu_demo()
        gpu = cuda_port.build_gpu_engine(self.cuda)
        assert gpu.device == self.cuda and gpu.dtype == torch.float16
        torch.testing.assert_close(next_logits(gpu, self.short_prompt),
                                   next_logits(self.cpu, self.short_prompt), atol=0.2, rtol=0.03)
        run = bind_greedy(gpu)
        assert collect(run, self.short_prompt, 8) == collect(bind_greedy(self.cpu), self.short_prompt, 8)
        benchmark(self.results, "CUDA FP16 full prefix", gpu, run, self.cases)
        self.gpu = gpu
        self.kv_ready = False
        self.int8 = None

    @torch.inference_mode()
    def _kv_cache(self):
        if self.gpu is None:
            print("Run the CUDA port first.")
            return
        gpu, prompt = self.gpu, self.short_prompt
        cache = kv_cache.KVCache(gpu, slots=1)
        kv_cache.cached_forward(gpu, cache, [prompt[:-2]], [0], [0])
        actual = kv_cache.cached_forward(gpu, cache, [prompt[-2:]], [0], [len(prompt) - 2],
                                         all_logits=True)
        expected = gpu.forward(token_tensor([prompt], gpu), all_logits=True)[:, -2:]
        torch.testing.assert_close(actual, expected, atol=0.15, rtol=0.03)
        del cache
        run = kv_cache.bind_cached(gpu)
        for _, ids, steps in self.cases:
            assert collect(run, ids, steps) == collect(bind_greedy(gpu), ids, steps)
        benchmark(self.results, "CUDA FP16 KV", gpu, run, self.cases)
        self.kv_ready = True

    @torch.inference_mode()
    def _quantisation(self):
        if not self.kv_ready:
            print("Run the KV cache exercise first.")
            return
        reference = self.gpu
        sample = token_tensor([[0, 0, 0], [-2, 0, 3]], reference).to(reference.dtype)
        q, scales = quantisation.quantise_rows(sample)
        assert q.dtype == torch.int8 and scales.dtype == torch.float32 and scales.shape == (2, 1)
        assert scales.isfinite().all() and (scales > 0).all()
        torch.testing.assert_close(q.float() * scales, sample.float(), atol=0.014, rtol=0)
        int8 = quantisation.Int8Engine(reference)
        full_bytes = sum(t.nbytes for t in reference.weights.values())
        assert int8.weight_bytes() < full_bytes
        print(f"Weight storage: {full_bytes / GIB:.2f} → {int8.weight_bytes() / GIB:.2f} GiB")
        for name, prompt, _ in self.cases:
            ids = token_tensor([prompt], reference)
            before = reference.forward(ids, all_logits=True)
            after = int8.forward(ids, all_logits=True)
            assert after.isfinite().all()
            agreement = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
            print(f"{name} teacher-forced top-1 agreement: {agreement:.1%}")
        benchmark(self.results, "CUDA INT8 weights + KV", int8, kv_cache.bind_cached(int8),
                  self.cases)
        self.int8 = int8

    def _in_flight_batching(self):
        if self.int8 is None:
            print("Run the quantisation exercise first.")
            return
        Request = in_flight_batching.Request
        serve = in_flight_batching.serve_in_flight
        workload = [
            Request("A", 0.000, self.long_prompt, 16),
            Request("B", 0.000, self.short_prompt, 4),
            Request("C", 0.010, self.repeat_prompt, 12),
            Request("D", 0.020, self.short_prompt, 6),
            Request("E", 0.030, self.long_prompt, 8),
            Request("F", 0.040, self.repeat_prompt, 6),
        ]
        solo = kv_cache.bind_cached(self.int8)
        expected = {r.name: collect(solo, r.prompt, r.steps) for r in workload}
        results = []
        for capacity in (1, 2, 4):
            warmup = serve(self.int8, workload, capacity)
            assert set(warmup) == set(expected)
            for request in workload:
                state = warmup[request.name]
                assert state.output == expected[request.name], request.name
                assert len(state.ready) == request.steps and state.ready[0] >= request.at
                assert state.ready == sorted(state.ready)
            trials = [serving_metrics(workload, serve(self.int8, workload, capacity))
                      for _ in range(3)]
            p50, p95, per_request, aggregate = (median(column) for column in zip(*trials))
            results.append((capacity, p50, p95, per_request, aggregate))
            print(f"Slots {capacity} | TTFT p50/p95 {p50:.1f}/{p95:.1f} ms | "
                  f"median request decode {per_request:.1f} tokens/s | aggregate {aggregate:.1f} tokens/s")

        # B completes early, so C should get B's slot while A is still decoding.
        refill = [Request("A", 0.0, self.short_prompt, 12), Request("B", 0.0, self.short_prompt, 2),
                  Request("C", 0.0, self.long_prompt, 2)]
        finished = serve(self.int8, refill, capacity=2)
        assert finished["C"].slot == finished["B"].slot
        assert finished["B"].ready[-1] <= finished["C"].ready[0] < finished["A"].ready[-1]
        assert finished["C"].output == collect(solo, self.long_prompt, 2)
        self.batch_results = results

    def _speculative_decoding(self):
        if self.int8 is None:
            print("Run the quantisation exercise first.")
            return
        engine = self.int8
        verify = speculative_decoding.verify_greedy
        speculate = speculative_decoding.speculative
        assert verify([1, 2], [1, 2, 3]) == ([1, 2, 3], 2)
        assert verify([1, 2], [1, 9, 3]) == ([1, 9], 1)
        assert verify([1, 2], [9, 2, 3]) == ([9], 0)
        assert verify([], [9]) == ([9], 0)

        greedy = kv_cache.bind_cached(engine)
        expected = collect(greedy, self.short_prompt, 8)

        def correct_draft(history, limit):
            generated = len(history) - len(self.short_prompt)
            return expected[generated:generated + limit]

        def wrong_draft(history, limit):
            return [(token + 1) % engine.config["vocab_size"] for token in correct_draft(history, limit)]

        for draft, accept_all in ((correct_draft, True), (wrong_draft, False)):
            output = []
            stats = speculate(engine, self.short_prompt, 8, output.append, draft=draft)
            assert output == expected and stats.proposed > 0
            if accept_all:
                assert stats.accepted == stats.proposed and stats.verify_calls < 7
            else:
                assert stats.accepted == 0 and stats.verify_calls == 7

        for name, prompt, steps in self.spec_cases:
            actual = []
            stats = speculate(engine, prompt, steps, actual.append)
            assert actual == collect(greedy, prompt, steps)
            print(f"{name}: {stats.accepted}/{stats.proposed} draft tokens accepted | "
                  f"{stats.verify_calls} target decode calls vs {steps - 1} for greedy")

        benchmark(self.results, "INT8 KV greedy control", engine, greedy, self.spec_cases)
        benchmark(self.results, "INT8 KV speculative", engine,
                  lambda prompt, steps, emit: speculate(engine, prompt, steps, emit), self.spec_cases)

    def _cuda_graphs(self):
        if self.gpu is None:
            print("Run the CUDA port first.")
            return
        batch_sizes = (1, 4)
        sweep_batch_sizes("GPU eager execution", self.gpu, self.short_prompt, 8,
                          batch_sizes=batch_sizes)
        sweep_batch_sizes(
            "GPU CUDA Graphs", self.gpu, self.short_prompt, 8,
            batch_sizes=batch_sizes, use_cuda_graphs=True, graph_runner=cuda_graphs.build_graph_runner,
        )
        print("CUDA Graph replay matched eager token IDs at both batch sizes.")

    def pareto(self):
        if self.cpu is None:
            self.cpu = Engine(load_weights(torch.device("cpu"), torch.float32))
        cpu_label = f"CPU FP32 ({torch.get_num_threads()} threads)"
        measurements = {cpu_label: sweep_batch_sizes(cpu_label, self.cpu, self.short_prompt, 8)}
        if self.cuda is None:
            print("CUDA unavailable in this kernel. The GPU curve requires a CUDA runtime.")
        else:
            gpu = Engine(load_weights(self.cuda, torch.float16))
            gpu_label = f"{torch.cuda.get_device_name(self.cuda)} FP16 · CUDA Graphs"
            measurements[gpu_label] = sweep_batch_sizes(
                gpu_label, gpu, self.short_prompt, 8, use_cuda_graphs=True,
            )
        plot_pareto(measurements)

    def show_results(self):
        show_results(self.results, self.batch_results)
