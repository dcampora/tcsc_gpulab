# LLM inference optimisation lab

Open [exercises.ipynb](exercises.ipynb) in JupyterLab. The notebook explains attention, runs the Qwen3-0.6B CPU demo, and benchmarks each exercise. The links in the notebook open the exercise files in separate JupyterLab tabs. Edit and save the file, then rerun its cell to check your implementation.

| Exercise | File |
|---|---|
| Port the engine to CUDA | [cuda_port.py](exercises/cuda_port.py) |
| Reuse past keys and values | [kv_cache.py](exercises/kv_cache.py) |
| Quantise linear weights | [quantisation.py](exercises/quantisation.py) |
| Batch requests in flight | [in_flight_batching.py](exercises/in_flight_batching.py) |
| Use speculative decoding | [speculative_decoding.py](exercises/speculative_decoding.py) |
| Add CUDA Graphs | [cuda_graphs.py](exercises/cuda_graphs.py) |

Use a Python 3.10+ environment with PyTorch 2.7 or newer. For the GPU exercises, install a CUDA-enabled PyTorch build compatible with the installed driver and your T4 (`sm_75`) or A100 allocation (`sm_80`). [PyTorch installation selector](https://pytorch.org/get-started/locally/)

Start JupyterLab from this directory so the kernel can import the exercise files.

```bash
python -m pip install jupyterlab ipykernel
python -m jupyterlab exercises.ipynb
```

The notebook installs its additional dependencies and downloads about 1.5 GB of public model weights on the first run. It uses FP16 on GPU, caps context at 256 tokens, and limits in-flight batching to four active slots.
