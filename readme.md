Heterogeneous Computing - Thematic CERN School of Computing
============

Welcome to the Heterogeneous Computing lab session of the thematic CERN School of Computing.

## CUDA basics

Open the [CUDA exercises notebook](exercises.ipynb) in JupyterLab for the CUDA basics and matrix multiplication exercises. Open the source files in separate tabs to edit them as you work through the notebook.

| Exercise | Source | Solution |
| --- | --- | --- |
| Device properties | [device_properties.cu](device_properties/device_properties.cu) | |
| Hello world | [hello_world.cu](hello_world/hello_world.cu) | [Solution](hello_world/hello_world_solution.cu) |
| Vector addition | [vector_addition.cu](vector_addition/vector_addition.cu) | [Solution](vector_addition/vector_addition_solution.cu) |

## Matrix multiplication exercises

| Exercise | Source | Solution |
| --- | --- | --- |
| Starting implementation | [matrix_multiply.cu](matrix_multiplication/matrix_multiply.cu) | |
| Threads in a block | [matrix_multiply_threads.cu](matrix_multiplication/matrix_multiply_threads.cu) | [Solution](matrix_multiplication/matrix_multiply_threads_solution.cu) |
| Grid of blocks | [matrix_multiply_grid.cu](matrix_multiplication/matrix_multiply_grid.cu) | [Solution](matrix_multiplication/matrix_multiply_grid_solution.cu) |
| Shared memory | [matrix_multiply_shared.cu](matrix_multiplication/matrix_multiply_shared.cu) | [Solution](matrix_multiplication/matrix_multiply_shared_solution.cu) |
| Precision | [matrix_multiply_precision.cu](matrix_multiplication/matrix_multiply_precision.cu) | [Solution](matrix_multiplication/matrix_multiply_precision_solution.cu) |
| Tensor Cores | [matrix_multiply_tensor_cores.cu](matrix_multiplication/matrix_multiply_tensor_cores.cu) | [Solution](matrix_multiplication/matrix_multiply_tensor_cores_solution.cu) |

## LLM inference optimisation exercises

Follow the [setup instructions](llm-inference/README.md), then open the [LLM Inference Optimisation notebook](llm-inference/exercises.ipynb) in JupyterLab. The lab starts with a CPU demo and has six CUDA exercises for a T4 or fractional A100.

1. [Port the engine to CUDA](llm-inference/exercises/cuda_port.py)
2. [Reuse past keys and values](llm-inference/exercises/kv_cache.py)
3. [Quantise the linear weights](llm-inference/exercises/quantisation.py)
4. [Batch requests in flight](llm-inference/exercises/in_flight_batching.py)
5. [Use speculative decoding](llm-inference/exercises/speculative_decoding.py)
6. [Add CUDA Graphs](llm-inference/exercises/cuda_graphs.py)
