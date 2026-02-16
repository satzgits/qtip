# Problem 6: GPU-Enabled Circuit Simulation (QuTiP-qip)

## Is this doable for a 3rd-year B.Tech student?
- Yes, GSoC is meant for students (undergrad/grad). You don’t need to be a PhD/MTech. What matters is demonstrated ability to learn, code, and deliver.
- You should show comfort with Python, numerical computing, and the willingness to set up GPU environments. A focused, realistic plan with small proofs of concept goes a long way.

## Problem statement (short paste)
Refactor qutip-qip circuit simulation to support a tensor-based execution path using `qutip.einsum` for gates and measurements, alongside the existing sparse-operator approach. Enable multiple backends (NumPy, JAX via qutip-jax, cuQuantum) without changing the public API. Benchmark and document performance across backends and circuit sizes.

## Expected tech stack / skills
- **Python + NumPy/SciPy**: arrays, broadcasting, `einsum`, basic linear algebra.
- **QuTiP/qutip-qip**: Qobj, circuit API, how gates are applied.
- **Tensor contractions**: applying 2×2 or 4×4 gates to reshaped state tensors.
- **JAX**: `jit`, device placement, understanding of GPU wheels and XLA.
- **CUDA basics**: drivers/toolkit matching; for cuQuantum installs.
- **cuQuantum**: installing the correct wheel for your CUDA version; basic usage for circuit sims.
- **Benchmarking/profiling**: `timeit`, `perf_counter`, maybe Nsight/nvprof; fair comparisons (warmup vs steady state).
- **Git/GitHub**: branching, PR hygiene, short logs of results.

## What kind of starter projects to show
- A tiny `numpy.einsum` mini-simulator (2–6 qubits) comparing against a naive sparse implementation.
- A JAX variant of that simulator with `jit`, showing speedup plots.
- Micro-benchmarks: timing layers of CNOTs or random 2-qubit gates vs qubit count; CPU vs GPU.
- A correctness harness: random small circuits checked against QuTiP dense sim.
- If possible, a cuQuantum smoke test on one GPU (local or DGX/Cloud).

## What mentors typically look for
- Clear plan with milestones (CPU einsum, JAX, cuQuantum, benchmarks).
- Evidence you can unblock yourself: set up envs, run tests, report issues clearly.
- Small demos already in your GitHub to prove you can code and measure performance.
- Communication: concise updates, willingness to take feedback.

_Last updated: 2026-02-16_
