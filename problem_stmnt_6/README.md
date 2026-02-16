# GSoC Problem 6 – GPU-Enabled Circuit Simulation in qutip-qip

## Problem statement (summary)
qutip-qip currently applies gates by constructing full sparse `Qobj` operators and multiplying state vectors—this becomes a bottleneck as systems scale. An optimized path applies local gate matrices directly to the reshaped state tensor via `einsum`. QuTiP now has `qutip.einsum`, enabling GPU-capable backends (NumPy, JAX via qutip-jax, and qutip-cuquantum).

**Goal:** Refactor qutip-qip circuit simulation to support a tensor-based execution path using `qutip.einsum` (for gates and measurements) alongside the existing sparse-operator path. Maintain API compatibility and validate correctness. Deliver benchmarks across CPU/GPU backends.

### Deliverables
- Benchmarks of current simulator on predefined algorithms/circuits.
- Two execution modes for gates/measurements:
  1) Conventional sparse `Qobj` operator build + multiply.
  2) Tensor-based local-gate application using `qutip.einsum`.
- Two GPU-capable backends:
  - JAX-based execution with JIT (qutip-jax).
  - cuQuantum-based execution with `Qobj` (qutip-cuquantum).
- Benchmarks + documentation of performance across backends and circuit sizes.

### Skills expected
- Quantum circuits and gate-based simulation basics.
- Numerical linear algebra and tensor ops.
- JAX (functional style, JIT) and/or GPU computing (CUDA/cuQuantum).

---
## Preparation guide (what to be ready with)
### Tech stack to prepare
- **Python + NumPy** fundamentals; sparse vs dense representations.
- **QuTiP + qutip-qip**: Qobj, circuit API, current simulator flow.
- **`einsum` patterns**: index notation for 2×2 / 4×4 gates on reshaped tensors.
- **JAX basics**: `jit`, `vmap`, explicit PRNG, device placement; understand jit/pmap tradeoffs.
- **cuQuantum basics**: installation, GPU memory considerations, stream usage at a high level.
- **Benchmarking skills**: fair baselines, warmup vs steady-state, measuring throughput vs latency.

### Tools/environment
- Python 3.10/3.11, virtualenv/conda.
- GPUs: CUDA-capable card (for cuQuantum) and a JAX-compatible build (CUDA wheels).
- Profilers: `%timeit`, `perf_counter`, and optionally `nvprof`/Nsight for GPU.
- Formatter/linter: `ruff` or `black` for style; `pytest` for tests.

### Portfolio prep (for your email/statement)
- Highlight prior work in: numerical computing (NumPy/SciPy), autodiff frameworks (JAX/PyTorch), GPU programming (CUDA/cuPy), or quantum toolkits (QuTiP/Qiskit/PennyLane).
- Small demonstrable projects to add to GitHub before emailing:
  - **Mini tensor simulator**: apply 1- and 2-qubit gates via `numpy.einsum` on a reshaped state; compare vs a naive sparse build for 4–6 qubits.
  - **JAX variant**: same mini simulator in JAX with `jit`; show speedup plots.
  - **Micro-benchmarks**: timing CNOT layers on increasing qubit counts; plot CPU vs GPU (if available).
  - **Correctness harness**: randomized circuits checked against QuTiP dense sim for small n.
- Certifications/learning signals: any coursework or badges in quantum computing, GPU programming, or numerical methods.

### Suggested first steps
1) Read qutip-qip simulator code path (where gates are expanded/applied).
2) Reproduce the existing `numpy.einsum` local-gate optimization in a small branch.
3) Prototype a `qutip.einsum` execution path behind a feature flag (CPU first), mirror measurements.
4) Add JAX backend: ensure array dispatch, wrap with `jit`, and validate outputs vs CPU.
5) Add cuQuantum path: set up environment, run simple circuits, measure memory and speed.
6) Build a benchmark suite (few known circuits: GHZ, random Clifford, QAOA layer) and report.

### What to include when emailing mentors
- Your background (numerical/ML/GPU/quantum) and links to the mini projects/benchmarks above.
- A short plan: milestones for CPU einsum path, JAX path, cuQuantum path, and benchmarking.
- Hardware you have (GPU model) and OS/driver/CUDA versions.

---
_Last updated: 2026-02-15_
