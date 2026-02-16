# GSoC 2026 – GPU-Enabled Circuit Simulation (QuTiP-qip)

This folder tracks prep and artifacts for the QuTiP-qip GPU-enabled circuit simulation project (Problem 6).

## Scope (reminder)
- Add a tensor-based execution path using `qutip.einsum` for gates and measurements, alongside the existing sparse `Qobj` path.
- Support CPU (NumPy) plus GPU backends (JAX via qutip-jax, and cuQuantum via qutip-cuquantum).
- Benchmark and document performance vs the current simulator.

## Folder structure
- `README.md` (this file): overview, plan, and checklist.
- `PROGRESS.md`: running log of what you tried, results, and next steps.
- `PROPOSAL_OUTLINE.md`: sections to flesh out for the GSoC proposal.
- `notes/`: scratch notes, links, snippets (create as needed).

## Quick plan
1) **Codebase familiarization**: read the qutip-qip simulator flow where gates expand/apply.
2) **CPU einsum path**: reproduce local-gate `einsum` application with `qutip.einsum` behind a flag; mirror measurements.
3) **JAX path**: route arrays through JAX, wrap with `jit`, validate vs CPU.
4) **cuQuantum path**: set up env, run sample circuits, validate, and measure.
5) **Benchmarks**: GHZ, random Clifford layers, QAOA-style layers; report CPU vs JAX vs cuQuantum.
6) **Docs**: summarize results, trade-offs, and API compatibility notes.

## Tech stack to prepare
- Python 3.10/3.11, NumPy/SciPy; `einsum`/tensor indexing.
- QuTiP/qutip-qip internals; Qobj representations.
- JAX basics (jit, device placement) and cuQuantum basics (installation, GPU memory).
- Benchmarking: `timeit`, `perf_counter`, optionally Nsight/nvprof.

## GitHub setup (when you push)
1) Create a new repo on GitHub (e.g., `gsoc-2026-qutip-einsum`).
2) Copy this `gsoc_2026_proposal/` folder as the repo root or keep it as a subfolder and push.
3) Add a license (MIT/Apache-2.0), and a short top-level README pointing to these docs.

## Milestone draft (edit to fit your timeline)
- Week 1: Read simulator code, set up environments (CPU, JAX, CUDA/cuQuantum), write tiny `numpy.einsum` demo.
- Weeks 2-3: Implement `qutip.einsum` execution path (gates + measurements); unit tests vs dense reference.
- Weeks 4-5: JAX backend + correctness/benchmarks; profile jit warmup vs steady state.
- Weeks 6-7: cuQuantum backend + benchmarks; validate memory and correctness.
- Week 8: Benchmark suite + report; polish docs/proposal.

## Minimal commands to remember
```bash
# Markdown preview in VS Code
# Ctrl+Shift+V (or right-click -> Open Preview)
```

_Last updated: 2026-02-16_
