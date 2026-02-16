# GSoC Proposal Outline (fill in and refine)

## 1. Project title
GPU-enabled circuit simulation in QuTiP-qip using `qutip.einsum`, JAX, and cuQuantum.

## 2. Abstract (150–200 words)
- What the project does, why it matters, expected impact on performance/backends.

## 3. Background and motivation
- Current bottleneck: sparse `Qobj` builds and multiplies per gate.
- Existing optimization: local-gate `einsum` path.
- New opportunity: `qutip.einsum` + GPU backends (JAX, cuQuantum).

## 4. Objectives
- Dual execution modes: sparse path and tensor/einsum path for gates + measurements.
- Backend support: NumPy (CPU), JAX (jit), cuQuantum (GPU).
- Benchmarks + documentation.

## 5. Deliverables
- Code: feature-flagged execution path, backend hooks, tests.
- Benchmarks: GHZ, random Clifford layers, QAOA-style circuits; CPU vs JAX vs cuQuantum.
- Docs: usage notes, performance summary, compatibility notes.

## 6. Implementation plan & timeline (edit weeks to match GSoC schedule)
- Week 1: Read qutip-qip simulator codepaths; set up environments (CPU/JAX/CUDA).
- Weeks 2–3: Implement `qutip.einsum` path for gates and measurements; unit tests vs dense reference.
- Weeks 4–5: Integrate JAX backend with jit; benchmarks and correctness.
- Weeks 6–7: Integrate cuQuantum path; benchmarks; memory checks.
- Week 8: Benchmark suite/report; polish docs, finalize PR plan.

## 7. Risks and mitigations
- GPU env setup: document versions; fall back to CPU if blocked.
- Performance regressions: keep sparse path; add benchmarks and microtests.
- API stability: feature flag and parity tests to ensure behavior matches baseline.

## 8. Prior work / personal background
- Summarize your relevant experience (numerical Python, JAX/PyTorch, CUDA/cuPy, quantum toolkits).
- Link small demo repos (mini einsum simulator, JAX variant, benchmarks).

## 9. Community interaction
- Plan to sync weekly on progress; share benchmark results early; propose PR milestones.

## 10. Success criteria
- Correctness parity with baseline on small circuits.
- Demonstrated speedups on representative circuits/backends.
- Clear documentation and reproducible benchmarks.
