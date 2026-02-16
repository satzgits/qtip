# JAX Q&A Log

## Q1. Where is JAX actually used? (Deep learning vs supply chain vs finance vs marketing vs quantum). What projects can I build, and what is the job outlook? 🤔

### TL;DR
JAX is a **fast, NumPy-like** numerical stack with **autodiff + XLA compilation**. It shines anywhere you need **heavy math, gradients, and vectorization**. Not just deep learning—anything that benefits from fast array math can fit.

### Where JAX shows up (real-world domains)
- 🧠 **Deep learning / GenAI**: Vision, text, audio models; large-scale training with Flax/Elegy.
- 🔬 **Science & simulation**: Physics, chemistry, climate, computational bio; differentiable sims for design/optimization.
- 🎲 **Probabilistic modeling**: NumPyro, BlackJAX for MCMC/VI on CPU/GPU/TPU.
- 🕹️ **Reinforcement learning**: Fast rollouts, policy gradients; brax, PureJaxRL, CleanRL-JAX.
- 📦 **Optimization / OR**: jaxopt for gradient or projection-based solvers; supply-chain routing, inventory, scheduling when framed as optimization.
- 💰 **Finance & risk**: Monte Carlo pricing, portfolio optimization, scenario generation—vectorization/autodiff help.
- 🛰️ **Graphics / geometry / robotics**: Differentiable rendering, kinematics, inverse problems.
- ⚛️ **Quantum/physics-adjacent**: Simulating systems, optimizing variational circuits; for actual QC circuits use Qiskit/PennyLane but JAX helps with surrounding optimization.

### Projects you can try
- ML/RL: Vision classifier in Flax; RL agent with JITed rollouts; fine-tune a Transformer with pjit/pmap.
- Probabilistic: Bayesian regression in NumPyro; custom MCMC kernels in BlackJAX.
- Optimization: Portfolio optimizer with constraints in jaxopt; differentiable supply-chain cost minimizer; JITed hyperparameter search loops.
- Simulation: Differentiable physics toys (pendulum, mass-spring); Monte Carlo options pricing; epidemic simulation with vectorized updates.
- Sci/Eng: Neural ODE fitting; inverse problems; simple differentiable rendering/geometry.

### Fit check (should you pick JAX?)
- ✅ **Good fit**: You need gradients + heavy linear algebra; you can batch or parallelize (Monte Carlo, ensembles, big batches).
- 🤝 **Maybe**: You use NumPy/SciPy and want GPU/TPU speedups with minimal code changes.
- ⚠️ **Less ideal**: Workloads are control-heavy Python with little numeric density; or domain stacks already solve it and you do not need autodiff.

### Jobs and future scope
- **Roles**: ML/AI research engineer, applied scientist, optimization engineer, RL engineer, quantitative researcher/engineer, simulation engineer.
- **Demand signals**: Growing use in research labs and OSS (Flax, NumPyro, Orbax, T5X, Pax, MaxText); valued for TPU/GPU scale and XLA skills.
- **Portable skills**: Autodiff, vectorization, pmap/pjit parallelism, numerical stability, optimizer/math chops transfer to PyTorch/XLA and TensorFlow/XLA.

### Why pick JAX
- 🔧 NumPy-like API with **first-class autodiff** (grad, value_and_grad) and transforms (jit, vmap, pmap, pjit).
- ⚡ XLA-backed speed on CPU/GPU/TPU—great for large batches and Monte Carlo workloads.
- 🧭 Functional, immutable style with explicit PRNG keys → reproducibility and clean, testable code.

---
_Last updated: 2026-02-15_
