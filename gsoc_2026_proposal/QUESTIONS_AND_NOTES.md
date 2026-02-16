# Questions & Notes (GSoC 2026 Prep)

Use this file to drop questions and quick answers as you learn. Simple explanations first, then extra detail.

## Quick definitions (explain it like I’m 5)
- **CUDA**: NVIDIA’s toolkit so your code can ask the GPU to do math instead of the CPU. Needs correct drivers + toolkit.
- **CuPy**: A Python library that mimics NumPy but runs on NVIDIA GPUs. If you know `numpy.array`, `cupy.array` looks the same, but it lives on the GPU.
- **QuTiP**: Quantum Toolbox in Python. It’s for simulating quantum systems and circuits on classical hardware. Good for building and simulating gates/states.
- **qutip-qip**: The quantum-circuit module inside QuTiP. It lets you define circuits and run simulators (statevector/density matrix).
- **qutip.einsum**: QuTiP’s optimized tensor contraction helper (like `numpy.einsum`) that can dispatch to different backends (NumPy, JAX, cuQuantum, etc.).
- **cuQuantum**: NVIDIA’s high-performance GPU libraries for quantum circuit simulation (tensor networks, statevectors). Very fast on RTX/Datacenter GPUs.
- **JAX**: NumPy-like library with auto-diff + JIT compilation to CPU/GPU/TPU (via XLA). Great for fast math with GPUs.

## How they relate in this project
- We refactor **qutip-qip** to optionally apply gates with **qutip.einsum** (tensor-style) instead of always building sparse operators.
- Backends:
  - **NumPy** backend: CPU reference path.
  - **JAX** backend: same tensor math, JIT-compiled on CPU/GPU.
  - **cuQuantum** backend: GPU-accelerated ops for even more speed.
- **CuPy** is a general GPU NumPy replacement; not directly the target here, but conceptually similar to using JAX/NumPy on GPU.

## What you’ll be doing (simple view)
1) Take a quantum state (big array).
2) Apply small gate matrices (2×2 or 4×4) to pieces of that state using tensor math (`einsum`).
3) Do this on different backends (CPU, JAX GPU, cuQuantum GPU), compare speed and correctness.

## Core tool list for your resume / prep
- Python, NumPy, SciPy.
- QuTiP + qutip-qip (circuits, Qobj, simulators).
- JAX (jit, vmap basics, GPU build), XLA concepts.
- cuQuantum (installation, basic usage for circuit sims).
- CUDA basics (drivers, toolkit alignment).
- Benchmarking/profiling tools: `timeit`, `perf_counter`, optionally Nsight/nvprof.
- Git/GitHub for code + reports.

## WSL2 issue and alternatives
- If WSL2 isn’t working, you can still use your RTX 4070 via:
  - **Native Windows + WSL1**: JAX and cuQuantum GPU wheels generally expect Linux/WSL2; WSL1 won’t give proper GPU access. For GPU work, prefer real Linux or WSL2.
  - **Dual-boot or separate Linux install**: Most reliable for CUDA/JAX/cuQuantum.
  - **Container with GPU passthrough (Docker on Windows with WSL2)**: requires WSL2, so fix WSL2 first if possible.
  - **Cloud fallback**: Use a Linux GPU VM (AWS/GCP/Azure/Colab Pro) if local WSL2 cannot be fixed soon.

### Tips to fix/try for WSL2
- Ensure **Virtualization + Virtualization-Based Security (VBS)** are enabled in BIOS/Windows features.
- Install **WSL2 kernel update** (`wsl --update`) and set default version: `wsl --set-default-version 2`.
- In PowerShell (Admin): `dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart` and `dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart`, then reboot.
- Update NVIDIA drivers; install CUDA toolkit only inside WSL after WSL2 works.

## Small study checklist (to stop forgetting)
- Revisit: What is a statevector? What is a gate matrix? How does CNOT act on |00>, |01>, |10>, |11>?
- Practice: Write a tiny 2–3 qubit simulator with `numpy.einsum` applying X, H, CX; compare to a naive sparse approach.
- JAX basics: `jit` a simple function, move data to GPU, measure speedup.
- cuQuantum basics: run a sample from docs on your GPU once WSL2/Linux works.

## Add your questions here
- Q: (write your question)
- A: (answer it when we discuss)

_Last updated: 2026-02-16_
