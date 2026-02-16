"""
Quick Start Example for qutip-jax
==================================

This script demonstrates basic usage of qutip-jax with examples
of quantum operations using JAX backend.

Prerequisites:
    pip install qutip qutip-jax jax jaxlib

Author: Your contribution journey starts here!
Date: January 22, 2026
"""

import qutip
import qutip_jax
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

print("=" * 60)
print("QuTiP-JAX Quick Start Examples")
print("=" * 60)

# ============================================
# Example 1: Creating Quantum Objects with JAX
# ============================================
print("\n[Example 1] Creating Quantum Objects with JAX Backend")
print("-" * 60)

# Method 1: Convert existing QuTiP object to JAX
H_numpy = qutip.rand_herm(3)
H_jax = H_numpy.to('jax')
print(f"Hamiltonian data type: {type(H_jax.data)}")
print(f"Shape: {H_jax.shape}")

# Method 2: Create directly with JAX array
jax_array = jnp.eye(3)
qobj_jax = qutip.Qobj(jax_array)
print(f"\nQobj from JAX array: {type(qobj_jax.data)}")

# Method 3: Use default_dtype context
with qutip.CoreOptions(default_dtype="jax"):
    destroy_op = qutip.destroy(5)
    create_op = qutip.create(5)
    number_op = qutip.num(5)
print(f"Number operator data type: {type(number_op.data)}")

# ============================================
# Example 2: Time Evolution with JAX
# ============================================
print("\n[Example 2] Time Evolution using DiffraxIntegrator")
print("-" * 60)

# Define a simple quantum system (2-level atom)
with qutip.CoreOptions(default_dtype="jax"):
    # Hamiltonian for 2-level system
    H = qutip.sigmax()
    
    # Initial state (ground state)
    psi0 = qutip.basis(2, 0)
    
    # Collapse operator (decay)
    c_ops = [0.1 * qutip.sigmam()]

# Time points
times = jnp.linspace(0, 10, 100)

# Solve using JAX backend with Diffrax
result = qutip.mesolve(
    H, psi0, times, c_ops=c_ops,
    options={"method": "diffrax"}
)

print(f"Simulation completed!")
print(f"Number of time points: {len(result.times)}")
print(f"Final state shape: {result.states[-1].shape}")

# ============================================
# Example 3: Auto-differentiation
# ============================================
print("\n[Example 3] Auto-differentiation with JAX")
print("-" * 60)

# Define time-dependent coefficient
@jax.jit
def coeff_func(t, omega):
    return jnp.cos(omega * t)

# Create time-dependent Hamiltonian
with qutip.CoreOptions(default_dtype="jax"):
    H_const = qutip.num(3)
    H_drive = qutip.destroy(3) + qutip.create(3)
    
    H_td = [
        H_const,
        [H_drive, qutip.coefficient(
            lambda t, args: coeff_func(t, args["omega"]),
            args={"omega": 1.0}
        )]
    ]

# Define function to compute expectation value
def expectation_at_time(omega):
    """Compute expectation value as function of drive frequency."""
    psi0 = qutip.basis(3, 0).to('jax')
    
    result = qutip.sesolve(
        H_td,
        psi0,
        [0, 5],
        e_ops=[qutip.num(3).to('jax')],
        args={"omega": omega},
        options={"method": "diffrax"}
    )
    
    return result.expect[0][-1].real

# Compute gradient of expectation value w.r.t. omega
grad_func = jax.grad(expectation_at_time)
omega_test = 1.5
gradient = grad_func(omega_test)

print(f"Testing frequency omega = {omega_test}")
print(f"Gradient of expectation w.r.t. omega = {gradient:.6f}")

# ============================================
# Example 4: GPU Acceleration (if available)
# ============================================
print("\n[Example 4] Device Information")
print("-" * 60)

devices = jax.devices()
print(f"Available JAX devices: {devices}")
print(f"Default device: {jax.devices()[0].device_kind}")

# Check if GPU is available
has_gpu = any('gpu' in str(d).lower() for d in devices)
if has_gpu:
    print("✓ GPU detected! Your quantum simulations can use GPU acceleration.")
else:
    print("⚠ No GPU detected. Using CPU (still faster with JIT compilation).")

# ============================================
# Example 5: Large Hilbert Space with JaxDia
# ============================================
print("\n[Example 5] Large Hilbert Space with JaxDia")
print("-" * 60)

# For very large systems, use 'jaxdia' (diagonal storage format)
N = 1000  # Large Hilbert space
print(f"Creating operators for N={N} dimensional system...")

with qutip.CoreOptions(default_dtype="jaxdia"):
    a_large = qutip.destroy(N)
    H_large = a_large.dag() * a_large
    print(f"Large Hamiltonian created: {H_large.shape}")
    print(f"Storage format: {type(H_large.data)}")

# ============================================
# Example 6: Batch Processing with vmap
# ============================================
print("\n[Example 6] Batch Processing Multiple Parameters")
print("-" * 60)

def single_expectation(omega):
    """Compute expectation for a single omega value."""
    with qutip.CoreOptions(default_dtype="jax"):
        H = qutip.num(2) + omega * qutip.sigmax()
        psi0 = qutip.basis(2, 0)
        
        result = qutip.sesolve(
            H, psi0, [0, 1],
            e_ops=[qutip.num(2)],
            options={"method": "diffrax"}
        )
    return result.expect[0][-1].real

# Vectorize for multiple omega values
batch_expectation = jax.vmap(single_expectation)

# Test with multiple frequencies
omegas = jnp.array([0.5, 1.0, 1.5, 2.0, 2.5])
print(f"Computing expectations for {len(omegas)} frequencies...")
expectations = batch_expectation(omegas)

print("\nResults:")
for omega, exp in zip(omegas, expectations):
    print(f"  ω = {omega:.1f}: <n> = {exp:.6f}")

# ============================================
# Summary and Next Steps
# ============================================
print("\n" + "=" * 60)
print("Summary & Next Steps")
print("=" * 60)
print("""
✓ You've learned to:
  1. Create quantum objects with JAX backend
  2. Perform time evolution with DiffraxIntegrator
  3. Use auto-differentiation for optimization
  4. Check device availability (CPU/GPU)
  5. Handle large systems with JaxDia
  6. Batch process with vmap

📚 Next steps:
  1. Read the documentation: https://qutip-jax.readthedocs.io/
  2. Explore the examples in the doc/source/ folder
  3. Look at the tests/ folder for more usage patterns
  4. Check GitHub issues for contribution opportunities

🚀 Ready to contribute?
  - Start with documentation improvements
  - Add new examples or tutorials
  - Implement missing features
  - Report bugs or suggest enhancements

Happy quantum computing! 🎉
""")
