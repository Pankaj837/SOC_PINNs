# Week 2 — The PINN: Architecture, Loss Function & Harmonic Oscillator

## Overview

Week 2 focused on building a complete, working Physics-Informed Neural Network from scratch. Using the skills from Week 1 (autograd w.r.t. inputs), a full PINN was constructed to solve the **damped harmonic oscillator** ODE. The week concluded with a frequency sweep in which the PINN failed for ω₀ ≥ 5. I first explained this by **spectral bias**; a later check showed that at ω₀ = 5 the main cause is too few collocation points.

> Notebook: [`PINNs_Week2.ipynb`](PINNs_Week2.ipynb). Its outputs are from the original run; source edits made afterwards (corrected reference solution, seed, comment fix; see Known issues) were not re-executed.

---

## Topics Covered

### PINN Components

A PINN is a neural network trained to satisfy a differential equation. It has three key components:

1. **The network:** A standard MLP that acts as the surrogate solution `u_θ(t)`
2. **Collocation points:** Time points where the ODE is enforced, replacing the mesh in classical methods (here 100 evenly spaced points in [0, 10])
3. **Loss function:** Sum of physics residual, initial condition, and boundary condition losses

---

### Loss Function Construction

The total loss has three parts:

```
L_total = L_pde + λ_ic × L_ic + λ_bc × L_bc
```

- **L_pde:** How much the network violates the differential equation at collocation points
- **L_ic:** How wrong the network is at the initial condition (t=0)
- **L_bc:** How wrong the network is at the boundaries
- **λ weights:** Used to emphasize certain conditions (e.g., λ_ic = 100)

There are no labels. The physics supervises the training.

---

### Soft Constraint Enforcement

Initial conditions and boundary conditions are enforced as weighted penalty terms in the loss, this is called **soft enforcement**. The network is penalized for violating them but not mathematically prevented.

---

### The Damped Harmonic Oscillator

The equation solved:

```
m ẍ + μ ẋ + kx = 0,   x(0) = 1,  ẋ(0) = 0,   t ∈ [0, 10]
m = 1,  μ = 0.1,  k = ω₀²
```

Exact solution (under-damped, with d = μ/2m and ω = √(ω₀² − d²)): `x(t) = e^(−dt) (cos ωt + (d/ω) sin ωt)`.

**Setup:** 2 hidden layers × 64 `tanh`, Adam (lr = 1e-3) for 100,000 steps, loss `L_ode + 100·L_ic` (the IC term covers both x(0) and ẋ(0); there are no boundary terms for an initial-value problem).

In plain terms: a mass on a spring with friction. It starts stretched (x=1) with zero velocity and oscillates while losing energy over time.

The PINN learns `x(t)`, the position at every time point, without being given labeled position data. Only the equation and initial conditions are used.

---

### Spectral Bias

Neural networks naturally learn **low-frequency (slowly changing) patterns** much faster than **high-frequency (rapidly oscillating) patterns**. This is called spectral bias.

**Why it happens:** When learning high-frequency patterns, gradient updates are chaotic, improving one oscillation disturbs another. The network cannot settle. For slow patterns, gradients are smooth and consistent.

---

## Assignment

### Task 1 — Frequency Sweep

Trained the PINN for each value of ω₀ ∈ {1, 5, 10, 15, 20} and recorded the final L² error, defined in the notebook as the RMS error `sqrt(mean((x_pred − x_exact)²))` on 300 evenly spaced test points in [0, 10].

### Task 2 — Written Reflection

Answered two questions about spectral bias and proposed a hypothetical fix.

---

## Key Results

| ω₀ | L2 Error |
|---|---|
| 1 | 0.028 (learned) |
| 5 | 0.548 (failed) |
| 10 | 0.554 (failed) |
| 15 | 0.555 (failed) |
| 20 | 0.555 (failed) |

The PINN learned `ω₀=1` (slow oscillation) closely. For `ω₀=5` and above, the error plateaued near 0.55, which is what predicting x ≈ 0 everywhere gives (the RMS of the exact solution itself is ≈ 0.56).

The worst-case plot for `ω₀=20` shows the PINN matching the initial condition for a fraction of a period and then collapsing to a flat line at zero while the exact solution keeps oscillating (period ≈ 0.31, about 32 cycles on [0, 10]). x ≡ 0 satisfies the ODE exactly, so once the IC is matched near t = 0 the trivial solution is an easy minimum of the residual loss. The network can jump from the IC to zero between two collocation points, where nothing checks the ODE.

### Follow-up check: what makes ω₀ = 5 fail?

[`collocation_check.py`](collocation_check.py) repeats the setup with three seeds ([all runs](collocation_check.json)). "Dense residual" is the mean squared ODE residual on 20,001 points.

| Run | Final loss | Dense residual | RMS error |
|---|---|---|---|
| PINN, ω₀ = 5, 100 collocation points (40,000 steps) | 0.0002–0.006 | 32–630 | 0.546–0.551 |
| PINN, ω₀ = 5, 1,000 points (40,000 steps) | 0.5–1.0 | 0.5–1.0 | 0.36–0.42 |
| Same network fitted directly to the exact x(t), ω₀ = 5 (20,000 steps) | 0.00001–0.0001 | – | 0.003–0.012 |
| Same network fitted directly to the exact x(t), ω₀ = 20 (20,000 steps) | 0.15–0.19 | – | 0.39–0.44 |

- **At ω₀ = 5 the network can represent the solution.** With 100 points the training loss is small although the ODE is badly violated between the points.
- **More points remove that loophole but do not solve the problem in this training time:** the loss is still high after 40,000 steps, so the PINN loss is also slow to minimise.
- **At ω₀ = 20 even the direct fit fails in this training time.** That is spectral bias, and it adds to the collocation problem.

---

## Written Reflection

### Q1: What is spectral bias and what does the experiment demonstrate?

Spectral bias is the tendency of neural networks to learn low-frequency patterns much faster and more accurately than high-frequency patterns. The frequency sweep alone does not isolate it. At ω₀=1 the PINN had an L2 error of 0.028, and for ω₀=5 and above the error jumped to ~0.55 and stayed flat, but at ω₀=5 the main cause is too few collocation points (see the follow-up check). The direct fit at ω₀=20 does show spectral bias. The worst-case plot for ω₀=20 shows the network predicting nearly zero everywhere (after t ≈ 0.3) instead of the rapidly oscillating exact solution.

### Q2: What would you try to fix the high-frequency failure?

First, use enough collocation points, or resample them during training, and check the residual on points that were not used. For the spectral-bias part, one approach is **Fourier feature embeddings**, instead of feeding raw time `t` into the network, first transform it into sine and cosine functions of many different frequencies. This gives the network explicit access to high-frequency information from the start, rather than having to discover it during training. This is planned for Week 5 of the project.

---

## Known issues

- **Reference solution (fixed in the notebook source after the run; outputs not regenerated).** The original `exact_solution` returned `e^(−dt) cos(ωt)`, whose derivative at t = 0 is −d = −0.05, so it did not satisfy ẋ(0) = 0. The correct solution adds the `(d/ω) sin(ωt)` term. On the same 300 test points the two references differ by an RMS of **0.0277 at ω₀ = 1**, essentially the whole reported 0.0279 error. So the ω₀ = 1 PINN error reported above cannot be separated from the reference's own error, and the true error is probably much smaller. For ω₀ ≥ 5 the difference is ≤ 0.006, negligible next to the ~0.55 failures.
- Each ω₀ was trained once with an unseeded initialisation; a seed has since been added.

---

## Conclusion & Next Steps

Week 2 demonstrated the full PINN workflow: define the equation, enforce initial conditions via loss, train the network, and evaluate against the exact solution. The frequency sweep showed that a small training loss does not mean that the equation is solved: the residual must also be checked between the collocation points.

In **Week 3**, the focus shifts from ODEs to PDEs, using the DeepXDE library to solve the heat and wave equations.
