# Week 7-8 — Track A: Inverse Problems & Parameter Identification (Burgers' Viscosity Recovery)

## Overview

Week 6 established the core idea: an unknown PDE parameter can be recovered by making it trainable alongside the network, using sparse data + the physics constraint jointly. Weeks 7-8 push that same idea onto a genuinely hard, nonlinear problem, recovering the viscosity `ν` in Burgers' equation from 200 sparse, noisy observations, and benchmark it against a classical curve-fitting baseline.

This module also documents a real debugging story: the first working version converged to the wrong answer, and finding out *why* mattered more than the fix itself.

> Notebooks: [`PINNs_Week7_Progress.ipynb`](PINNs_Week7_Progress.ipynb) (Week 7 checkpoint) and [`PINNs_Week8_Final.ipynb`](PINNs_Week8_Final.ipynb) (final, run on a Colab T4 GPU). Their outputs are from the original runs; source edits made afterwards (corrected reference solution, seed) were not re-executed. See **Known issues**.

---

## The Problem
- uₜ + u·uₓ = ν·uₓₓ,   x ∈ [−1, 1],  t ∈ [0, 1]
- u(x, 0) = −sin(πx),   u(±1, t) = 0
- ν_true = 0.01/π ≈ 0.003183   (unknown to the model)

200 noisy point observations of `u(x,t)` are given. The task: recover `ν` purely from those observations plus the known PDE structure.

---

## Debugging Journey: Why the First Attempt Failed

The first working implementation (not kept in this repo), same recipe as Week 6, ported to Burgers' equation, converged, but to the **wrong** ν: relative error stayed in the 75–215% range no matter how much training or optimizer tuning was applied (Adam, then Adam + L-BFGS refinement).

**Root cause:** ν this small (0.003) produces a viscous shock only ~0.006 wide, thinner than the spacing between the grid points the 200 observations were being sampled from (~0.03). Almost no observation ever landed inside the region where ν actually has a visible effect. Away from the shock, Burgers' solutions for very different ν values look nearly identical, so the training data genuinely couldn't distinguish the correct ν from a wrong one. No amount of extra optimization fixes a parameter that the data can't identify.

**The actual fix, three parts:**
1. **Continuous, shock-aware sampling** — observations sampled directly at continuous `(x,t)` locations instead of snapped to a coarse grid, with a portion deliberately placed inside the shock region (`x` near 0, `t` in [0.6, 1.0]), a normal experimental design choice (sensor placement), not a change to the true ν or the physics.
2. **Shock-concentrated collocation points** — extra PDE-residual evaluation points in the same region, so autograd's computed `u_xx` is accurate exactly where ν's effect on the residual is largest.
3. **Log-space parametrization** — training `log(ν)` instead of `ν` directly, avoiding a clamp-based positivity constraint that fights the optimizer near its boundary, and putting the search on the parameter's natural multiplicative scale.

This is the version documented below.

---

## Assignment

### Week 7 Checkpoint ([`PINNs_Week7_Progress.ipynb`](PINNs_Week7_Progress.ipynb))
Working PINN recovering ν from **clean** observations only: exact-solution setup, shock-aware data + collocation sampling, PINN with log-ν parametrization, Adam (15,000 epochs, lr = 1e-3 halved every 5,000) followed by L-BFGS refinement (strong-Wolfe line search, up to 10,000 iterations).

Data: 200 observations (140 uniform over the domain + 60 in the shock window x ∈ [−0.15, 0.15], t ∈ [0.6, 1]), 10,000 collocation points (8,000 uniform + 2,000 in the shock window), 100 IC and 200 BC points. Network: 4 × 100 `tanh`. Loss: `L_pde + 50·L_data + 10·L_ic + 10·L_bc`. ν starts at 0.05 (16× the true value).

### Week 8 — Final ([`PINNs_Week8_Final.ipynb`](PINNs_Week8_Final.ipynb))
Everything above, plus:
- Noise sensitivity sweep, σ ∈ {0, 0.01, 0.05, 0.10}: Gaussian noise with absolute standard deviation σ on observations of a solution with |u| ≤ 1 (so roughly 0–10% of the peak). Each level trains a fresh model: 8,000 Adam epochs (lr halved every 3,000) + up to 3,000 L-BFGS iterations
- Classical baseline: scipy `curve_fit` on an assumed linear-diffusion model
- Full results summary and discussion

---

## Key Results

### Clean-data recovery

From the final notebook (`PINNs_Week8_Final.ipynb`):

| Stage | Recovered ν | Relative Error |
|---|---|---|
| After Adam (15,000 epochs) | 0.003191 | 0.23% |
| After L-BFGS refinement | 0.003163 | 0.64% |

(True ν = 0.003183)

The Week 7 checkpoint run of the same code gave 0.003200 (0.52%) after Adam and 0.003163 (0.62%) after L-BFGS. In both runs the L-BFGS refinement moved ν slightly *away* from the true value (0.23% → 0.64% and 0.52% → 0.62%): the optimizer minimises the training loss, not the ν error, and at this level the two are not perfectly aligned.

### Noise Sensitivity

| Noise σ | Recovered ν | Rel. Error |
|---|---|---|
| 0.00 | 0.003172 | 0.36% |
| 0.01 | 0.003199 | 0.49% |
| 0.05 | 0.003166 | 0.55% |
| 0.10 | 0.003303 | 3.76% |

Error stays under 4% even at 10% observation noise: the PDE residual term acts as a regularizer, preventing the fit from chasing noise the way a purely data-driven method would. Each level is a single run with a single noise draw, so differences below ~1% (e.g. 0.36% vs 0.55%) are within run-to-run variation.

### PINN vs. Classical Baseline

| Method | Recovered ν | Rel. Error |
|---|---|---|
| PINN (this work) | 0.003163 | 0.64% |
| Classical baseline (scipy curve_fit) | 0.040888 | 1184.55% |

The baseline fits `u(x,t) ≈ A·sin(πx)·exp(−k·t)` (the single-mode solution of the *linear* heat equation) with `scipy.optimize.curve_fit` and converts the decay rate via `ν = k/π²`. It fails completely on Burgers' equation because that assumption breaks down under the nonlinear `u·uₓ` term. The PINN makes no such assumption; it learns the full nonlinear solution and recovers ν from the physics constraint plus the data.

This baseline is deliberately simple, a closed-form fit. A stronger classical baseline would wrap a numerical Burgers solver (finite differences or FEM) in a least-squares fit over ν; it would very likely also recover ν well, at the cost of one full PDE solve per optimizer step. The comparison above shows the cost of a wrong model assumption, not that PINNs beat every classical method.

---

## Discussion

**Where PINNs win here:** closed-form parameter fitting needs a model of the solution's shape. For a nonlinear PDE like Burgers', no simple closed form exists, and the baseline's 1184% error is exactly this assumption failing. A PINN needs no such assumption; it discovers the shape and the parameter simultaneously, without an inner PDE solver.

**Where identifiability, not optimization, was the real constraint:** the debugging journey above is the main finding of this module. A converged, low-loss training run is not sufficient evidence that a recovered parameter is correct — if the data can't distinguish between candidate values of ν, the optimizer will happily converge to a self-consistent but wrong answer. Sensor placement (or sample coverage) matters as much as model capacity or training budget.

---

## Known issues

- **Observations generated from a slightly wrong reference (fixed in the notebook source; outputs not regenerated).** The "exact" observations came from `exact_burgers`, which integrated the Hopf-Cole formula over η ∈ [−1, 1] only. That truncates the kernel near the walls, and `scipy.quad` also missed narrow peaks at a few points. Regenerating the same 200 seeded observation points and comparing against a converged evaluation shows:
  - All **60 shock-window observations are accurate** (RMS deviation 4e-5). These are the observations that identify ν.
  - **28 of the 140 general observations are off by more than 0.01** (max 0.085). 21 of them lie near the walls (|x| > 0.8), where the truncated reference failed to decay to the boundary value u(±1, t) = 0, so they pull against the boundary loss. Over all 200 points the RMS deviation is 0.016.

  So the "clean" runs actually fitted data with a systematic error of about the size of the σ = 0.01 noise level, placed mostly where ν has little influence. The headline conclusion (ν recovered to ≈ 0.6% once the shock is sampled) is therefore plausible, but the exact numbers would change somewhat on a re-run with the corrected reference. They are reported as they were produced.
- The observation locations were seeded (`np.random.seed(42)`), but PyTorch was not: collocation points, initialisation and noise draws were random. A `torch.manual_seed(0)` has since been added.
- Single run per configuration (see the noise-sweep caveat above).

## Conclusion

Track A demonstrates the full arc of this project: from differentiating a network's output (Week 1) to using that mechanism to recover an unknown physical constant from sparse, noisy data on a nonlinear PDE (Week 7-8), while being honest about the one place a naive implementation silently fails, and why.
