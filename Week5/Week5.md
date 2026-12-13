# Week 5 — Spectral Bias Mitigation: Fourier Features & Gradient-Norm Balancing

## Overview

Week 4 exposed a real limitation: the PINN's error concentrated along the Burgers' shock (`x=0`, `t ≳ 0.35`), a symptom of **spectral bias**: networks learn low-frequency content first and struggle with sharp, high-frequency features. Week 5 addresses this directly with two independent fixes, built on the exact same Burgers' setup from Week 4, and compares them head-to-head.

> Notebook: [`PINNs_Week5.ipynb`](PINNs_Week5.ipynb). Its outputs are from the original run; source edits made afterwards (corrected reference solution and a seed; see Known issues) were not re-executed.

---

## Topics Covered

### Random Fourier Feature Embeddings

Instead of feeding raw `(x, t)` into the network, first project it through fixed random sine/cosine features:

```python
B = torch.randn(d_model, 2) * sigma   # fixed, not trained
proj = xt @ B.T
embedded = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
```

This gives the network direct access to high-frequency basis functions from the start, rather than having to discover them slowly through training. `σ` controls the embedding's frequency range, higher `σ` biases toward sharper, higher-frequency features.

### Gradient-Norm Adaptive Loss Balancing

In a standard PINN loss (`L_pde + λ_ic·L_ic + λ_bc·L_bc`), the PDE term's gradient (involving second derivatives) is typically much larger than the IC/BC terms', so the optimizer effectively ignores IC/BC. Gradient-norm balancing rescales each loss term's weight, at every step, so their gradient contributions stay comparable:

```python
lambda_ic = mean_gradient_norm / (gn_ic + eps)
lambda_bc = mean_gradient_norm / (gn_bc + eps)
```

---

## Assignment

Setup carried over unchanged from Week 4 Part A (10,000 collocation points, 100 IC and 200 BC points, 4×100 tanh network, soft BCs with `L_pde + 10·L_ic + 10·L_bc`, Adam at lr = 1e-3, 10,000 epochs). The Fourier models embed `(x, t)` with 128 random frequencies (256 sin/cos features).

### Task 1 — Fourier Feature Embedding
Trained with `σ = 1` and `σ = 10` to compare how the embedding's frequency scale affects convergence.

### Task 2 — Gradient-Norm Loss Balancing
Implemented adaptive reweighting of `L_pde`, `L_ic`, `L_bc` based on their gradient norms.

### Task 3 — Comparative Experiment
Trained three variants under identical conditions: vanilla PINN, +Fourier features (σ=10), +gradient-norm balancing. Compared loss curves and final L² error.

### Task 4 — Analysis
Written reflection on which fix helped most, and why.

---

## Key Results

L2 error = RMS error `sqrt(mean((u_pred − u_exact)²))` on a 256 × 100 grid.

| Method | L2 Error |
|---|---|
| Vanilla PINN | 0.0289 |
| + Fourier Features (σ=1) | 0.0235 |
| + Fourier Features (σ=10) | 0.0205  |
| + Gradient-Norm Balancing | 0.0277 |

In this run Fourier features gave the largest improvement, cutting L2 error by ~29% relative to vanilla, with `σ=10` outperforming `σ=1`: the higher-frequency embedding matches the shock's sharpness better. Gradient-norm balancing gave a smaller, more marginal improvement. The training losses point the same way: after 9,000 epochs the σ=10 model's loss was ~1e-4 against ~1e-3 for vanilla.

**How much to trust the ranking:** each variant was trained once, and the differences (0.020 to 0.029) are smaller than both the run-to-run spread (the same vanilla setup gave 0.072 in Week 4) and the possible error in the reference solution (±0.020, see Known issues). The ranking is suggestive, not established; several seeds per variant, scored against the corrected reference, would be needed.

---

## Analysis

### Which fix helped most?

Fourier features (σ=10) helped most for the shock region. By embedding `(x,t)` into high-frequency sine/cosine features, the network gained access to sharp-gradient basis functions from the start of training, rather than having to discover them slowly. Gradient-norm balancing improved training stability but had a smaller effect on the shock itself, since it doesn't change what frequencies the network can represent, it only rebalances competing loss terms.

### Gradient norm observation

The expectation was that `L_pde` has the largest gradient norm (second-order derivatives amplify gradients) and drowns out `L_ic` and `L_bc`, which would also explain why hard BCs (Week 4) helped by removing `L_bc` from the competition. The notebook does not log the per-term gradient norms, so this is not verified. The one observable hint points the other way at initialisation: the balanced loss at epoch 0 was 0.27 against 4.8 for vanilla. Since the raw IC loss of a near-constant untrained network is about mean(sin²(πx)) ≈ 0.5 either way, this implies the adaptive IC/BC weights started well below 1, i.e. the IC/BC gradients were initially *larger* than average (the PDE residual is near zero for an untrained, almost constant network).

---

## Conclusion & Next Steps

Week 5 found Fourier feature embeddings to be the more promising fix for shock-region spectral bias, with gradient-norm balancing as a complementary but secondary improvement (single-run evidence; see the caveat above).

In **Week 6**, the focus shifts from forward problems to **inverse problems**, using the physics constraint to recover an unknown PDE parameter directly from data.

## Known issues

- **Reference solution (fixed in the notebook source after the run; outputs not regenerated).** Same `exact_burgers` truncation bug as in Week 4: the reference used for the L2 errors has an RMS error of 0.020 (max 0.43) against a converged evaluation, so every number in the table could be off by up to ±0.020.
- No seed was set and each variant was trained once (a seed has since been added).
- The "gradient norm" in `compute_loss_balanced` is the sum of the per-tensor gradient norms, not the global L2 norm. It is a reasonable proxy for balancing, but not the textbook quantity.
