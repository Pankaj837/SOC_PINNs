# SOC-26: Physics-Informed Neural Networks

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![DeepXDE](https://img.shields.io/badge/DeepXDE-PDE%20solver-0b7285)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
A from-scratch implementation of Physics-Informed Neural Networks in PyTorch, progressing from automatic differentiation fundamentals to solving canonical PDEs, mitigating spectral bias, and finally recovering unknown physical parameters from sparse, noisy sensor data on a nonlinear PDE.

## Project Goal
Build a solid practical understanding of Physics-Informed Neural Networks (PINNs), neural networks trained to satisfy differential equations as part of their loss function, progressing from automatic differentiation fundamentals to solving canonical PDEs, the benchmark Burgers' equation, and inverse problems where an unknown physical parameter is recovered purely from sparse sensor data.

## Highlight — Track A: recovering Burgers' viscosity from sparse, noisy data

| Setting | Recovered ν error |
|---|---|
| PINN, clean observations | **0.64 %** |
| PINN, 10 % observation noise | **< 4 %** |
| Classical scipy curve fit (linear-diffusion assumption) | 1184 % |

A PINN treats the unknown viscosity ν of the nonlinear Burgers' equation as a trainable parameter and fits it jointly
with the solution from only **200 sparse, noisy observations**. The first version converged to the wrong ν (75–215 %
error) whatever the optimizer settings. The root cause was **identifiability**: at this small ν the viscous shock is so
thin that no observation landed inside it. Sampling observations and collocation points with deliberate coverage of the
shock, a log-space parametrization of ν, and L-BFGS refinement after Adam fixed it. The classical baseline fails because
it assumes a closed-form solution shape that the nonlinear problem does not have. Full write-up:
[`Week7&8/Week7&8.md`](Week7%268/Week7%268.md).

## Repo layout

```
SOC_PINNs
├── README.md
├── Week1/  Week1.md, PINNs_Week1.ipynb        autograd fundamentals
├── Week2/  Week2.md, PINNs_Week2.ipynb        first PINN: damped harmonic oscillator
├── Week3/  Week3.md, PINNS_Week3.ipynb        heat and wave equations (DeepXDE)
├── Week4/  Week4.md, PINNS_Week4.ipynb        Burgers' equation, soft vs hard BCs
├── Week5/  Week5.md, PINNs_Week5.ipynb        spectral bias: Fourier features, loss balancing
├── Week6/  Week6.md, PINNs_Week6.ipynb        inverse problem: diffusion-reaction rate
└── Week7&8/ Week7&8.md, PINNs_Week7_Progress.ipynb, PINNs_Week8_Final.ipynb
                                               Track A: Burgers' viscosity recovery
```

Each `WeekN.md` documents that module: the problem, the approach, the results, and what it feeds into next. The
notebook next to it is self-contained: open it in Colab or Jupyter and run all cells top to bottom. (Backup copy of the
notebooks: [Google Drive](https://drive.google.com/drive/folders/10SzPzSxJl2s6ZP1kIzczt-fP4zIfiqas?usp=sharing).)

## What to Expect

**Week 1 — PDEs, Neural Network Refresher & Automatic Differentiation**

- PDE classification: elliptic, parabolic, hyperbolic
- MLP architecture and forward pass in PyTorch
- Automatic differentiation using `torch.autograd.grad`
- Differentiating network outputs w.r.t. inputs (the key PINN skill)
- Verified derivatives against analytical functions (`sin(x)`, `cos(x)`, `-sin(x)`)

**Week 2 — The PINN: Architecture, Loss Function & Harmonic Oscillator**

- PINN components: network as surrogate solution, collocation points, loss construction
- PDE residual loss, initial condition loss, boundary condition loss
- Solved the damped harmonic oscillator ODE from scratch in PyTorch
- Frequency sweep experiment revealing spectral bias

**Week 3 — Canonical PDEs: Heat Equation & Wave Equation**

- Scaled from ODEs to PDEs (2D: space + time)
- Solved the 1D heat equation and 1D wave equation using DeepXDE
- Collocation sampling experiment: error vs number of collocation points
- Qualitative comparison between heat and wave equation solutions

**Week 4 — Burgers' Equation, Boundary Conditions & Classical Solver Comparison**

- Reproduced the benchmark PINN result from Raissi et al. 2019 (Burgers' equation) in pure PyTorch
- Implemented soft vs hard boundary condition enforcement
- Compared training loss curves and L2 errors for both approaches
- Written analysis: when to choose PINNs over classical FEM solvers

**Week 5 — Spectral Bias Mitigation: Fourier Features & Gradient-Norm Balancing**

- Random Fourier feature embeddings (σ = 1 and σ = 10) to give the network direct access to high-frequency content
- Gradient-norm adaptive loss balancing across PDE/IC/BC terms
- Comparative experiment: vanilla vs Fourier vs gradient-balanced, on the Week 4 Burgers' setup

**Week 6 — Inverse Problems: Parameter Recovery in a Diffusion-Reaction Equation**

- Treated an unknown reaction rate `k` as a trainable network parameter
- Recovered `k` from 100 sparse, noisy observations, jointly with the forward solution
- Noise sensitivity sweep (σ ∈ {0%, 1%, 5%})
- Track proposal — selected Track A: Inverse Problems & Parameter Identification

**Week 7-8 — Track A: Burgers' Viscosity Recovery**

- Extended the inverse-problem approach to the nonlinear Burgers' equation
- Recovered the unknown viscosity `ν` from 200 sparse, noisy observations
- Noise sensitivity sweep (σ ∈ {0%, 1%, 5%, 10%})
- Benchmarked against a classical scipy curve-fitting baseline

## Why this progression

Each module builds a capability the next one needs:

1. **Differentiate a network w.r.t. its inputs** (Week 1) → the one trick that makes PINNs possible
2. **Assemble that into a full physics-constrained loss** (Week 2) → and immediately hit spectral bias, a real limitation
3. **Scale to full PDEs in space+time** (Week 3)
4. **Handle nonlinearity and boundary conditions properly** (Week 4) → using the field's standard benchmark, Burgers' equation
5. **Fix spectral bias** (Week 5) → so the network can actually resolve sharp features
6. **Use the physics constraint to recover unknowns, not just solve forward problems** (Week 6) → this is where PINNs do something classical solvers can't
7. **Push that to a genuinely hard nonlinear inverse problem** (Week 7-8) → and prove it against a classical baseline

---

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Week1/PINNs_Week1.ipynb
```

Or open any notebook directly in Google Colab. The notebooks share no state, so each one runs on its own.

---

## Status

This repository contains completed work for Weeks 1–8, including the Track A specialization (Inverse Problems & Parameter Identification) of the SOC-26 project (Summer of Code 2026, IIT Bombay), submitted as the end-term report.

## License

[MIT](LICENSE)
