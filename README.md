# SOC-26: Physics-Informed Neural Networks

![CI](https://github.com/Pankaj837/SOC_PINNs/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![DeepXDE](https://img.shields.io/badge/DeepXDE-PDE%20solver-0b7285)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

This repo implements Physics-Informed Neural Networks (PINNs) from scratch in PyTorch over eight weekly modules. It
starts with automatic-differentiation fundamentals, moves on to solving canonical PDEs and mitigating spectral bias, and
ends by recovering an unknown physical parameter of a nonlinear PDE from sparse, noisy sensor data.

## Project goal

The goal is a solid practical understanding of PINNs: neural networks that are trained to satisfy a differential
equation as part of their loss function. The course works through automatic differentiation, canonical PDEs and the
benchmark Burgers' equation, and finishes with inverse problems, where an unknown physical parameter is recovered from
sparse sensor data alone.

## Highlight: Track A, recovering Burgers' viscosity from sparse, noisy data

| Noise σ | Seeds | PINN, mean ν error (range) | Least-squares fit with the exact solution, mean (range) |
|---|---:|---:|---:|
| 0 (clean) | 3 | **0.01 %** (0.00–0.02 %) | 0.00 % |
| 0.01 | 3 | **0.64 %** (0.13–1.53 %) | 1.09 % (0.26–2.41 %) |
| 0.05 | 8 | **6.94 %** (2.52–11.88 %) | 5.80 % (1.24–12.87 %) |
| 0.10 | 8 | **27.51 %** (4.99–50.87 %) | 11.78 % (2.44–27.58 %) |

A fit that assumes linear diffusion instead of Burgers' equation (scipy `curve_fit`) is off by 1229 %.

- **Without noise the PINN recovers ν almost exactly.**
- **At σ = 0.05 its average error is similar to that of a fit that already knows the exact solution** (6.9 % vs 5.8 %).
  But the PINN is already biased: its ν is 4.9 % too low on average (too low in 7 of 8 runs), against 0.9 % for the fit.
- **At σ = 0.10 the PINN is clearly worse than that fit** and underestimates ν in 7 of 8 runs. The error appears in the
  L-BFGS stage: it is 8 % on average after Adam and 28 % after L-BFGS. A likely reason, not tested, is that L-BFGS fits the
  noise. Stopping after Adam is no general cure: on clean data ν is then still 8 % too high.

These numbers come from [`rerun_track_a.py`](Week7%268/rerun_track_a.py), which repeats the notebook's recipe with the
corrected reference solution and several seeds. The submitted notebook reported 0.64 % (clean) and 3.76 % (σ = 0.10) from
one run each. The 3.76 % was a lucky draw: none of the eight repeats came that close.

A PINN treats the unknown viscosity ν of the nonlinear Burgers' equation as a trainable parameter. It fits ν jointly
with the solution, using only **200 sparse, noisy observations** and a starting guess 16× too large. The first version
converged to the wrong ν (75–215 % error) whatever the optimizer settings. Three changes made together fixed it: more
observations in the shock, more collocation points in the shock, and a log-space parametrization of ν. I did not test them
one by one. At this small ν the viscous shock is very thin, and observations inside it make ν about three times better
determined. The first version's data did contain ν, though: on clean data from a similar coarse grid, a fit with the exact
solution recovers it almost exactly. So its failure was at least partly in the PINN training. The linear-diffusion fit fails because it assumes a solution shape that the nonlinear problem
does not have. The fit with the exact solution is the stronger comparison, and it beats the PINN at high noise. It is
only possible because this problem has a known solution; the PINN needs just the equation.

Full write-up: [`Week7&8/Week7&8.md`](Week7%268/Week7%268.md).

## Results by week

| Week | Topic | Key result (from the notebook outputs) |
|---|---|---|
| [1](Week1/Week1.md) | Autograd w.r.t. inputs | Network fit of sin(x): max error 0.007 (u), 0.110 (u′), 0.604 (u″) |
| [2](Week2/Week2.md) | First PINN: damped oscillator | RMS error 0.028 at ω₀ = 1 (as large as the old reference's own error); ≈ 0.55 (collapse to zero) for ω₀ ≥ 5, at ω₀ = 5 mainly because 100 collocation points are too few |
| [3](Week3/Week3.md) | Heat & wave equations (DeepXDE) | Heat equation relative L2 error 0.027; collocation sweep 500 → 10,000 points |
| [4](Week4/Week4.md) | Burgers' equation, soft vs hard BCs | RMS error 0.072 (soft) vs 0.023 (hard BCs) |
| [5](Week5/Week5.md) | Fourier features, gradient-norm balancing | RMS error 0.029 (vanilla) → 0.020 (Fourier features, σ = 10) |
| [6](Week6/Week6.md) | Inverse problem: reaction rate k | k recovered to 2–10 % (clean), 40 % at σ = 0.05 (one lucky draw: this data cannot determine k at that noise) |
| [7–8](Week7%268/Week7%268.md) | Inverse problem: Burgers' viscosity ν | ν error 0.01 % (clean), 0.6 % at σ = 0.01, 7 % at σ = 0.05, 28 % at σ = 0.10 (means over 3–8 seeds) |

## Repo layout

```
SOC_PINNs
├── README.md
├── Week1/    Week1.md, PINNs_Week1.ipynb       autograd fundamentals
├── Week2/    Week2.md, PINNs_Week2.ipynb       first PINN: damped harmonic oscillator
├── Week3/    Week3.md, PINNS_Week3.ipynb       heat and wave equations (DeepXDE)
├── Week4/    Week4.md, PINNS_Week4.ipynb       Burgers' equation, soft vs hard BCs
├── Week5/    Week5.md, PINNs_Week5.ipynb       spectral bias: Fourier features, loss balancing
├── Week6/    Week6.md, PINNs_Week6.ipynb       inverse problem: diffusion-reaction rate
├── Week7&8/  Week7&8.md, PINNs_Week7_Progress.ipynb, PINNs_Week8_Final.ipynb
│                                               Track A: Burgers' viscosity recovery
├── tests/    test_reference_solutions.py       checks the analytical reference solutions used for scoring
├── requirements.txt, requirements-dev.txt      notebook / CI dependencies
├── pyproject.toml                              ruff and pytest configuration
└── .github/workflows/ci.yml                    notebook validation, ruff, pytest
```

Each `WeekN.md` documents its module: the problem, the approach, the results, any known issues, and what it feeds into
next. The notebook next to it is self-contained, so you can open it in Colab or Jupyter and run all cells top to bottom.
(A backup copy of the notebooks is on
[Google Drive](https://drive.google.com/drive/folders/10SzPzSxJl2s6ZP1kIzczt-fP4zIfiqas?usp=sharing).)

## What each week covers

**Week 1: PDEs, neural network refresher and automatic differentiation**

- PDE classification: elliptic, parabolic, hyperbolic
- MLP architecture and forward pass in PyTorch
- Automatic differentiation using `torch.autograd.grad`
- Differentiating network outputs w.r.t. inputs (the key PINN skill)
- Verified derivatives against analytical functions (`sin(x)`, `cos(x)`, `-sin(x)`)

**Week 2: the PINN (architecture, loss function, harmonic oscillator)**

- PINN components: network as surrogate solution, collocation points, loss construction
- Physics-residual loss and initial-condition loss (soft constraints)
- Solved the damped harmonic oscillator ODE from scratch in PyTorch
- Frequency sweep in which the PINN fails, and a check of the causes: too few collocation points and spectral bias

**Week 3: canonical PDEs (heat equation and wave equation)**

- Scaled from ODEs to PDEs (2D: space + time)
- Solved the 1D heat equation and 1D wave equation using DeepXDE
- Collocation sampling experiment: error vs number of collocation points
- Qualitative comparison between heat and wave equation solutions

**Week 4: Burgers' equation, boundary conditions and comparison with classical solvers**

- Reproduced the benchmark PINN setup from Raissi et al. 2019 (Burgers' equation) in pure PyTorch
- Implemented soft vs hard boundary condition enforcement
- Compared training loss curves and L2 errors for both approaches
- Written analysis: when to choose PINNs over classical FEM solvers

**Week 5: spectral bias mitigation (Fourier features and gradient-norm balancing)**

- Random Fourier feature embeddings (σ = 1 and σ = 10) to give the network direct access to high-frequency content
- Gradient-norm adaptive loss balancing across PDE/IC/BC terms
- Comparative experiment: vanilla vs Fourier vs gradient-balanced, on the Week 4 Burgers' setup

**Week 6: inverse problems (parameter recovery in a diffusion-reaction equation)**

- Treated an unknown reaction rate `k` as a trainable network parameter
- Recovered `k` from 100 sparse, noisy observations, jointly with the forward solution
- Noise sensitivity sweep (σ ∈ {0, 0.01, 0.05})
- Track proposal: selected Track A, Inverse Problems & Parameter Identification

**Weeks 7–8: Track A, Burgers' viscosity recovery**

- Extended the inverse-problem approach to the nonlinear Burgers' equation
- Recovered the unknown viscosity `ν` from 200 sparse, noisy observations
- Noise sensitivity sweep (σ ∈ {0, 0.01, 0.05, 0.10})
- Benchmarked against a classical scipy curve-fitting baseline

## Why this progression

Each module builds a capability the next one needs:

1. **Differentiate a network w.r.t. its inputs** (Week 1): the one trick that makes PINNs possible
2. **Assemble that into a full physics-constrained loss** (Week 2), and see it fail on faster oscillations
3. **Scale to full PDEs in space and time** (Week 3)
4. **Handle nonlinearity and boundary conditions properly** (Week 4), using the field's standard benchmark, Burgers' equation
5. **Reduce spectral bias** (Week 5), so the network can better resolve sharp features
6. **Use the physics constraint to recover unknowns, not just solve forward problems** (Week 6)
7. **Push that to a hard nonlinear inverse problem** (Weeks 7–8), and compare it with a classical baseline

---

## Run it

All data is synthetic and generated inside the notebooks (analytical solutions, a finite-difference solve, or random
sampling), so there is nothing to download.

**Google Colab (easiest).** Open any notebook from GitHub in Colab and choose *Runtime → Run all*. Colab already has
PyTorch, NumPy, SciPy and Matplotlib; the Week 3 notebook installs DeepXDE itself (`!pip install deepxde`). Only the
Week 8 notebook moves tensors to a GPU (it was run on a Colab T4). The other notebooks run on the CPU even on a GPU
runtime. The heaviest CPU notebooks are Week 2 (six runs of 100,000 Adam steps) and Weeks 4, 5 and 7 (10,000–15,000
steps on 10,000 collocation points per model). Week 3's training cells took 17–58 s each on Colab; other runtimes were
not recorded.

**Locally.**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Week1/PINNs_Week1.ipynb
```

The notebooks share no state, so each one runs on its own. Week 3's DeepXDE picks the first backend it finds: the
original Colab run used TensorFlow, and with only `requirements.txt` installed it uses PyTorch (the code works with
either).

**Reproducibility.** The committed outputs are the evidence from the original runs and were not re-executed. Seeds
(`torch.manual_seed`, `dde.config.set_random_seed`) and the reference-solution fixes below were added to the notebook
source afterwards, so a re-run will not reproduce the committed numbers digit for digit.

### Checks (CI)

```bash
pip install -r requirements-dev.txt
ruff check .     # lints the notebooks and tests (config in pyproject.toml)
pytest           # verifies the analytical reference solutions, CPU only, ~5 s
```

The tests load `exact_burgers` (Weeks 4, 5, 7, 8) and `exact_solution` (Week 2) straight from the notebooks. They then
check that these functions satisfy their PDE/ODE, initial and boundary conditions, and symmetry. CI also validates
every notebook against the nbformat schema.

## Known issues

These were found in a later review. The notebook code has been fixed, but the outputs (and so the reported numbers) are
from the original runs. Details are in each week's write-up.

- **Burgers' reference solution (Weeks 4, 5, 7, 8).** `exact_burgers` integrated the Hopf-Cole formula over [−1, 1]
  instead of the whole real line, and `scipy.quad` missed narrow peaks at a few points. The old reference has an RMS
  error of 0.020 (max 0.43) on the evaluation grid. Effects: the Week 4 result (hard BCs beat soft BCs) holds
  for that pair of runs only: the same soft-BC setup scored 0.029 in Week 5, close to the 0.023 of the
  hard BCs. The Week 5 ranking between methods is not conclusive. In Track A, all 60 shock-region
  observations were accurate, but 28 of the 140 general observations (mostly near x = ±1) were off by more than 0.01;
  Track A has been rerun with the corrected solution (see the highlight above).
- **Oscillator reference solution (Week 2).** It omitted a term needed for ẋ(0) = 0. Its own RMS error at ω₀ = 1
  (0.028) is as large as the reported PINN error there. The failures for ω₀ ≥ 5 are unaffected.
- **Week 2 explanation.** The failure at ω₀ = 5 was first put down to spectral bias. A follow-up check with three seeds
  ([Week2](Week2/Week2.md)) shows that the network can represent that solution, and violates the ODE between the points.
- **Week 3 write-up numbers** have been corrected to match the notebook: relative L2 error 0.027 (not 0.013), and maximum
  absolute error ≈ 0.018 (not 0.007).
- **Single runs.** Every notebook experiment was trained once without a PyTorch seed (the Track A rerun uses 3–8 seeds). Run-to-run variation is large: the same
  vanilla Burgers PINN scored 0.072 in Week 4 and 0.029 in Week 5.

## Status

This repository contains the completed work for Weeks 1–8 of the SOC-26 project (Summer of Code 2026, IIT Bombay),
including the Track A specialization (Inverse Problems & Parameter Identification). It was submitted as the end-term
report.

## License

[MIT](LICENSE)
