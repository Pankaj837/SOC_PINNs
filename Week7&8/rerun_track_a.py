"""
Track A rerun: recover Burgers' viscosity with the corrected reference solution, over several seeds.

Same recipe as PINNs_Week8_Final.ipynb (observation points, collocation points, network, loss weights, Adam
schedule, L-BFGS refinement). Two things differ from the notebook's recorded outputs:

  * the 200 observations come from the corrected `exact_burgers`; the original integrated over [-1, 1] only;
  * every setting is repeated for several seeds (sampling, initialisation and noise), not run once.

For each noisy data set it also fits nu by least squares with the exact solution. That needs no training and knows the
solution's form, so it shows how well nu can be determined from this data at all.

Usage:
    python rerun_track_a.py --out rerun_track_a.json                     # full run (3 seeds), GPU recommended
    python rerun_track_a.py --noise 0.05 0.1 --seeds 0 1 2 3 4 5 6 7    # then 8 seeds for the two noisiest levels
    python rerun_track_a.py --smoke_test                                 # a few iterations, checks the code path

The smoke test writes to smoke_test.json unless --out is given, so it never touches the saved results.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import curve_fit

NU_TRUE = 0.01 / np.pi
NU_INIT = 0.05


def exact_burgers(x, t, nu=NU_TRUE, n_quad=4001):
    """Hopf-Cole solution for u(x, 0) = -sin(pi x), u(+-1, t) = 0 (see the notebook for the derivation)."""
    if t == 0:
        return -np.sin(np.pi * x)
    half_width = np.sqrt(4 * t * (1 / np.pi + 40 * nu))
    eta = np.linspace(x - half_width, x + half_width, n_quad)
    log_w = -np.cos(np.pi * eta) / (2 * np.pi * nu) - (x - eta) ** 2 / (4 * nu * t)
    w = np.exp(log_w - log_w.max())
    return -np.sum(np.sin(np.pi * eta) * w) / np.sum(w)


def observations():
    """The notebook's 200 observation points (140 uniform + 60 near the shock), NumPy seed 42."""
    rng = np.random.RandomState(42)
    x_gen, t_gen = rng.uniform(-1, 1, 140), rng.uniform(0, 1, 140)
    x_shock, t_shock = rng.uniform(-0.15, 0.15, 60), rng.uniform(0.6, 1.0, 60)
    x, t = np.concatenate([x_gen, x_shock]), np.concatenate([t_gen, t_shock])
    return x, t, np.array([exact_burgers(xi, ti) for xi, ti in zip(x, t, strict=True)])


def burgers_at(x, t, nu, n_quad=2001):
    """`exact_burgers` for arrays of points with t > 0."""
    half_width = np.sqrt(4 * t * (1 / np.pi + 40 * nu))
    eta = x[:, None] + half_width[:, None] * np.linspace(-1, 1, n_quad)[None, :]
    log_w = -np.cos(np.pi * eta) / (2 * np.pi * nu) - (x[:, None] - eta) ** 2 / (4 * nu * t[:, None])
    w = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    return -(np.sin(np.pi * eta) * w).sum(axis=1) / w.sum(axis=1)


def exact_solution_fit(x, t, u_obs, lo=3e-4, hi=5e-2):
    """Least-squares nu using the exact solution: a search over log(nu) on a grid that zooms in five times."""
    a, b = np.log(lo), np.log(hi)
    for _ in range(5):
        grid = np.linspace(a, b, 25)
        errors = [np.sum((burgers_at(x, t, np.exp(g)) - u_obs) ** 2) for g in grid]
        i = int(np.argmin(errors))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    return float(np.exp(grid[i]))


def noisy_observations(sigma, seed):
    """The 200 observations plus Gaussian noise. Seeds torch, so the PINN and the exact fit see the same data."""
    torch.manual_seed(seed)
    x, t, u = observations()
    return x, t, u + sigma * torch.randn(len(u)).numpy()


class PINN(nn.Module):
    def __init__(self, width=100, depth=4):
        super().__init__()
        sizes = [2] + [width] * depth
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.Linear(a, b), nn.Tanh()]
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


def recover_nu(sigma, seed, adam_steps, lr_step, lbfgs_iters, device):
    """Train one PINN on observations with noise level `sigma`; return nu after Adam and after L-BFGS."""
    x_np, t_np, u_noisy = noisy_observations(sigma, seed)

    def col(a):
        return torch.as_tensor(a, dtype=torch.float32).reshape(-1, 1).to(device)

    def uniform(n, lo, hi):
        return torch.empty(n, 1).uniform_(lo, hi)

    x_obs, t_obs, u_obs = col(x_np), col(t_np), col(u_noisy)

    x_f = torch.cat([uniform(8000, -1, 1), uniform(2000, -0.15, 0.15)]).to(device).requires_grad_(True)
    t_f = torch.cat([uniform(8000, 0, 1), uniform(2000, 0.6, 1.0)]).to(device).requires_grad_(True)
    x_ic = uniform(100, -1, 1).to(device)
    t_ic, u_ic = torch.zeros_like(x_ic), -torch.sin(np.pi * x_ic)
    x_bc = torch.cat([-torch.ones(100, 1), torch.ones(100, 1)]).to(device)
    t_bc = uniform(200, 0, 1).to(device)

    model = PINN().to(device)
    log_nu = nn.Parameter(torch.tensor([np.log(NU_INIT)], dtype=torch.float32, device=device))
    params = [*model.parameters(), log_nu]

    def loss_fn():
        u = model(x_f, t_f)
        u_x, u_t = torch.autograd.grad(u.sum(), (x_f, t_f), create_graph=True)
        u_xx = torch.autograd.grad(u_x.sum(), x_f, create_graph=True)[0]
        pde = (u_t + u * u_x - torch.exp(log_nu) * u_xx).pow(2).mean()
        data = (model(x_obs, t_obs) - u_obs).pow(2).mean()
        ic = (model(x_ic, t_ic) - u_ic).pow(2).mean()
        bc = model(x_bc, t_bc).pow(2).mean()
        return pde + 50 * data + 10 * ic + 10 * bc

    adam = torch.optim.Adam(params, lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(adam, step_size=lr_step, gamma=0.5)
    for _ in range(adam_steps):
        adam.zero_grad()
        loss_fn().backward()
        adam.step()
        sched.step()
    nu_adam = torch.exp(log_nu).item()

    lbfgs = torch.optim.LBFGS(
        params, lr=1.0, max_iter=lbfgs_iters, max_eval=lbfgs_iters, history_size=100, line_search_fn="strong_wolfe"
    )

    def closure():
        lbfgs.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    lbfgs.step(closure)
    return nu_adam, torch.exp(log_nu).item()


def baseline_nu():
    """Classical baseline: fit A sin(pi x) exp(-k t) (pure linear diffusion) to the clean observations."""
    x, t, u = observations()
    (_, k), _ = curve_fit(lambda xt, a, k: a * np.sin(np.pi * xt[0]) * np.exp(-k * xt[1]), (x, t), u, p0=[-1.0, 0.05])
    return k / np.pi**2


def error_pct(nu):
    return abs(nu - NU_TRUE) / NU_TRUE * 100


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.10])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--adam_steps", type=int, default=8000)
    p.add_argument("--lr_step", type=int, default=3000)
    p.add_argument("--lbfgs_iters", type=int, default=3000)
    p.add_argument(
        "--out",
        help="results file; finished runs in it are skipped "
        "(default rerun_track_a.json, or smoke_test.json with --smoke_test)",
    )
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args(argv)
    if args.smoke_test:
        args.noise, args.seeds, args.adam_steps, args.lbfgs_iters = [0.0], [0], 3, 2
    if args.out is None:
        args.out = "smoke_test.json" if args.smoke_test else "rerun_track_a.json"
    return args


def main(argv=None):
    args = parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    recipe = {"adam_steps": args.adam_steps, "lr_step": args.lr_step, "lbfgs_iters": args.lbfgs_iters}
    results = {"nu_true": NU_TRUE, "recipe": recipe, "runs": []}
    if os.path.exists(args.out):
        with open(args.out) as f:
            saved = json.load(f)
        if saved["recipe"] != recipe:
            raise SystemExit(f"{args.out} was made with a different recipe: {saved['recipe']}")
        results = saved
    results["baseline_nu"] = baseline_nu()
    results["baseline_error_pct"] = error_pct(results["baseline_nu"])

    done = {(r["sigma"], r["seed"]) for r in results["runs"]}
    for sigma in args.noise:
        for seed in args.seeds:
            if (sigma, seed) in done:
                continue
            start = time.time()
            nu_adam, nu = recover_nu(sigma, seed, args.adam_steps, args.lr_step, args.lbfgs_iters, device)
            err = error_pct(nu)
            results["runs"].append({"sigma": sigma, "seed": seed, "nu_adam": nu_adam, "nu": nu, "error_pct": err})
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
            secs = time.time() - start
            print(f"sigma={sigma:.2f} seed={seed} nu={nu:.6f} error={err:.2f}% ({secs:.0f}s)", flush=True)

    results["runs"].sort(key=lambda r: (r["sigma"], r["seed"]))
    for r in results["runs"]:
        if "exact_fit_nu" not in r:
            r["exact_fit_nu"] = exact_solution_fit(*noisy_observations(r["sigma"], r["seed"]))
            r["exact_fit_error_pct"] = error_pct(r["exact_fit_nu"])
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    def cell(errs):
        return f"{np.mean(errs):.2f}% ({min(errs):.2f}-{max(errs):.2f}%)"

    print(f"\ntrue nu {NU_TRUE:.6f}; linear-diffusion baseline error {results['baseline_error_pct']:.0f}%")
    print("mean error (range over seeds):\n")
    print("| noise | seeds | PINN | exact-solution fit |\n| ---: | ---: | ---: | ---: |")
    for sigma in sorted({r["sigma"] for r in results["runs"]}):
        runs = [r for r in results["runs"] if r["sigma"] == sigma]
        pinn, exact = (cell([r[k] for r in runs]) for k in ("error_pct", "exact_fit_error_pct"))
        print(f"| {sigma:.2f} | {len(runs)} | {pinn} | {exact} |")


if __name__ == "__main__":
    main()
