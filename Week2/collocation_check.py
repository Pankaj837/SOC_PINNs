"""Why does the Week 2 network fail at omega0 = 5? Too few collocation points, or spectral bias?

Three runs with the notebook's network (1-64-64-1, tanh), loss and Adam settings:
  pinn 100    the notebook's recipe: 100 fixed collocation points on [0, 10]
  pinn 1000   the same, with 1000 points
  supervised  no ODE: fit the same network directly to the exact x(t)
"Dense residual" is the mean squared ODE residual on 20,001 points, most of which the training never saw.

    python Week2/collocation_check.py            # omega0 = 5, seeds 0-2, writes collocation_check.json
                                                 # (about 25 minutes on a laptop CPU)
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn

DELTA = 0.05


def exact(t, w0):
    w = math.sqrt(w0**2 - DELTA**2)
    return torch.exp(-DELTA * t) * (torch.cos(w * t) + DELTA / w * torch.sin(w * t))


def residual(net, t, w0):
    x = net(t)
    dx = torch.autograd.grad(x.sum(), t, create_graph=True)[0]
    ddx = torch.autograd.grad(dx.sum(), t, create_graph=True)[0]
    return ddx + 2 * DELTA * dx + w0**2 * x


def run(job):
    mode, w0, points, steps, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t = torch.linspace(0, 10, points).view(-1, 1).requires_grad_(True)
    t0 = torch.zeros(1, 1, requires_grad=True)
    for _ in range(steps):
        opt.zero_grad()
        if mode == "supervised":
            loss = (net(t) - exact(t.detach(), w0)).pow(2).mean()
        else:
            x0 = net(t0)
            v0 = torch.autograd.grad(x0.sum(), t0, create_graph=True)[0]
            loss = residual(net, t, w0).pow(2).mean() + 100 * ((x0 - 1) ** 2 + v0**2).sum()
        loss.backward()
        opt.step()
    dense = torch.linspace(0, 10, 20001).view(-1, 1).requires_grad_(True)
    r = residual(net, dense, w0).pow(2).mean().item()
    test = torch.linspace(0, 10, 300).view(-1, 1)
    with torch.no_grad():
        rms = (net(test) - exact(test, w0)).pow(2).mean().sqrt().item()
    return {"mode": mode, "omega0": w0, "points": points, "steps": steps, "seed": seed,
            "final_loss": loss.item(), "dense_residual": r, "rms_error": rms}


JOBS = [job for seed in range(3) for job in (("pinn", 5.0, 100, 40_000, seed), ("pinn", 5.0, 1000, 40_000, seed),
                                             ("supervised", 5.0, 300, 20_000, seed),
                                             ("supervised", 20.0, 300, 20_000, seed))]

if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for row in pool.map(run, JOBS):
            print("{mode:<10} omega0={omega0:<4g} points={points:<5} seed={seed} loss={final_loss:.2g} "
                  "dense residual={dense_residual:.2g} RMS error={rms_error:.4f}".format(**row), flush=True)
            rows.append(row)
    Path(__file__).with_suffix(".json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
