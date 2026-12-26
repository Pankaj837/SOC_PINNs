"""Check the analytical reference solutions that the notebooks score their PINNs against.

The functions are read straight out of the notebooks and scripts (no copies to drift out of sync) and run on CPU
with NumPy only, so these tests need neither torch nor a GPU.
"""

import argparse
import ast
import json
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NU = 0.01 / np.pi

BURGERS_NOTEBOOKS = [
    "Week4/PINNS_Week4.ipynb",
    "Week5/PINNs_Week5.ipynb",
    "Week7&8/PINNs_Week7_Progress.ipynb",
    "Week7&8/PINNs_Week8_Final.ipynb",
]
RERUN_SCRIPT = "Week7&8/rerun_track_a.py"

# Minimal NumPy stand-in for the few torch calls used by the Week 2 reference solution.
TORCH_SHIM = types.SimpleNamespace(sqrt=np.sqrt, tensor=np.asarray, exp=np.exp, cos=np.cos, sin=np.sin)


def code_blocks(path: str) -> list[str]:
    """The code cells of a notebook, or the whole text of a .py file."""
    text = (ROOT / path).read_text(encoding="utf-8")
    if path.endswith(".py"):
        return [text]
    return ["".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "code"]


def function_source(path: str, name: str) -> str:
    """Return the source of the top-level function `name` defined in a notebook or script."""
    for src in code_blocks(path):
        if f"def {name}(" not in src:
            continue
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(src, node)
    raise LookupError(f"{name} not found in {path}")


def load_function(path: str, name: str, **namespace):
    ns = {"np": np, "nu_true": NU, "NU_TRUE": NU, **namespace}
    exec(function_source(path, name), ns)
    return ns[name]


# ---------------------------------------------------------------- Burgers (Weeks 4, 5, 7, 8)


@pytest.fixture(scope="module", params=[*BURGERS_NOTEBOOKS, RERUN_SCRIPT])
def exact_burgers(request):
    return load_function(request.param, "exact_burgers")


def test_all_notebooks_share_one_burgers_reference():
    sources = {function_source(nb, "exact_burgers").replace("nu=nu_true", "nu=0.01/np.pi") for nb in BURGERS_NOTEBOOKS}
    assert len(sources) == 1


def test_rerun_script_uses_the_notebook_observation_points():
    exact = load_function(RERUN_SCRIPT, "exact_burgers")
    x, t, u = load_function(RERUN_SCRIPT, "observations", exact_burgers=exact)()
    np.random.seed(42)  # the draw order of the Week 8 notebook
    x_gen, t_gen = np.random.uniform(-1, 1, 140), np.random.uniform(0, 1, 140)
    x_shock, t_shock = np.random.uniform(-0.15, 0.15, 60), np.random.uniform(0.6, 1.0, 60)
    assert np.array_equal(x, np.concatenate([x_gen, x_shock]))
    assert np.array_equal(t, np.concatenate([t_gen, t_shock]))
    assert u.shape == (200,) and np.abs(u).max() <= 1.0


def test_exact_solution_fit_recovers_the_viscosity_from_clean_data():
    exact = load_function(RERUN_SCRIPT, "exact_burgers")
    x, t, u = load_function(RERUN_SCRIPT, "observations", exact_burgers=exact)()
    burgers_at = load_function(RERUN_SCRIPT, "burgers_at")
    assert np.abs(burgers_at(x, t, NU) - u).max() < 1e-9  # the vectorised version agrees with the scalar one
    nu = load_function(RERUN_SCRIPT, "exact_solution_fit", burgers_at=burgers_at)(x, t, u)
    assert nu == pytest.approx(NU, rel=1e-3)


def test_rerun_smoke_test_keeps_away_from_the_saved_results():
    # Run from Week7&8/, the smoke test used to open rerun_track_a.json and stop on the recipe check.
    parse_args = load_function(RERUN_SCRIPT, "parse_args", argparse=argparse)
    assert parse_args([]).out == "rerun_track_a.json"
    assert parse_args(["--smoke_test"]).out == "smoke_test.json"
    assert parse_args(["--smoke_test", "--out", "s.json"]).out == "s.json"


def test_burgers_initial_condition(exact_burgers):
    for x in np.linspace(-1, 1, 11):
        assert exact_burgers(x, 0.0) == pytest.approx(-np.sin(np.pi * x), abs=1e-12)
    # Continuity at t -> 0+ (the integral branch, not the t == 0 shortcut).
    assert exact_burgers(0.5, 1e-6) == pytest.approx(-1.0, abs=1e-3)


@pytest.mark.parametrize("t", [0.05, 0.3, 0.65, 1.0])
def test_burgers_boundary_values_are_zero(exact_burgers, t):
    # The original [-1, 1]-truncated quadrature gave |u(+-1, 1)| ~ 0.098 here.
    assert abs(exact_burgers(-1.0, t)) < 1e-10
    assert abs(exact_burgers(1.0, t)) < 1e-10


def test_burgers_is_odd_in_x(exact_burgers):
    for x, t in [(0.2, 0.1), (0.7, 0.5), (0.05, 0.9)]:
        assert exact_burgers(-x, t) == pytest.approx(-exact_burgers(x, t), abs=1e-12)


@pytest.mark.parametrize("x, t", [(0.5, 0.3), (-0.3, 0.7), (0.9, 0.9), (0.2078, 0.1717)])
def test_burgers_satisfies_pde(exact_burgers, x, t):
    # (0.2078, 0.1717) is a point where the original scipy.quad version returned -0.47 instead of -0.90.
    h = 1e-4
    u = exact_burgers(x, t)
    u_t = (exact_burgers(x, t + h) - exact_burgers(x, t - h)) / (2 * h)
    u_x = (exact_burgers(x + h, t) - exact_burgers(x - h, t)) / (2 * h)
    u_xx = (exact_burgers(x + h, t) - 2 * u + exact_burgers(x - h, t)) / h**2
    assert abs(u_t + u * u_x - NU * u_xx) < 1e-5


@pytest.mark.parametrize("x, t", [(0.01, 1.0), (-0.4, 0.5), (0.95, 0.2)])
def test_burgers_quadrature_is_converged(exact_burgers, x, t):
    assert exact_burgers(x, t) == pytest.approx(exact_burgers(x, t, n_quad=40001), abs=1e-10)


# ---------------------------------------------------------------- damped oscillator (Week 2)


@pytest.mark.parametrize("omega0", [1, 5, 20])
def test_oscillator_reference_solution(omega0):
    mu, m = 0.1, 1.0
    exact = load_function("Week2/PINNs_Week2.ipynb", "exact_solution", torch=TORCH_SHIM, mu=mu, m=m)
    h = 1e-5
    assert exact(0.0, omega0) == pytest.approx(1.0, abs=1e-12)
    assert (exact(h, omega0) - exact(-h, omega0)) / (2 * h) == pytest.approx(0.0, abs=1e-6)  # x'(0) = 0
    for t in [0.7, 3.3, 9.1]:
        x = exact(t, omega0)
        x_t = (exact(t + h, omega0) - exact(t - h, omega0)) / (2 * h)
        x_tt = (exact(t + h, omega0) - 2 * x + exact(t - h, omega0)) / h**2
        assert abs(m * x_tt + mu * x_t + omega0**2 * x) < 1e-3 * omega0**2
