"""Checks that the fast implementation reproduces the original one.

  python check_fast.py oracles      # fast solvers vs Gurobi (LP relaxation and 0-1 MIP)
  python check_fast.py trajectory   # fast training loop vs the authors' loop, same seed
"""
import random
import sys
import time

import compat  # noqa: F401
import numpy as np
import torch
from torch import optim

from compat import load_knapsack_data, solveKnapsackProblemExact
from fast_knapsack import FastKnapsackLearner, knapsack_exact, knapsack_relax
from KnapsackSolving import solveKnapsackProblemRelaxation


def check_oracles():
    rng = np.random.default_rng(0)
    worst = 0.0
    n_diff_sol = 0
    total = 0
    t_g = t_f = 0.0
    for kind, caps in [("unweighted", range(5, 46, 5)), ("weighted", range(30, 211, 30))]:
        _, y_tr, _, _, _, _, W = load_knapsack_data(kind)
        w = W.ravel()
        Y = y_tr.reshape(-1, 48)
        for C in caps:
            # real days, SPO-style shifted values (2*pred - true, with negatives), random values
            days = Y[rng.choice(len(Y), 15, replace=False)]
            shifted = 2 * (days + rng.normal(0, days.std(), days.shape)) - days
            rand = rng.normal(0, 100, (10, 48))
            for V in np.vstack([days, shifted, rand]):
                for relax in (False, True):
                    t = time.perf_counter()
                    g = (solveKnapsackProblemRelaxation(V, W, [C]) if relax
                         else solveKnapsackProblemExact(V, W, [C]))
                    t_g += time.perf_counter() - t
                    xg = np.array(g["assignments"], dtype=float)
                    t = time.perf_counter()
                    xf = (knapsack_relax if relax else knapsack_exact)(V[None], w, C)[0]
                    t_f += time.perf_counter() - t
                    assert xf @ w <= C + 1e-9, "infeasible"
                    gap = abs(V @ xg - V @ xf) / max(1.0, abs(V @ xg))
                    worst = max(worst, gap)
                    n_diff_sol += int(not np.allclose(xg, xf, atol=1e-6))
                    total += 1
    print(f"{total} instances: max relative objective gap = {worst:.2e}, "
          f"different (but equally optimal) solutions = {n_diff_sol}")
    print(f"time per solve: Gurobi {1e3 * t_g / total:.2f} ms, fast {1e3 * t_f / total:.3f} ms")
    assert worst < 1e-6


def check_trajectory(kind="weighted", cap=60, method="spo_relax", epochs=1, seed=3):
    from hparams import spo_hp, MSE_HP
    from SPO_dp_lr import SGD_SPO_dp_lr, Pytorch_regression
    X_tr, y_tr, X_val, y_val, X_te, y_te, W = load_knapsack_data(kind)
    relax = method == "spo_relax"
    hp = dict(spo_hp(kind, cap, relax) if method != "mse" else MSE_HP[kind])
    opt = {"SGD": optim.SGD, "Adam": optim.Adam}[hp.pop("optimizer")]

    def seed_all():
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    seed_all(); t = time.time()
    if method == "mse":
        orig = Pytorch_regression(weights=W, epochs=epochs, optimizer=opt, capacity=[cap], store_result=True, **hp)
    else:
        orig = SGD_SPO_dp_lr(weights=W, epochs=epochs, optimizer=opt, capacity=[cap], use_relaxation=relax,
                             validation_relax=relax, store_result=True, **hp)
    a = orig.fit(X_tr, y_tr, X_val, y_val, X_te, y_te); ta = time.time() - t
    seed_all(); t = time.time()
    fast = FastKnapsackLearner("mse" if method == "mse" else "spo", cap, W, epochs, opt, relax=relax,
                               validation_relax=relax, **hp)
    b = fast.fit(X_tr, y_tr, X_val, y_val, X_te, y_te); tb = time.time() - t
    for col in ["test_regret_full", "validation_regret_full", "test_loss"]:
        d = np.max(np.abs(a[col].values - b[col].values) / np.maximum(1, np.abs(a[col].values)))
        print(f"  {kind} cap {cap} {method}: {col:24s} max rel. diff = {d:.1e}")
    print(f"  original {ta:.1f}s  fast {tb:.1f}s  -> x{ta / tb:.0f}")
    return a, b


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "oracles"
    if what == "icon":
        what = None
    if what is None:
        pass
    elif what == "oracles":
        check_oracles()
    else:
        for kind, cap in [("unweighted", 10), ("weighted", 60), ("weighted", 150)]:
            for m in ["mse", "spo_relax", "spo_full"]:
                check_trajectory(kind, cap, m, epochs=2 if m != "mse" else 20)


def check_icon(n_days=30):
    """fast_icon vs the original Gurobi_ICON.solve_model on the same models."""
    import ICON
    import fast_icon
    from get_energy import get_energy
    from run_energy import instance_file
    _, y, _, _ = get_energy(compat.os.path.join(compat.REPO, "prices2013.dat"))
    Y = y.reshape(-1, 48)
    rng = np.random.default_rng(0)
    days = np.vstack([Y[:n_days // 2], 2 * (Y[:n_days // 2] + rng.normal(0, 20, (n_days // 2, 48))) - Y[:n_days // 2]])
    fast_icon.patch(ICON)
    for inst in ["load1", "load2", "load6"]:
        param = ICON.data_reading(instance_file(inst))
        for relax, presolve in [(True, True), (False, False)]:
            s = ICON.Gurobi_ICON(relax=relax, reset=True, presolve=presolve, **param); s.make_model()
            t0 = time.perf_counter(); a = [ICON.Gurobi_ICON._orig_solve_model(s, d) for d in days]; ta = time.perf_counter() - t0
            t0 = time.perf_counter(); b = [s.solve_model(d) for d in days]; tb = time.perf_counter() - t0
            gap = max(abs(d @ pa - d @ pb) / max(1, abs(d @ pa)) for d, (pa, _), (pb, _) in zip(days, a, b))
            g = sum(r for _, r in b)
            print(f"  {inst} {'LP ' if relax else 'MIP'}: max rel. objective gap {gap:.1e} | per solve: original "
                  f"{1e3 * ta / len(days):.1f} ms, fast {1e3 * tb / len(days):.1f} ms (Gurobi itself {1e3 * g / len(days):.1f} ms)")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "icon":
    check_icon()
