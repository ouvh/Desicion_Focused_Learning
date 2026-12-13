"""Fast, exact knapsack oracles and training loops.

Same algorithms and protocol as the authors' SPO_dp_lr.py (SGD_SPO_dp_lr, Pytorch_regression),
but the knapsack is solved by specialised vectorised algorithms instead of building a Gurobi model
per call, and evaluation solves all days of a split in one batched call.

Oracles (all exact for the problem they solve, batched over days):
  * relaxation (SPO-relax, LP)  : Dantzig's greedy - sort by value/weight, fill, last item fractional.
  * 0-1 problem (SPO-full, MIP) : dynamic programming over integer capacities (weights are integers).
Items with non-positive value are never selected (as in the LP/MIP optimum, x >= 0).

The training loops consume the random number generators in the same order as the authors' code
(torch init of nn.Linear, then random.shuffle once per epoch), so with the same seed they follow
the same trajectory; check_fast.py verifies this.
"""
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing
from torch import nn


# ----------------------------------------------------------------------------- oracles
try:
    from numba import njit
except ImportError:  # pragma: no cover - pure numpy fallback below
    njit = None

if njit is not None:
    @njit(cache=True)
    def _relax_nb(V, w, C):
        B, n = V.shape
        X = np.zeros((B, n))
        for b in range(B):
            order = np.argsort(-(V[b] / w), kind="mergesort")
            cap = C
            for k in range(n):
                i = order[k]
                if V[b, i] <= 0 or cap <= 0:
                    break
                f = min(1.0, cap / w[i])
                X[b, i] = f
                cap -= f * w[i]
        return X

    @njit(cache=True)
    def _exact_nb(V, w, C):
        B, n = V.shape
        X = np.zeros((B, n))
        dp = np.zeros(C + 1)
        take = np.zeros((n, C + 1), dtype=np.bool_)
        for b in range(B):
            dp[:] = 0.0
            take[:, :] = False
            for i in range(n):
                wi = w[i]
                v = V[b, i]
                if wi > C or v <= 0:
                    continue
                for c in range(C, wi - 1, -1):  # descending: each item used at most once
                    cand = dp[c - wi] + v
                    if cand > dp[c] + 1e-12:
                        dp[c] = cand
                        take[i, c] = True
            c = C
            for i in range(n - 1, -1, -1):
                if take[i, c]:
                    X[b, i] = 1.0
                    c -= w[i]
        return X


def knapsack_relax(V, w, C):
    V = np.ascontiguousarray(np.atleast_2d(V), dtype=np.float64)
    if njit is not None:
        return _relax_nb(V, np.asarray(w, dtype=np.float64), float(C))
    return _knapsack_relax_np(V, w, C)


def knapsack_exact(V, w, C):
    V = np.ascontiguousarray(np.atleast_2d(V), dtype=np.float64)
    if njit is not None:
        return _exact_nb(V, np.asarray(w).astype(np.int64), int(C))
    return _knapsack_exact_np(V, w, C)


def _knapsack_relax_np(V, w, C):
    """LP relaxation, batched. V: (B, n) values, w: (n,) weights, C: capacity. Returns (B, n) in [0, 1]."""
    V = np.atleast_2d(np.asarray(V, dtype=np.float64))
    w = np.asarray(w, dtype=np.float64)
    B, n = V.shape
    order = np.argsort(-(V / w), axis=1, kind="stable")
    Vs = np.take_along_axis(V, order, axis=1)
    ws = w[order]
    pos = Vs > 0
    ws_pos = np.where(pos, ws, 0.0)
    cum_before = np.cumsum(ws_pos, axis=1) - ws_pos
    frac = np.clip((C - cum_before) / ws, 0.0, 1.0) * pos
    X = np.zeros_like(V)
    np.put_along_axis(X, order, frac, axis=1)
    return X


def _knapsack_exact_np(V, w, C):
    """0-1 knapsack, batched dynamic programming. w must be positive integers. Returns (B, n) in {0, 1}."""
    V = np.atleast_2d(np.asarray(V, dtype=np.float64))
    w = np.asarray(w).astype(np.int64)
    C = int(C)
    B, n = V.shape
    dp = np.zeros((B, C + 1))
    take = np.zeros((n, B, C + 1), dtype=bool)
    for i in range(n):
        wi = w[i]
        if wi > C:
            continue
        cand = dp[:, : C + 1 - wi] + V[:, i:i + 1]
        better = cand > dp[:, wi:] + 1e-12
        take[i, :, wi:] = better
        dp[:, wi:] = np.where(better, cand, dp[:, wi:])
    X = np.zeros((B, n))
    cap = np.full(B, C)
    rows = np.arange(B)
    for i in range(n - 1, -1, -1):
        t = take[i, rows, cap]
        X[t, i] = 1.0
        cap = cap - t * w[i]
    return X


def oracle(V, w, C, relax):
    return knapsack_relax(V, w, C) if relax else knapsack_exact(V, w, C)


# ----------------------------------------------------------------------------- training loops
class _Split:
    def __init__(self, X, y, scaler, n_items):
        self.X = torch.from_numpy(scaler.transform(X[:, 1:])).float()
        self.y = torch.from_numpy(np.array([y]).T).float()
        self.Y = self.y.numpy().reshape(-1, n_items)  # (days, items), float32 as in the original


def _evaluate(model, split, w, C, relax, sol_true, n_items):
    """Same quantities as sgd_learner.test_fwd: MSE loss, MEDIAN regret, accuracy, solver time."""
    model.eval()
    with torch.no_grad():
        P = model(split.X)
        loss = nn.MSELoss()(P, split.y).item()
    model.train()
    Vp = P.numpy().reshape(-1, n_items)
    t = time.perf_counter()
    sol = oracle(Vp, w, C, relax)
    rt = time.perf_counter() - t
    regret = np.sum(split.Y * (sol_true - sol), axis=1)
    acc = None if relax else float(np.mean(sol_true == sol))
    return {"loss": loss, "regret_full": float(np.median(regret)), "accuracy": acc, "runtime": rt}


class FastKnapsackLearner:
    """method = 'spo' (SGD_SPO_dp_lr) or 'mse' (Pytorch_regression, full batch)."""

    def __init__(self, method, capacity, weights, epochs, optimizer, relax=False, validation_relax=False,
                 n_items=48, eval_every=20, **hyperparam):
        self.method, self.C, self.w = method, int(capacity), np.asarray(weights).ravel()
        self.epochs, self.optimizer, self.hp = epochs, optimizer, hyperparam
        self.relax, self.validation_relax = relax, validation_relax
        self.n_items, self.eval_every = n_items, eval_every
        self.time = 0.0

    def _solve(self, V, relax):
        t = time.perf_counter()
        X = oracle(V, self.w, self.C, relax)
        self.time += time.perf_counter() - t
        return X

    def fit(self, X_tr, y_tr, X_val, y_val, X_te, y_te):
        n = self.n_items
        scaler = preprocessing.StandardScaler().fit(X_tr[:, 1:])
        tr, va, te = _Split(X_tr, y_tr, scaler, n), _Split(X_val, y_val, scaler, n), _Split(X_te, y_te, scaler, n)
        # True solutions: solved ONCE per split with the original Gurobi oracle (sgd_learner.get_kn_indicators),
        # exactly as the authors do. True prices contain ties (equal prices in a day), and the chosen optimal
        # solution enters the SPO gradient, so keeping Gurobi's tie-breaking keeps the authors' trajectory.
        import sgd_learner
        W2 = self.w[None, :]

        def true_sols(Y, relax, count_time):
            out = [sgd_learner.get_kn_indicators(v, [self.C], weights=W2, relaxation=relax) for v in Y]
            if count_time:
                self.time += sum(t for _, t in out)
            return np.array([s for s, _ in out], dtype=np.float64)

        spo = self.method == "spo"
        sol_tr = true_sols(tr.Y, self.relax if spo else False, spo)
        sol_va = true_sols(va.Y, self.validation_relax, True)
        sol_te = true_sols(te.Y, False, False)

        model = nn.Linear(tr.X.shape[1], 1)  # same init call as sgd_learner.LinearRegression
        opt = self.optimizer(model.parameters(), **self.hp)
        crit = nn.MSELoss()
        days = list(range(tr.Y.shape[0]))
        rows, sub = [], 0

        def log(sub):
            dv = _evaluate(model, va, self.w, self.C, self.validation_relax, sol_va, n)
            dt = _evaluate(model, te, self.w, self.C, False, sol_te, n)
            self.time += dv["runtime"]
            rows.append({"validation_loss": dv["loss"], "validation_regret_full": dv["regret_full"],
                         "validation_accuracy": dv["accuracy"], "test_loss": dt["loss"],
                         "test_regret_full": dt["regret_full"], "test_accuracy": dt["accuracy"],
                         "subepoch": sub, "time": self.time})

        for epoch in range(self.epochs):
            random.shuffle(days)
            if self.method == "mse":
                loss = crit(model(tr.X), tr.y)
                opt.zero_grad(); loss.backward(); opt.step()
                sub += 1
                log(sub)
                continue
            for cnt, d in enumerate(days, start=1):
                Xd = tr.X[d * n:(d + 1) * n]
                model.eval()
                with torch.no_grad():
                    v_pred = model(Xd).numpy().T[0]
                model.train()
                v_true = tr.Y[d]
                sol_spo = self._solve(2 * v_pred - v_true, self.relax)[0]
                grad = sol_spo - sol_tr[d]
                out = model(Xd)
                opt.zero_grad()
                out.backward(gradient=torch.from_numpy(np.array([grad]).T).float())
                opt.step()
                sub += 1
                if cnt % self.eval_every == 0:
                    log(sub)
        return pd.DataFrame(rows)
