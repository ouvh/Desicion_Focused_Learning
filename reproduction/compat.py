"""
Compatibility layer that lets the ORIGINAL code of
"Smart Predict-and-Optimize for Hard Combinatorial Optimization Problems" (Mandi et al., AAAI 2020)
run on a modern Python stack, WITHOUT editing the authors' source files.

Everything here is a monkey-patch applied at import time. Each patch is documented
because it matters for reproducibility:

1. sys.path        : the repo relies on relative imports from the repo root, QPTL/ and EnergyCost/.
2. sklearn shim    : KnapsackSolving.py imports `sklearn.metrics.scorer._BaseScorer` (removed in
                     sklearn >= 0.24). It is never used, so a dummy module is injected.
3. exact knapsack  : in the released KnapsackSolving.py the line creating BINARY variables is
                     commented out, so `solveKnapsackProblem` ("full"/exact solver) actually solves
                     the LP relaxation and truncates fractional values with int(). The paper says
                     SPO-full and the test regret use the exact discrete problem. With
                     KNAPSACK_SOLVER="exact" (default) we restore a true 0-1 MIP. With
                     KNAPSACK_SOLVER="released" the released behaviour is kept.
4. skip train eval : SPO_dp_lr / Pytorch_regression evaluate the regret on the full TRAINING set
                     (552 knapsacks) every 20 sub-epochs. That number is logged but never used in
                     any figure of the paper. Skipping it only saves time and does not change
                     training (it runs under torch.no_grad()). Can be disabled.
5. compact ICON    : the free pip Gurobi licence limits models to 2000 variables. The original
                     scheduling model creates x[f,m,t] for all t and then forces infeasible starts to
                     0 with equality constraints. We build the *same* model but only create variables
                     for feasible start times t in [E_f, L_f - D_f]. This is mathematically identical
                     (the removed variables are fixed to 0) and is what Gurobi presolve does anyway.
"""
import os
import sys
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in [REPO, os.path.join(REPO, "QPTL"), os.path.join(REPO, "EnergyCost")]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ---------------------------------------------------------------- 2. sklearn shim
if "sklearn.metrics.scorer" not in sys.modules:
    shim = types.ModuleType("sklearn.metrics.scorer")
    class _BaseScorer:  # noqa: N801 - mimic original name
        pass
    shim._BaseScorer = _BaseScorer
    sys.modules["sklearn.metrics.scorer"] = shim

import numpy as np  # noqa: E402
import gurobipy as gp  # noqa: E402
from gurobipy import GRB  # noqa: E402

KNAPSACK_SOLVER = os.environ.get("KNAPSACK_SOLVER", "exact")
SKIP_TRAIN_EVAL = os.environ.get("SKIP_TRAIN_EVAL", "1") == "1"

import KnapsackSolving  # noqa: E402
import sgd_learner  # noqa: E402

_ENV = gp.Env(empty=True)
_ENV.setParam("OutputFlag", 0)
_ENV.start()


# ---------------------------------------------------------------- 3. exact knapsack
def solveKnapsackProblemExact(profits, weights, capacity, warmstart=None, time_limit=None, use_dp=True):
    profits = [float(v) for v in profits]
    n = len(profits)
    m = gp.Model(env=_ENV)
    x = m.addVars(n, vtype=GRB.BINARY, name="x")
    if warmstart is not None:
        for i in range(n):
            x[i].Start = float(round(warmstart[i]))
    m.setObjective(gp.quicksum(x[i] * profits[i] for i in range(n)), GRB.MAXIMIZE)
    for w in weights:
        for c in capacity:
            m.addConstr(gp.quicksum(x[i] * float(w[i]) for i in range(n)) <= c)
    m.optimize()
    if m.status == GRB.OPTIMAL:
        sol = [int(round(x[i].X)) for i in range(n)]
        return {"runtime": m.Runtime, "objective": m.objVal, "assignments": sol}
    print("Knapsack MIP did not solve to optimality, status", m.status)
    return {"runtime": m.Runtime, "objective": 0, "assignments": [0] * n}


if KNAPSACK_SOLVER == "exact":
    KnapsackSolving.solveKnapsackProblem = solveKnapsackProblemExact
    sgd_learner.solveKnapsackProblem = solveKnapsackProblemExact

import SPO_dp_lr  # noqa: E402  (imports sgd_learner via *, so patch its own globals too)
if KNAPSACK_SOLVER == "exact":
    SPO_dp_lr.solveKnapsackProblem = solveKnapsackProblemExact

# ---------------------------------------------------------------- 4. skip train eval
_orig_test_fwd = sgd_learner.test_fwd
TRAIN_ROWS_THRESHOLD = 20000  # train = 552*48 = 26496 rows; val = 2880; test = 8496


def _test_fwd_skip_train(model, criterion, trch_X, trch_y, *args, **kwargs):
    if trch_X.shape[0] > TRAIN_ROWS_THRESHOLD:
        return {"loss": float("nan"), "regret_full": float("nan"), "accuracy": float("nan"),
                "tn": 0, "fp": 0, "fn": 0, "tp": 0, "runtime": 0.0,
                "nonzero_regrsm": 0, "nonzero_regrfl": 0}
    return _orig_test_fwd(model, criterion, trch_X, trch_y, *args, **kwargs)


if SKIP_TRAIN_EVAL:
    SPO_dp_lr.test_fwd = _test_fwd_skip_train


# ---------------------------------------------------------------- 5. compact ICON model
def compact_make_model(self):
    """Same model as EnergyCost/ICON.py::Gurobi_ICON.make_model, but variables only for
    feasible start times (start in [E_f, L_f - D_f]); see module docstring."""
    Machines = range(self.nbMachines)
    Tasks = range(self.nbTasks)
    Resources = range(self.nbResources)
    MC, U, D, E, L = self.MC, self.U, self.D, self.E, self.L
    N = 1440 // self.q
    M = gp.Model("icon", env=_ENV)
    if self.verbose:
        M.setParam("OutputFlag", 1)
    vtype = GRB.CONTINUOUS if self.relax else GRB.BINARY
    idx = [(f, m, t) for f in Tasks for m in Machines for t in range(E[f], L[f] - D[f] + 1)]
    x = M.addVars(idx, lb=0.0, ub=1.0, vtype=vtype, name="x")
    # each task starts exactly once
    M.addConstrs((x.sum(f, "*", "*") == 1 for f in Tasks))
    # capacity
    for r in Resources:
        for m in Machines:
            for t in range(N):
                expr = gp.quicksum(x[(f, m, t1)] * U[f][r] for f in Tasks
                                   for t1 in range(max(0, t - D[f] + 1), t + 1) if (f, m, t1) in x)
                if expr.size() > 0:
                    M.addConstr(expr <= MC[m][r])
    if self.presolve:
        M = M.presolve()
    else:
        M.update()
    self.model = M
    self.x = dict()
    for var in M.getVars():
        name = var.VarName
        if name.startswith("x["):
            (f, m, t) = map(int, name[2:-1].split(","))
            self.x[(f, m, t)] = var


def patch_icon(module):
    module.Gurobi_ICON.make_model = compact_make_model


import ICON as _icon_mod  # noqa: E402  (EnergyCost/ICON.py, imported as top-level 'ICON')
patch_icon(_icon_mod)
try:
    import EnergyCost.ICON as _icon_pkg  # imported by sgd_learner as a package path
    patch_icon(_icon_pkg)
except Exception:  # pragma: no cover
    pass


# ---------------------------------------------------------------- 6. legacy autograd (QPTL)
def patch_qpth(use_icon_copy=False):
    """qpthlocal.qp.QPFunction is a *legacy* torch.autograd.Function (non-static forward/backward,
    instantiated per call). PyTorch >= 1.5 refuses to call those. We keep the authors' forward and
    backward code unchanged and only route the call through a new-style Function."""
    import torch
    if use_icon_copy:  # QPTL_ICON/ ships its own (slightly different) copy of qpthlocal
        sys.path.insert(0, os.path.join(REPO, "QPTL_ICON"))
    import qpthlocal.qp as qp

    def save_for_backward(self, *tensors):
        self._saved = tensors

    def _call(self, *inputs):
        legacy = self

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args):
                return legacy.forward(*args)

            @staticmethod
            def backward(ctx, *grads):
                return tuple(legacy.backward(*grads))

        return _Fn.apply(*inputs)

    # removed batched-LU API used by qpthlocal/solvers/pdipm/batch.py (torch <= 1.1)
    def _btrifact(self, pivot=True):
        return tuple(torch.linalg.lu_factor(self, pivot=pivot))

    def _btrisolve(self, LU, piv):
        if self.dim() == LU.dim() - 1:  # batch of vectors
            return torch.lu_solve(self.unsqueeze(-1), LU, piv).squeeze(-1)
        return torch.lu_solve(self, LU, piv)

    def _btriunpack(LU, piv, unpack_data=True, unpack_pivots=True):
        return torch.lu_unpack(LU, piv.int(), unpack_data=unpack_data, unpack_pivots=unpack_pivots)

    torch.Tensor.btrifact = _btrifact
    torch.Tensor.btrisolve = _btrisolve
    torch.btriunpack = _btriunpack

    # factor_kkt indexes with a uint8 mask (`torch.eye(..).byte()`); modern torch needs bool masks.
    # Only inside that function, make .byte() return a bool tensor.
    from qpthlocal.solvers.pdipm import batch as pdipm_b
    if not getattr(pdipm_b.factor_kkt, "_patched", False):
        _orig_factor = pdipm_b.factor_kkt

        def _factor_kkt(*a, **k):
            orig_byte = torch.Tensor.byte
            torch.Tensor.byte = torch.Tensor.bool
            try:
                return _orig_factor(*a, **k)
            finally:
                torch.Tensor.byte = orig_byte

        _factor_kkt._patched = True
        pdipm_b.factor_kkt = _factor_kkt

    qp.QPFunction.save_for_backward = save_for_backward
    qp.QPFunction.saved_tensors = property(lambda self: self._saved)
    qp.QPFunction.__call__ = _call
    return qp


# ---------------------------------------------------------------- data helpers
def load_knapsack_data(kind):
    """Exactly the data loading of experiments/Knapsack/knapsack_exps.py."""
    from get_energy import get_energy
    if kind == "weighted":
        data = np.load(os.path.join(REPO, "Data.npz"))
        X_tr, y_tr = data["X_1gtrain"], data["y_train"]
        X_te, y_te = data["X_1gtest"], data["y_test"]
        weights = np.array([data["weights"].tolist()])
    else:
        X_tr, y_tr, X_te, y_te = get_energy(os.path.join(REPO, "prices2013.dat"))
        weights = np.array([[1 for _ in range(48)]])
    X_val, y_val = X_te[0:2880, :], y_te[0:2880]
    X_te, y_te = X_te[2880:, :], y_te[2880:]
    return X_tr, y_tr, X_val, y_val, X_te, y_te, weights
