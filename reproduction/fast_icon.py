"""Faster wrapper around the authors' scheduling solver (EnergyCost/ICON.py::Gurobi_ICON.solve_model).

The Gurobi model and the solve are unchanged. Only the Python work around each solve is vectorised:
  * objective: the original builds a quicksum expression term by term at every call
    (coef[f,m,t] = sum(price[t:t+D_f]) * P_f * q/60). Here a sparse matrix A (n_vars x N) is
    precomputed once and the coefficients are pushed with one Model.setAttr("Obj", ...) call.
  * solution: the original reads var.X one by one and rebuilds the power profile with Python loops.
    Here X is read with one getAttr call and the profile is A.T @ X (same definition).
Used with  python run_energy.py ... --impl fast
"""
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB


def _prepare(self):
    q = self.q
    N = 1440 // q
    keys = list(self.x.keys())
    rows, cols, vals = [], [], []
    for r, (f, m, t) in enumerate(keys):
        for k in range(t, min(t + self.D[f], N)):
            rows.append(r); cols.append(k); vals.append(self.P[f] * q / 60)
    self._keys = keys
    self._vars = [self.x[k] for k in keys]
    self._A = sp.csr_matrix((vals, (rows, cols)), shape=(len(keys), N))
    self._prepared_for = self.model


def fast_solve_model(self, price, timelimit=None):
    if self.warmstart:  # never used by SGD_SPO_generic (it forces warmstart=False); keep original path
        return self._orig_solve_model(price, timelimit=timelimit)
    if getattr(self, "_prepared_for", None) is not self.model:
        _prepare(self)
    M = self.model
    if self.reset:
        M.reset()
    price = np.asarray(price, dtype=np.float64)
    M.setAttr("Obj", self._vars, (self._A @ price).tolist())
    M.ModelSense = GRB.MINIMIZE
    if timelimit:
        M.setParam("TimeLimit", timelimit)
    M.setParam("Method", self.method)
    M.optimize()
    N = 1440 // self.q
    if M.status in [GRB.Status.OPTIMAL, 9] and M.SolCount > 0:
        X = np.asarray(M.getAttr("X", self._vars))
        return self._A.T @ X, M.Runtime
    if M.status not in [GRB.Status.OPTIMAL, 9]:
        print("Optimization ended with status %d" % M.status)
    return np.zeros(N), M.Runtime


def patch(module):
    cls = module.Gurobi_ICON
    if not hasattr(cls, "_orig_solve_model"):
        cls._orig_solve_model = cls.solve_model
        cls.solve_model = fast_solve_model
