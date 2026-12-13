"""Run ONE energy-cost-aware scheduling experiment (ICON 'easy' instances: load1/load2/load6)
with the authors' classes and save the learning curve in reproduction/results/.

Methods
  spo_relax / spo_full : EnergyCost/torch_SPO_updated.py::SGD_SPO_generic (authors' code)
  qptl                 : QPTL_ICON/qptl_model.py::qptl_ICON (authors' code; load1 only with the
                         size-limited Gurobi licence, the QP has tasks*machines*48 variables)
  mse                  : the repo contains no MSE-r class for scheduling, so it is re-implemented
                         here following SPO_dp_lr.Pytorch_regression (full-batch SGD, lr=0.1 as
                         logged in experiments/Results/Load*_reg_timelimit.csv), regret computed with
                         the authors' Gurobi_ICON solver.
Example:
    python run_energy.py --instance load1 --method spo_relax --seed 0 --epochs 10
"""
import argparse
import os
import random
import time
import zipfile

import compat  # noqa: F401
compat.patch_qpth(use_icon_copy=True)
import numpy as np
import pandas as pd
import torch
from torch import nn, optim

REPO = compat.REPO
OUT = os.path.join(os.path.dirname(__file__), "results")
DATA = os.path.join(os.path.dirname(__file__), "icon_data")

# hyper-parameters recovered from the authors' logs (experiments/Results/Load*_*.csv)
SPO_HP = {  # *_SPO_timelimit.csv (used for Fig. 2/3) -> SGD lr 1e-5 for every instance
    "load1": {"lr": 1e-5}, "load2": {"lr": 1e-5}, "load6": {"lr": 1e-5}}
SPO_HP_FIG4 = {  # *_SPO_warmstart_corrected.csv, reset=True presolve=True warmstart=False, best val
    "load1": {"lr": 1e-5}, "load2": {"lr": 1e-4}, "load6": {"lr": 1e-5, "momentum": 0.1}}
QPTL_HP = {"load1": {"optimizer": optim.Adam, "lr": 0.01, "tau": 100000.0}}
MSE_HP = {"lr": 0.1}


def ensure_icon_data():
    """Extract EnergyCost/ICON_data.zip once. Safe when many processes start at the same time:
    each extracts into its own temporary folder, which is then renamed into place atomically."""
    marker = os.path.join(DATA, ".complete")
    if os.path.exists(marker):
        return
    import shutil
    import tempfile
    parent = os.path.dirname(DATA)
    if os.path.isdir(DATA):  # left half-extracted by an older version of this function: move it away
        try:
            os.rename(DATA, tempfile.mktemp(prefix="icon_data_broken_", dir=parent))
        except OSError:
            pass
    tmp = tempfile.mkdtemp(prefix="icon_data_tmp_", dir=parent)
    try:
        with zipfile.ZipFile(os.path.join(REPO, "EnergyCost", "ICON_data.zip")) as z:
            z.extractall(tmp)
        open(os.path.join(tmp, ".complete"), "w").close()
        try:
            os.rename(tmp, DATA)
        except OSError:  # another process finished first
            if not os.path.exists(marker):
                raise
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        for d in os.listdir(parent):
            if d.startswith("icon_data_broken_"):
                shutil.rmtree(os.path.join(parent, d), ignore_errors=True)


def instance_file(name):
    ensure_icon_data()
    return os.path.join(DATA, name, "day01.txt")


def regret_fn(V_true, sol_true, sol_pred):
    # minimisation: regret = cost(pred schedule) - cost(optimal schedule), both under true prices
    return float(np.sum(V_true * sol_pred) - np.sum(V_true * sol_true))


def run_mse(param, X_tr, y_tr, X_val, y_val, X_te, y_te, epochs, seed):
    from sklearn import preprocessing
    from ICON import Gurobi_ICON
    sc = preprocessing.StandardScaler().fit(X_tr[:, 1:])
    T = lambda X: torch.from_numpy(sc.transform(X[:, 1:])).float()  # noqa: E731
    Xtr, Xval, Xte = T(X_tr), T(X_val), T(X_te)
    ytr = torch.from_numpy(y_tr).float().unsqueeze(1)
    model = nn.Linear(Xtr.shape[1], 1)
    opt = optim.SGD(model.parameters(), **MSE_HP)
    crit = nn.MSELoss()
    solv_val = Gurobi_ICON(relax=True, reset=True, presolve=True, **param); solv_val.make_model()
    solv_te = Gurobi_ICON(relax=False, reset=True, presolve=False, **param); solv_te.make_model()
    sol = lambda s, y: [s.solve_model(y[i * 48:(i + 1) * 48]) for i in range(len(y) // 48)]  # noqa: E731
    t_solver = 0.0
    true_val = sol(solv_val, y_val); t_solver += sum(t for _, t in true_val)
    true_te = sol(solv_te, y_te)
    rows = []
    for ep in range(epochs):
        out = model(Xtr); loss = crit(out, ytr)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pv, pt = model(Xval).numpy().ravel(), model(Xte).numpy().ravel()
        pred_val = sol(solv_val, pv); t_solver += sum(t for _, t in pred_val)
        pred_te = sol(solv_te, pt)
        rv = [regret_fn(y_val[i * 48:(i + 1) * 48], true_val[i][0], pred_val[i][0]) for i in range(len(pred_val))]
        rt = [regret_fn(y_te[i * 48:(i + 1) * 48], true_te[i][0], pred_te[i][0]) for i in range(len(pred_te))]
        rows.append({"subepoch": ep + 1, "validation_loss": float(np.mean((pv - y_val) ** 2)),
                     "test_loss": float(np.mean((pt - y_te) ** 2)),
                     "validation_regret_full": np.median(rv), "test_regret_full": np.median(rt),
                     "time": t_solver})
        print(f"epoch {ep + 1}: val regret {np.median(rv):.1f} test regret {np.median(rt):.1f}", flush=True)
    return pd.DataFrame(rows), MSE_HP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", choices=["load1", "load2", "load6"], required=True)
    ap.add_argument("--method", choices=["mse", "spo_relax", "spo_full", "qptl"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hp", choices=["fig23", "fig4"], default="fig4")
    ap.add_argument("--reset", type=int, default=1)
    ap.add_argument("--presolve", type=int, default=1)
    ap.add_argument("--warmstart", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--impl", choices=["fast", "original"], default="fast",
                    help="fast = fast_icon.py wrapper (same Gurobi model, vectorised objective/solution I/O)")
    args = ap.parse_args()
    if args.impl == "fast":
        import fast_icon, ICON
        import EnergyCost.ICON as ICON_pkg
        fast_icon.patch(ICON); fast_icon.patch(ICON_pkg)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    from get_energy import get_energy
    from ICON import data_reading
    param = data_reading(instance_file(args.instance))
    X_tr, y_tr, X_te, y_te = get_energy(os.path.join(REPO, "prices2013.dat"))
    X_val, y_val = X_te[0:2880, :], y_te[0:2880]
    X_te, y_te = X_te[2880:, :], y_te[2880:]
    start = time.time()

    if args.method == "mse":
        df, hp = run_mse(param, X_tr, y_tr, X_val, y_val, X_te, y_te, args.epochs or 30, args.seed)
    elif args.method in ("spo_relax", "spo_full"):
        from torch_SPO_updated import SGD_SPO_generic
        from ICON import Gurobi_ICON
        relax = args.method == "spo_relax"
        hp = (SPO_HP if args.hp == "fig23" else SPO_HP_FIG4)[args.instance]
        clf = SGD_SPO_generic(solver=Gurobi_ICON, accuracy_measure=False, relax=relax, validation_relax=relax,
                              verbose=True, param=param, maximize=False, epochs=args.epochs or 10,
                              reset=bool(args.reset), presolve=bool(args.presolve), warmstart=bool(args.warmstart),
                              **hp)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
    else:
        from qptl_model import qptl_ICON
        hp = QPTL_HP[args.instance]
        clf = qptl_ICON(epochs=args.epochs or 3, param=param, verbose=True, validation=True,
                        validation_relax=True, **hp)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
        df = df.rename(columns={"validation_regret": "validation_regret_full", "test_regret": "test_regret_full",
                                "validation_mse": "validation_loss", "test_mse": "test_loss"})
    df["instance"] = args.instance
    df["method"] = args.method
    df["seed"] = args.seed
    df["hyperparams"] = str({k: (v.__name__ if isinstance(v, type) else v) for k, v in hp.items()})
    df["reset"], df["presolve"], df["warmstart"] = args.reset, args.presolve, args.warmstart
    df["wall_time"] = time.time() - start
    df["impl"] = args.impl
    os.makedirs(OUT, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    path = os.path.join(OUT, f"energy_{args.instance}_{args.method}{tag}_s{args.seed}.csv")
    df.to_csv(path, index=False)
    print(f"saved {path} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
