"""Run ONE knapsack experiment (one method, one capacity, one seed) with the authors' classes
and append the learning curve to a CSV in reproduction/results/.

Example:
    python run_knapsack.py --kind unweighted --method spo_relax --capacity 10 --seed 0 --epochs 12
"""
import argparse
import os
import random
import time

import compat  # noqa: F401  (must be first: patches the original code)
compat.patch_qpth()
import numpy as np
import torch
from torch import optim

from compat import load_knapsack_data
from hparams import MSE_HP, qptl_hp, spo_hp

OPT = {"SGD": optim.SGD, "Adam": optim.Adam}
OUT = os.path.join(os.path.dirname(__file__), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["unweighted", "weighted"], required=True)
    ap.add_argument("--method", choices=["mse", "spo_relax", "spo_full", "qptl", "surrogate", "surrogate_refresh"],
                    required=True)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--impl", choices=["fast", "original"], default="fast",
                    help="fast = fast_knapsack.py (checked identical by check_fast.py); original = authors' classes")
    # surrogate method only (surrogate_knapsack.py)
    ap.add_argument("--lr", type=float, default=0.01, help="surrogate: Adam learning rate of the predictor")
    ap.add_argument("--temperature", type=float, default=1.0, help="surrogate: sigmoid temperature of g_phi")
    ap.add_argument("--pool", type=int, default=60000, help="surrogate: number of solver-labelled costs")
    ap.add_argument("--surr-epochs", type=int, default=40)
    ap.add_argument("--no-diag", action="store_true", help="surrogate: skip the gradient diagnostics")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    X_tr, y_tr, X_val, y_val, X_te, y_te, weights = load_knapsack_data(args.kind)
    cap = args.capacity
    start = time.time()

    if args.method.startswith("surrogate"):
        from surrogate_knapsack import SurrogateKnapsackLearner
        hp_used = {"optimizer": "Adam", "lr": args.lr, "temperature": args.temperature, "pool": args.pool,
                   "surr_epochs": args.surr_epochs, "refresh_every": 3 if args.method == "surrogate_refresh" else 0}
        clf = SurrogateKnapsackLearner(cap, weights, args.epochs or 15, lr=args.lr, temperature=args.temperature,
                                       pool_size=args.pool, surr_epochs=args.surr_epochs,
                                       refresh_every=hp_used["refresh_every"], diag=not args.no_diag, seed=args.seed)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
    elif args.impl == "fast" and args.method in ("mse", "spo_relax", "spo_full"):
        from fast_knapsack import FastKnapsackLearner
        relax = args.method == "spo_relax"
        hp = dict(MSE_HP[args.kind]) if args.method == "mse" else spo_hp(args.kind, cap, relax)
        hp_used = dict(hp)
        opt = OPT[hp.pop("optimizer")]
        clf = FastKnapsackLearner("mse" if args.method == "mse" else "spo", cap, weights,
                                  args.epochs or (50 if args.method == "mse" else 12), opt,
                                  relax=relax, validation_relax=relax, **hp)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
    elif args.method == "mse":
        from SPO_dp_lr import Pytorch_regression
        hp = dict(MSE_HP[args.kind])
        opt = OPT[hp.pop("optimizer")]
        clf = Pytorch_regression(weights=weights, epochs=args.epochs or 50, optimizer=opt, capacity=[cap],
                                 store_result=True, validation_relax=False, **hp)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
        hp_used = MSE_HP[args.kind]
    elif args.method in ("spo_relax", "spo_full"):
        from SPO_dp_lr import SGD_SPO_dp_lr
        relax = args.method == "spo_relax"
        hp = spo_hp(args.kind, cap, relax)
        hp_used = dict(hp)
        opt = OPT[hp.pop("optimizer")]
        clf = SGD_SPO_dp_lr(weights=weights, epochs=args.epochs or 12, optimizer=opt, capacity=[cap],
                            use_relaxation=relax, validation_relax=relax, store_result=True, **hp)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
    else:
        from melding_knapsack import qptl
        hp = qptl_hp(args.kind, cap)
        hp_used = dict(hp)
        opt = OPT[hp.pop("optimizer")]
        clf = qptl(cap, weights, epochs=args.epochs or 12, optimizer=opt, validation=True, verbose=True, **hp)
        df = clf.fit(X_tr, y_tr, X_val, y_val, X_te, y_te)
        df = df.rename(columns={"validation_regret": "validation_regret_full", "test_regret": "test_regret_full",
                                "validation_mse": "validation_loss", "test_mse": "test_loss"})

    df["kind"] = args.kind
    df["method"] = args.method
    df["capacity"] = cap
    df["seed"] = args.seed
    df["hyperparams"] = str(hp_used)
    df["total_time"] = time.time() - start
    df["solver"] = compat.KNAPSACK_SOLVER
    df["impl"] = args.impl
    os.makedirs(OUT, exist_ok=True)
    tag = ("" if args.impl == "fast" or args.method.startswith("surrogate") else "_orig") + args.tag
    path = os.path.join(OUT, f"knapsack_{args.kind}_{args.method}{tag}_c{cap}_s{args.seed}.csv")
    df.to_csv(path, index=False)
    print(f"saved {path}  ({time.time() - start:.0f}s, best test regret {df['test_regret_full'].min():.2f})")


if __name__ == "__main__":
    main()
