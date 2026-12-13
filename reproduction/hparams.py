"""Hyper-parameters used for the reproduction.

They are recovered from the authors' own raw logs (experiments/Results/*.csv) with the
selection rule of their plotting notebook (eda/eda.ipynb): for each (capacity, model) keep the
hyper-parameter setting with the lowest mean validation regret.
"""
import ast
import os
import re

import pandas as pd

RES = os.path.join(os.path.dirname(__file__), "..", "experiments", "Results")

SPO_FILES = {"unweighted": "UnweightedSPO_timelimit.csv", "weighted": "weightedSPO_timelimit.csv"}
QPTL_FILES = {"unweighted": "Unweighted_QPTL.csv", "weighted": "weighted_QPTL.csv"}

# MSE baselines: fixed in experiments/Knapsack/knapsack_exps.py and in the logs
MSE_HP = {"unweighted": {"optimizer": "SGD", "lr": 0.1},
          "weighted": {"optimizer": "SGD", "lr": 0.01, "momentum": 0.1}}


def parse_hp(s):
    s = re.sub(r"<class 'torch\.optim\.\w+\.(\w+)'>", r"'\1'", s)
    return ast.literal_eval(s)


def _best(df, val_col):
    g = df.groupby("hyperparams")[val_col].mean()
    return parse_hp(g.idxmin())


def spo_hp(kind, capacity, relax):
    df = pd.read_csv(os.path.join(RES, SPO_FILES[kind]))
    df = df[(df.capacity == capacity) & (df.training_relaxation == relax) & (df.validation_relaxation == relax)]
    hp = _best(df, "validation_regret_full")
    if "optimizer" not in hp:
        hp["optimizer"] = "SGD"  # logged {'lr','momentum'} settings are SGD (default of SGD_SPO_dp_lr)
    return hp


def qptl_hp(kind, capacity):
    df = pd.read_csv(os.path.join(RES, QPTL_FILES[kind]))
    df = df[df.capacity == capacity]
    hp = _best(df, "validation_regret")
    hp.setdefault("optimizer", "Adam")  # default of the qptl class
    return hp


if __name__ == "__main__":
    for kind, caps in [("unweighted", range(5, 46, 5)), ("weighted", range(30, 211, 30))]:
        for c in caps:
            print(kind, c, "SPO-relax", spo_hp(kind, c, True), "| SPO-full", spo_hp(kind, c, False),
                  "| QPTL", qptl_hp(kind, c))
