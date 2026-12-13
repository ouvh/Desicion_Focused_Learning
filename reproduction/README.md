# Reproduction of Mandi et al., *Smart Predict-and-Optimize for Hard Combinatorial Optimization Problems* (AAAI 2020)

Original code: <https://github.com/JayMan91/aaai_predit_then_optimize> (cloned in the parent folder; **no original file was modified**).

## Layout

| file | role |
|---|---|
| `compat.py` | monkey-patches that make the 2019 code run on Python 3.10 / PyTorch 2.x / Gurobi 13 (see below) |
| `hparams.py` | hyper-parameters recovered from the authors' raw logs (lowest mean validation regret, the rule of `eda/eda.ipynb`) |
| `run_knapsack.py` | one knapsack run (MSE-r, SPO-relax, SPO-full or QPTL) with the authors' classes |
| `run_energy.py` | one energy-scheduling run (ICON easy instances load1/load2/load6) |
| `run_all.py` | the whole grid, in parallel, resumable |
| `plot_figures.py` | Figures 1-5 + Table 1. **Top row = authors' raw logs (`experiments/Results`), bottom row = our re-run** |
| `results/`, `logs/`, `figures/` | outputs |

## Environment

```
conda create -n spo python=3.10
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install gurobipy numpy pandas scikit-learn scipy matplotlib seaborn cvxpy
pip install --no-deps qpth
```
Gurobi: the free pip licence (size-limited to 2000 variables/constraints) is enough for everything we run.
`gurobi.env` sets `Threads 1` so parallel runs do not oversubscribe the CPU.

Run: `python run_all.py --workers 6` then `python plot_figures.py`.

## Compatibility patches (no change to the algorithms)

1. `sklearn.metrics.scorer` (removed from sklearn) is imported but unused → dummy module.
2. `qpthlocal` (QPTL) is a *legacy* `torch.autograd.Function` and uses removed batched-LU calls
   (`btrifact`, `btrisolve`, `btriunpack`, uint8 masks). We route it through a new-style Function and map
   the LU calls to `torch.linalg.lu_factor / lu_solve / lu_unpack`. Forward/backward maths unchanged.
3. ICON scheduling model: variables are created only for feasible start times (the original creates all
   and fixes the others to 0 with equality constraints). Identical model, but it fits the size-limited licence.
4. The regret on the *training* set (552 instances, every 20 iterations) is not computed: it is logged by
   the original code but used in no figure. Training itself is unaffected.

## Discrepancies found between the paper and the released code

| # | where | what | consequence |
|---|---|---|---|
| D1 | `KnapsackSolving.py::solveKnapsackProblem` | the `GRB.BINARY` line is commented out: the "exact" solver solves the **LP relaxation** and truncates with `int()` | in the released code SPO-full ≈ SPO-relax and the test regret of weighted knapsack is not the true 0-1 regret. We restore an exact 0-1 MIP (`KNAPSACK_SOLVER=exact`, default; `released` keeps the original behaviour) |
| D2 | `sgd_learner.test_fwd`, `torch_SPO_updated.test_score` | the reported "regret" is the **median** over test instances, not the mean | numbers are not average regrets as one would assume from the paper; we keep the median to stay comparable |
| D3 | `torch_SPO_updated.SGD_SPO_generic.__init__` | `self.warmstart = False` regardless of the argument | the "warmstart" (Pstart/VBasis) option of Table 1 is never activated in this version; only `reset`/`presolve` change |
| D4 | `QPTL_ICON/qptl_model.py::make_model_matrix` | the latest-end constraint `A3` covers indices from machine 0, t ≥ L−D+1 **to the end of all other machines**; the earliest-start constraint `A2` only covers machine 0 | the QPTL baseline is trained on a *one-machine* version of the scheduling problem (its test regret is still computed on the right problem) |
| D5 | experiment scripts | the MSE-r scheduling baseline (`Load*_reg_timelimit.csv`) has no code in the repo | re-implemented in `run_energy.py::run_mse` following the knapsack `Pytorch_regression` |
| D6 | `experiments/Results/Load1_SPO_warmstart_corrected.csv` | in the authors' own logs, SPO-relax on instance 1 *worsens* after ~1 epoch when the Fig. 5 selection rule is applied | Fig. 5e top row differs from the paper's narrative |

## Protocol (paper → ours)

**Scope for now: the three methods MSE-r, SPO-full and SPO-relax.** The QPTL baseline (Wilder et al.)
is left out of the runs and figures; the compatibility patches for it are kept in `compat.py`.

* Data, splits (552/60/177 days), linear model, optimisers, evaluation frequency: identical to the code.
* Knapsack: 10 seeds of each method on every capacity (as in the paper); SPO 15 epochs,
  MSE-r 50 full-batch epochs (as logged).
* Scheduling: 3 seeds instead of 10, each method on the three instances; SPO 10 epochs on instance-1,
  6 epochs on instance-2/3; MSE-r 30 epochs. SPO-full and SPO-relax use the hyper-parameters of the
  authors' `Load*_SPO_timelimit.csv` logs (the only scheduling logs that contain both variants).
* Fig. 4 therefore compares MSE-r / SPO-full / SPO-relax (the paper compares MSE-r / QPTL / SPO-relax);
  Fig. 5 (SPO-relax vs QPTL) is not produced.
* Not reproduced: Table 2 (hard ICON instances, 6 h of solving per run and per instance), the
  MSE-warm-start column of Table 1.
* Cost: about 60 CPU-hours (`python run_all.py --dry`). The largest share is SPO-full on scheduling
  instance-3 (exact MIP solves during training, about 4 h per run).

## Results

*(filled in after the runs finish, see `figures/`)*
