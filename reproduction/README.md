# Reproduction of Mandi et al., *Smart Predict-and-Optimize for Hard Combinatorial Optimization Problems* (AAAI 2020)

Original code: <https://github.com/JayMan91/aaai_predit_then_optimize> (cloned in the parent folder; **no original file was modified**).

## Layout

| file | role |
|---|---|
| `compat.py` | monkey-patches that make the 2019 code run on Python 3.10 / PyTorch 2.x / Gurobi 13 (see below) |
| `hparams.py` | hyper-parameters recovered from the authors' raw logs (lowest mean validation regret, the rule of `eda/eda.ipynb`) |
| `run_knapsack.py` | one knapsack run (MSE-r, SPO-relax, SPO-full or QPTL) with the authors' classes |
| `run_energy.py` | one energy-scheduling run (ICON easy instances load1/load2/load6) |
| `surrogate_knapsack.py` | **our method**: decision-focused learning through a learned neural surrogate of the solver (see below) |
| `run_all.py` | the whole grid, in parallel, resumable |
| `plot_figures.py` | Figures 1-5 + Table 1. **Top row = authors' raw logs (`experiments/Results`), bottom row = our re-run** |
| `results/`, `logs/`, `figures/` | outputs |

## Environment and running on another machine

```bash
git clone -b reproduction https://github.com/ouvh/Desicion_Focused_Learning.git
cd Desicion_Focused_Learning/reproduction
conda create -n spo python=3.10 -y && conda activate spo
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is enough, no GPU needed
pip install -r requirements.txt

python check_fast.py oracles            # optional sanity checks (a few minutes)
python run_all.py --dry                 # list jobs and estimated CPU-hours
python run_all.py --workers N           # N = number of physical cores minus 1 or 2
python run_all.py --status              # progress, from another terminal while it runs
python plot_figures.py                  # figures/ (top row: authors' logs, bottom row: re-run)
```

* On a SLURM cluster, do not run on the login node: `conda activate spo && sbatch run_slurm.sh` from
  `reproduction/` (one node, 40 CPUs, 8 h; edit the `#SBATCH` lines for your partition/account).
  Follow with `tail -f slurm-<jobid>.out` or `python run_all.py --status`; resubmit if it times out.
* Gurobi: the free pip licence (size-limited to 2000 variables/constraints) is enough for everything we run.
  `gurobi.env` sets `Threads 1` so parallel runs do not oversubscribe the CPU. Run the scripts from
  `reproduction/` so that file is picked up.
* `run_all.py` is resumable: finished jobs (files in `results/`) are skipped, so it can be stopped and
  restarted. `--only energy|knapsack|fig3|table1` runs one group.
* Wall time ≈ max(CPU-hours / N, longest job ≈ 2.5 h). Jobs are independent, so more cores help almost
  linearly; a GPU does not help (the work is Gurobi solves on tiny problems and a 9-parameter model).

## Optimised implementation (default)

Both runners take `--impl fast` (default) or `--impl original` (the authors' classes).

* **Knapsack — `fast_knapsack.py`.** One knapsack has 48 items and one constraint, yet the original code
  builds a fresh Gurobi model for each of the ~100,000 solves of a run (≈0.7 ms each, mostly model
  construction). The fast version uses exact specialised algorithms compiled with numba:
  Dantzig's greedy for the LP relaxation (SPO-relax) and dynamic programming over the integer capacity
  for the 0-1 problem (SPO-full), ≈5 µs per day. Evaluation solves all validation/test days in one
  batched call. The *true* solutions are still computed once with Gurobi, because real prices contain
  ties and the chosen optimal solution enters the SPO gradient.
  The training loop consumes the random generators in the same order as the authors' code.
* **Scheduling — `fast_icon.py`.** Same Gurobi model and solve; only the per-call Python work is
  vectorised (objective coefficients pushed with one `setAttr`, solution read with one `getAttr`, power
  profile as a sparse product). The exact (MIP) solves are dominated by Gurobi itself, so the gain is
  mostly on the LP relaxation.
* **Figure 3** plots regret against *solver time*. For knapsack that axis only has the paper's meaning
  with the Gurobi oracle, so its two knapsack panels are re-run with `--impl original` (5 seeds).

Checks (`python check_fast.py oracles|trajectory|icon`):

| check | result |
|---|---|
| knapsack solvers vs Gurobi, 1,280 instances (real, SPO-shifted with negative values, random) | max relative objective gap 1.9e-16 |
| fast vs original training loop, same seed, 3 problems × {MSE-r, SPO-relax, SPO-full} | test/validation regret and MSE **identical** (difference 0.0); 11-19× faster on 2-epoch runs |
| scheduling wrapper vs original, 30 days × 3 instances × {LP, MIP} | same objective (LP ≤ 4e-16; MIP ≤ 8e-5, within Gurobi's default 1e-4 MIP gap); LP solve 14→2 ms |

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
* Cost with the optimised implementation: about 29 CPU-hours for the reproduction (+16 for our method) (`python run_all.py --dry`), down from about
  60 with the original code (knapsack 24 h -> 3 h). Scheduling is now ~20 h of it, mostly the exact MIP
  test-set evaluation on instance-3 (177 MIPs of ~0.2 s, 11 times per epoch).

## Our method: learning through a neural surrogate of the solver (`surrogate_knapsack.py`)

**Idea.** The map from costs to the optimal solution, c -> x\*(c), is piecewise constant, so its gradient
is zero almost everywhere; SPO+ replaces it with a hand-designed subgradient. Instead we
1. **learn the map**: an MLP g_phi(c) ~ x\*(c) (48 -> 256 -> 256 -> 48, sigmoid output, input divided by
   its mean absolute value because x\* is scale invariant), trained with binary cross-entropy on
   60 000 pairs (c, x\*(c)) labelled by the exact knapsack solver;
2. **freeze phi** and train the linear price predictor c_hat = f_theta(features) with the loss
   -c_true . g_phi(c_hat) (the regret up to a constant), back-propagating through g_phi with respect to
   its **input only**. The solver is never called inside the training loop, only to label data and to
   evaluate.

The surrogate must be accurate where the predictor's outputs lie, so the cost pool mixes: the true
training costs, the true costs plus Gaussian noise, predictions of linear models around the
least-squares fit, predictions of randomly initialised linear models, and interpolations between the
least-squares predictions and the truth. `surrogate_refresh` also adds the current predictions to the
pool every 3 epochs and fine-tunes g_phi on them.

The protocol is the same as SPO: one step per day, 15 epochs, exact-oracle evaluation every 20 days,
and median regret. Adam is used with lr 1e-2 or 1e-3, and the validation regret selects one, as for the
other methods' hyper-parameters. A run takes about 1.5 min, of which about 40 s is generating the pool
and training g_phi.

**Gradient diagnostics (the hypothesis test).** Once per epoch, on 64 fixed training days, the
gradient of each loss with respect to c_hat is compared, by cosine, with a reference: a Monte-Carlo
estimate (100 antithetic pairs, exact solver) of the gradient of the *perturbed* regret
E_z[-c . x\*(c_hat + s z)], with s = 0.2 std(c_hat) (Berthet et al. 2020). This is done for the
surrogate gradient, the SPO+ subgradient x\*(2c_hat - c) - x\*(c), and the MSE gradient 2(c_hat - c).

Columns `cos_*_pert` hold the comparison in cost space (per day, averaged) and `cos_theta_*_pert` in
parameter space (summed over the 64 days, the direction the optimiser follows). Because the
reference is itself a noisy estimate, `cos_pert_pert` (two independent estimates) gives the ceiling.
A value c / sqrt(ceiling) approximates the cosine with the exact smoothed gradient.

Outputs: `results/knapsack_{kind}_surrogate[_refresh]_lr{1e2,1e3}_c{cap}_s{seed}.csv`. In
`figures/`: the NN-surrogate bars in the bottom row of Fig. 4, `fig_surrogate_gradients.png` and
`summary_surrogate_gradients.csv`. Grid: `python run_all.py --only surrogate` (480 jobs, about 16 CPU-hours).

**Small test (2 seeds, 6 epochs, 4 capacities; not the final protocol).** Test regret at the
validation-selected checkpoint (in brackets: at the last checkpoint):

| | MSE-r | SPO-full | NN-surrogate lr 1e-2 | NN-surrogate lr 1e-3 | + refresh (lr 1e-3) |
|---|---|---|---|---|---|
| unweighted c10 | 21.3 | 17.3 | **16.4** (21.7) | 34.5 (18.5) | 34.5 (15.3) |
| unweighted c20 | 28.8 | 55.5 (28.2) | 22.0 | 22.1 | **20.5** |
| weighted c60 | 687 | 562 | **560** | 709 (558) | 568 |
| weighted c150 | 397 | 253 | 260 | **242** | 249 |

* **Regret.** The surrogate is at the level of SPO-full and clearly better than MSE-r, with no solver
  call during training. The surrogate reaches 91-96% bit accuracy (12-25% of instances exactly right).
* **Parameter-space gradient.** Averaged over training, the cosine with the smoothed-regret gradient
  is 0.44 / 0.51 for the surrogate (unweighted / weighted), against 0.42 / 0.24 for SPO+ and
  0.29 / 0.21 for MSE; the ceiling is 0.58 / 0.60. At initialisation the values are 0.96 (surrogate),
  0.86 (SPO+) and 0.79 (MSE).
* **Cost-space gradient.** Per instance, SPO+ is closer to the reference (0.27 / 0.18) than the
  surrogate (0.14 / 0.15), whose per-day gradients are not much better than MSE's.

So the evidence so far is that the surrogate gives good *aggregate* descent directions, not accurate
per-instance gradients. The full grid (10 seeds, 15 epochs) should settle this.

## Results

*(filled in after the runs finish, see `figures/`)*
