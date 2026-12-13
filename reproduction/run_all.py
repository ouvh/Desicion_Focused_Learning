"""Launch the whole reproduction grid in parallel (resumable: finished jobs are skipped).

    python run_all.py --workers 7            # everything
    python run_all.py --only knapsack        # subset
    python run_all.py --dry                  # just list the jobs

Protocol (paper -> ours):
  knapsack  : 10 runs per method/capacity in the paper. Ours: 10 seeds for MSE-r and SPO-relax,
              10 seeds of SPO-full on the two capacities shown in Fig. 2/3, 5 seeds of QPTL
              (QPTL is the slowest method). SPO / QPTL trained 15 epochs, MSE-r 50 epochs (as logged).
  energy    : 10 runs in the paper. Ours: 3 seeds; instance-1 SPO-relax/full 10 epochs (Fig. 2/3),
              instance-2/3 SPO-relax 6 epochs, MSE-r 30 epochs, QPTL 2 seeds x 4 epochs on instance-1 only
              (larger QPs exceed the size-limited Gurobi licence).
  table 1   : SPO-relax, 1 epoch, per warm-start configuration, 2 seeds.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "logs")
PY = sys.executable


def jobs():
    J = []  # (group, est_minutes, out_file, argv)
    # ---- energy (long jobs first)
    for s in range(3):
        J.append(("energy", 90, f"energy_load1_spo_full_s{s}.csv",
                  ["run_energy.py", "--instance", "load1", "--method", "spo_full", "--seed", s, "--epochs", 10, "--hp", "fig23"]))
        J.append(("energy", 60, f"energy_load6_spo_relax_s{s}.csv",
                  ["run_energy.py", "--instance", "load6", "--method", "spo_relax", "--seed", s, "--epochs", 6]))
        J.append(("energy", 25, f"energy_load1_spo_relax_s{s}.csv",
                  ["run_energy.py", "--instance", "load1", "--method", "spo_relax", "--seed", s, "--epochs", 10, "--hp", "fig23"]))
        J.append(("energy", 25, f"energy_load2_spo_relax_s{s}.csv",
                  ["run_energy.py", "--instance", "load2", "--method", "spo_relax", "--seed", s, "--epochs", 6]))
        for inst in ["load1", "load2", "load6"]:
            J.append(("energy", 15, f"energy_{inst}_mse_s{s}.csv",
                      ["run_energy.py", "--instance", inst, "--method", "mse", "--seed", s, "--epochs", 30]))
    for s in range(2):
        J.append(("energy", 90, f"energy_load1_qptl_s{s}.csv",
                  ["run_energy.py", "--instance", "load1", "--method", "qptl", "--seed", s, "--epochs", 4]))
    # ---- table 1: warm-starting the solver (reset=1,presolve=0 is the plain baseline)
    for s in range(2):
        for inst in ["load1", "load2", "load6"]:
            for r, p in [(1, 0), (1, 1), (0, 1)]:
                tag = f"ws_r{r}p{p}"
                J.append(("table1", 15, f"energy_{inst}_spo_relax_{tag}_s{s}.csv",
                          ["run_energy.py", "--instance", inst, "--method", "spo_relax", "--seed", s, "--epochs", 1,
                           "--reset", r, "--presolve", p, "--tag", tag]))
    # ---- knapsack
    caps = {"unweighted": range(5, 46, 5), "weighted": range(30, 211, 30)}
    fig23 = {"unweighted": 10, "weighted": 60}
    for kind, cs in caps.items():
        for c in cs:
            for s in range(10):
                J.append(("knapsack", 4, f"knapsack_{kind}_spo_relax_c{c}_s{s}.csv",
                          ["run_knapsack.py", "--kind", kind, "--method", "spo_relax", "--capacity", c, "--seed", s, "--epochs", 15]))
                J.append(("knapsack", 1, f"knapsack_{kind}_mse_c{c}_s{s}.csv",
                          ["run_knapsack.py", "--kind", kind, "--method", "mse", "--capacity", c, "--seed", s, "--epochs", 50]))
                if c == fig23[kind]:
                    J.append(("knapsack", 5, f"knapsack_{kind}_spo_full_c{c}_s{s}.csv",
                              ["run_knapsack.py", "--kind", kind, "--method", "spo_full", "--capacity", c, "--seed", s, "--epochs", 15]))
                if s < 5:
                    J.append(("knapsack", 8, f"knapsack_{kind}_qptl_c{c}_s{s}.csv",
                              ["run_knapsack.py", "--kind", kind, "--method", "qptl", "--capacity", c, "--seed", s, "--epochs", 15]))
    return J


def run(job):
    group, _, out, argv = job
    if os.path.exists(os.path.join(RES, out)):
        return out, "skip", 0
    t = time.time()
    log = os.path.join(LOG, out.replace(".csv", ".log"))
    with open(log, "w") as f:
        rc = subprocess.call([PY, "-W", "ignore"] + [str(a) for a in argv], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    status = "ok" if rc == 0 and os.path.exists(os.path.join(RES, out)) else f"FAILED rc={rc}"
    return out, status, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default=None, help="energy | table1 | knapsack")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    J = [j for j in jobs() if a.only is None or j[0] == a.only]
    todo = [j for j in J if not os.path.exists(os.path.join(RES, j[2]))]
    print(f"{len(J)} jobs, {len(todo)} to run, ~{sum(j[1] for j in todo) / 60:.1f} CPU-hours", flush=True)
    if a.dry:
        for j in todo:
            print(j[2])
        return
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for out, status, dt in ex.map(run, todo):
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} {out}: {status} ({dt / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
