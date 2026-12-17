"""Launch the whole reproduction grid in parallel (resumable: finished jobs are skipped).

    python run_all.py --workers 7            # everything
    python run_all.py --only knapsack        # subset (energy | table1 | knapsack | fig3 | surrogate)
    python run_all.py --dry                  # just list the jobs

Protocol (paper -> ours). Only the three methods MSE-r, SPO-full and SPO-relax (QPTL left out for now):
  knapsack  : 10 runs per method/capacity in the paper. Ours: 10 seeds of all three methods on every
              capacity. SPO trained 15 epochs, MSE-r 50 epochs (as logged).
  energy    : 10 runs in the paper. Ours: 3 seeds of all three methods on the three instances;
              SPO 10 epochs on instance-1, 6 epochs on instance-2/3; MSE-r 30 epochs.
  table 1   : SPO-relax, 1 epoch, per warm-start configuration, 2 seeds.
  surrogate : our method (NN surrogate of the solver, surrogate_knapsack.py), 10 seeds, every capacity,
              lr 1e-2 and 1e-3, plus the refresh variant (lr 1e-3); 15 epochs like SPO.
  fig3      : knapsack panels of Fig. 3 (time axis) re-run with the original Gurobi-based code, 5 seeds.
Knapsack uses fast_knapsack.py and scheduling uses fast_icon.py by default (check_fast.py shows both
reproduce the original results).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "logs")
PY = sys.executable


def jobs():
    J = []  # (group, est_minutes, out_file, argv)
    # ---- energy (long jobs first). SPO-full and SPO-relax share the hyper-parameters of the
    # authors' *_SPO_timelimit.csv logs (the only logs that contain both variants).
    epochs = {"load1": 10, "load2": 6, "load6": 6}
    # minutes per run, from 1-epoch benchmarks with the fast wrapper (7 jobs sharing an 8-core laptop);
    # load6 SPO-full is a conservative guess
    est = {"spo_full": {"load1": 39, "load2": 21, "load6": 150},
           "spo_relax": {"load1": 29, "load2": 16, "load6": 99}}
    for s in range(3):
        for m in ["spo_full", "spo_relax"]:
            for inst in ["load6", "load2", "load1"]:
                J.append(("energy", est[m][inst], f"energy_{inst}_{m}_s{s}.csv",
                          ["run_energy.py", "--instance", inst, "--method", m, "--seed", s,
                           "--epochs", epochs[inst], "--hp", "fig23"]))
        for inst in ["load1", "load2", "load6"]:
            J.append(("energy", 15, f"energy_{inst}_mse_s{s}.csv",
                      ["run_energy.py", "--instance", inst, "--method", "mse", "--seed", s, "--epochs", 30]))
    J.sort(key=lambda j: -j[1])
    # ---- table 1: warm-starting the solver (reset=1,presolve=0 is the plain baseline)
    for s in range(2):
        for inst in ["load1", "load2", "load6"]:
            for r, p in [(1, 0), (1, 1), (0, 1)]:
                tag = f"ws_r{r}p{p}"
                J.append(("table1", 15, f"energy_{inst}_spo_relax_{tag}_s{s}.csv",
                          ["run_energy.py", "--instance", inst, "--method", "spo_relax", "--seed", s, "--epochs", 1,
                           "--reset", r, "--presolve", p, "--tag", tag]))
    # ---- knapsack
    # fast implementation (fast_knapsack.py, identical trajectories - see check_fast.py)
    caps = {"unweighted": range(5, 46, 5), "weighted": range(30, 211, 30)}
    for kind, cs in caps.items():
        for c in cs:
            for s in range(10):
                for m, est_min in [("spo_full", 0.5), ("spo_relax", 0.4)]:
                    J.append(("knapsack", est_min, f"knapsack_{kind}_{m}_c{c}_s{s}.csv",
                              ["run_knapsack.py", "--kind", kind, "--method", m, "--capacity", c, "--seed", s, "--epochs", 15]))
                J.append(("knapsack", 0.2, f"knapsack_{kind}_mse_c{c}_s{s}.csv",
                          ["run_knapsack.py", "--kind", kind, "--method", "mse", "--capacity", c, "--seed", s, "--epochs", 50]))
    # ---- our method: NN surrogate of the knapsack solution map (surrogate_knapsack.py). Same protocol as
    # SPO (one step per day, 15 epochs); two learning rates (the validation regret picks one, as for the
    # other methods' hyper-parameters) and a variant that refreshes the surrogate on current predictions.
    for kind, cs in caps.items():
        for c in cs:
            for s in range(10):
                for m, lr, tag in [("surrogate", 0.01, "_lr1e2"), ("surrogate", 0.001, "_lr1e3"),
                                   ("surrogate_refresh", 0.001, "_lr1e3")]:
                    J.append(("surrogate", 2, f"knapsack_{kind}_{m}{tag}_c{c}_s{s}.csv",
                              ["run_knapsack.py", "--kind", kind, "--method", m, "--capacity", c, "--seed", s,
                               "--epochs", 15, "--lr", lr, "--tag", tag]))
    # Fig. 3 plots test regret against SOLVER time: that axis only means something with the authors'
    # Gurobi oracle, so the two Fig. 3 panels are also run with the original implementation.
    for kind, c in [("unweighted", 10), ("weighted", 60)]:
        for s in range(5):
            for m, est_min, ep in [("spo_full", 5, 15), ("spo_relax", 4, 15), ("mse", 1, 50)]:
                J.append(("fig3", est_min, f"knapsack_{kind}_{m}_orig_c{c}_s{s}.csv",
                          ["run_knapsack.py", "--kind", kind, "--method", m, "--capacity", c, "--seed", s,
                           "--epochs", ep, "--impl", "original"]))
    return J


def run(job):
    group, _, out, argv = job
    if os.path.exists(os.path.join(RES, out)):
        return out, "skip", 0
    t = time.time()
    log = os.path.join(LOG, out.replace(".csv", ".log"))
    with open(log, "w") as f:
        rc = subprocess.call([PY, "-u", "-W", "ignore"] + [str(a) for a in argv], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    status = "ok" if rc == 0 and os.path.exists(os.path.join(RES, out)) else f"FAILED rc={rc}"
    if status != "ok":  # show the error, the full traceback is in logs/<job>.log
        with open(log, errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        err = [ln for ln in lines if "Error" in ln or "error" in ln] or lines[-1:]
        status += f" -> {err[-1][:200] if err else 'no output'}  [log: logs/{os.path.basename(log)}]"
    return out, status, time.time() - t


def prepare():
    """One-off setup done BEFORE the workers start, so parallel jobs never race on it:
    extract the scheduling instances and compile/cache the numba knapsack solvers."""
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    os.makedirs(RES, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    from run_energy import ensure_icon_data
    ensure_icon_data()
    import numpy as np
    from fast_knapsack import knapsack_exact, knapsack_relax
    V, w = np.ones((1, 3)), np.array([1, 2, 3])
    knapsack_exact(V, w, 3); knapsack_relax(V, w, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default=None, help="energy | table1 | knapsack | fig3 | surrogate")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--status", action="store_true", help="show progress of a run (can be used while it runs)")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    J = [j for j in jobs() if a.only is None or j[0] == a.only]
    todo = [j for j in J if not os.path.exists(os.path.join(RES, j[2]))]
    print(f"{len(J)} jobs, {len(todo)} to run, ~{sum(j[1] for j in todo) / 60:.1f} CPU-hours", flush=True)
    if a.status:
        return status(J)
    if a.dry:
        for j in todo:
            print(j[2])
        return
    print("preparing (data extraction, numba compilation)...", flush=True)
    prepare()
    print(f"started {min(a.workers, len(todo))} workers; lines appear as jobs FINISH (long scheduling jobs take hours,\n"
          f"knapsack jobs seconds). Progress at any time: python run_all.py --status", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futures = [ex.submit(run, j) for j in todo]
        for fut in as_completed(futures):
            out, st, dt = fut.result()
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} {out}: {st} ({dt / 60:.1f} min)", flush=True)


def status(J):
    """Progress from the files on disk: results/ = finished, logs/ without result = running or failed."""
    from collections import Counter
    done, tot, running = Counter(), Counter(), []
    now = time.time()
    for g, est, out, _ in J:
        tot[g] += 1
        log = os.path.join(LOG, out.replace(".csv", ".log"))
        if os.path.exists(os.path.join(RES, out)):
            done[g] += 1
        elif os.path.exists(log):
            age = (now - os.path.getmtime(log)) / 60
            last = ""
            with open(log, errors="replace") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if lines:
                last = lines[-1][:110]
            running.append((out, est, age, last))
    for g in tot:
        print(f"{g:9s} {done[g]:4d} / {tot[g]:4d} finished")
    print(f"{'total':9s} {sum(done.values()):4d} / {sum(tot.values()):4d} finished")
    if running:
        print("\nstarted, no result yet (running, or failed if the log is old):")
        for out, est, age, last in running:
            print(f"  {out:45s} est. {est:5.0f} min | log updated {age:5.1f} min ago | {last}")


if __name__ == "__main__":
    main()
