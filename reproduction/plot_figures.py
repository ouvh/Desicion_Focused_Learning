"""Re-create Figures 1-5 (and Table 1) of Mandi et al. (AAAI 2020).

Each figure has two rows:
  * top    : "authors' logs"  -> the raw CSV logs shipped in experiments/Results/, processed with the
             same selection rules as the authors' plotting notebook eda/eda.ipynb
  * bottom : "our re-run"     -> the CSVs written by run_knapsack.py / run_energy.py in results/

Usage:  python plot_figures.py            (writes figures/*.png and figures/summary_*.csv)
"""
import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
AUTH = os.path.join(HERE, "..", "experiments", "Results")
OURS = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
N_TRAIN = 552  # training days = knapsacks / schedules per epoch

PALETTE = {"MSE-r": "#4C72B0", "SPO-full": "#DD8452", "SPO-relax": "#55A868", "QPTL": "#C44E52",
           "NN-surrogate": "#8172B3", "NN-surrogate+refresh": "#937860"}
MARKERS = {"MSE-r": "v", "SPO-full": "D", "SPO-relax": "*", "QPTL": "s", "NN-surrogate": "o",
           "NN-surrogate+refresh": "P"}
sns.set_style("whitegrid")
sns.set_context("talk", font_scale=0.8)

COLS = ["domain", "cap", "model", "subepoch", "epoch", "time", "val", "test", "test_mse", "train_mse", "hp", "src"]


def _std(df, domain, cap, model, val, test, test_mse="test_loss", train_mse=None, epoch_from_sub=True,
         hp="hyperparams", src=""):
    out = pd.DataFrame({
        "domain": domain,
        "cap": df[cap] if isinstance(cap, str) and cap in df else cap,
        "model": model if isinstance(model, str) else model,
        "subepoch": df["subepoch"],
        "epoch": df["subepoch"] / N_TRAIN if epoch_from_sub else df["subepoch"].astype(float),
        "time": df["time"] if "time" in df else np.nan,
        "val": df[val] if val in df else np.nan,
        "test": df[test],
        "test_mse": df[test_mse] if test_mse in df else np.nan,
        "train_mse": df[train_mse] if (train_mse and train_mse in df) else np.nan,
        "hp": df[hp].astype(str) if hp in df else "",
        "src": src,
    })
    return out


# ----------------------------------------------------------------------------- authors' logs
def load_authors():
    R = lambda f: pd.read_csv(os.path.join(AUTH, f))  # noqa: E731
    frames = []
    for dom, spo_f, reg_f, q_f in [("unweighted", "UnweightedSPO_timelimit.csv", "Unweighted_reg_timelimit.csv",
                                    "Unweighted_QPTL.csv"),
                                   ("weighted", "weightedSPO_timelimit.csv", "weighted_reg_timelimit.csv",
                                    "weighted_QPTL.csv")]:
        s = R(spo_f)
        s = s[s.training_relaxation == s.validation_relaxation]
        model = np.where(s.training_relaxation, "SPO-relax", "SPO-full")
        d = _std(s, dom, "capacity", None, "validation_regret_full", "test_regret_full", train_mse="train_loss")
        d["model"] = model
        frames.append(d)
        r = R(reg_f)
        frames.append(_std(r, dom, "capacity", "MSE-r", "validation_regret_full", "test_regret_full",
                           train_mse="train_loss", epoch_from_sub=False))
        q = R(q_f)
        frames.append(_std(q, dom, "capacity", "QPTL", "validation_regret", "test_regret", test_mse="test_mse"))
    for k, L in enumerate(["Load1", "Load2", "Load6"]):
        inst = f"instance-{k + 1}"
        s = R(f"{L}_SPO_timelimit.csv")  # used by the authors for Fig. 2/3
        s = s[s.training_relaxation == s.validation_relaxation]
        d = _std(s, "energy", inst, None, "validation_regret_full", "test_regret_full", src="fig23")
        d["model"] = np.where(s.training_relaxation, "SPO-relax", "SPO-full")
        frames.append(d)
        w = R(f"{L}_SPO_warmstart_corrected.csv")  # used by the authors for Fig. 4/5
        w = w[(w.training_relaxation == True) & (w.validation_relaxation == True) & (w.reset == True)  # noqa: E712
              & (w.presolve == True) & (w.warmstart == False)]  # noqa: E712
        frames.append(_std(w, "energy", inst, "SPO-relax", "validation_regret_full", "test_regret_full", src="fig45"))
        r = R(f"{L}_reg_timelimit.csv")
        frames.append(_std(r, "energy", inst, "MSE-r", "validation_regret_full", "test_regret_full",
                           epoch_from_sub=False))
        q = R(f"{L}_qptl.csv")
        if L == "Load6":
            q = q[q.subepoch < 3000]  # same filter as the authors' notebook
        frames.append(_std(q, "energy", inst, "QPTL", "validation_regret", "test_regret", test_mse="test_mse"))
    df = pd.concat(frames, ignore_index=True)
    df["source"] = "authors' logs"
    return df


# ----------------------------------------------------------------------------- our results
MODEL_NAME = {"mse": "MSE-r", "spo_full": "SPO-full", "spo_relax": "SPO-relax", "qptl": "QPTL",
              "surrogate": "NN-surrogate", "surrogate_refresh": "NN-surrogate+refresh"}
INST = {"load1": "instance-1", "load2": "instance-2", "load6": "instance-3"}


def load_ours():
    frames = []
    for f in glob.glob(os.path.join(OURS, "knapsack_*.csv")):
        d = pd.read_csv(f)
        if d.empty or "_s99" in f:
            continue
        m = d["method"].iloc[0]
        k = _std(d, d["kind"].iloc[0], "capacity", MODEL_NAME[m], "validation_regret_full",
                 "test_regret_full", epoch_from_sub=(m != "mse"), train_mse="train_loss")
        k["impl"] = "original" if "_orig_" in os.path.basename(f) else "fast"
        frames.append(k)
    for f in glob.glob(os.path.join(OURS, "energy_*.csv")):
        d = pd.read_csv(f)
        if d.empty or "smoke" in f or "_ws" in f:
            continue
        m = d["method"].iloc[0]
        frames.append(_std(d, "energy", INST[d["instance"].iloc[0]], MODEL_NAME[m], "validation_regret_full",
                           "test_regret_full", epoch_from_sub=(m != "mse"), src="all"))
    if not frames:
        return pd.DataFrame(columns=COLS + ["source", "impl"])
    df = pd.concat(frames, ignore_index=True)
    df["source"] = "our re-run"
    return df


# ----------------------------------------------------------------------------- helpers
def pick(df, domain, cap, models, src=None):
    d = df[(df.domain == domain) & (df.cap == cap) & (df.model.isin(models))]
    if src is not None and "src" in d:
        d = d[(d.src == src) | (d.src == "") | (d.src == "all")]
    return d


def best_hp(d):
    """Hyper-parameter setting with lowest mean validation regret (eda.ipynb rule)."""
    out = []
    for m, g in d.groupby("model"):
        if g.hp.nunique() > 1:
            h = g.groupby("hp").val.mean().idxmin()
            g = g[g.hp == h]
        out.append(g)
    return pd.concat(out) if out else d


def lineplot(ax, d, x, title, xlabel, ylim=None, round_x=None):
    if d.empty:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11)
        return
    d = d.copy()
    if round_x is not None:
        d[x] = round_x(d[x])
    models = [m for m in PALETTE if m in d.model.unique()]
    sns.lineplot(data=d, x=x, y="test", hue="model", style="model", hue_order=models, style_order=models,
                 palette=PALETTE, markers=MARKERS, dashes=False, ax=ax, errorbar=("ci", 95), markersize=6)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test regret")
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8, loc="upper right")


def two_rows(n, title, h=4.2):
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 2 * h), squeeze=False)
    fig.suptitle(title, fontsize=14)
    for ax, lab in zip(axes[:, 0], ["Authors' logs", "Our re-run"]):
        ax.annotate(lab, xy=(-0.32, 0.5), xycoords="axes fraction", rotation=90, va="center", fontsize=13,
                    fontweight="bold")
    return fig, axes


def bin_epoch(x):
    return (x * 2).round() / 2  # half-epoch bins


# ----------------------------------------------------------------------------- figures
def fig1(A, O):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Fig. 1 - MSE (left axis) vs test regret (right axis) while training MSE-r, weighted knapsack cap 60",
                 fontsize=12)
    for ax, (lab, df) in zip(axes, [("Authors' logs", A), ("Our re-run", O)]):
        d = pick(df, "weighted", 60, ["MSE-r"])
        if d.empty:
            ax.set_title(lab + " (no data)")
            continue
        g = d.groupby("epoch").agg(mse=("train_mse", "mean"), reg=("test", "mean")).reset_index()
        ax.plot(g.epoch, g.mse, color="#4C72B0", ls="--", marker=".", label="MSE (train)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE", color="#4C72B0")
        ax2 = ax.twinx()
        ax2.plot(g.epoch, g.reg, color="#C44E52", marker=".", label="Regret (test)")
        ax2.set_ylabel("Regret", color="#C44E52"); ax2.grid(False)
        ax.set_title(lab, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_mse_vs_regret.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


PANELS_23 = [("unweighted", 10, "Unweighted knapsack (cap 10)", (10, 40)),
             ("weighted", 60, "Weighted knapsack (cap 60)", (500, 2000)),
             ("energy", "instance-1", "Energy scheduling (instance 1)", None)]


def fig2(A, O):
    fig, axes = two_rows(3, "Fig. 2 - Per-epoch learning curves of MSE-r, SPO-full and SPO-relax")
    for r, df in enumerate([A, O]):
        for c, (dom, cap, title, yl) in enumerate(PANELS_23):
            d = pick(df, dom, cap, ["MSE-r", "SPO-full", "SPO-relax"], src="fig23")
            d = best_hp(d)
            d = d[d.epoch <= (12 if dom == "energy" else 15)]
            lineplot(axes[r, c], d, "epoch", title, "Epoch", ylim=yl, round_x=bin_epoch)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_learning_curves_epoch.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig3(A, O):
    fig, axes = two_rows(3, "Fig. 3 - Learning curves vs solver time (seconds)")
    tmax = {"unweighted": 120, "weighted": 150, "energy": 1500}
    for r, df in enumerate([A, O]):
        for c, (dom, cap, title, yl) in enumerate(PANELS_23):
            d = pick(df, dom, cap, ["MSE-r", "SPO-full", "SPO-relax"], src="fig23")
            d = best_hp(d)
            d = d[d.time < tmax[dom]]
            step = {"unweighted": 5, "weighted": 5, "energy": 50}[dom]
            lineplot(axes[r, c], d, "time", title, "Time (seconds)", ylim=yl,
                     round_x=lambda x, s=step: (x / s).round() * s)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_learning_curves_time.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def best_checkpoint(d, min_sub):
    """eda.ipynb rule: per model, (hyperparams, logging step) with the lowest mean validation regret
    (SPO restricted to subepoch > min_sub, i.e. after ~1 epoch); return all test values there."""
    rows = []
    for m, g in d.groupby("model"):
        if m != "MSE-r":
            g = g[g.subepoch > min_sub]
        g = g.dropna(subset=["val"])
        if g.empty:
            continue
        key = g.groupby(["hp", "subepoch"]).val.mean().idxmin()
        rows.append(g[(g.hp == key[0]) & (g.subepoch == key[1])])
    return pd.concat(rows) if rows else d.iloc[0:0]


def fig4(A, O):
    fig, axes = two_rows(3, "Fig. 4 - Test regret of the validation-selected model (QPTL left out; NN-surrogate = our method, re-run only)", h=4.4)
    summary = []
    order = ["MSE-r", "SPO-full", "SPO-relax", "NN-surrogate", "NN-surrogate+refresh"]
    for r, (lab, df) in enumerate([("authors' logs", A), ("our re-run", O)]):
        for c, dom in enumerate(["unweighted", "weighted", "energy"]):
            ax = axes[r, c]
            parts = []
            for cap in sorted(df[df.domain == dom].cap.unique(), key=lambda v: (str(type(v)), v)):
                # energy: the authors' *_SPO_timelimit.csv logs are the only ones with both SPO variants
                d = pick(df, dom, cap, order, src=None if dom != "energy" else "fig23")
                if dom == "energy":
                    d = d[d.src != "fig45"]
                b = best_checkpoint(d, 550 if dom == "energy" else 600)
                parts.append(b)
            if not parts or all(p.empty for p in parts):
                ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
                continue
            b = pd.concat(parts)
            hue = [m for m in order if m in b.model.unique()]
            sns.barplot(data=b, x="cap", y="test", hue="model", hue_order=hue, palette=PALETTE, ax=ax,
                        errorbar=("ci", 95), capsize=0.1)
            ax.set_xlabel("Capacity" if dom != "energy" else "")
            ax.set_ylabel("Test regret")
            ax.set_title({"unweighted": "(a) Unweighted knapsack", "weighted": "(b) Weighted knapsack",
                          "energy": "(c) Energy scheduling"}[dom], fontsize=11)
            ax.legend(fontsize=8)
            if dom == "unweighted":
                ax.set_ylim(0, 100)
            s = b.groupby(["cap", "model"]).test.agg(["mean", "std", "count"]).reset_index()
            s["domain"], s["source"] = dom, lab
            summary.append(s)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_bars_all_instances.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    if summary:
        S = pd.concat(summary)
        S = S.pivot_table(index=["domain", "cap", "model"], columns="source", values="mean").reset_index()
        S.to_csv(os.path.join(FIG, "summary_fig4_test_regret.csv"), index=False)
        return S


PANELS_5 = [("unweighted", 10, "(a) Unweighted cap 10", (0, 100)), ("unweighted", 20, "(b) Unweighted cap 20", (0, 400)),
            ("weighted", 60, "(c) Weighted cap 60", (400, 1500)), ("weighted", 120, "(d) Weighted cap 120", None),
            ("energy", "instance-1", "(e) Energy instance 1", (12000, 25000)),
            ("energy", "instance-2", "(f) Energy instance 2", (5000, 25000))]


def fig5(A, O):
    fig, axes = two_rows(6, "Fig. 5 - Learning curves of SPO-relax vs QPTL", h=4.0)
    for r, df in enumerate([A, O]):
        for c, (dom, cap, title, yl) in enumerate(PANELS_5):
            d = pick(df, dom, cap, ["SPO-relax", "QPTL"], src="fig45" if dom == "energy" else None)
            if dom == "energy":
                d = d[d.src != "fig23"]
            b = best_checkpoint(d, 550 if dom == "energy" else 600)
            hps = dict(zip(b.model, b.hp))
            d = d[d.apply(lambda row: row.hp == hps.get(row.model, row.hp), axis=1)] if not d.empty else d
            d = d[d.epoch < (6 if dom == "energy" else 15)]
            lineplot(axes[r, c], d, "epoch", title, "Epochs", ylim=yl, round_x=bin_epoch)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_spo_vs_qptl.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def table1():
    """Per-epoch solver time of SPO-relax for the warm-start strategies (Table 1)."""
    rows = []
    for k, L in enumerate(["Load1", "Load2", "Load6"]):
        w = pd.read_csv(os.path.join(AUTH, f"{L}_SPO_warmstart_corrected.csv"))
        w["epoch"] = np.ceil(w.subepoch / N_TRAIN)
        for (reset, pre, ws), g in w.groupby(["reset", "presolve", "warmstart"]):
            per_ep = g.Runtime.max() / g.epoch.max()
            rows.append({"instance": k + 1, "source": "authors' logs", "reset": reset, "presolve": pre,
                         "warmstart": ws, "solver_s_per_epoch": per_ep})
    for f in glob.glob(os.path.join(OURS, "energy_*_ws*.csv")):
        d = pd.read_csv(f)
        ep = np.ceil(d.subepoch.max() / N_TRAIN)
        rows.append({"instance": {"load1": 1, "load2": 2, "load6": 3}[d.instance.iloc[0]], "source": "our re-run",
                     "reset": bool(d.reset.iloc[0]), "presolve": bool(d.presolve.iloc[0]),
                     "warmstart": bool(d.warmstart.iloc[0]), "solver_s_per_epoch": d.Runtime.max() / ep})
    T = pd.DataFrame(rows).groupby(["instance", "source", "reset", "presolve", "warmstart"]) \
        .solver_s_per_epoch.agg(["mean", "std", "count"]).round(2)
    T.to_csv(os.path.join(FIG, "table1_warmstart.csv"))
    return T


def fig_surrogate():
    """Gradient diagnostics of the NN-surrogate runs (surrogate_knapsack.py): cosine between each method's
    gradient and the Monte-Carlo gradient of the perturbed (smoothed) regret, along training."""
    fs = glob.glob(os.path.join(OURS, "knapsack_*_surrogate*_c*_s*.csv"))
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if D.empty or "cos_theta_surr_pert" not in D:
        return None
    D = D.dropna(subset=["cos_theta_surr_pert"]).copy()
    D["epoch"] = D.subepoch / N_TRAIN
    D["variant"] = D.method.map(MODEL_NAME) + " " + D.hyperparams.str.extract(r"'lr': ([\d.e-]+)")[0].radd("lr=")
    names = {"surr": "NN-surrogate", "spo": "SPO+", "mse": "MSE", "pert": "2nd MC estimate (noise floor)"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey="row")
    for c, kind in enumerate(["unweighted", "weighted"]):
        d = D[D.kind == kind]
        for r, (space, lab) in enumerate([("cos_theta_{}_pert", "parameter space (summed over 64 days)"),
                                          ("cos_{}_pert", "cost space (mean over 64 days)")]):
            ax = axes[r, c]
            L = pd.concat([d.assign(gradient=names[g], cos=d[space.format(g)]) for g in names if space.format(g) in d], ignore_index=True)
            sns.lineplot(data=L, x="epoch", y="cos", hue="gradient", ax=ax, errorbar=("ci", 95), marker="o")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"{kind} knapsack - {lab}", fontsize=11)
            ax.set_ylabel("cosine with smoothed-regret gradient")
            ax.legend(fontsize=8)
    fig.suptitle("Does the learned surrogate give a good gradient? (all capacities, seeds and NN-surrogate variants)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_surrogate_gradients.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    cols = [c for c in D if c.startswith("cos_")]
    S = D.groupby(["kind", "capacity", "variant"])[cols].mean().round(3)
    S.to_csv(os.path.join(FIG, "summary_surrogate_gradients.csv"))
    return S


if __name__ == "__main__":
    A = load_authors()
    O_all = load_ours()
    O_all["impl"] = O_all["impl"].fillna("fast") if "impl" in O_all else "fast"
    # knapsack time axis (Fig. 3) only from runs of the original Gurobi-based code; everything else from
    # the fast implementation (identical trajectories, see check_fast.py)
    O = O_all[O_all.impl != "original"]
    O3 = O_all[(O_all.domain == "energy") | (O_all.impl == "original")]
    print("authors rows:", len(A), " our rows:", len(O))
    fig1(A, O); fig2(A, O); fig3(A, O3)
    S = fig4(A, O)
    # fig5(A, O)  # SPO-relax vs QPTL: QPTL left out for now
    fig_surrogate()
    print(table1())
    if S is not None:
        print(S.round(1).to_string())
