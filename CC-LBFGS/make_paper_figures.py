"""
Figures of Section 6 of the paper, from the stage-1/stage-2 data.

  python make_paper_figures.py --s1 stage1_results --s2 stage2_results --out paper_figs

  fig_cutest_main_{iterations,nfev}.pdf   performance profiles, main comparison
  fig_cutest_base_{iterations,nfev}.pdf   performance profiles, scalar-rule baselines
  fig_logistic_<data set>.pdf             ||grad l(x_k)|| vs iteration
  fig_bp_alpha<a>.pdf                     median relative error over 20 instances (IQR band)

The convergence curves need the iteration histories (logistic_histories.pkl,
bp_histories.pkl), which are written by run_logistic.py and run_basis_pursuit.py
but are not included in results/; without them only the profiles are drawn.

Profiles: a run counts as solved iff its final gradient norm is finite and
<= 1e-6; unsolved runs get r = inf. The problem set of each profile consists of
the problems solved by at least one of the plotted methods.
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "axes.edgecolor": "#52514e",
    "axes.linewidth": 0.8,
})

# reference categorical palette (validated: adjacent CVD dE >= 9.1, normal-vision >= 22.9);
# colour follows the method; markers give a second, colour-independent encoding
STYLE = {
    "CC-LBFGS":   dict(color="#2a78d6", marker="D", lw=2.0, zorder=5),
    "L-BFGS":     dict(color="#eb6834", marker="o", lw=1.5, zorder=4),
    "LBFGSM":     dict(color="#1baf7a", marker="s", lw=1.5, zorder=3),
    "L-BFGS-D":   dict(color="#eda100", marker="v", lw=1.5, zorder=3),
    "L-BFGS-C":   dict(color="#eb6834", marker="o", lw=1.5, zorder=4),
    "L-BFGS-BB1": dict(color="#1baf7a", marker="^", lw=1.5, zorder=3),
    "L-BFGS-GM":  dict(color="#eda100", marker="P", lw=1.5, zorder=3),
    "L-BFGS-CL":  dict(color="#e87ba4", marker="X", lw=1.5, zorder=3),
}
LABEL = {"L-BFGS-C": "Classical", "L-BFGS-BB1": "BB1", "L-BFGS-GM": "GM",
         "L-BFGS-CL": "Cheng-Li"}
MAIN = ["CC-LBFGS", "L-BFGS", "LBFGSM", "L-BFGS-D"]
BASE = ["CC-LBFGS", "L-BFGS-C", "L-BFGS-BB1", "L-BFGS-GM", "L-BFGS-CL"]
METRIC_LABEL = {"iterations": "iterations", "nfev": "function evaluations"}


def tidy(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, which="major", color="#e4e3df", linewidth=0.6)
    ax.tick_params(direction="out", length=3, width=0.7, colors="#52514e")


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_cutest(path):
    d = pd.read_csv(path)
    d["ok"] = d["success"].astype(str).str.lower().isin(["true", "1"])
    return d


def profile(d, algs, metric, path, tau_max=2 ** 5):
    P = d[d.algorithm.isin(algs)].pivot(index="problem", columns="algorithm")
    ok = P["ok"][algs].astype(bool)
    keep = ok.any(axis=1)
    T = P[metric][algs][keep].astype(float).where(ok[keep], np.inf)
    T = T.clip(lower=1.0)                       # an iteration count of 0 -> 1
    best = T.min(axis=1)
    R = T.div(best, axis=0)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for a in algs:
        r = np.sort(R[a].values)
        xs = np.unique(np.r_[1.0, r[np.isfinite(r) & (r <= tau_max)], tau_max])
        ys = np.array([(r <= t).mean() for t in xs])
        st = STYLE[a]
        ax.step(xs, ys, where="post", color=st["color"], lw=st["lw"], zorder=st["zorder"],
                label=LABEL.get(a, a))
        mk = np.array([1, 1.5, 2, 4, 8, 16])
        mk = mk[mk <= tau_max]
        ax.plot(mk, [(r <= t).mean() for t in mk], linestyle="none", marker=st["marker"],
                ms=4.5, color=st["color"], markeredgecolor="white", markeredgewidth=0.6,
                zorder=st["zorder"] + 1)
    ax.set_xscale("log", base=2)
    ax.set_xlim(1, tau_max)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"Performance ratio $\tau$")
    ax.set_ylabel(r"$\rho_s(\tau)$")
    ax.set_title(f"{METRIC_LABEL[metric].capitalize()} ({int(keep.sum())} problems)")
    tidy(ax)
    # legend handles with markers
    handles = [plt.Line2D([], [], color=STYLE[a]["color"], lw=STYLE[a]["lw"],
                          marker=STYLE[a]["marker"], ms=4.5, markeredgecolor="white",
                          markeredgewidth=0.6) for a in algs]
    ax.legend(handles, [LABEL.get(a, a) for a in algs], loc="lower right", frameon=False)
    save(fig, path)
    return int(keep.sum())


COMPACT = dict(size=(2.45, 1.82), suffix="_c", legend=False)


def legend_strip(out, algs=MAIN):
    fig = plt.figure(figsize=(6.6, 0.32))
    handles = [plt.Line2D([], [], color=STYLE[a]["color"], lw=STYLE[a]["lw"] * 0.85,
                          marker=STYLE[a]["marker"], ms=4.5, markeredgecolor="white",
                          markeredgewidth=0.5) for a in algs]
    fig.legend(handles, algs, loc="center", ncol=len(algs), frameon=False, fontsize=9,
               handlelength=2.6, columnspacing=2.2)
    save(fig, os.path.join(out, "fig_legend_main.pdf"))


def logistic_curves(res_dir, out, compact=None):
    with open(os.path.join(res_dir, "logistic_histories.pkl"), "rb") as fh:
        H = pickle.load(fh)
    datasets = list(dict.fromkeys(k[0] for k in H))
    size, suffix, show_leg = (compact["size"], compact["suffix"], compact["legend"]) if compact else ((3.4, 2.7), "", True)
    for ds in datasets:
        fig, ax = plt.subplots(figsize=size)
        for a in MAIN:
            if (ds, a) not in H:
                continue
            g = H[(ds, a)]["gnorm"]
            st = STYLE[a]
            ax.semilogy(np.arange(g.size), g, color=st["color"], lw=st["lw"] * 0.85,
                        zorder=st["zorder"], marker=st["marker"], ms=3.8,
                        markevery=max(1, g.size // 8), markeredgecolor="white",
                        markeredgewidth=0.5, label=a)
        ax.axhline(1e-6, color="#8a8984", lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$\|\nabla \ell(x_k)\|_2$")
        ax.set_title(ds)
        tidy(ax)
        if show_leg:
            ax.legend(frameon=False, fontsize=8)
        save(fig, os.path.join(out, f"fig_logistic_{ds.replace('.', '_')}{suffix}.pdf"))
    return datasets


def bp_curves(res_dir, out, compact=None):
    df = pd.read_csv(os.path.join(res_dir, "bp_results.csv"))
    with open(os.path.join(res_dir, "bp_histories.pkl"), "rb") as fh:
        H = pickle.load(fh)
    nu = (df["err_final"] / df["relerr_final"]).groupby(df["instance"]).median()
    ok = df["success"].astype(str).str.lower().isin(["true", "1"])
    for a_ in sorted(df["alpha"].unique()):
        # x range: up to the largest termination iteration of the methods that converged
        # (LBFGSM is excluded: it runs up to the iteration limit for alpha >= 15)
        conv = df[(df.alpha == a_) & ok & df.algorithm.isin([m for m in MAIN if m != "LBFGSM"])]
        xmax = int(np.ceil(conv["iter"].max() * 1.08 / 50.0) * 50)
        size, suffix, show_leg = (compact["size"], compact["suffix"], compact["legend"]) if compact else ((3.4, 2.7), "", True)
        fig, ax = plt.subplots(figsize=size)
        for a in MAIN:
            curves = [H[(float(a_), int(i), a)] / nu[i] for i in sorted(nu.index)
                      if (float(a_), int(i), a) in H]
            if not curves:
                continue
            L = max(c.size for c in curves)
            M = np.vstack([np.r_[c, np.full(L - c.size, c[-1])] for c in curves])
            k = np.arange(L)
            med = np.median(M, axis=0)
            q1, q3 = np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0)
            st = STYLE[a]
            ax.fill_between(k, q1, q3, color=st["color"], alpha=0.14, lw=0, zorder=1)
            ax.semilogy(k, med, color=st["color"], lw=st["lw"] * 0.85, zorder=st["zorder"],
                        marker=st["marker"], ms=3.8, markevery=max(1, min(L, xmax) // 8),
                        markeredgecolor="white", markeredgewidth=0.5, label=a)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$\|x_k-u\|_2/\|u\|_2$")
        ax.set_title(rf"$\alpha={a_:g}$")
        tidy(ax)
        if show_leg:
            ax.legend(frameon=False, fontsize=8)
        save(fig, os.path.join(out, f"fig_bp_alpha{a_:g}{suffix}.pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", default="stage1_results")
    ap.add_argument("--s2", default="stage2_results")
    ap.add_argument("--out", default="paper_figs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = load_cutest(os.path.join(args.s2, "stage2_cutest.csv"))
    for metric in ("iterations", "nfev"):
        n1 = profile(d, MAIN, metric, os.path.join(args.out, f"fig_cutest_main_{metric}.pdf"))
        n2 = profile(d, BASE, metric, os.path.join(args.out, f"fig_cutest_base_{metric}.pdf"))
    print("profile problem sets: main", n1, "baselines", n2)
    lg_dir = os.path.join(args.s2, "results_logistic_s2")
    bp_dir = os.path.join(args.s2, "results_bp_s2")
    if os.path.isfile(os.path.join(lg_dir, "logistic_histories.pkl")):
        print("logistic:", logistic_curves(lg_dir, args.out))
        # compact version (three panels per row in the main text)
        logistic_curves(lg_dir, args.out, COMPACT)
    else:
        print("no logistic_histories.pkl in", lg_dir, "- convergence curves skipped")
    if os.path.isfile(os.path.join(bp_dir, "bp_histories.pkl")):
        bp_curves(bp_dir, args.out)
        bp_curves(bp_dir, args.out, COMPACT)
    else:
        print("no bp_histories.pkl in", bp_dir, "- convergence curves skipped")
    legend_strip(args.out)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
