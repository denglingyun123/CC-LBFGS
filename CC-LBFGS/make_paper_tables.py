"""
LaTeX tables of Section 6 of the paper, from the stage-1/stage-2 data.

  python make_paper_tables.py --s1 stage1_results --s2 stage2_results --out paper_tables

Ratios are geometric means of (method / reference) over the problems or
instances solved by both; p-values are from the paired Wilcoxon signed-rank
test on the same pairs. CUTEst success: finite ||g|| <= 1e-6.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# equation numbers of the projection (20)-(21) in the manuscript; set by make_supplement.py
PROJ_EQ = "(20)--(21)"


def okcol(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def paired(x, y):
    """geometric-mean ratio x/y and Wilcoxon p on paired positive arrays."""
    x = np.maximum(np.asarray(x, float), 1e-300)
    y = np.maximum(np.asarray(y, float), 1e-300)
    r = float(np.exp(np.mean(np.log(x / y))))
    p = wilcoxon(x, y).pvalue if np.any(x != y) and x.size >= 5 else np.nan
    return r, p


# ----------------------------------------------------------------------------- CUTEst
def load_cutest(s1, s2):
    a = pd.read_csv(os.path.join(s1, "stage1_cutest.csv"))
    a["algorithm"] = a["algorithm"].replace({"CC-LBFGS": "CC-eta0.5"})   # eta_bar = 0.5 in the shipped stage-1 file
    a = a[a["algorithm"] != "CC-eta0.25"]                                # = new default
    b = pd.read_csv(os.path.join(s2, "stage2_cutest.csv"))
    d = pd.concat([a, b]).drop_duplicates(["problem", "algorithm"], keep="last")
    d["ok"] = okcol(d["success"])
    d["okrel"] = (d["final_gnorm"] <= 1e-6 * np.maximum(1.0, d["initial_gnorm"])) & np.isfinite(d["final_gnorm"])
    return d.pivot(index="problem", columns="algorithm")


def cutest_comp(P, a, ref, metric):
    both = P["ok"][a].astype(bool) & P["ok"][ref].astype(bool)
    x = np.maximum(P[metric][a][both].astype(float), 1)
    y = np.maximum(P[metric][ref][both].astype(float), 1)
    r, p = paired(x, y)
    return r, p, int(both.sum())


def tab_cutest_summary(P, out):
    rows = [("CC-LBFGS", "CC-LBFGS"), ("L-BFGS", "L-BFGS"), ("LBFGSM", "LBFGSM"),
            ("L-BFGS-D", "L-BFGS-D"), ("L-BFGS-C", "Classical"), ("L-BFGS-BB1", "BB1"),
            ("L-BFGS-GM", "GM"), ("L-BFGS-CL", "Cheng--Li")]
    lines = []
    for k, (a, lab) in enumerate(rows):
        s, sr = int(P["ok"][a].sum()), int(P["okrel"][a].sum())
        if a == "CC-LBFGS":
            lines.append(f"{lab} & {s} & {sr} & -- & 1 & -- & 1 & -- \\\\")
            continue
        ri, pi, n = cutest_comp(P, a, "CC-LBFGS", "iterations")
        rf, pf, _ = cutest_comp(P, a, "CC-LBFGS", "nfev")
        lines.append(f"{lab} & {s} & {sr} & {n} & {ri:.3f} & {fmt_p(pi)} & {rf:.3f} & {fmt_p(pf)} \\\\")
        if a == "L-BFGS-D":
            lines.append("\\midrule")
    body = "\n".join(lines)
    tex = ("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
           " & \\multicolumn{2}{c}{Solved} & & \\multicolumn{2}{c}{Iterations} & \\multicolumn{2}{c}{Function evaluations} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
           "Method & abs. & rel. & Common & Ratio & $p$ & Ratio & $p$ \\\\\n\\midrule\n"
           + body + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_cutest_summary.tex"), "w").write(tex)


def tab_cutest_sensitivity(P, out):
    groups = [
        ("Mixture and projection", [("CC-eta0", r"$\bar\eta=0$ (multi-secant only)"),
                                    ("CC-LC", r"$\eta_k\equiv1$ (log-centering only)"),
                                    ("CC-fix0.25", r"$\eta_k\equiv0.25$ (fixed weight)"),
                                    ("CC-noproj", "no projection " + PROJ_EQ)]),
        (r"Forgetting factor $\tau$ (default 0.85)", [("CC-tau0.5", r"$\tau=0.5$"), ("CC-tau0.7", r"$\tau=0.7$"),
                                       ("CC-tau1", r"$\tau=1$")]),
        (r"Bounds (default $[10^{-12},10^{12}]$)",
         [("CC-b6", r"$[10^{-6},10^{6}]$"), ("CC-b3", r"$[10^{-3},10^{3}]$")]),
    ]
    lines = [f"Default ($\\bar\\eta=0.25$, $\\tau=0.85$) & {int(P['ok']['CC-LBFGS'].sum())} & -- & 1 & -- & 1 & -- \\\\"]
    for title, items in groups:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for a, lab in items:
            ri, pi, n = cutest_comp(P, a, "CC-LBFGS", "iterations")
            rf, pf, _ = cutest_comp(P, a, "CC-LBFGS", "nfev")
            lines.append(f"\\quad {lab} & {int(P['ok'][a].sum())} & {n} & {ri:.3f} & {fmt_p(pi)} & {rf:.3f} & {fmt_p(pf)} \\\\")
    # memory size: CC-LBFGS versus L-BFGS with the same m
    lines.append("\\midrule")
    lines.append("\\multicolumn{7}{@{}l}{\\emph{Memory size \\(m\\), relative to L-BFGS with the same \\(m\\)}} \\\\")
    for m, (c, l) in [(3, ("CC-m3", "L-BFGS-m3")), (5, ("CC-LBFGS", "L-BFGS")),
                      (10, ("CC-m10", "L-BFGS-m10")), (20, ("CC-m20", "L-BFGS-m20"))]:
        ri, pi, n = cutest_comp(P, c, l, "iterations")
        rf, pf, _ = cutest_comp(P, c, l, "nfev")
        lines.append(f"\\quad $m={m}$ & {int(P['ok'][c].sum())}/{int(P['ok'][l].sum())} & {n} & "
                     f"{ri:.3f} & {fmt_p(pi)} & {rf:.3f} & {fmt_p(pf)} \\\\")
    tex = ("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
           " & & & \\multicolumn{2}{c}{Iterations} & \\multicolumn{2}{c}{Evaluations} \\\\\n"
           "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
           "Variant & Solved & Common & Ratio & $p$ & Ratio & $p$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_cutest_sensitivity.tex"), "w").write(tex)


def tab_memory(P, out):
    lines = []
    for m, (c, l) in [(3, ("CC-m3", "L-BFGS-m3")), (5, ("CC-LBFGS", "L-BFGS")),
                      (10, ("CC-m10", "L-BFGS-m10")), (20, ("CC-m20", "L-BFGS-m20"))]:
        ri, pi, n = cutest_comp(P, c, l, "iterations")
        rf, pf, _ = cutest_comp(P, c, l, "nfev")
        lines.append(f"{m} & {int(P['ok'][l].sum())} & {int(P['ok'][c].sum())} & {n} & "
                     f"{ri:.3f} & {fmt_p(pi)} & {rf:.3f} & {fmt_p(pf)} \\\\")
    tex = ("\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\n"
           " & \\multicolumn{2}{c}{Solved} & & \\multicolumn{2}{c}{Iterations} & \\multicolumn{2}{c}{Function evaluations} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
           "$m$ & L-BFGS & CC-LBFGS & Common & Ratio & $p$ & Ratio & $p$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_memory.tex"), "w").write(tex)


# ----------------------------------------------------------------------------- eta grid
def app_ratio(df, keycols, a, ref, metric):
    ok = okcol(df["success"])
    P = df.assign(ok=ok).pivot_table(index=keycols, columns="algorithm", values=[metric, "ok"])
    m = (P["ok"][a] == 1) & (P["ok"][ref] == 1)
    return paired(P[metric][a][m], P[metric][ref][m])


def tab_eta(P, s1, s2, out):
    lg = pd.read_csv(os.path.join(s1, "results_logistic_eta", "logistic_results.csv"))
    bp = pd.read_csv(os.path.join(s1, "results_bp_eta", "bp_results.csv"))
    # in the shipped stage-1 files CC-LBFGS denotes eta_bar = 0.5 (run_stage1.sh now
    # labels it CC-eta0.5); CC-eta0.25 is the final default
    lg["algorithm"] = lg["algorithm"].replace({"CC-LBFGS": "CC-eta0.5"})
    bp["algorithm"] = bp["algorithm"].replace({"CC-LBFGS": "CC-eta0.5"})
    s1name = {k: k for k in ("CC-eta0", "CC-eta0.1", "CC-eta0.25", "CC-eta0.5",
                             "CC-eta0.75", "CC-fix0.5", "CC-LC")}
    cname = {"CC-eta0.25": "CC-LBFGS"}      # name in the merged CUTEst table
    rows = [("CC-eta0", r"0 (multi-secant only)"), ("CC-eta0.1", "0.1"),
            ("CC-eta0.25", r"\textbf{0.25} (default)"), ("CC-eta0.5", "0.5"),
            ("CC-eta0.75", "0.75"), ("CC-fix0.5", r"fixed $\eta_k\equiv0.5$"),
            ("CC-LC", r"fixed $\eta_k\equiv1$ (log-centering only)")]
    lines = [f"L-BFGS (reference) & {int(P['ok']['L-BFGS'].sum())} & 1 & 1 & 1 & 1 & 1 & 1 \\\\", "\\midrule"]
    for key, lab in rows:
        c = cname.get(key, key)
        ri, pi, _ = cutest_comp(P, c, "L-BFGS", "iterations")
        rf, pf, _ = cutest_comp(P, c, "L-BFGS", "nfev")
        li, lpi = app_ratio(lg, ["dataset"], s1name[key], "L-BFGS", "iter")
        lf, lpf = app_ratio(lg, ["dataset"], s1name[key], "L-BFGS", "nfev")
        bi, bpi = app_ratio(bp, ["alpha", "instance"], s1name[key], "L-BFGS", "iter")
        bf, bpf = app_ratio(bp, ["alpha", "instance"], s1name[key], "L-BFGS", "nfev")
        star = lambda r, p: f"{r:.3f}" + ("$^{*}$" if np.isfinite(p) and p < 0.05 else "")
        lines.append(f"{lab} & {int(P['ok'][c].sum())} & {star(ri, pi)} & {star(rf, pf)} & "
                     f"{star(li, lpi)} & {star(lf, lpf)} & {star(bi, bpi)} & {star(bf, bpf)} \\\\")
    tex = ("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
           " & \\multicolumn{3}{c}{CUTEst} & \\multicolumn{2}{c}{Logistic regression} & \\multicolumn{2}{c}{Sparse recovery} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
           "$\\bar\\eta$ & Solved & Iter. & Nfev & Iter. & Nfev & Iter. & Nfev \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_eta.tex"), "w").write(tex)


# ----------------------------------------------------------------------------- applications
def tab_logistic(s2, out):
    d = pd.read_csv(os.path.join(s2, "results_logistic_s2", "logistic_results.csv"))
    algs = ["L-BFGS", "LBFGSM", "L-BFGS-D", "CC-LBFGS"]
    order = ["australian", "ijcnn1", "ionosphere", "splice", "duke", "real-sim",
             "rcv1.binary", "news20.binary"]
    lines = []
    for ds in order:
        s = d[d.dataset == ds].set_index("algorithm").reindex(algs)
        cells = []
        for col, f in (("iter", "{:d}"), ("nfev", "{:d}"), ("cpu_median", "{:.3g}")):
            v = s[col].values
            best = np.min(v)
            for x in v:
                t = f.format(int(x)) if col != "cpu_median" else f.format(x)
                cells.append("\\textbf{" + t + "}" if x == best else t)
        lines.append(f"{ds} & " + " & ".join(cells) + " \\\\")
    head = " & L-BFGS & LBFGSM & L-BFGS-D & CC-LBFGS" * 3
    tex = ("\\begin{tabular}{@{}lrrrrrrrrrrrr@{}}\n\\toprule\n"
           "\\multirow{2}{*}{Data set} & \\multicolumn{4}{c}{Iterations} & \\multicolumn{4}{c}{Function evaluations} & \\multicolumn{4}{c}{CPU time (s)} \\\\\n"
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-13}\n"
           + head + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_logistic.tex"), "w").write(tex)
    # spread of repeated CPU times, for the text
    spread = (d.cpu_max / d.cpu_min)
    return float(spread.median()), float(spread.max())


def tab_bp(s2, out):
    """rows: metric x method, columns: alpha; cells: mean (std) over the 20 instances"""
    d = pd.read_csv(os.path.join(s2, "results_bp_s2", "bp_results.csv"))
    d["ok"] = okcol(d["success"])
    algs = ["L-BFGS", "LBFGSM", "L-BFGS-D", "CC-LBFGS"]
    alphas = sorted(d.alpha.unique())
    lines = []
    for col, title, f in (("iter", "Iterations", "{:.1f}"), ("nfev", "Function evaluations", "{:.1f}"),
                          ("cpu_median", "CPU time (s)", "{:.3f}")):
        if lines:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{{len(alphas) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        g = d.groupby(["alpha", "algorithm"])
        mu, sd, sr = g[col].mean(), g[col].std(), g["ok"].mean()
        best = {a_: min(mu[(a_, a)] for a in algs if sr[(a_, a)] >= 1) for a_ in alphas}
        for a in algs:
            cells = []
            for a_ in alphas:
                t = f.format(mu[(a_, a)]) + " (" + f.format(sd[(a_, a)]) + ")"
                if sr[(a_, a)] >= 1 and mu[(a_, a)] == best[a_]:
                    t = "\\textbf{" + t + "}"
                if sr[(a_, a)] < 1:
                    t += "$^{\\dagger}$"
                cells.append(t)
            lines.append(f"\\quad {a} & " + " & ".join(cells) + " \\\\")
    head = "Method & " + " & ".join(f"$\\alpha={a_:g}$" for a_ in alphas)
    tex = (f"\\begin{{tabular}}{{@{{}}l{'r' * len(alphas)}@{{}}}}\n\\toprule\n" + head + " \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_bp.tex"), "w").write(tex)
    lb = d[d.algorithm == "LBFGSM"].groupby("alpha").ok.mean()
    return lb.to_dict()


def tab_app_ratios(s2, out):
    lg = pd.read_csv(os.path.join(s2, "results_logistic_s2", "logistic_results.csv"))
    bp = pd.read_csv(os.path.join(s2, "results_bp_s2", "bp_results.csv"))
    rows = [("L-BFGS", "L-BFGS"), ("LBFGSM", "LBFGSM"), ("L-BFGS-D", "L-BFGS-D"),
            ("L-BFGS-C", "Classical"), ("L-BFGS-BB1", "BB1"), ("L-BFGS-GM", "GM"),
            ("L-BFGS-CL", "Cheng--Li")]
    lines = []
    for a, lab in rows:
        cells = []
        for df, keys in ((lg, ["dataset"]), (bp, ["alpha", "instance"])):
            for col in ("iter", "nfev", "cpu_median"):
                r, p = app_ratio(df, keys, a, "CC-LBFGS", col)
                cells.append(f"{r:.3f}" + ("$^{*}$" if np.isfinite(p) and p < 0.05 else ""))
        bsn = int(okcol(bp[bp.algorithm == a]["success"]).sum())
        cells.append(f"{bsn}")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if a == "L-BFGS-D":
            lines.append("\\midrule")
    tex = ("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
           " & \\multicolumn{3}{c}{Logistic regression (8 data sets)} & \\multicolumn{4}{c}{Sparse recovery (120 instances)} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(l){5-8}\n"
           "Method & Iter. & Nfev & CPU & Iter. & Nfev & CPU & Solved \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(out, "tab_app_ratios.tex"), "w").write(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", default="stage1_results")
    ap.add_argument("--s2", default="stage2_results")
    ap.add_argument("--out", default="paper_tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    P = load_cutest(args.s1, args.s2)
    tab_cutest_summary(P, args.out)
    tab_cutest_sensitivity(P, args.out)
    tab_memory(P, args.out)
    tab_eta(P, args.s1, args.s2, args.out)
    med, mx = tab_logistic(args.s2, args.out)
    lb = tab_bp(args.s2, args.out)
    tab_app_ratios(args.s2, args.out)
    print(f"logistic CPU spread max/min over repeats: median {med:.3f}, max {mx:.3f}")
    print("LBFGSM success rate per alpha (sparse recovery):", lb)
    print("tables written to", args.out)


if __name__ == "__main__":
    main()
