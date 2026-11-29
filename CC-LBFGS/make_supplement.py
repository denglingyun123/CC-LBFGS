"""
Supplementary material of the paper.

  python make_supplement.py --s1 stage1_results --s2 stage2_results --aux "<manuscript>.aux" --out supplement

Writes supplement/Supplementary_Material.tex (compile with pdflatex) and
supplement/cutest_results.csv; the tables of Section S5 are produced with make_paper_tables.py.

  S1 implementation details and reproducibility
  S2 CUTEst problem list (Table S1)
  S3 per-problem CUTEst results: L-BFGS-type methods (Table S2), single-pair rules (Table S3)
  S4 detailed application results of all methods (Tables S4, S5)
  S5 ablation and sensitivity analysis (Tables S6, S7)
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd

import make_paper_tables as mpt

MAIN = ["CC-LBFGS", "L-BFGS", "LBFGSM", "L-BFGS-D"]
BASE = ["L-BFGS-C", "L-BFGS-BB1", "L-BFGS-GM", "L-BFGS-CL"]
ALL = ["CC-LBFGS", "L-BFGS", "LBFGSM", "L-BFGS-D", "L-BFGS-C", "L-BFGS-BB1", "L-BFGS-GM", "L-BFGS-CL"]
LAB = {"L-BFGS-C": "Classical", "L-BFGS-BB1": "BB1", "L-BFGS-GM": "GM", "L-BFGS-CL": "Cheng--Li"}
# numbers of the manuscript items cited in Section S5 (overridden by --aux)
NUM_DEFAULT = {"eta": "17", "proj1": "20", "proj2": "21", "prop_di": "4.2", "sec41": "4.1",
               "sec62": "6.2", "sec621": "6.2.1", "sec622": "6.2.2"}
NUM_LABELS = {"eta": "eq:sec4_eta", "proj1": "eq:sec4_projection_bounds", "proj2": "eq:sec4_final_scaling",
              "prop_di": "prop:sec4_data_interval", "sec41": "subsec41",
              "sec62": "subsec61", "sec621": "subsubsec_main", "sec622": "subsubsec_baselines"}
MSG = {"Converge": "C", "MaxIter": "M", "LineSearchFail": "L", "ZeroDirection": "Z"}
DATASETS = ["australian", "ijcnn1", "ionosphere", "splice", "duke", "real-sim", "rcv1.binary", "news20.binary"]
FIGS = ([f"fig_logistic_{d.replace('.', '_')}.pdf" for d in DATASETS]
        + [f"fig_bp_alpha{a}.pdf" for a in (5, 10, 15, 20, 25, 30)])

FIG_S4_CAPTION = (r"Effect of a single atypical curvature pair on the scaling parameters (Section 4 of the main text). "
                  r"In each panel, four stored pairs are held fixed and a fifth, newest pair is added; its curvature estimate "
                  r"\(\lambda_j\) varies along the horizontal axis. The curvature estimates of the four fixed pairs lie in "
                  r"\([1,1.6]\) in panel (a) and in \([1,8]\) in panel (b); this range is shaded. Top: \(\log_{10}(\gamma/\gamma')\), "
                  r"where \(\gamma\) is the classical scaling (3) of the main text, \(\gamma_k^{\mathrm{LC}}\), or \(\widetilde{\gamma}_k\) "
                  r"computed with the fifth pair, and \(\gamma'\) is the same quantity computed without it (for the classical scaling, "
                  r"from the newest of the four fixed pairs); a value of zero means that the fifth pair has no effect. Bottom: mixing "
                  r"weight \(\eta_k\) with the fifth pair (solid) and without it (dotted). In all cases, \(\tau=0.85\), "
                  r"\(\bar{\eta}=0.5\) (a larger cap than the default 0.25, so that the effect of the log-centering component is more visible), "
                  r"and every pair has \(\cos^2\angle(s_i,y_i)=0.8\) and \(s_i^Ty_i=1\).")


def tex_name(p):
    return p.replace("_", r"\_")


def efmt(x, d=1):
    if not np.isfinite(x):
        return "NaN"
    return f"{x:.{d}e}".replace("e-0", "e-").replace("e+0", "e+")


def okcol(s):
    return s.astype(str).str.lower().isin(["true", "1"])


def table_logistic(s2):
    d = pd.read_csv(os.path.join(s2, "results_logistic_s2", "logistic_results.csv"))
    d["ok"] = okcol(d["success"])
    lines = []
    for col, title, f in (("iter", "Iterations", "{:d}"), ("nfev", "Function evaluations", "{:d}"),
                          ("cpu_median", "CPU time (s), median of five runs", "{:.3g}")):
        if lines:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for ds in DATASETS:
            s = d[d.dataset == ds].set_index("algorithm").reindex(ALL)
            v = s[col].values.astype(float)
            best = np.nanmin(np.where(s["ok"].values, v, np.nan))
            cells = []
            for x, ok in zip(v, s["ok"].values):
                t = f.format(int(x)) if col != "cpu_median" else f.format(x)
                if ok and x == best:
                    t = r"\textbf{" + t + "}"
                if not ok:
                    t += r"$^\dagger$"
                cells.append(t)
            lines.append(rf"\quad {ds} & " + " & ".join(cells) + r" \\")
    head = "Data set & " + " & ".join(LAB.get(a, a) for a in ALL)
    return (r"\begin{tabular}{@{}l" + "r" * len(ALL) + r"@{}}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_bp(s2):
    d = pd.read_csv(os.path.join(s2, "results_bp_s2", "bp_results.csv"))
    d["ok"] = okcol(d["success"])
    alphas = sorted(d.alpha.unique())
    g = d.groupby(["alpha", "algorithm"])
    lines = []
    for col, title, f in (("iter", "Iterations", "{:.1f}"), ("nfev", "Function evaluations", "{:.1f}"),
                          ("cpu_median", "CPU time (s), median of three runs", "{:.3f}")):
        if lines:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        mu, sd, sr = g[col].mean(), g[col].std(), g["ok"].mean()
        for a_ in alphas:
            full = [a for a in ALL if sr[(a_, a)] >= 1]
            best = min(mu[(a_, a)] for a in full)
            cells = []
            for a in ALL:
                t = f.format(mu[(a_, a)]) + " (" + f.format(sd[(a_, a)]) + ")"
                if sr[(a_, a)] >= 1 and mu[(a_, a)] == best:
                    t = r"\textbf{" + t + "}"
                if sr[(a_, a)] < 1:
                    t += r"$^\dagger$"
                cells.append(t)
            lines.append(rf"\quad $\alpha={a_:g}$ & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{@{}l}{\emph{Number of the 20 instances reaching the accuracy target}} \\")
    sn = g["ok"].sum()
    for a_ in alphas:
        lines.append(rf"\quad $\alpha={a_:g}$ & " + " & ".join(f"{int(sn[(a_, a)])}" for a in ALL) + r" \\")
    head = "& " + " & ".join(LAB.get(a, a) for a in ALL)
    return (r"\begin{tabular}{@{}l" + "r" * len(ALL) + r"@{}}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", default="stage1_results")
    ap.add_argument("--s2", default="stage2_results")
    ap.add_argument("--out", default="supplement")
    ap.add_argument("--aux", default=None,
                    help="aux file of the compiled manuscript, to take equation/section numbers from")
    args = ap.parse_args()
    num = dict(NUM_DEFAULT)
    if args.aux and os.path.isfile(args.aux):
        import re
        aux = open(args.aux, encoding="utf-8", errors="ignore").read()
        for key, label in NUM_LABELS.items():
            m = re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{([^}]*)\}", aux)
            if m:
                num[key] = m.group(1)
    mpt.PROJ_EQ = f"({num['proj1']})--({num['proj2']})"
    os.makedirs(args.out, exist_ok=True)
    # Tables S5 and S6 (eta_bar grid; ablation and sensitivity on CUTEst)
    tdir = os.path.join(args.out, "_tables")
    os.makedirs(tdir, exist_ok=True)
    P = mpt.load_cutest(args.s1, args.s2)
    mpt.tab_eta(P, args.s1, args.s2, tdir)
    mpt.tab_cutest_sensitivity(P, tdir)
    tabS5 = open(os.path.join(tdir, "tab_eta.tex")).read().rstrip()
    tabS6 = open(os.path.join(tdir, "tab_cutest_sensitivity.tex")).read().rstrip()
    shutil.rmtree(tdir)

    d = pd.read_csv(os.path.join(args.s2, "stage2_cutest.csv"))
    d["ok"] = okcol(d["success"])
    d.sort_values(["problem", "algorithm"]).to_csv(os.path.join(args.out, "cutest_results.csv"), index=False)
    probs = d.groupby("problem")["n"].max().reset_index().sort_values("problem")

    # Table S1: problem list, 4 (name, n) pairs per row
    rows = list(probs.itertuples(index=False))
    k = int(np.ceil(len(rows) / 4))
    cols = [rows[i * k:(i + 1) * k] for i in range(4)]
    s1 = []
    for r in range(k):
        cells = []
        for c in cols:
            if r < len(c):
                cells += [tex_name(c[r].problem), "--" if not np.isfinite(c[r].n) else f"{int(c[r].n)}"]
            else:
                cells += ["", ""]
        s1.append(" & ".join(cells) + r" \\")

    # Tables S2 and S3: per-problem results of the L-BFGS-type methods and of the single-pair rules
    def per_problem(methods):
        P = d[d.algorithm.isin(methods)].set_index(["problem", "algorithm"])
        rows_ = []
        for p, n in probs.itertuples(index=False):
            if not np.isfinite(n):
                rows_.append(tex_name(p) + r" & -- & \multicolumn{20}{l}{problem could not be decoded by SIFDecode (not run)} \\")
                continue
            cells = [tex_name(p), f"{int(n)}"]
            for a in methods:
                r = P.loc[(p, a)]
                g = efmt(float(r.final_gnorm))
                if not r.ok:
                    g = r"\textit{" + g + "}"
                cells += [f"{int(r.iterations)}", f"{int(r.nfev)}", g, efmt(float(r.final_f), 6),
                          MSG.get(str(r.message), "E")]
            rows_.append(" & ".join(cells) + r" \\")
        head = (r"\multirow{2}{*}{Problem} & \multirow{2}{*}{$n$} & "
                + " & ".join(rf"\multicolumn{{5}}{{c}}{{{LAB.get(a, a)}}}" for a in methods) + r" \\" + "\n"
                + "".join(rf"\cmidrule(lr){{{3 + 5 * i}-{7 + 5 * i}}}" for i in range(len(methods))) + "\n"
                + " & & " + " & ".join(["it & nfev & $\\|g\\|$ & $f$ & st"] * len(methods)) + r" \\")
        return head, rows_

    head2, s2 = per_problem(MAIN)
    head3, s3 = per_problem(BASE)

    tex = r"""\documentclass[10pt]{article}
\usepackage[margin=1.8cm]{geometry}
\usepackage{longtable,booktabs,multirow,pdflscape,amsmath,amssymb,graphicx,subfigure}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thesection}{S\arabic{section}}
\title{Supplementary material for\\ ``A curvature-centered scaling strategy for limited-memory Broyden-Fletcher-Goldfarb-Shanno methods in large-scale optimization''}
\date{}
\begin{document}
\sloppy
\maketitle
Section, equation, table, and figure numbers without the prefix S refer to the main text.

\section{Implementation details and reproducibility}
\textbf{Environment.} Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1 (LIBSVM reader), and PyCUTEst 1.8.2 with SIFDecode and CUTEst compiled from source; Ubuntu 22.04 on an Intel Xeon Platinum 8470Q CPU, with the BLAS library restricted to one thread.

\textbf{Line search.} All methods use the same strong Wolfe line search with $c_1=10^{-4}$ and $c_2=0.9$, implemented by the algorithm of Mor\'e and Thuente (1994) as a Python translation of the MINPACK-2 routines \texttt{dcsrch} and \texttt{dcstep}. The first trial step is $\alpha=1$. The search uses safeguarded cubic and quadratic interpolation, brackets a step satisfying the strong Wolfe conditions with extrapolation factors in $[1.1,4]$, keeps the step in $[10^{-20},10^{5}]$ with relative interval tolerance $10^{-30}$, and uses at most 20 function evaluations. Two safeguards are applied identically to all methods. A trial point at which the objective or the gradient is not finite is not passed to the line search; instead, the trial step is divided by 10, at most 30 times. If the search ends without a point satisfying the strong Wolfe conditions, the evaluated point with the smallest objective value is accepted provided that it decreases the objective; otherwise the run is terminated with a line-search failure.

\textbf{Timing.} The logistic regression and sparse recovery runs were executed one at a time on an otherwise idle machine; each run was repeated five times (logistic regression) or three times (sparse recovery), and the median time is reported. Over all application runs, the ratio between the largest and the smallest repeated time has a median of at most $1.03$ and a maximum of $1.45$.

\textbf{Code and data.} The CUTEst experiments are run by \texttt{run\_compare.py} (algorithm settings in \texttt{cutest\_benchmark.py}), the logistic regression and sparse recovery experiments by \texttt{run\_logistic.py} and \texttt{run\_basis\_pursuit.py} (algorithm settings in \texttt{ml\_common.py}), and the two stages of the study by \texttt{run\_stage1.sh} and \texttt{run\_stage2.sh}. The figures and tables of Section~6 are produced from the result files by \texttt{make\_paper\_figures.py} and \texttt{make\_paper\_tables.py}. The sparse recovery instances use the seeds $97006855+i$, $i=0,\dots,19$, of the PCG64 generator of NumPy. The complete CUTEst results of all methods and variants are given in the file \texttt{cutest\_results.csv}.

\section{CUTEst test problems}
Table~\ref{tab:problems} lists the """ + str(len(rows)) + r""" unconstrained CUTEst problems returned by the PyCUTEst search, with their dimensions $n$ for the default SIF parameters. TRIDIA could not be decoded by SIFDecode in our installation and was not run, so 286 problems were used.

\begin{center}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{longtable}{@{}lr@{\hspace{1.2em}}lr@{\hspace{1.2em}}lr@{\hspace{1.2em}}lr@{}}
\caption{Unconstrained CUTEst problems used in Section~""" + num["sec62"] + r""".}\label{tab:problems}\\
\toprule
Problem & $n$ & Problem & $n$ & Problem & $n$ & Problem & $n$ \\
\midrule
\endfirsthead
\caption[]{(continued)}\\
\toprule
Problem & $n$ & Problem & $n$ & Problem & $n$ & Problem & $n$ \\
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(s1) + r"""
\end{longtable}
\end{center}

\begin{landscape}
\section{Per-problem CUTEst results}
For every CUTEst problem, Table~\ref{tab:cutest_main} reports the results of the four L-BFGS-type methods compared in Section~""" + num["sec621"] + r""", and Table~\ref{tab:cutest_single} those of the four single-pair scaling rules of Section~""" + num["sec622"] + r""": the number of iterations (it), the number of function evaluations (nfev),
the final gradient norm $\|g\|$, the final objective value $f$, and the termination status (st): C = first-order or stagnation test, M = iteration limit ($k_{\max}=2000$),
L = line-search failure, Z = zero or non-descent direction, E = evaluation error. A gradient norm in italics marks a run that did not reach the accuracy target $\|g\|\le10^{-6}$.
The single-pair rules are implemented in the same algorithm as CC-LBFGS, so the results of CC-LBFGS to compare them with are those in Table~\ref{tab:cutest_main}.

\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{longtable}{@{}lr""" + "rrrrc" * 4 + r"""@{}}
\caption{Per-problem results of the L-BFGS-type methods on the CUTEst problems.}\label{tab:cutest_main}\\
\toprule
""" + head2 + r"""
\midrule
\endfirsthead
\caption[]{(continued)}\\
\toprule
""" + head2 + r"""
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(s2) + r"""
\end{longtable}

\clearpage
\begin{longtable}{@{}lr""" + "rrrrc" * 4 + r"""@{}}
\caption{Per-problem results of the single-pair scaling rules on the CUTEst problems.}\label{tab:cutest_single}\\
\toprule
""" + head3 + r"""
\midrule
\endfirsthead
\caption[]{(continued)}\\
\toprule
""" + head3 + r"""
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(s3) + r"""
\end{longtable}
\end{landscape}

\section{Detailed results of the application experiments}
Tables~\ref{tab:logistic} and~\ref{tab:bp} report the results of all methods of Section~6, including the single-pair scaling rules of Section~""" + num["sec622"] + r""", for every data set and every value of $\alpha$.

\begin{table}[htbp]
\centering
\caption{Regularized logistic regression: results of all methods on each data set. The best value is in bold. All methods reach the accuracy target $\|g\|\le10^{-6}$ on all data sets.}\label{tab:logistic}
\footnotesize
\setlength{\tabcolsep}{4pt}
""" + table_logistic(args.s2) + r"""
\end{table}

\begin{landscape}
\begin{table}[htbp]
\centering
\caption{Sparse signal recovery: mean (standard deviation) over 20 instances for each value of $\alpha$. The best mean among the methods that reach the target on all instances is in bold; $^\dagger$: target not reached on all instances.}\label{tab:bp}
\footnotesize
\setlength{\tabcolsep}{4pt}
""" + table_bp(args.s2) + r"""
\end{table}
\end{landscape}

\section{Ablation and sensitivity analysis}
Owing to the page limit of the main text, the ablation and sensitivity analysis of CC-LBFGS is reported in this section. Table~\ref{tab:eta} reports the effect of the mixing cap $\bar\eta$ in (""" + num["eta"] + r""") on the three problem classes, relative to classical L-BFGS. The extreme cases form the ablation of the mixture. The multi-secant estimate alone ($\bar\eta=0$) solves 135 CUTEst problems and gives almost no reduction in iterations; the log-centered estimate alone ($\eta_k\equiv1$) solves only 130 problems and needs more function evaluations than L-BFGS (ratios 1.122 on CUTEst and 1.572 on sparse recovery). Between these extremes, increasing $\bar\eta$ reduces the number of iterations and increases the number of function evaluations in all three classes. The value $\bar\eta=0.25$ is the largest value in the grid for which the number of function evaluations is not significantly larger than for L-BFGS in any class (for $\bar\eta\ge 0.5$ it is significantly larger on CUTEst and on sparse recovery), and it is used as the default. The value $\bar\eta=0.1$ has the same property but reduces the number of iterations less and solves fewer CUTEst problems.

Replacing the adaptive weight by the constant $\eta_k\equiv\bar\eta=0.25$ does not change the results (Table~\ref{tab:sens}). Since $\Delta_k/(1+\Delta_k)\ge 0.25$ whenever $\Delta_k\ge 1/3$, that is, whenever the extreme curvature estimates in the window differ by more than a factor $e^{1/3}\approx1.4$, the cap is active in most iterations, so $\bar\eta$ is the parameter that matters in practice. We keep (""" + num["eta"] + r""") because it lets $\eta_k$ vanish continuously when all curvature estimates coincide and because of its variational interpretation in Section~""" + num["sec41"] + r""", but a constant weight $\eta_k=\bar\eta$ performs equally well. Removing the projection (""" + num["proj1"] + r""")--(""" + num["proj2"] + r""") has no measurable effect: the counts are identical on 132 of the 143 common problems, and the other differences are due to rounding. This agrees with Proposition~""" + num["prop_di"] + r""": the raw mixture always lies in the data interval, so the projection can only become active at the global bounds and acts as a safeguard. The forgetting factor $\tau\in\{0.5,0.7,1\}$ and the bounds $[10^{-6},10^{6}]$ and $[10^{-3},10^{3}]$ cause no significant change.

The last block of Table~\ref{tab:sens} compares CC-LBFGS with L-BFGS for the same memory size $m$. The number of problems solved by CC-LBFGS increases with $m$, from 144 to 150, and exceeds that of L-BFGS for $m\ge5$. The reduction in iterations is largest for small memory: for $m=3$, the ratio of the iteration counts of CC-LBFGS to those of L-BFGS is 0.931 ($p<0.001$). For $m\in\{10,20\}$, CC-LBFGS solves more problems, but on the common problems the iteration ratios are 1.060 and 1.068 and the function-evaluation ratios are 1.042 and 1.025. One explanation is that the influence of the initial matrix on the search direction decreases as more pairs enter the two-loop recursion, so that a better scalar initialization helps most when the memory is small.

\begin{table}[htbp]
\centering
\caption{Sensitivity to the mixing cap $\bar\eta$ on the three problem classes. Solved: CUTEst problems with final $\|g\|\le10^{-6}$. The other columns give geometric-mean ratios relative to L-BFGS over the problems (CUTEst), data sets (logistic regression), or instances (sparse recovery) solved by both methods; values below one favour the variant. $^*$: $p<0.05$ in the two-sided Wilcoxon signed-rank test.}\label{tab:eta}
\footnotesize
\setlength{\tabcolsep}{4pt}
""" + tabS5 + r"""
\end{table}

\begin{table}[htbp]
\centering
\caption{Ablation and sensitivity of CC-LBFGS on the CUTEst problems. Ratios are relative to the default CC-LBFGS over the common problems solved by both, except in the last block, where CC-LBFGS is compared with L-BFGS using the same memory size (Solved: CC-LBFGS/L-BFGS); $p$: two-sided Wilcoxon signed-rank test.}\label{tab:sens}
\footnotesize
\setlength{\tabcolsep}{4pt}
""" + tabS6 + r"""
\end{table}

\end{document}
"""
    open(os.path.join(args.out, "Supplementary_Material.tex"), "w").write(tex)
    print("problems:", len(rows), "->", args.out)


if __name__ == "__main__":
    main()
