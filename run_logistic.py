"""
Regularized logistic regression experiments.

    l(x) = (1/N) sum_i log(1 + exp(-b_i a_i^T x)) + mu ||x||^2,  mu = 1e-2/N,  x0 = 0

For every (data set, algorithm) pair the solver is run --repeats times; the
iteration/evaluation counts come from the first run (the runs are
deterministic) and the wall-clock time is summarized over all runs (median, min,
quartiles). Runs are serial and BLAS is pinned to one thread by default.

Examples
--------
  python run_logistic.py --data-dir ./libsvm --repeats 5
  python run_logistic.py --data-dir ./libsvm --datasets australian splice
  python run_logistic.py --data-dir ./libsvm --download          # fetch missing files

Outputs (in --out): logistic_results.csv, logistic_histories.pkl, logistic_env.txt
"""

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    # one thread for comparable timings (platforms such as AutoDL preset
    # OMP_NUM_THREADS to the core count); set CCLBFGS_THREADS to change it
    os.environ[_k] = os.environ.get("CCLBFGS_THREADS", "1")

import argparse
import csv
import pickle
import platform
import sys
import time

import numpy as np
import scipy

from ml_common import (MAIN_ALGORITHMS, algorithm_registry, common_opts,
                       is_success, run_solver, cpu_stats, blas_threads)
from ml_problems import PAPER_DATASETS, load_logistic

FIELDS = ["dataset", "N", "n", "nnz", "algorithm", "iter", "nfev", "f_final",
          "gnorm0", "gnorm_final", "success", "msg", "stop_reason",
          "cpu_median", "cpu_min", "cpu_max", "cpu_q1", "cpu_q3", "repeats",
          "cpu_all", "path"]


def write_env(path, args):
    with open(path, "w") as fh:
        fh.write(f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"python: {sys.version.split()[0]}\nnumpy: {np.__version__}\n"
                 f"scipy: {scipy.__version__}\nplatform: {platform.platform()}\n"
                 f"processor: {platform.processor() or platform.machine()}\n"
                 f"BLAS threads (OMP_NUM_THREADS): {blas_threads()}\n")
        try:
            import sklearn
            fh.write(f"scikit-learn: {sklearn.__version__}\n")
        except ImportError:
            pass
        fh.write(f"args: {vars(args)}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=".", help="folder holding the LIBSVM files")
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    ap.add_argument("--algorithms", nargs="+", default=MAIN_ALGORITHMS)
    ap.add_argument("--repeats", type=int, default=5, help="timed runs per pair")
    ap.add_argument("--maxit", type=int, default=1000)
    ap.add_argument("--m", type=int, default=5, help="memory size")
    ap.add_argument("--gtol", type=float, default=1e-6)
    ap.add_argument("--download", action="store_true",
                    help="download missing data sets from the LIBSVM site")
    ap.add_argument("--out", default="results_logistic")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    write_env(os.path.join(args.out, "logistic_env.txt"), args)
    base = common_opts(gtol=args.gtol, xtol=1e-6, ftol=1e-16, maxit=args.maxit, m=args.m)
    reg = algorithm_registry(base)
    unknown = [a for a in args.algorithms if a not in reg]
    if unknown:
        sys.exit(f"unknown algorithms {unknown}; available: {list(reg)}")

    csv_path = os.path.join(args.out, "logistic_results.csv")
    hist_path = os.path.join(args.out, "logistic_histories.pkl")
    histories = {}
    if os.path.isfile(hist_path):
        with open(hist_path, "rb") as fh:
            histories = pickle.load(fh)
    done = set()
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as fh:
            done = {(r["dataset"], r["algorithm"]) for r in csv.DictReader(fh)}
    new_file = not os.path.isfile(csv_path)
    fcsv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    for name in args.datasets:
        todo = [a for a in args.algorithms if (name, a) not in done]
        if not todo:
            print(f"[{name}] already done, skipped")
            continue
        try:
            prob, path = load_logistic(name, args.data_dir, download=args.download)
        except Exception as exc:                       # missing file etc.
            print(f"[{name}] SKIPPED: {exc}")
            continue
        x0 = np.zeros(prob.n)
        f0, g0 = prob(x0)
        g0n = float(np.linalg.norm(g0))
        print(f"\n[{name}] N={prob.N} n={prob.n} nnz={prob.A.nnz} "
              f"f0={f0:.6e} ||g0||={g0n:.3e}")
        print(f"  {'algorithm':<12}{'iter':>6}{'nfev':>7}{'f':>15}{'||g||':>11}"
              f"{'cpu(med)':>10}  status")
        for alg in todo:
            solver, opts = reg[alg]
            times, first, err = [], None, None
            for r in range(max(1, args.repeats)):
                try:
                    x, f, g, Out, t = run_solver(solver, x0, prob, opts)
                except Exception as exc:
                    err = repr(exc)
                    break
                times.append(t)
                if first is None:
                    first = (x, f, g, Out)
            if first is None:
                row = dict(dataset=name, N=prob.N, n=prob.n, nnz=prob.A.nnz,
                           algorithm=alg, msg="Error: " + str(err), success=False,
                           path=path)
                writer.writerow(row); fcsv.flush()
                print(f"  {alg:<12} ERROR {err}")
                continue
            x, f, g, Out = first
            gn = float(np.linalg.norm(g))
            row = dict(dataset=name, N=prob.N, n=prob.n, nnz=prob.A.nnz,
                       algorithm=alg, iter=int(Out.iter), nfev=int(Out.nfe),
                       f_final=f, gnorm0=g0n, gnorm_final=gn,
                       success=is_success(gn, args.gtol), msg=Out.msg,
                       stop_reason=getattr(Out, "stopReason", ""), path=path,
                       **cpu_stats(times))
            writer.writerow(row); fcsv.flush()
            histories[(name, alg)] = {
                "gnorm": np.r_[g0n, np.asarray(Out.nrmG, dtype=float)],
                "f": np.asarray(Out.f, dtype=float)}
            with open(hist_path, "wb") as fh:
                pickle.dump(histories, fh)
            print(f"  {alg:<12}{row['iter']:>6}{row['nfev']:>7}{f:>15.8e}{gn:>11.3e}"
                  f"{row['cpu_median']:>10.4f}  {Out.msg}"
                  f"{'' if row['success'] else '  (target not met)'}")
    fcsv.close()
    print(f"\nresults: {csv_path}\nhistories: {hist_path}")


if __name__ == "__main__":
    main()
