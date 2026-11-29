"""
Sparse signal recovery experiments, with several independent random instances per value of alpha.

Dual of  min ||x||_1 + ||x||^2/(2 alpha)  s.t.  Ax = b :
    phi(y) = -b^T y + (alpha/2) ||A^T y - P_[-1,1](A^T y)||^2,
    x(y)   = alpha (A^T y - P_[-1,1](A^T y)),   grad phi(y) = A x(y) - b.

Instance i uses seed = --seed + i: A (p x q) with N(0,1) entries, a sparse u
with round(sparsity*q) N(0,1) nonzeros, b = A u, y0 = A x0 - b with x0 ~ N(0,I).
The same instances are used for every alpha and every algorithm.

Stopping/success test (common to all methods): ||grad phi(y)|| = ||A x(y) - b||
<= gtol_rel * ||b|| (default gtol_rel = 1e-6), together with the usual
displacement and stagnation tests. An absolute 1e-6 cannot be reached in double
precision here (||b|| ~ 2e2, attainable ||grad|| ~ 1e-8 ||b||).

For each (alpha, instance, algorithm): one run that stores the iterates gives
the counts and the error history ||x(y_k) - u||; then --repeats timed runs
(iterates not stored) give the wall-clock time. Runs are serial, BLAS single-threaded.

Examples
--------
  python run_basis_pursuit.py                       # 6 alphas x 20 instances
  python run_basis_pursuit.py --alphas 5 30 --instances 5 --repeats 1

Outputs (in --out): bp_results.csv, bp_histories.pkl, bp_env.txt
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
from ml_problems import BasisPursuitDual, make_bp_instance

FIELDS = ["alpha", "instance", "seed", "algorithm", "norm_b", "gtol", "iter",
          "nfev", "f_final", "gnorm_final", "success", "msg", "stop_reason", "err0", "err_final",
          "relerr_final", "cpu_median", "cpu_min", "cpu_max", "cpu_q1", "cpu_q3",
          "repeats", "cpu_all"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alphas", nargs="+", type=float, default=[5, 10, 15, 20, 25, 30])
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--seed", type=int, default=97006855, help="seed of instance 0")
    ap.add_argument("--p", type=int, default=512)
    ap.add_argument("--q", type=int, default=1024)
    ap.add_argument("--sparsity", type=float, default=0.1)
    ap.add_argument("--algorithms", nargs="+", default=MAIN_ALGORITHMS)
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per triple")
    ap.add_argument("--maxit", type=int, default=1000)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--gtol-rel", type=float, default=1e-6,
                    help="stop/success when ||A x(y) - b|| <= gtol_rel*||b||")
    ap.add_argument("--xtol", type=float, default=1e-8)
    ap.add_argument("--out", default="results_bp")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bp_env.txt"), "w") as fh:
        fh.write(f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                 f"python: {sys.version.split()[0]}\nnumpy: {np.__version__}\n"
                 f"scipy: {scipy.__version__}\nplatform: {platform.platform()}\n"
                 f"processor: {platform.processor() or platform.machine()}\n"
                 f"BLAS threads (OMP_NUM_THREADS): {blas_threads()}\n"
                 f"RNG: numpy.random.default_rng (PCG64), seeds {args.seed}.."
                 f"{args.seed + args.instances - 1}\nargs: {vars(args)}\n")

    reg = algorithm_registry(common_opts(m=args.m))
    unknown = [a for a in args.algorithms if a not in reg]
    if unknown:
        sys.exit(f"unknown algorithms {unknown}; available: {list(reg)}")

    csv_path = os.path.join(args.out, "bp_results.csv")
    hist_path = os.path.join(args.out, "bp_histories.pkl")
    histories = {}
    if os.path.isfile(hist_path):
        with open(hist_path, "rb") as fh:
            histories = pickle.load(fh)
    done = set()
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as fh:
            done = {(float(r["alpha"]), int(r["instance"]), r["algorithm"])
                    for r in csv.DictReader(fh)}
    new_file = not os.path.isfile(csv_path)
    fcsv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    t_start = time.time()
    for inst in range(args.instances):
        seed = args.seed + inst
        A, u, b, y0 = make_bp_instance(seed, args.p, args.q, args.sparsity)
        nu = float(np.linalg.norm(u))
        nb = float(np.linalg.norm(b))
        gtol = args.gtol_rel * nb
        reg = algorithm_registry(common_opts(gtol=gtol, xtol=args.xtol, ftol=1e-16,
                                             maxit=args.maxit, m=args.m))
        for alpha in args.alphas:
            todo = [a for a in args.algorithms if (float(alpha), inst, a) not in done]
            if not todo:
                continue
            prob = BasisPursuitDual(A, b, alpha)
            err0 = float(np.linalg.norm(prob.primal(y0) - u))
            line = [f"inst {inst:2d} alpha {alpha:g}:"]
            for alg in todo:
                solver, opts = reg[alg]
                row = dict(alpha=alpha, instance=inst, seed=seed, algorithm=alg,
                           norm_b=nb, gtol=gtol, err0=err0)
                try:
                    # run 1: store iterates -> counts + error history (not timed)
                    y, f, g, Out, _ = run_solver(solver, y0, prob, dict(opts, storeitr=1))
                    errs = np.array([np.linalg.norm(prob.primal(yk) - u)
                                     for yk in Out.xitr])
                    # timed runs without stored iterates
                    times = [run_solver(solver, y0, prob, dict(opts, storeitr=0))[4]
                             for _ in range(max(1, args.repeats))]
                except Exception as exc:
                    row.update(msg="Error: " + repr(exc), success=False)
                    writer.writerow(row); fcsv.flush()
                    line.append(f"{alg}=ERROR")
                    continue
                gn = float(np.linalg.norm(g))
                row.update(iter=int(Out.iter), nfev=int(Out.nfe), f_final=f,
                           gnorm_final=gn, success=is_success(gn, gtol),
                           msg=Out.msg, stop_reason=getattr(Out, "stopReason", ""),
                           err_final=float(errs[-1]), relerr_final=float(errs[-1] / nu),
                           **cpu_stats(times))
                writer.writerow(row); fcsv.flush()
                histories[(float(alpha), inst, alg)] = errs.astype(np.float32)
                line.append(f"{alg}={row['iter']}{'' if row['success'] else '*'}")
            with open(hist_path, "wb") as fh:
                pickle.dump(histories, fh)
            print("  ".join(line), f"[{time.time() - t_start:.0f}s]", flush=True)
    fcsv.close()
    print(f"\n(* = accuracy target ||grad|| <= {args.gtol_rel:g}*||b|| not met)\n"
          f"results: {csv_path}\nhistories: {hist_path}")


if __name__ == "__main__":
    main()
