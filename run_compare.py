"""
Parallel comparison of the algorithms on the CUTEst problems.

Each (problem, algorithm) pair is one task. Iteration and evaluation counts do
not depend on the machine, so running in parallel is fine here; CPU times in
the output are NOT comparable and are not used in the paper.

Success = finite final gradient norm <= gtol at the returned point.
The old rule (solver says 'Converge') is kept in column old_success.

Usage:
    python run_compare.py --all --max-iter 2000 --jobs 16
    python run_compare.py --problems ROSENBR,AKIVA --jobs 4
    python run_compare.py --all --jobs 16 --resume      # continue after interruption

Writes the CSV given by --out (one row per pair) and, next to it, a pickle file
with the BenchmarkResult objects (same base name, extension .pkl).
"""

import argparse
import csv
import os
import pickle
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

from cutest_benchmark import CUTEstBenchmark, BenchmarkResult

COLUMNS = ["problem", "n", "algorithm", "success", "old_success", "message",
           "iterations", "nfev", "final_gnorm", "initial_gnorm", "final_f",
           "cpu_time", "error"]

_BENCH = None
_TIMEOUT = 600


class _Timeout(BaseException):
    """BaseException so the benchmark's own `except Exception` cannot swallow it."""


def _on_alarm(signum, frame):
    raise _Timeout()


def run_pair(pair):
    prob, algo = pair
    if _TIMEOUT > 0:
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(_TIMEOUT)
    try:
        res = _BENCH.run_algorithm_on_problem(prob, algo)
    except _Timeout:
        res = BenchmarkResult(prob, algo, None)
        res.message = "Timeout"
    except Exception as exc:  # noqa: BLE001
        res = BenchmarkResult(prob, algo, None)
        res.message = f"Error: {exc}"
        res.error = str(exc)
    finally:
        if _TIMEOUT > 0:
            signal.alarm(0)
    return res


def to_row(r):
    return {
        "problem": r.problem_name, "n": r.dimension, "algorithm": r.algorithm_name,
        "success": int(bool(r.success)),
        "old_success": int(bool(getattr(r, "converge_flag", False))),
        "message": r.message, "iterations": r.iterations, "nfev": r.nfev,
        "final_gnorm": f"{r.final_gnorm:.3e}" if np.isfinite(r.final_gnorm) else r.final_gnorm,
        "initial_gnorm": (f"{r.initial_gnorm:.3e}"
                          if np.isfinite(getattr(r, "initial_gnorm", np.inf)) else "inf"),
        "final_f": f"{r.final_f:.6e}" if np.isfinite(r.final_f) else r.final_f,
        "cpu_time": f"{r.cpu_time:.4f}" if np.isfinite(r.cpu_time) else r.cpu_time,
        "error": r.error or "",
    }


def summarize(rows, algos):
    print("\n" + "=" * 78)
    print(f"{'algorithm':<12s} {'pairs':>6s} {'success':>8s} {'old rule':>9s} "
          f"{'LSFail':>7s} {'MaxIter':>8s} {'Timeout':>8s} {'Error':>6s}")
    print("-" * 78)
    for a in algos:
        rs = [r for r in rows if r["algorithm"] == a]
        cnt = lambda pred: sum(1 for r in rs if pred(r))  # noqa: E731
        print(f"{a:<12s} {len(rs):>6d} {cnt(lambda r: r['success'] in ('1', 1)):>8d} "
              f"{cnt(lambda r: r['old_success'] in ('1', 1)):>9d} "
              f"{cnt(lambda r: r['message'] == 'LineSearchFail'):>7d} "
              f"{cnt(lambda r: r['message'] == 'MaxIter'):>8d} "
              f"{cnt(lambda r: r['message'] == 'Timeout'):>8d} "
              f"{cnt(lambda r: str(r['message']).startswith(('Error', 'Failed', 'Algorithm error'))):>6d}")
    print("=" * 78)
    # problems solved by every algorithm (basis of a fair profile)
    probs = sorted({r["problem"] for r in rows})
    ok = {(r["problem"], r["algorithm"]) for r in rows if r["success"] in ("1", 1)}
    allok = [p for p in probs if all((p, a) in ok for a in algos)]
    anyok = [p for p in probs if any((p, a) in ok for a in algos)]
    print(f"problems: {len(probs)}, solved by at least one: {len(anyok)}, "
          f"solved by all: {len(allok)}")


def main():
    global _BENCH, _TIMEOUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--problems", type=str, default=None)
    ap.add_argument("--max-dim", type=int, default=10000)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--algorithms", type=str, default=None,
                    help="comma list; default: all (4 methods + CC variants)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=str, default="compare.csv")
    args = ap.parse_args()

    _BENCH = CUTEstBenchmark(max_dimension=args.max_dim, max_iter=args.max_iter,
                             include_extra=True)
    _TIMEOUT = max(0, args.timeout)
    algos = ([a.strip() for a in args.algorithms.split(",")] if args.algorithms
             else list(_BENCH.algorithms.keys()))
    if args.problems:
        probs = [p.strip() for p in args.problems.split(",") if p.strip()]
    elif args.all:
        probs = _BENCH.get_cutest_problems(min_dim=2, max_dim=args.max_dim)
    else:
        raise SystemExit("Give --all or --problems.")

    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if args.resume and os.path.exists(out_path):
        with open(out_path, newline="") as fh:
            done = {(r["problem"], r["algorithm"]) for r in csv.DictReader(fh)}
    pairs = [(p, a) for p in probs for a in algos if (p, a) not in done]
    print(f"{len(probs)} problems x {len(algos)} algorithms; {len(done)} done, "
          f"{len(pairs)} to run; maxit = {args.max_iter}, jobs = {args.jobs}")

    results = []
    with open(out_path, "a" if done else "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if not done:
            w.writeheader()

        def handle(i, r):
            results.append(r)
            w.writerow(to_row(r))
            fh.flush()
            tag = "OK  " if r.success else "fail"
            print(f"[{i}/{len(pairs)}] {tag} {r.problem_name:<14s} {r.algorithm_name:<11s} "
                  f"{r.message:<15s} it={r.iterations} g={r.final_gnorm:.2e}", flush=True)

        if args.jobs <= 1:
            for i, pr in enumerate(pairs, 1):
                handle(i, run_pair(pr))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                futs = [pool.submit(run_pair, pr) for pr in pairs]
                for i, fut in enumerate(as_completed(futs), 1):
                    try:
                        handle(i, fut.result())
                    except Exception as exc:  # noqa: BLE001
                        print(f"[{i}/{len(pairs)}] worker error: {exc}", flush=True)

    with open(out_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    summarize(rows, algos)

    pkl = os.path.splitext(out_path)[0] + ".pkl"
    old = []
    if args.resume and os.path.exists(pkl):
        with open(pkl, "rb") as fh:
            old = pickle.load(fh)["results"]
    with open(pkl, "wb") as fh:
        pickle.dump({"results": old + results, "max_dimension": args.max_dim,
                     "max_iter": args.max_iter, "time_limit": _TIMEOUT,
                     "algorithms": algos, "timestamp": datetime.now().isoformat()}, fh)
    print(f"Wrote {out_path} and {pkl}")


if __name__ == "__main__":
    main()
