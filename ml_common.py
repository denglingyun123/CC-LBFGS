"""
Shared settings for the application experiments (logistic regression and
sparse signal recovery): algorithm registry, success test and timing.

The algorithm options mirror cutest_benchmark.py, so that the CUTEst runs and
the application runs use the same implementations and the same safeguards
(strong Wolfe search with the ls_safe wrapper, line 16 of Algorithm 1
in CC-LBFGS, textbook s'y > 0 rule in L-BFGS).
"""

import time
import numpy as np

from fminLBFGS_Loop import fminLBFGS_Loop
from fminLBFGSM_Loop import fminLBFGSM_Loop
from fminLBFGSD_Loop import fminLBFGSD_Loop
from fminCCLBFGS_Loop import fminCCLBFGS_Loop

MAIN_ALGORITHMS = ["L-BFGS", "LBFGSM", "L-BFGS-D", "CC-LBFGS"]


def common_opts(gtol=1e-6, xtol=1e-6, ftol=1e-16, maxit=1000, m=5):
    return {"gtol": gtol, "xtol": xtol, "ftol": ftol, "maxit": maxit, "m": m,
            "record": 0}


def algorithm_registry(base):
    """name -> (solver, opts). `base` holds the common stopping options."""
    cc = dict(base, linesearch="wolfe", scaleDecay=0.85, scaleEtaMax=0.25,
              scaleFloor=1e-12, scaleCeil=1e12, curvTol=1e-12,
              curvRule="rel", cautiousEps=1e-10)
    reg = {
        "L-BFGS":   (fminLBFGS_Loop, dict(base)),
        "LBFGSM":   (fminLBFGSM_Loop, dict(base, c0=1e-4, c1=1,
                                           c2=1.0 / (2 * base["m"] + 3),
                                           linesearch="wolfe")),
        "L-BFGS-D": (fminLBFGSD_Loop, dict(base, linesearch="wolfe",
                                           diagModified=True, diagEta=1e-1,
                                           diagPhi=1e-1, curvTol=1e-12)),
        "CC-LBFGS": (fminCCLBFGS_Loop, cc),
        # ablation / sensitivity variants (same names as in cutest_benchmark.py)
        "CC-eta0":    (fminCCLBFGS_Loop, dict(cc, scaleEtaMax=0.0)),   # multi-secant only
        "CC-eta0.1":  (fminCCLBFGS_Loop, dict(cc, scaleEtaMax=0.1)),
        "CC-eta0.25": (fminCCLBFGS_Loop, dict(cc, scaleEtaMax=0.25)),
        "CC-eta0.5":  (fminCCLBFGS_Loop, dict(cc, scaleEtaMax=0.5)),
        "CC-eta0.75": (fminCCLBFGS_Loop, dict(cc, scaleEtaMax=0.75)),
        "CC-fix0.25": (fminCCLBFGS_Loop, dict(cc, scaleEtaFixed=0.25)),
        "CC-fix0.5":  (fminCCLBFGS_Loop, dict(cc, scaleEtaFixed=0.5)), # fixed weight
        "CC-LC":      (fminCCLBFGS_Loop, dict(cc, scaleEtaFixed=1.0)), # log-centering only
        "CC-noproj":  (fminCCLBFGS_Loop, dict(cc, scaleProject=False)),
        # single-pair scalar rules inside the same algorithm (only gamma_k differs)
        "L-BFGS-C":   (fminCCLBFGS_Loop, dict(cc, scaleRule="classical")),
        "L-BFGS-BB1": (fminCCLBFGS_Loop, dict(cc, scaleRule="bb1")),
        "L-BFGS-GM":  (fminCCLBFGS_Loop, dict(cc, scaleRule="gm")),
        "L-BFGS-CL":  (fminCCLBFGS_Loop, dict(cc, scaleRule="cheng-li")),
    }
    for mm in (3, 10, 20):
        reg[f"CC-m{mm}"] = (fminCCLBFGS_Loop, dict(cc, m=mm))
        reg[f"L-BFGS-m{mm}"] = (fminLBFGS_Loop, dict(base, m=mm))
    return reg


def is_success(gnorm, gtol):
    """Common accuracy target used for all methods: finite ||g|| <= gtol."""
    return bool(np.isfinite(gnorm) and gnorm <= gtol)


def run_solver(solver, x0, fun, opts):
    """Run one solve and time it (wall-clock, perf_counter)."""
    t0 = time.perf_counter()
    x, f, g, Out = solver(np.array(x0, dtype=np.float64, copy=True), fun, dict(opts))
    t = time.perf_counter() - t0
    return x, float(f), np.asarray(g), Out, t


def cpu_stats(times):
    t = np.asarray(times, dtype=float)
    return {"cpu_median": float(np.median(t)), "cpu_min": float(t.min()),
            "cpu_max": float(t.max()), "cpu_q1": float(np.percentile(t, 25)),
            "cpu_q3": float(np.percentile(t, 75)), "repeats": int(t.size),
            "cpu_all": ";".join(f"{v:.6g}" for v in t)}


def blas_threads():
    import os
    return os.environ.get("OMP_NUM_THREADS", "?")
