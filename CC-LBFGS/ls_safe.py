"""
Safeguarded strong-Wolfe line search shared by all compared solvers.

It drives the same More-Thuente routine (ls_csrch, MINPACK-2) that the solvers
used before and returns the same point in the normal case (CONVERGENCE).
Two safeguards are added, identically for every method:

1. A trial point with non-finite f or gradient is never passed to ls_csrch.
   The trial step is divided by 10 and the search restarts from there
   (at most ``max_shrink`` times).
2. The returned (x, f, g) always belong to one evaluated point:
     - CONVERGENCE          -> the last evaluated point (unchanged behaviour)
     - WARNING (task = -1)  -> the last evaluated point if it decreases f,
                               otherwise the best evaluated point
     - EXCEED MAX ITERATIONS, input error, or exhausted shrinking
                            -> the best (lowest f) evaluated point
   The step is accepted only if that point gives f < f(xp); otherwise the
   search reports failure and the caller keeps xp.
"""

import numpy as np

from ls_csrch import WorkLS, ls_csrch


def wolfe_search(fun, args, xp, fp, gp, d, deriv0, parsls, stp0=1.0,
                 max_shrink=30):
    """
    Returns
    -------
    stp, x, f, g, nfe, ok, info
        ``ok`` is False when no evaluated point decreases f; then
        (x, f, g) = (xp, fp, gp) and stp = 0.
    """
    nfe = 0
    stp = float(stp0)
    shrinks = 0
    best = None   # (f, stp, x, g)
    last = None
    info = ""

    while True:
        workls = WorkLS()
        workls.task = 1
        f_ls, d_ls = fp, deriv0
        hit_nonfinite = False
        while True:
            try:
                stp, f_ls, d_ls, parsls, workls = ls_csrch(stp, f_ls, d_ls, parsls, workls)
            except ValueError as exc:   # input error, e.g. non-descent direction
                workls.task = -5
                workls.msg = str(exc)
                break
            if workls.task != 2:
                break
            x = xp + stp * d
            f, g = fun(x, *args)
            f = float(np.asarray(f, dtype=float).reshape(()))
            g = np.asarray(g, dtype=float).reshape(-1)
            nfe += 1
            if not (np.isfinite(f) and np.all(np.isfinite(g))):
                hit_nonfinite = True
                break
            last = (f, stp, x, g)
            if best is None or f < best[0]:
                best = last
            f_ls, d_ls = f, float(g @ d)

        if hit_nonfinite and shrinks < max_shrink:
            shrinks += 1
            stp = 0.1 * stp
            continue
        info = "NONFINITE" if hit_nonfinite else str(getattr(workls, "msg", ""))
        break

    if info == "CONVERGENCE" and last is not None:
        chosen = last
    elif workls.task == -1 and last is not None and last[0] < fp:
        chosen = last
    else:
        chosen = best

    if chosen is None or not chosen[0] < fp:
        return 0.0, xp, fp, gp, nfe, False, info or "NO DECREASE"

    f, stp, x, g = chosen
    return stp, x, f, g, nfe, True, info
