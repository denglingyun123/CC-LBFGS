"""
L-BFGS-D based on diagonal BFGS updates.

The method maintains a diagonal Hessian approximation D_k and uses
H0 = alpha_k D_k^{-1} as the initial matrix in the standard L-BFGS
two-loop recursion.

Interface:
    x, f, g, Out = fminLBFGSD_Loop(x0, fun, opts)

where fun(x) returns (f, g).
"""

import numpy as np
from ls_csrch import ls_csrch, WorkLS
from ls_safe import wolfe_search


class OutputStruct:
    def __init__(self):
        self.f = []
        self.nrmG = []
        self.xitr = []
        self.nfe = 0
        self.nge = 0
        self.nrmg = 0.0
        self.iter = 0
        self.msg = ""
        self.seedScale = []


def _as_float_gradient(g):
    return np.asarray(g, dtype=float).reshape(-1)


def fminLBFGSD_Loop(x, fun, opts=None, *args):
    if opts is None:
        opts = {}

    xtol = opts.get("xtol", 1e-6)
    gtol = opts.get("gtol", 1e-6)
    ftol = opts.get("ftol", 1e-16)
    m = int(opts.get("m", 5))
    maxit = int(opts.get("maxit", 1000))
    storeitr = opts.get("storeitr", 0)
    record = opts.get("record", 0)
    itPrint = int(opts.get("itPrint", 1))
    linesearch_type = opts.get("linesearch", "wolfe").lower()

    if m < 1:
        raise ValueError("fminLBFGSD_Loop requires opts['m'] >= 1.")

    parsls = {
        "ftol": opts.get("rho1", 1e-4),
        "gtol": opts.get("rho2", 0.9),
    }

    useModified = opts.get("diagModified", True)
    diagEta = opts.get("diagEta", 1e-1)
    diagPhi = opts.get("diagPhi", 1e-1)
    diagMin = opts.get("diagMin", 1e-16)
    diagMax = opts.get("diagMax", 1e16)
    curvTol = opts.get("curvTol", 1e-12)
    # 'abs1' (default, original rule) or 'rel' (scale invariant, no max(1, .))
    curvRule = opts.get("curvRule", "abs1")

    x = np.asarray(x, dtype=float).reshape(-1)
    f, g = fun(x, *args)
    f = float(f)
    g = _as_float_gradient(g)
    nrmx = np.linalg.norm(x)

    Out = OutputStruct()
    Out.f = [f]
    Out.nfe = 1
    Out.nrmg = np.linalg.norm(g)
    if storeitr:
        Out.xitr = [x.copy()]

    n = x.size
    SK = np.zeros((m, n))  # row i = s_i (contiguous)
    YK = np.zeros((m, n))  # row i = y_i (contiguous)
    rho = np.zeros(m)
    istore = 0
    status = 0
    perm = []
    Ddiag = np.ones(n)

    def project_diag(d):
        d = np.asarray(d, dtype=float).copy()
        d[~np.isfinite(d)] = 1.0
        return np.minimum(np.maximum(d, diagMin), diagMax)

    def choose_y(delta, s, g_old):
        if not useModified:
            return delta
        ss = float(s @ s)
        if ss <= 0:
            return delta
        correction = max(-float(delta @ s) / ss, 0.0)
        return delta + correction * s + diagEta * np.linalg.norm(g_old) * s

    def seed_diagonal():
        latest = perm[status - 1]
        sLast = SK[latest]
        yLast = YK[latest]
        ysLast = float(yLast @ sLast)

        Drecip = 1.0 / project_diag(Ddiag)
        denom = float(yLast @ (Drecip * yLast))
        if denom > 0 and ysLast > 0:
            seedScale = ysLast / denom
        else:
            seedScale = 1.0

        h0diag = project_diag(seedScale * Drecip)
        return h0diag, seedScale

    def update_D(y, s, g_old):
        nonlocal Ddiag
        Ds = Ddiag * s
        denom1 = float(s @ Ds)
        denom2 = float(y @ s)
        if denom1 <= 0 or denom2 <= 0:
            return

        Dnew = Ddiag - (Ds * Ds) / denom1 + (y * y) / denom2
        if useModified:
            Dnew = Dnew + diagPhi * min(1.0, np.linalg.norm(g_old))
        Ddiag = project_diag(Dnew)

    def apply_lbfgs_vec(v, h0diag, idx):
        q = v.copy()
        cnt = len(idx)
        alpha = np.zeros(cnt)

        for ii in range(cnt - 1, -1, -1):
            kk = idx[ii]
            alpha[ii] = rho[kk] * (SK[kk] @ q)
            q = q - alpha[ii] * YK[kk]

        Hv = h0diag * q

        for ii in range(cnt):
            kk = idx[ii]
            beta = rho[kk] * (YK[kk] @ Hv)
            Hv = Hv + SK[kk] * (alpha[ii] - beta)

        return Hv

    if record == 1:
        header = f"{'iter':>5s}  {'stp':>6s}  {'obj':>10s}  {'diffx':>6s}  {'nrmG':>6s}  {'scale':>6s}  {'task':>6s}"

    Out.msg = "MaxIter"
    itr = 0
    eps = np.finfo(float).eps

    for itr in range(1, maxit + 1):
        xp = x.copy()
        nrmxp = nrmx
        fp = f
        gp = g.copy()

        if status == 0:
            h0diag = np.ones(n)
            seedScale = 1.0
            d = -g
        else:
            h0diag, seedScale = seed_diagonal()
            d = apply_lbfgs_vec(-g, h0diag, perm[:status])

        deriv0 = float(d @ g)
        if (not np.isfinite(deriv0)) or deriv0 >= -eps * max(1.0, np.linalg.norm(d)) * max(1.0, np.linalg.norm(g)):
            d = -g

        deriv = float(d @ g)
        normd = np.linalg.norm(d)
        stp = 1.0

        if linesearch_type == "armijo":
            beta_armijo = 0.5
            task = 1
            while True:
                x_trial = xp + stp * d
                f_trial, g_trial = fun(x_trial, *args)
                f_trial = float(f_trial)
                g_trial = _as_float_gradient(g_trial)
                Out.nfe += 1

                if f_trial <= fp + parsls["ftol"] * stp * deriv:
                    x = x_trial
                    f = f_trial
                    g = g_trial
                    task = 1
                    break

                stp *= beta_armijo
                if stp < 1e-16:
                    x = x_trial
                    f = f_trial
                    g = g_trial
                    task = -1
                    break
        else:
            workls = WorkLS()
            workls.task = 1
            stp, x, f, g, nfe_ls, ls_ok, ls_info = wolfe_search(fun, args, xp, fp, gp, d, deriv, parsls)
            Out.nfe += nfe_ls
            if not ls_ok:
                Out.nrmg = np.linalg.norm(g)
                Out.msg = "LineSearchFail"
                break
            task = 0

        nrms = stp * normd
        diffX = nrms / max(nrmxp, 1.0)
        nrmG = np.linalg.norm(g)

        Out.nrmg = nrmG
        Out.f.append(f)
        Out.nrmG.append(nrmG)
        Out.seedScale.append(seedScale)
        if storeitr:
            Out.xitr.append(x.copy())
        nrmx = np.linalg.norm(x)

        cstop = ((diffX < xtol) and (nrmG < gtol)) or (abs(fp - f) / (abs(fp) + 1.0) < ftol)

        if record == 1 and (cstop or itr == 1 or itr == maxit or itr % itPrint == 0):
            if itr == 1 or (itr % (20 * itPrint) == 0 and itr != maxit and not cstop):
                print("\n" + header)
            print(f"{itr:4d}  {stp:+2.1e}  {f:+2.1e}  {diffX:+2.1e}  {nrmG:+2.1e}  {seedScale:+2.1e}  {task:2d}")

        if cstop:
            Out.msg = "Converge"
            break

        delta = g - gp
        s = x - xp
        ypair = choose_y(delta, s, gp)
        ys = float(ypair @ s)
        ns = np.linalg.norm(s)
        ny = np.linalg.norm(ypair)

        if curvRule == "rel":
            pair_ok = ys > curvTol * ns * ny
        else:
            pair_ok = ys > curvTol * max(1.0, ns) * max(1.0, ny)
        if pair_ok:
            update_D(ypair, s, gp)

            istore += 1
            pos = istore % m
            if pos == 0:
                pos = m
            pos -= 1

            SK[pos] = s
            YK[pos] = ypair
            rho[pos] = 1.0 / ys

            if istore <= m:
                status = istore
                perm.append(pos)
            else:
                status = m
                perm = perm[1:m] + [perm[0]]

    Out.iter = itr
    Out.nge = Out.nfe
    return x, f, g, Out

