"""
CC-LBFGS solver: L-BFGS with the curvature-centered (CC) scaling of the
initial inverse-Hessian approximation.

Calling convention (shared by all solvers in this folder):

    x, f, g, Out = fminCCLBFGS_Loop(x0, fun, opts)

where ``fun(x, *args)`` returns ``(f, g)``.  The method is standard L-BFGS
with strong Wolfe line search; only the initial inverse-Hessian seed
``H0 = gamma_k I`` is changed by the deterministic CC scaling rule. The option
``scaleRule`` selects the single-pair rules used as baselines in the paper
('classical', 'bb1', 'gm', 'cheng-li'); the default 'cc' is CC-LBFGS.
"""

import numpy as np

from ls_csrch import WorkLS, ls_csrch
from ls_safe import wolfe_search


class OutputStruct:
    """Output container used by the benchmark framework."""

    def __init__(self):
        self.f = []
        self.nrmG = []
        self.xitr = []
        self.nfe = 0
        self.nge = 0
        self.nrmg = 0.0
        self.iter = 0
        self.msg = ""
        self.gamma = []
        self.gammaLS = []
        self.gammaLC = []
        self.scaleEta = []
        self.scaleSpread = []
        self.stp = []
        self.stopReason = ""
        self.diag = None


def _as_scalar(value):
    return float(np.asarray(value, dtype=float).reshape(()))


def _as_vector(value):
    return np.asarray(value, dtype=float).reshape(-1)


def _finite_or_default(value, default):
    value = float(value)
    return value if np.isfinite(value) else default


def _bounded(value, lower, upper):
    return min(max(float(value), lower), upper)


def fminCCLBFGS_Loop(x, fun, opts=None, *args):
    """
    Minimize an unconstrained smooth objective with CC-LBFGS.

    Parameters
    ----------
    x : array_like
        Initial point.
    fun : callable
        Objective wrapper returning ``(f, g)``.
    opts : dict, optional
        Solver options. Important scaling
        options are ``scaleDecay``, ``scaleEtaMax``, ``scaleFloor``,
        ``scaleCeil`` and ``curvTol``.
    *args
        Extra positional arguments passed to ``fun``.
    """

    if opts is None:
        opts = {}

    xtol = opts.get("xtol", 1e-6)
    gtol = opts.get("gtol", 1e-6)
    ftol = opts.get("ftol", 1e-16)
    maxit = int(opts.get("maxit", 1000))
    storeitr = opts.get("storeitr", 0)
    record = opts.get("record", 0)
    itPrint = int(opts.get("itPrint", 1))
    m = max(0, int(round(opts.get("m", 5))))
    # Diagnostics only record quantities; they never change the iterates.
    diagnostics = bool(opts.get("diagnostics", False))

    parsls = {
        "ftol": opts.get("rho1", 1e-4),
        "gtol": opts.get("rho2", 0.9),
    }

    scaleDecay = opts.get("scaleDecay", 0.85)
    scaleEtaMax = opts.get("scaleEtaMax", 0.25)
    scaleFloor = opts.get("scaleFloor", 1e-12)
    scaleCeil = opts.get("scaleCeil", 1e12)
    curvTol = opts.get("curvTol", 1e-12)
    # Pair acceptance (Algorithm 1, line 16): a pair is stored iff
    #   (a) s'y > curvTol * ||s|| * ||y||      (relative test, curvRule='rel')
    #   (b) s'y >= cautiousEps * ||s||^2       (cautious test)
    # curvRule='abs1' (s'y > curvTol*max(1, ||s||*||y||)) with cautiousEps=0 gives an
    # older acceptance rule that is not used in the paper.
    cautiousEps = float(opts.get("cautiousEps", 1e-10))
    curvRule = opts.get("curvRule", "rel")
    # Ablation: fixed mixing weight instead of min(etaMax, spread/(1+spread)).
    # None = adaptive rule (default); 0 = multi-secant only; 1 = log-centering only.
    scaleEtaFixed = opts.get("scaleEtaFixed", None)
    # Ablation: scaleProject=False skips the projection (20)-(21) and uses the
    # raw geometric mixture (only a positivity/finiteness fallback remains).
    scaleProject = bool(opts.get("scaleProject", True))
    # Scalar rule for H_k^(0) = gamma_k I. 'cc' = proposed rule (default). The
    # other rules are single-pair baselines run inside the same algorithm (same
    # acceptance test, line search and global bounds), so that only gamma_k differs:
    #   'classical' gamma = s'y / y'y          (newest pair; standard L-BFGS)
    #   'bb1'       gamma = s's / s'y          (newest pair; long BB step)
    #   'gm'        gamma = ||s|| / ||y||      (newest pair; geometric mean of the
    #                                           two BB steps = single-pair log-centering)
    #   'cheng-li'  pairs (s_i, gamma_i y_i), gamma_i = s_i'y_i / y_i'y_i, i.e. the
    #               spectral-scaling secant equation B s = gamma y of Cheng & Li (2010)
    #               used for every stored pair, with H^(0) = I
    scaleRule = str(opts.get("scaleRule", "cc")).lower()
    if scaleRule not in ("cc", "classical", "bb1", "gm", "cheng-li"):
        raise ValueError(f"unknown scaleRule '{scaleRule}'")

    scaleDecay = _finite_or_default(scaleDecay, 0.85)
    if scaleDecay <= 0.0 or scaleDecay > 1.0:
        scaleDecay = 0.85

    scaleEtaMax = _finite_or_default(scaleEtaMax, 0.25)
    if scaleEtaMax < 0.0 or scaleEtaMax > 1.0:
        scaleEtaMax = 0.25

    scaleFloor = _finite_or_default(scaleFloor, 1e-12)
    if scaleFloor <= 0.0:
        scaleFloor = 1e-12

    scaleCeil = _finite_or_default(scaleCeil, 1e12)
    if scaleCeil <= scaleFloor:
        scaleCeil = 1e12

    curvTol = _finite_or_default(curvTol, 1e-12)
    if curvTol <= 0.0:
        curvTol = 1e-12

    x = _as_vector(x)
    f, g = fun(x, *args)
    f = _as_scalar(f)
    g = _as_vector(g)
    nrmx = np.linalg.norm(x)

    Out = OutputStruct()
    Out.f = [f]
    Out.nfe = 1
    Out.msg = "MaxIter"
    Out.nrmg = np.linalg.norm(g)
    if storeitr:
        Out.xitr = [x.copy()]

    initial_gnorm = np.linalg.norm(g)
    if initial_gnorm <= gtol:
        Out.nrmg = initial_gnorm
        Out.iter = 0
        Out.nge = Out.nfe
        Out.msg = "Converge"
        return x, f, g, Out

    n = x.size
    SK = np.zeros((m, n))  # row i = s_i (contiguous)
    YK = np.zeros((m, n))  # row i = y_i (contiguous)
    rho = np.zeros(m)
    # per-pair scalars s_i'y_i, y_i'y_i, s_i's_i, cached when the pair is stored,
    # so that the scaling costs O(m) per iteration instead of O(mn)
    ys_c = np.zeros(m)
    yy_c = np.zeros(m)
    ss_c = np.zeros(m)
    istore = 0
    status = 0
    perm = []
    tiny = np.finfo(float).tiny
    eps = np.finfo(float).eps
    mpsc_info = {"computed": False}
    if diagnostics:
        Out.diag = {
            "proj_active": [],       # final gamma differs from the raw mixture
            "raw_outside_data": [],  # raw mixture outside [min ys/yy, max ss/ys]
            "eta_capped": [],        # eta_k reached scaleEtaMax
            "sd_restart": 0,         # steepest-descent restarts (d'g >= 0)
            "cand_curv": [],         # ys/ss of every candidate pair
            "cand_accepted": [],     # accepted by the current curvature test
        }

    def compute_single_pair_gamma():
        mpsc_info["computed"] = False
        if status == 0 or scaleRule == "cheng-li":
            return 1.0, 1.0, 1.0, 0.0, 0.0
        kk = perm[status - 1]                      # newest stored pair
        ys_, yy_, ss_ = ys_c[kk], yy_c[kk], ss_c[kk]
        if scaleRule == "classical":
            gam = ys_ / yy_
        elif scaleRule == "bb1":
            gam = ss_ / ys_
        else:                                      # 'gm'
            gam = np.sqrt(ss_ / yy_)
        gam = _bounded(gam, scaleFloor, scaleCeil)
        if not np.isfinite(gam) or gam <= 0.0:
            gam = _bounded(1.0, scaleFloor, scaleCeil)
        return gam, gam, gam, 0.0, 0.0

    def compute_mpsc_gamma():
        if scaleRule != "cc":
            return compute_single_pair_gamma()
        mpsc_info["computed"] = False
        gamma = 1.0
        gamma_ls = 1.0
        gamma_lc = 1.0
        eta = 0.0
        spread = 0.0

        if status == 0:
            return gamma, gamma_ls, gamma_lc, eta, spread

        wsum_ys = 0.0
        wsum_yy = 0.0
        loglam = []
        gamma_bb1 = []
        gamma_bb2 = []

        for ii, kk in enumerate(perm[:status], start=1):
            ysi = ys_c[kk]
            yyi = yy_c[kk]
            ssi = ss_c[kk]

            if ysi > 0.0 and yyi > 0.0 and ssi > 0.0:
                age = status - ii
                cos2 = (ysi * ysi) / (yyi * ssi)
                cos2 = min(1.0, max(0.0, cos2))
                wi = (scaleDecay ** age) * cos2
                wsum_ys += wi * ysi
                wsum_yy += wi * yyi
                loglam.append(np.log(max(tiny, ysi / ssi)))
                gamma_bb1.append(ysi / yyi)
                gamma_bb2.append(ssi / ysi)

        if wsum_yy <= 0.0 or not loglam:
            return gamma, gamma_ls, gamma_lc, eta, spread

        gamma_ls = wsum_ys / wsum_yy
        lam_min_log = min(loglam)
        lam_max_log = max(loglam)
        spread = lam_max_log - lam_min_log
        gamma_lc = float(np.exp(-0.5 * (lam_min_log + lam_max_log)))
        if scaleEtaFixed is None:
            eta = min(scaleEtaMax, spread / (1.0 + spread))
        else:
            eta = float(scaleEtaFixed)

        raw_gamma = float(
            np.exp(
                (1.0 - eta) * np.log(max(tiny, gamma_ls))
                + eta * np.log(max(tiny, gamma_lc))
            )
        )

        data_lo = min(gamma_bb1)
        data_hi = max(gamma_bb2)
        lower = max(scaleFloor, data_lo)
        upper = min(scaleCeil, data_hi)
        if (
            not np.isfinite(lower)
            or not np.isfinite(upper)
            or lower > upper
        ):
            lower = scaleFloor
            upper = scaleCeil

        gamma = _bounded(raw_gamma, lower, upper) if scaleProject else raw_gamma
        if not np.isfinite(gamma) or gamma <= 0.0:
            gamma = _bounded(1.0, scaleFloor, scaleCeil)

        mpsc_info.update(computed=True, raw=raw_gamma,
                         data_lo=data_lo, data_hi=data_hi)

        return gamma, gamma_ls, gamma_lc, eta, spread

    def apply_lbfgs(v, gamma_seed):
        q = v.copy()
        alpha = np.zeros(status)

        for di in range(status - 1, -1, -1):
            kk = perm[di]
            alpha[di] = rho[kk] * float(SK[kk] @ q)
            q = q - alpha[di] * YK[kk]

        Hv = gamma_seed * q

        for di in range(status):
            kk = perm[di]
            beta = rho[kk] * float(YK[kk] @ Hv)
            Hv = Hv + SK[kk] * (alpha[di] - beta)

        return Hv

    if record == 1:
        header = (
            f"{'iter':>5s}  {'stp':>6s}  {'obj':>10s}  {'diffx':>6s}  "
            f"{'nrmG':>6s}  {'gamma':>6s}  {'eta':>6s}  {'sprd':>6s}"
        )

    itr = 0
    for itr in range(1, maxit + 1):
        xp = x.copy()
        nrmxp = nrmx
        fp = f
        gp = g.copy()

        gamma_k, gamma_ls, gamma_lc, eta_k, spread_k = compute_mpsc_gamma()
        if status == 0:
            d = -gamma_k * g
        else:
            d = apply_lbfgs(-g, gamma_k)

        deriv0 = float(d @ g)
        restarted = not np.isfinite(deriv0) or deriv0 >= 0.0
        if diagnostics:
            if restarted:
                Out.diag["sd_restart"] += 1
            elif mpsc_info["computed"]:
                raw = mpsc_info["raw"]
                rtol = 1e-12
                Out.diag["proj_active"].append(
                    abs(gamma_k - raw) > rtol * max(abs(raw), tiny))
                Out.diag["raw_outside_data"].append(
                    raw < mpsc_info["data_lo"] * (1.0 - rtol)
                    or raw > mpsc_info["data_hi"] * (1.0 + rtol))
                Out.diag["eta_capped"].append(eta_k >= scaleEtaMax - 1e-15)
        if restarted:
            d = -g
            gamma_k = 1.0
            gamma_ls = 1.0
            gamma_lc = 1.0
            eta_k = 0.0
            spread_k = 0.0
            deriv0 = float(d @ g)

        normd = np.linalg.norm(d)
        if normd <= eps or deriv0 >= 0.0:
            Out.msg = "ZeroDirection"
            break

        workls = WorkLS()
        workls.task = 1
        deriv = deriv0
        stp = 1.0

        stp, x, f, g, nfe_ls, ls_ok, ls_info = wolfe_search(fun, args, xp, fp, gp, d, deriv, parsls)
        Out.nfe += nfe_ls
        if not ls_ok:
            Out.nrmg = np.linalg.norm(g)
            Out.msg = "LineSearchFail"
            break

        nrms = stp * normd
        diffX = nrms / max(nrmxp, 1.0)
        nrmG = np.linalg.norm(g)
        Out.nrmg = nrmG
        Out.f.append(f)
        Out.nrmG.append(nrmG)
        Out.gamma.append(gamma_k)
        Out.gammaLS.append(gamma_ls)
        Out.gammaLC.append(gamma_lc)
        Out.scaleEta.append(eta_k)
        Out.scaleSpread.append(spread_k)
        Out.stp.append(stp)
        if storeitr:
            Out.xitr.append(x.copy())
        nrmx = np.linalg.norm(x)

        grad_stop = (diffX < xtol) and (nrmG < gtol)
        ftol_stop = abs(fp - f) / (abs(fp) + 1.0) < ftol
        cstop = grad_stop or ftol_stop

        if record == 1 and (cstop or itr == 1 or itr == maxit or itr % itPrint == 0):
            if itr == 1 or (itr % (20 * itPrint) == 0 and itr != maxit and not cstop):
                print("\n" + header)
            print(
                f"{itr:4d}  {stp:+2.1e}  {f:+2.1e}  {diffX:+2.1e}  "
                f"{nrmG:+2.1e}  {gamma_k:+2.1e}  {eta_k:+2.1e}  {spread_k:+2.1e}"
            )

        if cstop:
            Out.msg = "Converge"
            Out.stopReason = "grad" if grad_stop else "ftol"
            break

        ynew = g - gp
        snew = x - xp
        ys = float(ynew @ snew)
        yy = float(ynew @ ynew)
        ss = float(snew @ snew)
        if curvRule == "rel":
            curv_ok = ys > curvTol * np.sqrt(yy * ss)
        else:
            curv_ok = ys > curvTol * max(1.0, np.sqrt(yy * ss))
        accept = curv_ok and yy > 0.0 and ss > 0.0 and m > 0
        if cautiousEps > 0.0:
            accept = accept and ys >= cautiousEps * ss

        if diagnostics:
            Out.diag["cand_curv"].append(ys / ss if ss > 0.0 else np.nan)
            Out.diag["cand_accepted"].append(bool(accept))

        if accept:
            istore += 1
            pos = istore % m
            if pos == 0:
                pos = m
            pos -= 1

            if scaleRule == "cheng-li":
                # store the spectrally scaled pair (s, c*y), c = s'y/y'y
                c = ys / yy
                ynew = c * ynew
                ys, yy = c * ys, c * c * yy
            SK[pos] = snew
            YK[pos] = ynew
            rho[pos] = 1.0 / ys
            ys_c[pos] = ys
            yy_c[pos] = yy
            ss_c[pos] = ss

            if istore <= m:
                status = istore
                perm.append(pos)
            else:
                status = m
                perm = perm[1:] + [perm[0]]

    Out.iter = itr
    Out.nge = Out.nfe
    return x, f, g, Out
