"""
LBFGSM optimization algorithm (Modified L-BFGS with Cautious Updating).

Reference: Florian Mannel (2025) "A Globalization of L-BFGS and the
Barzilai-Borwein Method for Nonconvex Unconstrained Optimization"

Key modifications:
1. Dynamic threshold: omega_k = min(c0, c1*||g||^c2) varies with gradient norm
2. Adaptive initial matrix: gamma_k selected from [gamma_k^-, gamma_k^+] and [omega_k, omega_k^{-1}]
3. BB steps as backup: Uses Barzilai-Borwein steps when L-BFGS not applicable
4. Strong global convergence: Every iteration is a descent step, local convergence guaranteed
"""

import numpy as np
import sys
from ls_csrch import ls_csrch, WorkLS
from ls_safe import wolfe_search


class OutputStruct:
    """Output structure for optimization results"""
    def __init__(self):
        self.f = []
        self.nrmG = []
        self.xitr = []
        self.nfe = 0
        self.nge = 0
        self.nrmg = 0
        self.iter = 0
        self.msg = ''


def fminLBFGSM_Loop(x, fun, opts=None, *args):
    """
    LBFGSM algorithm - Modified L-BFGS with cautious updating.

    Parameters
    ----------
    x : ndarray
        Initial point
    fun : callable
        Objective function returning (f, g)
    opts : dict, optional
        Options dictionary with additional LBFGSM-specific fields:
        - c0: LBFGSM cautious parameter (recommended: 1e-4)
        - c1: LBFGSM cautious parameter (recommended: 1)
        - c2: LBFGSM cautious parameter (must be < 1/(2m+2), recommended: 1/(2m+3))
        - linesearch: 'wolfe' or 'armijo' (default: 'wolfe')
        (plus standard L-BFGS options)
    *args : optional
        Additional arguments for fun

    Returns
    -------
    x, f, g, Out : Solution, function value, gradient, and output structure
    """

    if opts is None:
        opts = {}

    # Set default options
    xtol = opts.get('xtol', 1e-6)
    gtol = opts.get('gtol', 1e-6)
    ftol = opts.get('ftol', 1e-16)
    m = opts.get('m', 5)
    maxit = opts.get('maxit', 1000)
    storeitr = opts.get('storeitr', 0)
    record = opts.get('record', 0)
    itPrint = opts.get('itPrint', 1)
    linesearch_type = opts.get('linesearch', 'wolfe')

    # LBFGSM specific parameters (from Table 1 in paper)
    c0 = opts.get('c0', 1e-4)
    c1 = opts.get('c1', 1)
    c2 = opts.get('c2', 1.0 / (2 * m + 3))

    parsls = {}
    parsls['ftol'] = opts.get('rho1', 1e-4)
    parsls['gtol'] = opts.get('rho2', 0.9)

    # Parameter validation (from Assumption 4.3 in paper)
    if linesearch_type.lower() == 'armijo':
        if c2 >= 1.0 / (2 * m + 1):
            print(f'Warning: With Armijo line search, c2 should be < 1/(2m+1) = {1.0/(2*m+1):.4f} for convergence guarantee')
    elif linesearch_type.lower() == 'wolfe':
        if c2 >= 1.0 / (2 * m + 2):
            print(f'Warning: With Wolfe line search, c2 should be < 1/(2m+2) = {1.0/(2*m+2):.4f} for convergence guarantee')

    # Initialize
    x = np.asarray(x, dtype=float).flatten()
    f, g = fun(x, *args)
    g = np.asarray(g, dtype=float).flatten()
    nrmx = np.linalg.norm(x)

    Out = OutputStruct()
    Out.f = [f]
    Out.nfe = 1
    Out.nrmG = []
    Out.nrmg = np.linalg.norm(g)
    if storeitr:
        Out.xitr = [x.copy()]

    # Initialize L-BFGS storage
    n = len(x)
    SK = np.zeros((m, n))  # row i = s_i (contiguous)
    YK = np.zeros((m, n))  # row i = y_i (contiguous)
    QK = np.zeros(m)  # Store q(s^i, y^i) for cautious updating
    rho = np.zeros(m)
    istore = 0
    pos = 0
    status = 0
    perm = []

    # LBFGSM specific: BB step bounds
    gamma_minus = 0.0       # gamma_k^- (BB short step)
    gamma_plus = np.inf     # gamma_k^+ (BB long step)
    gamma_k = c0            # Initial scaling

    if record == 1:
        str_head = f"{'iter':>5s}  {'stp':>6s}  {'obj':>10s}  {'diffx':>6s}  {'nrmG':>6s}  {'omega':>6s}  {'task':>6s}\n"
        str_num = "%4d  %+2.1e  %+2.1e  %+2.1e  %+2.1e  %+2.1e  %2d\n"

    def LBFGSM_Hg_Loop(dv, omega_threshold):
        """Modified L-BFGS two-loop recursion with cautious updating"""
        q = dv.copy()
        alpha = np.zeros(status)
        used_pairs = np.zeros(status, dtype=bool)

        # Step A: First loop (backward) with cautious updating
        for di in range(status - 1, -1, -1):
            k = perm[di]
            # Cautious criterion: only use pairs with q_j >= omega_k (Algorithm LBFGSM, Line 6)
            if QK[k] >= omega_threshold:
                alpha[di] = (q @ SK[k]) * rho[k]
                q = q - alpha[di] * YK[k]
                used_pairs[di] = True
            else:
                alpha[di] = 0
                used_pairs[di] = False

        # Step B: Apply initial matrix H_k^(0) = gamma_k * I (Algorithm LBFGSM, Line 5)
        y = gamma_k * q

        # Step C: Second loop (forward)
        for di in range(status):
            k = perm[di]
            # Only process pairs used in first loop
            if used_pairs[di]:
                beta = rho[k] * (y @ YK[k])
                y = y + SK[k] * (alpha[di] - beta)

        return y

    Out.msg = 'MaxIter'
    for itr in range(1, maxit + 1):
        xp = x.copy()
        nrmxp = nrmx
        fp = f
        gp = g.copy()

        # Step 2.2: Compute dynamic threshold omega_k (Algorithm LBFGSM, Line 3)
        # Formula: omega_k = min{c0, c1*||∇f(x_k)||^c2}
        nrmG = np.linalg.norm(g)
        omega_k = min(c0, c1 * nrmG**c2)
        omega_k = min(max(omega_k, np.finfo(float).tiny), 1.0)

        # Step 2.3: Select initial matrix scaling gamma_k (Algorithm LBFGSM, Line 4)
        # Same rule as fminLBFGSM_Loop.m (choose_gamma with 'bb1'): the BB1 value
        # gamma^- (1 if unavailable) is projected onto
        # [gamma^-, gamma^+] ∩ [omega_k, 1/omega_k] when this set is nonempty,
        # and onto [omega_k, 1/omega_k] otherwise.
        candidate = gamma_minus
        if not np.isfinite(candidate) or candidate <= 0:
            candidate = 1.0
        interval_low = max(gamma_minus, omega_k)
        interval_high = min(gamma_plus, 1.0 / omega_k)
        if np.isfinite(interval_low) and np.isfinite(interval_high) and interval_low <= interval_high:
            gamma_k = min(max(candidate, interval_low), interval_high)
        else:
            gamma_k = min(max(candidate, omega_k), 1.0 / omega_k)

        # Step 2.4: Compute search direction with modified L-BFGS
        if istore == 0:
            d = -gamma_k * g
        else:
            d = LBFGSM_Hg_Loop(-g, omega_k)

        # Descent safeguard (same rule in all compared methods)
        deriv_chk = float(d @ g)
        if not np.isfinite(deriv_chk) or deriv_chk >= 0.0:
            d = -g

        # Step 2.5: Line search (Algorithm LBFGSM, Line 7)
        deriv = d @ g
        normd = np.linalg.norm(d)
        stp = 1.0

        if linesearch_type.lower() == 'armijo':
            # Armijo backtracking line search (from Table 1: beta=0.5)
            beta_armijo = 0.5
            workls = WorkLS()
            workls.task = 1

            while True:
                x_trial = xp + stp * d
                f_trial, g_trial = fun(x_trial, *args)
                g_trial = np.asarray(g_trial, dtype=float).flatten()
                Out.nfe += 1

                # Armijo condition: f(x+alpha*d) <= f(x) + sigma*alpha*∇f(x)^T*d
                if f_trial <= fp + parsls['ftol'] * stp * deriv:
                    x = x_trial
                    f = f_trial
                    g = g_trial
                    workls.task = 1
                    break

                # Backtrack
                stp = beta_armijo * stp
                if stp < 1e-16:
                    workls.task = -1
                    x = x_trial
                    f = f_trial
                    g = g_trial
                    break

        else:
            # Wolfe-Powell line search (using ls_csrch)
            workls = WorkLS()
            workls.task = 1

            stp, x, f, g, nfe_ls, ls_ok, ls_info = wolfe_search(fun, args, xp, fp, gp, d, deriv, parsls)
            Out.nfe += nfe_ls
            if not ls_ok:
                Out.nrmg = np.linalg.norm(g)
                Out.msg = 'LineSearchFail'
                break
            workls.task = 0

        # Update information
        nrms = stp * normd
        diffX = nrms / max(nrmxp, 1)
        nrmG = np.linalg.norm(g)
        Out.nrmg = nrmG
        Out.f.append(f)
        Out.nrmG.append(nrmG)
        if storeitr:
            Out.xitr.append(x.copy())
        nrmx = np.linalg.norm(x)

        # Check convergence
        cstop = ((diffX < xtol) and (nrmG < gtol)) or (abs(fp - f) / (abs(fp) + 1)) < ftol

        # Print
        if (record == 1) and (cstop or itr == 1 or itr == maxit or itr % itPrint == 0):
            if itr == 1 or (itr % (20 * itPrint) == 0 and itr != maxit and not cstop):
                print('\n' + str_head, end='')
            print(str_num % (itr, stp, f, diffX, nrmG, omega_k, workls.task), end='')

        if cstop:
            Out.msg = 'Converge'
            break

        # Step 2.10: Update L-BFGS history (Algorithm LBFGSM, Lines 9-15)
        ygk = g - gp
        s = x - xp
        ys = ygk @ s

        # Line 9: Curvature condition
        if ys > 0:
            istore += 1

            pos = istore % m
            if pos == 0:
                pos = m
            pos -= 1  # Convert to 0-based

            # Store new pair
            YK[pos] = ygk
            SK[pos] = s
            rho[pos] = 1.0 / ys

            # Line 10: Compute q(s_k, y_k) (Definition in paper)
            # q(s,y) = min{ y^T*s/||s||^2, y^T*s/||y||^2 }
            ss = s @ s
            yy = ygk @ ygk
            if ss > np.finfo(float).eps and yy > np.finfo(float).eps:
                QK[pos] = min(ys / ss, ys / yy)
            else:
                QK[pos] = 0

            # Update effective storage status and order
            if istore <= m:
                status = istore
                perm.append(pos)
            else:
                status = m
                perm = perm[1:] + [perm[0]]

            # Line 11: Update gamma_{k+1}^-, gamma_{k+1}^+ (Definition 2.1)
            gamma_minus = ys / yy  # BB short step
            gamma_plus = ss / ys   # BB long step

        else:
            # Line 13: Skip update
            gamma_minus = 0.0
            gamma_plus = np.inf

    Out.iter = itr
    Out.nge = Out.nfe

    return x, f, g, Out
