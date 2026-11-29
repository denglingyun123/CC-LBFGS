"""
L-BFGS optimization algorithm (unconstrained optimization).

L-BFGS is a limited-memory variant of BFGS that is more suitable for
large-scale problems. It stores only m vector pairs instead of the full
Hessian approximation.
"""

import numpy as np
import sys
from ls_csrch import ls_csrch, WorkLS
from ls_safe import wolfe_search


class OutputStruct:
    """Output structure for optimization results"""
    def __init__(self):
        self.f = []          # Function value history
        self.nrmG = []       # Gradient norm history
        self.xitr = []       # Iterate history (if storeitr > 0)
        self.nfe = 0         # Number of function evaluations
        self.nge = 0         # Number of gradient evaluations
        self.nrmg = 0        # Final gradient norm
        self.iter = 0        # Number of iterations
        self.msg = ''        # Convergence message


def fminLBFGS_Loop(x, fun, opts=None, *args):
    """
    L-BFGS optimization algorithm for unconstrained optimization.

    Minimizes f(x) using the L-BFGS method, a limited-memory variant of BFGS.
    The search direction d^k = H^k * nabla f(x^k) is computed using a two-loop
    recursion algorithm without explicitly storing the Hessian approximation.

    Parameters
    ----------
    x : ndarray
        Initial point (n-dimensional vector)
    fun : callable
        Objective function that returns (f, g) where:
        - f is the function value at x
        - g is the gradient at x
    opts : dict, optional
        Options dictionary with fields:
        - xtol: tolerance for x change (default: 1e-6)
        - gtol: tolerance for gradient norm (default: 1e-6)
        - ftol: tolerance for function value change (default: 1e-16)
        - rho1: Armijo condition parameter (default: 1e-4)
        - rho2: Wolfe condition parameter (default: 0.9)
        - m: L-BFGS memory size (default: 5)
        - maxit: maximum iterations (default: 1000)
        - storeitr: whether to store iterates (default: 0)
        - record: whether to print detailed info (default: 0)
        - itPrint: print frequency (default: 1)
    *args : optional
        Additional arguments to pass to fun

    Returns
    -------
    x : ndarray
        Optimal solution found
    f : float
        Function value at solution
    g : ndarray
        Gradient at solution
    Out : OutputStruct
        Output structure containing optimization history and statistics
    """

    # Step 1: Initialize parameters
    if opts is None:
        opts = {}

    # Set default options
    xtol = opts.get('xtol', 1e-6)
    gtol = opts.get('gtol', 1e-6)
    ftol = opts.get('ftol', 1e-16)
    curvTol = opts.get('curvTol', 1e-12)
    # Pair acceptance: 'pos' = s'y > 0 (textbook, default); 'rel' = s'y > curvTol*||s||*||y||;
    # 'abs1' = s'y > curvTol*max(1, ||s||*||y||)
    curvRule = opts.get('curvRule', 'pos')
    m = opts.get('m', 5)
    maxit = opts.get('maxit', 1000)
    storeitr = opts.get('storeitr', 0)
    record = opts.get('record', 0)
    itPrint = opts.get('itPrint', 1)

    # Line search parameters
    parsls = {}
    parsls['ftol'] = opts.get('rho1', 1e-4)
    parsls['gtol'] = opts.get('rho2', 0.9)

    # Evaluate function and gradient at initial point
    x = np.asarray(x, dtype=float).flatten()
    f, g = fun(x, *args)
    g = np.asarray(g, dtype=float).flatten()
    nrmx = np.linalg.norm(x)

    # Initialize output structure
    Out = OutputStruct()
    Out.f = [f]
    Out.nfe = 1
    Out.nrmG = []
    Out.nrmg = np.linalg.norm(g)

    # Store initial iterate if requested
    if storeitr:
        Out.xitr = [x.copy()]

    # Initialize L-BFGS storage (store up to m pairs of s, y)
    n = len(x)
    SK = np.zeros((m, n))  # row i = s_i (contiguous)  # Store s^i = x^{i+1} - x^i
    YK = np.zeros((m, n))  # row i = y_i (contiguous)  # Store y^i = g^{i+1} - g^i
    rho = np.zeros(m)      # Store rho = 1/(y^T*s)
    istore = 0             # Number of stored pairs
    pos = 0                # Current storage position
    status = 0             # Current effective storage count
    perm = []              # Storage order permutation

    # Set up print format
    if record == 1:
        str_head = f"{'iter':>5s}  {'stp':>6s}  {'obj':>10s}  {'diffx':>6s}  {'nrmG':>6s}  {'task':>6s}\n"
        str_num = "%4d  %+2.1e  %+2.1e  %+2.1e  %+2.1e  %2d\n"

    # L-BFGS two-loop recursion algorithm
    def LBFGS_Hg_Loop(dv):
        """
        L-BFGS two-loop recursion algorithm to compute Hessian-vector product.

        Parameters
        ----------
        dv : ndarray
            Input vector (typically -g)

        Returns
        -------
        y : ndarray
            Result of H * dv (H is Hessian approximation)
        """
        q = dv.copy()
        alpha = np.zeros(status)

        # Step A: First loop (backward)
        # The first loop iterates over the stored pairs in reverse order
        for di in range(status - 1, -1, -1):
            k = perm[di]  # Get actual storage position
            alpha[di] = (q @ SK[k]) * rho[k]  # alpha_i = rho_i * s_i^T * q
            q = q - alpha[di] * YK[k]         # q = q - alpha_i * y_i

        # Step B: Apply initial Hessian approximation
        # r^{k-m} = hat{H}^{k-m} * q^{k-m}
        y = q / (rho[pos] * (ygk @ ygk))

        # Step C: Second loop (forward)
        # The second loop iterates in forward order
        for di in range(status):
            k = perm[di]  # Get actual storage position
            beta = rho[k] * (y @ YK[k])       # beta_i = rho_i * y_i^T * r
            y = y + SK[k] * (alpha[di] - beta) # r = r + s_i * (alpha_i - beta_i)

        return y

    # Step 2: Main loop
    Out.msg = 'MaxIter'  # Default exit message
    for itr in range(1, maxit + 1):

        # Step 2.1: Record previous iteration results
        xp = x.copy()
        nrmxp = nrmx
        fp = f
        gp = g.copy()

        # Step 2.2: L-BFGS two-loop recursion to find search direction
        # On first iteration, use steepest descent direction; otherwise use L-BFGS
        if istore == 0:
            d = -g  # First iteration: steepest descent
        else:
            d = LBFGS_Hg_Loop(-g)

        # Descent safeguard (same rule in all compared methods)
        deriv_chk = float(d @ g)
        if not np.isfinite(deriv_chk) or deriv_chk >= 0.0:
            d = -g

        # Step 2.3: Line search along direction d
        # Uses ls_csrch function for line search (reference: MINPACK-2)
        workls = WorkLS()
        workls.task = 1
        deriv = d @ g
        normd = np.linalg.norm(d)
        stp = 1.0

        # Line search (safeguarded More-Thuente, identical for all methods; see ls_safe.py)
        stp, x, f, g, nfe_ls, ls_ok, ls_info = wolfe_search(fun, args, xp, fp, gp, d, deriv, parsls)
        Out.nfe += nfe_ls
        if not ls_ok:
            Out.nrmg = np.linalg.norm(g)
            Out.msg = 'LineSearchFail'
            break
        workls.task = 0

        # Step 2.4: Update information
        nrms = stp * normd  # ||s_k||
        diffX = nrms / max(nrmxp, 1)  # Relative position change

        # Compute ||x^{k+1}||, ||g^{k+1}|| and record iteration info
        nrmG = np.linalg.norm(g)
        Out.nrmg = nrmG
        Out.f.append(f)
        Out.nrmG.append(nrmG)
        if storeitr:
            Out.xitr.append(x.copy())
        nrmx = np.linalg.norm(x)

        # Step 2.5: Check convergence
        cstop = ((diffX < xtol) and (nrmG < gtol)) or (abs(fp - f) / (abs(fp) + 1)) < ftol

        # Step 2.6: Print iteration information
        if (record == 1) and (cstop or itr == 1 or itr == maxit or itr % itPrint == 0):
            if itr == 1 or (itr % (20 * itPrint) == 0 and itr != maxit and not cstop):
                print('\n' + str_head, end='')
            print(str_num % (itr, stp, f, diffX, nrmG, workls.task), end='')

        # Step 2.7: Check for convergence
        if cstop:
            Out.msg = 'Converge'
            break

        # Step 2.8: Update L-BFGS history
        # Compute s^k = x^{k+1} - x^k, y^k = g^{k+1} - g^k
        ygk = g - gp
        s = x - xp

        ys = float(ygk @ s)
        yy = float(ygk @ ygk)
        ss = float(s @ s)
        if curvRule == 'rel':
            curv_ok = ys > curvTol * np.sqrt(yy * ss)
        elif curvRule == 'abs1':
            curv_ok = ys > curvTol * max(1.0, np.sqrt(yy * ss))
        else:
            curv_ok = ys > 0.0
        if yy > 1e-20 and curv_ok:
            istore += 1

            # Determine storage position (circular buffer)
            pos = istore % m
            if pos == 0:
                pos = m
            pos -= 1  # Convert to 0-based indexing

            # Store new pair
            YK[pos] = ygk
            SK[pos] = s
            rho[pos] = 1.0 / (ygk @ s)

            # Update effective storage status and order
            if istore <= m:
                status = istore
                perm.append(pos)
            else:
                status = m
                perm = perm[1:] + [perm[0]]  # Rotate permutation

    # Step 3: Finalize results
    Out.iter = itr
    Out.nge = Out.nfe

    return x, f, g, Out
