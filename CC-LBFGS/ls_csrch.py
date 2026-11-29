"""
Line search using strong Wolfe conditions.
This is a Python translation of the MINPACK-2 dcsrch subroutine.
"""

import numpy as np
from ls_dcstep import ls_dcstep


class WorkLS:
    """Work structure for line search state"""
    def __init__(self):
        self.task = 1
        self.msg = ''
        self.brackt = False
        self.stage = 1
        self.ginit = 0.0
        self.gtest = 0.0
        self.gx = 0.0
        self.gy = 0.0
        self.finit = 0.0
        self.fx = 0.0
        self.fy = 0.0
        self.stx = 0.0
        self.sty = 0.0
        self.stmin = 0.0
        self.stmax = 0.0
        self.width = 0.0
        self.width1 = 0.0
        self.bestfx = 0.0
        self.bestgx = 0.0
        self.beststp = 0.0
        self.iter = 0


def ls_csrch(stp, f, g, options, work):
    """
    Subroutine dcsrch

    This subroutine finds a step that satisfies a sufficient
    decrease condition and a curvature condition.

    Each call of the subroutine updates an interval with
    endpoints stx and sty. The interval is initially chosen
    so that it contains a minimizer of the modified function

          psi(stp) = f(stp) - f(0) - ftol*stp*f'(0).

    If psi(stp) <= 0 and f'(stp) >= 0 for some step, then the
    interval is chosen so that it contains a minimizer of f.

    The algorithm is designed to find a step that satisfies
    the sufficient decrease condition

          f(stp) <= f(0) + ftol*stp*f'(0),

    and the curvature condition

          abs(f'(stp)) <= gtol*abs(f'(0)).

    Parameters
    ----------
    stp : float
        Current estimate of a satisfactory step.
    f : float
        Value of the function at stp.
    g : float
        Derivative of the function at stp.
    options : dict
        Options dictionary with fields:
        - ftol: tolerance for sufficient decrease condition
        - gtol: tolerance for curvature condition
        - xtol: relative tolerance for acceptable step
        - stpmin: lower bound for step
        - stpmax: upper bound for step
        - maxiter: maximum iterations
        - display: 'iter' or 'no'
    work : WorkLS
        Work structure for maintaining state between calls.

    Returns
    -------
    stp : float
        New step estimate
    f : float
        Function value (unchanged if task != 2)
    g : float
        Derivative value (unchanged if task != 2)
    options : dict
        Options (may be updated with defaults)
    work : WorkLS
        Updated work structure

    Notes
    -----
    work.task indicates the required action:
      1  = START (initial entry)
      2  = FG (evaluate function and gradient at stp)
      0  = CONV (convergence achieved)
     -1  = WARN (warning, best point returned)
     -5  = ERROR (input error)

    References
    ----------
    MINPACK-1 Project. June 1983.
    Argonne National Laboratory.
    Jorge J. More' and David J. Thuente.

    MINPACK-2 Project. November 1993.
    Argonne National Laboratory and University of Minnesota.
    Brett M. Averick, Richard G. Carter, and Jorge J. More'.
    """

    zero = 0.0
    p5 = 0.5
    p66 = 0.66
    xtrapl = 1.1
    xtrapu = 4.0

    # Initialization block
    if work.task == 1:
        # Default options
        if 'maxiter' not in options:
            options['maxiter'] = 20

        if 'display' not in options:
            options['display'] = 'no'

        # Options for Wolfe condition
        if 'ftol' not in options:
            options['ftol'] = 1e-3

        if 'gtol' not in options:
            options['gtol'] = 0.2

        if 'xtol' not in options:
            options['xtol'] = 1e-30

        if 'stpmin' not in options:
            options['stpmin'] = 1e-20

        if 'stpmax' not in options:
            options['stpmax'] = 1e5

        # Check the input arguments for errors

        if stp < options['stpmin']:
            work.task = -5
            work.msg = 'ERROR: STP .LT. STPMIN'

        if stp > options['stpmax']:
            work.task = -5
            work.msg = 'ERROR: STP .GT. STPMAX'

        if g > zero:
            work.task = -5
            work.msg = 'ERROR: INITIAL G .GE. ZERO'

        if options['ftol'] < zero:
            work.task = -5
            work.msg = 'ERROR: FTOL .LT. ZERO'

        if options['gtol'] < zero:
            work.task = -5
            work.msg = 'ERROR: GTOL .LT. ZERO'

        if options['xtol'] < zero:
            work.task = -5
            work.msg = 'ERROR: XTOL .LT. ZERO'

        if options['stpmin'] < zero:
            work.task = -5
            work.msg = 'ERROR: STPMIN .LT. ZERO'

        if options['stpmax'] < options['stpmin']:
            work.task = -5
            work.msg = 'ERROR: STPMAX .LT. STPMIN'

        # Exit if there are errors on input
        if work.task == -5:
            raise ValueError(work.msg)

        # Initialize local variables
        work.brackt = False
        work.stage = 1
        work.ginit = g
        work.gtest = options['ftol'] * work.ginit
        work.gx = work.ginit
        work.gy = work.ginit
        work.finit = f
        work.fx = work.finit
        work.fy = work.finit
        work.stx = zero
        work.sty = zero
        work.stmin = zero
        work.stmax = stp + xtrapu * stp
        work.width = options['stpmax'] - options['stpmin']
        work.width1 = work.width / p5

        work.bestfx = f
        work.bestgx = g
        work.beststp = stp

        work.iter = 0
        work.task = 2
        work.msg = 'FG'

        return stp, f, g, options, work

    # Main loop
    # If work.task == 2, the code comes back with new f and g
    if work.task == 2:
        if work.bestfx > f:
            work.bestfx = f
            work.bestgx = g
            work.beststp = stp

    # Exceed max iterations
    if work.iter >= options['maxiter']:
        # Currently, just set work.task = 0
        work.task = 0
        work.msg = 'EXCEED MAX ITERATIONS'

        # Set the stp to best in the history
        stp = work.beststp
        f = work.bestfx
        g = work.bestgx

        return stp, f, g, options, work

    work.iter = work.iter + 1

    # If psi(stp) <= 0 and f'(stp) >= 0 for some step, then the
    # algorithm enters the second stage.

    ftest = work.finit + stp * work.gtest

    if (work.stage == 1) and (f <= ftest) and (g >= zero):
        work.stage = 2

    # Test for warnings

    if work.brackt and (stp < work.stmin or stp >= work.stmax):
        work.task = -1
        work.msg = 'WARNING: ROUNDING ERRORS PREVENT PROGRESS'

    if work.brackt and work.stmax - work.stmin <= options['xtol'] * work.stmax:
        work.task = -1
        work.msg = 'WARNING: XTOL TEST SATISFIED'

    if stp >= options['stpmax'] and f <= ftest and g <= work.gtest:
        work.task = -1
        work.msg = 'WARNING: STP = STPMAX'

    if stp <= options['stpmin'] and (f > ftest or g >= work.gtest):
        work.task = -1
        work.msg = 'WARNING: STP = STPMIN'

    if options['display'] == 'iter':
        print(f'stpmin: {work.stmin:4.3e} \t stpmax: {work.stmax:4.3e} \t stage: {work.stage}, brackt: {work.brackt}')

    # Test for convergence

    if f <= ftest and abs(g) <= options['gtol'] * (-work.ginit):
        work.task = 0
        work.msg = 'CONVERGENCE'

    # Test for termination

    if work.task == -1 or work.task == 0:
        return stp, f, g, options, work

    # A modified function is used to predict the step during the
    # first stage if a lower function value has been obtained but
    # the decrease is not sufficient.

    if work.stage == 1 and f <= work.fx and f >= ftest:
        # Define the modified function and derivative values

        fm = f - stp * work.gtest
        fxm = work.fx - work.stx * work.gtest
        fym = work.fy - work.sty * work.gtest
        gm = g - work.gtest
        gxm = work.gx - work.gtest
        gym = work.gy - work.gtest

        # Call dcstep to update stx, sty, and to compute the new step

        work.stx, fxm, gxm, work.sty, fym, gym, stp, fm, gm, work.brackt = \
            ls_dcstep(work.stx, fxm, gxm, work.sty, fym, gym,
                     stp, fm, gm, work.brackt, work.stmin, work.stmax)

        # Reset the function and derivative values for f

        work.fx = fxm + work.stx * work.gtest
        work.fy = fym + work.sty * work.gtest
        work.gx = gxm + work.gtest
        work.gy = gym + work.gtest

    else:
        # Call dcstep to update stx, sty, and to compute the new step

        work.stx, work.fx, work.gx, work.sty, work.fy, work.gy, stp, f, g, work.brackt = \
            ls_dcstep(work.stx, work.fx, work.gx, work.sty, work.fy,
                     work.gy, stp, f, g, work.brackt, work.stmin, work.stmax)

    # Decide if a bisection step is needed

    if work.brackt:
        if abs(work.sty - work.stx) >= p66 * work.width1:
            stp = work.stx + p5 * (work.sty - work.stx)

        work.width1 = work.width
        work.width = abs(work.sty - work.stx)

    # Set the minimum and maximum steps allowed for stp

    if work.brackt:
        work.stmin = min(work.stx, work.sty)
        work.stmax = max(work.stx, work.sty)
    else:
        work.stmin = stp + xtrapl * (stp - work.stx)
        work.stmax = stp + xtrapu * (stp - work.stx)

    # Force the step to be within the bounds stpmax and stpmin

    stp = max(stp, options['stpmin'])
    stp = min(stp, options['stpmax'])

    # If further progress is not possible, let stp be the best
    # point obtained during the search

    if (work.brackt and (stp <= work.stmin or stp >= work.stmax)) or \
       (work.brackt and work.stmax - work.stmin <= options['xtol'] * work.stmax):
        stp = work.stx

    # Obtain another function and derivative

    work.task = 2
    work.msg = 'FG'

    return stp, f, g, options, work
