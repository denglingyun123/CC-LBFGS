"""
Line search step computation using safeguarded cubic/quadratic interpolation.
This is a Python translation of the MINPACK-2 dcstep subroutine.
"""

import numpy as np


def ls_dcstep(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt, stpmin, stpmax):
    """
    Subroutine dcstep

    This subroutine computes a safeguarded step for a search
    procedure and updates an interval that contains a step that
    satisfies a sufficient decrease and a curvature condition.

    The parameter stx contains the step with the least function
    value. If brackt is set to True then a minimizer has
    been bracketed in an interval with endpoints stx and sty.
    The parameter stp contains the current step.
    The subroutine assumes that if brackt is set to True then

          min(stx,sty) < stp < max(stx,sty),

    and that the derivative at stx is negative in the direction
    of the step.

    Parameters
    ----------
    stx : float
        On entry stx is the best step obtained so far and is an
        endpoint of the interval that contains the minimizer.
        On exit stx is the updated best step.
    fx : float
        On entry fx is the function at stx.
        On exit fx is the function at stx.
    dx : float
        On entry dx is the derivative of the function at stx.
        The derivative must be negative in the direction of the step.
        On exit dx is the derivative of the function at stx.
    sty : float
        On entry sty is the second endpoint of the interval that
        contains the minimizer.
        On exit sty is the updated endpoint of the interval.
    fy : float
        On entry fy is the function at sty.
        On exit fy is the function at sty.
    dy : float
        On entry dy is the derivative of the function at sty.
        On exit dy is the derivative of the function at sty.
    stp : float
        On entry stp is the current step.
        On exit stp is a new trial step.
    fp : float
        On entry fp is the function at stp.
        On exit fp is unchanged.
    dp : float
        On entry dp is the derivative of the function at stp.
        On exit dp is unchanged.
    brackt : bool
        On entry brackt specifies if a minimizer has been bracketed.
        On exit brackt specifies if a minimizer has been bracketed.
    stpmin : float
        Lower bound for the step.
    stpmax : float
        Upper bound for the step.

    Returns
    -------
    stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt : tuple
        Updated values

    References
    ----------
    MINPACK-1 Project. June 1983
    Argonne National Laboratory.
    Jorge J. More' and David J. Thuente.

    MINPACK-2 Project. November 1993.
    Argonne National Laboratory and University of Minnesota.
    Brett M. Averick and Jorge J. More'.
    """

    zero = 0.0
    p66 = 0.66
    two = 2.0
    three = 3.0

    sgnd = dp * (dx / abs(dx))

    # First case: A higher function value. The minimum is bracketed.
    # If the cubic step is closer to stx than the quadratic step, the
    # cubic step is taken, otherwise the average of the cubic and
    # quadratic steps is taken.

    if fp > fx:
        theta = three * (fx - fp) / (stp - stx) + dx + dp
        s = max(abs(theta), abs(dx), abs(dp))
        gamma = s * np.sqrt((theta / s)**2 - (dx / s) * (dp / s))
        if stp < stx:
            gamma = -gamma
        p = (gamma - dx) + theta
        q = ((gamma - dx) + gamma) + dp
        r = p / q
        stpc = stx + r * (stp - stx)
        stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / two) * (stp - stx)
        if abs(stpc - stx) < abs(stpq - stx):
            stpf = stpc
        else:
            stpf = stpc + (stpq - stpc) / two

        brackt = True

    # Second case: A lower function value and derivatives of opposite
    # sign. The minimum is bracketed. If the cubic step is farther from
    # stp than the secant step, the cubic step is taken, otherwise the
    # secant step is taken.

    elif sgnd < zero:
        theta = three * (fx - fp) / (stp - stx) + dx + dp
        s = max(abs(theta), abs(dx), abs(dp))
        gamma = s * np.sqrt((theta / s)**2 - (dx / s) * (dp / s))

        if stp > stx:
            gamma = -gamma

        p = (gamma - dp) + theta
        q = ((gamma - dp) + gamma) + dx
        r = p / q
        stpc = stp + r * (stx - stp)
        stpq = stp + (dp / (dp - dx)) * (stx - stp)

        if abs(stpc - stp) > abs(stpq - stp):
            stpf = stpc
        else:
            stpf = stpq
        brackt = True

    # Third case: A lower function value, derivatives of the same sign,
    # and the magnitude of the derivative decreases.

    elif abs(dp) < abs(dx):
        # The cubic step is computed only if the cubic tends to infinity
        # in the direction of the step or if the minimum of the cubic
        # is beyond stp. Otherwise the cubic step is defined to be the
        # secant step.

        theta = three * (fx - fp) / (stp - stx) + dx + dp
        s = max(abs(theta), abs(dx), abs(dp))

        # The case gamma = 0 only arises if the cubic does not tend
        # to infinity in the direction of the step.

        gamma = s * np.sqrt(max(zero, (theta / s)**2 - (dx / s) * (dp / s)))
        if stp > stx:
            gamma = -gamma

        p = (gamma - dp) + theta
        q = (gamma + (dx - dp)) + gamma
        r = p / q
        if r < zero and gamma != zero:
            stpc = stp + r * (stx - stp)
        elif stp > stx:
            stpc = stpmax
        else:
            stpc = stpmin
        stpq = stp + (dp / (dp - dx)) * (stx - stp)

        if brackt:
            # A minimizer has been bracketed. If the cubic step is
            # closer to stp than the secant step, the cubic step is
            # taken, otherwise the secant step is taken.

            if abs(stpc - stp) > abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            if stp > stx:
                stpf = min(stp + p66 * (sty - stp), stpf)
            else:
                stpf = max(stp + p66 * (sty - stp), stpf)

        else:
            # A minimizer has not been bracketed. If the cubic step is
            # farther from stp than the secant step, the cubic step is
            # taken, otherwise the secant step is taken.

            if abs(stpc - stp) > abs(stpq - stp):
                stpf = stpc
            else:
                stpf = stpq
            stpf = min(stpmax, stpf)
            stpf = max(stpmin, stpf)

    # Fourth case: A lower function value, derivatives of the same sign,
    # and the magnitude of the derivative does not decrease. If the
    # minimum is not bracketed, the step is either stpmin or stpmax,
    # otherwise the cubic step is taken.

    else:
        if brackt:
            theta = three * (fp - fy) / (sty - stp) + dy + dp
            s = max(abs(theta), abs(dx), abs(dp))
            gamma = s * np.sqrt((theta / s)**2 - (dy / s) * (dp / s))
            if stp > sty:
                gamma = -gamma
            p = (gamma - dp) + theta
            q = ((gamma - dp) + gamma) + dy
            r = p / q
            stpc = stp + r * (sty - stp)
            stpf = stpc
        elif stp > stx:
            stpf = stpmax
        else:
            stpf = stpmin

    # Update the interval which contains a minimizer.

    if fp > fx:
        sty = stp
        fy = fp
        dy = dp
    else:
        if sgnd < zero:
            sty = stx
            fy = fx
            dy = dx
        stx = stp
        fx = fp
        dx = dp

    # Compute the new step.

    stp = stpf

    return stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt
