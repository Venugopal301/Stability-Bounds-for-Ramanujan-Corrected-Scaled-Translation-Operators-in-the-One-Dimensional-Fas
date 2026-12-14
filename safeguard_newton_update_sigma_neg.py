# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 16:29:54 2026

@author: se22pmat003
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Safeguarded Newton iteration for the rank-one secular equation
when sigma < 0.

The Newton iterate is accepted if it satisfies the theoretical
interlacing intervals. Otherwise, bisection is applied to the
corresponding roots.

Author: Venugopal
"""


import numpy as np


def check_interlacing_sigma_neg(x, y, q, sigma, tol=1e-12):
    """
    Check interlacing for sigma < 0.

    Root intervals:

        x[0] + sigma*||q||_2^2 <= y[0] < x[0]

        x[i-1] < y[i] < x[i], i = 1,...,n-1

    Returns
    -------
    ok : bool
    num_failed : int
    failed_indices : ndarray
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)

    # if sigma >= 0:
    #     raise ValueError("sigma must be negative.")

    n = len(x)

    if len(y) != n or len(q) != n:
        raise ValueError("x, y and q must have equal lengths.")

    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")

    failed_indices = []

    # Leftmost root
    lower_bound = x[0] + sigma * np.sum(q)

    if not (lower_bound - tol <= y[0] < x[0]):
        failed_indices.append(0)

    # Remaining roots
    for i in range(1, n):

        if not (x[i - 1] < y[i] < x[i]):
            failed_indices.append(i)

    failed_indices2 = np.asarray(failed_indices, dtype=int)

    # Check all remaining roots in one step
    failed_indices.extend((np.where(~((x[:-1] < y[1:]) & (y[1:] < x[1:])))[0] + 1).tolist())

    return len(failed_indices) == 0, len(failed_indices), failed_indices


# ============================================================
# One-step bisection safeguard
# ============================================================


def safeguard_newton_update_sigma_neg(x, q, sigma, ynew, tol=1e-12):
    """
    Apply one bisection step only to Newton iterates
    that violate the interlacing intervals.

    """

    x = np.asarray(x, dtype=float)
    q = np.asarray(q, dtype=float)

    ynew = np.asarray(ynew, dtype=float).copy()

    # Identify failed roots
    ok, num_failed, failed_indices = check_interlacing_sigma_neg(x, ynew, q, sigma, tol)

    # All roots satisfy interlacing
    if ok:
        return ynew, 0

    # Apply one bisection step to failed roots only
    for i in failed_indices:

        if i == 0:

            a = x[0] + sigma * np.sum(q)
            b = x[0]

        else:

            a = x[i - 1]
            b = x[i]

        # One bisection step: replace failed Newton value by midpoint
        ynew[i] = a + 0.5 * (b - a)

    return ynew, num_failed
