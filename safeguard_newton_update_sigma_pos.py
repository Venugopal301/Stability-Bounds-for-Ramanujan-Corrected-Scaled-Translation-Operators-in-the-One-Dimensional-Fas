# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 17:48:35 2026

@author: se22pmat003
"""

# -*- coding: utf-8 -*-
"""
Safeguarded Newton iteration for the rank-one secular equation
when sigma > 0.

Author: Venugopal
"""

import numpy as np


def check_interlacing_sigma_pos(x, y, q, sigma, tol=1e-12):
    """
    Check interlacing for sigma > 0.

    Root intervals:

        x[i] < y[i] < x[i+1], i = 0,...,n-2

        x[n-1] < y[n-1] <= x[n-1] + sigma*sum(q)

    q contains squared components.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)

    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    n = len(x)

    if len(y) != n or len(q) != n:
        raise ValueError("x, y and q must have equal lengths.")

    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")

    failed_indices = []

    # First n-1 roots: check all intervals simultaneously
    failed_indices.extend(np.where(~((x[:-1] < y[:-1]) & (y[:-1] < x[1:])))[0].tolist())

    # Rightmost root
    upper_bound = x[-1] + sigma * np.sum(q)

    if not (x[-1] < y[-1] <= upper_bound + tol):
        failed_indices.append(n - 1)

    failed_indices = np.asarray(failed_indices, dtype=int)

    return len(failed_indices) == 0, len(failed_indices), failed_indices


# ============================================================
# One-step midpoint safeguard
# ============================================================


def safeguard_newton_update_sigma_pos(x, q, sigma, ynew, tol=1e-12):

    x = np.asarray(x, dtype=float)
    q = np.asarray(q, dtype=float)
    ynew = np.asarray(ynew, dtype=float).copy()

    # Identify failed roots
    ok, num_failed, failed_indices = check_interlacing_sigma_pos(x, ynew, q, sigma, tol)
    n = len(x)

    if ok:
        return ynew, 0

    # Apply one midpoint step only to failed roots
    for i in failed_indices:

        if i == n - 1:
            a = x[-1]
            b = x[-1] + sigma * np.sum(q)

        else:
            a = x[i]
            b = x[i + 1]

        ynew[i] = a + 0.5 * (b - a)

    return ynew, num_failed
