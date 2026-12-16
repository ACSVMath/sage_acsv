
from sage.matrix.constructor import matrix
from sage.misc.misc_c import prod
from sage.rings.qqbar import QQbar
from sage.rings.rational_field import QQ
from sage.rings.real_mpfi import RealIntervalField
from sage.symbolic.ring import SR

from sage_acsv.helpers import (
    ACSVException,
    is_contributing,
)
from sage_acsv.helpers.factorization import compute_transverse_factorization_at_point
from sage_acsv.helpers.utils import _point_height

def _filter_positive_real_minimal_contributing_point(solutions_by_dimension, H, vs, r):
    r"""Filters critical point solutions for a unique real positive minimal contributing point.

    INPUT:

    * ``solutions_by_dimension`` -- A ``dict`` mapping dimension to a list of all critical points
      lying in a stratum of that dimension, where each critical point is represented as a list of numbers.
    * ``H`` -- A polynomial for which minimality is tested against.
    * ``vs`` -- A list of variables.
    * ``r`` -- A list of numbers.

    OUTPUT:

    A list of critical points.
    """
    H = H.change_ring(QQbar)
    vs = [v.change_ring(QQbar) for v in vs]
    contributing_pos_minimals = []
    for d, pos_minimals in sorted(solutions_by_dimension.items(), reverse=True):
        if len(contributing_pos_minimals) > 0:
            break

        for x in pos_minimals:
            _, factors, _ = compute_transverse_factorization_at_point(H, vs, x, 1)
            if is_contributing(vs, x, r, factors, len(vs) - d):
                contributing_pos_minimals.append(x)

    if len(contributing_pos_minimals) == 0:
        raise ACSVException("No contributing points found.")
    if len(contributing_pos_minimals) > 1:
        raise ACSVException(
            f"More than one minimal contributing point with positive real coordinates found: {contributing_pos_minimals}"
        )
    return contributing_pos_minimals[0]

def _filter_contributing_points(solutions_by_dimension, H, vs, r, allow_boundary=False):
    r"""Filters critical point solutions for a unique real positive minimal contributing point.

    INPUT:

    * ``solutions_by_dimension`` -- A ``dict`` mapping dimension to a list of all critical points
        lying in a stratum of that dimension, where each critical point is represented as a list of numbers.
    * ``H`` -- A polynomial for which contributing is tested against.
    * ``vs`` -- A list of variables.
    * ``r`` -- A list of numbers.

    OUTPUT:

    A list of contributing points.
    """
    H = H.change_ring(QQbar)
    vs = [v.change_ring(QQbar) for v in vs]
    contributing_points = []
    for d, critical_points in sorted(solutions_by_dimension.items(), reverse=True):
        for w in critical_points:
            _, factors, _ = compute_transverse_factorization_at_point(H, vs, w, 1)
            if is_contributing(vs, w, r, factors, len(vs) - d, allow_boundary):
                contributing_points.append(w)

    return contributing_points

def _filter_minimal_points(solutions, minimal_points):
    r"""Filters critical point solutions for ones equal in modulus to a candidate minimal point.

    INPUT:

    * ``solutions`` -- A list of critical points.
    * ``minimal_points`` -- A list of candidate minimal points.

    OUTPUT:

    A list of minimal critical points.
    """
    return [
        w for w in solutions if any(
            all(
                abs(w_i) == abs(min_i) for w_i, min_i in zip(w, pt)
            ) for pt in minimal_points
        )
    ]

def _filter_contributing_points_by_height(points, H, vs, r):
    r"""Filters critical point solutions for ones that are contributing and separates
    ones with largest height.

    INPUT:

    * ``points`` -- A list critical points.
    * ``H`` -- A polynomial for which contributing is tested against.
    * ``vs`` -- A list of variables.
    * ``r`` -- A list of numbers.

    OUTPUT:

    A list of contributing points of largest height, and a list of all other contributing points.
    """
    H_factored = list(H.factor())
    Hs = [H.parent()(f) for f, _ in H_factored] # Sage 10.2 factoring bug
    r_normalized = [ri/r[0] for ri in r]
    irrational_r = any(ri not in QQ for ri in r_normalized)
    # Sort all critical points by height
    cps_by_height = [(pt, _point_height(pt, r_normalized)) for pt in points]
    cps_by_height.sort(key=lambda x: x[1])

    minimal_contributing_points = []
    next_contributing_points = []

    contributing_height = None
    for cp, h in cps_by_height:
        subs_dict = {vs[i]: cp[i] for i in range(len(vs))}

        factors = [f for f in Hs if f.subs(subs_dict) == 0]
        s = len(factors)
        normals = matrix(
            [[f.derivative(v).subs(subs_dict) for v in vs] for f in factors]
        )
        if normals.rank() < s:
            raise ACSVException(
                "Not a transverse intersection. Cannot deal with this case."
            )

        # If contributing_height != None, then a contributing point has been found. Any other contributing points
        # of larger height are just for the error bound, so they don't need to be generic.
        # The points need not be minimal, so the log-normals are oriented by the value of each
        # factor at the origin instead of by an arbitrary coordinate.
        if is_contributing(
            vs, cp, r, factors, s,
            allow_boundary=contributing_height is not None and h > contributing_height,
            orient_by_origin=True,
        ):
            if contributing_height is None or h == contributing_height:
                contributing_height = h
                minimal_contributing_points.append(cp)
            elif irrational_r and (RealIntervalField(2**10)(h - contributing_height)).contains_zero():
                # If direction is irrational, we actually can't compare heights exactly
                raise ACSVException(
                    "The contributing points routine for hyperplanes is currently unsupported for irrational directions. " \
                    "Use the standard routine if it is known to be combinatorial.", retry_with_new_strategy=True
                )
            else:
                next_contributing_points.append(cp)

    return minimal_contributing_points, next_contributing_points
