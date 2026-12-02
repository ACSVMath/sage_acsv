"""Functions related to computing the Kronecker representation of
a system of polynomials.
"""

from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from sage_acsv.backends.julia import get_parametrization


def _kronecker_representation_julia(system, u_, vs, return_linear_form=False):
    r"""Computes the Kronecker Representation of a system of polynomials.

    Internal wrapper for processing a julia kronecker representation output.

    INPUT:

    * ``system`` -- A system of polynomials in ``d`` variables
    * ``u_`` -- Variable not contained in the variables in system
    * ``vs`` -- Variables of the system
    * ``return_linear_form`` -- (Optional) Whether or not to return the separating
        linear form used by msolve.

    OUTPUT:

    A polynomial ``P`` and ``d`` polynomials ``Q1, ..., Q_d`` such
    that ``z_i = Q_i(u)/P'(u)`` for ``u`` ranging over the roots of ``P`` or
    -1, [] if the system has no complex solutions.
    """

    try:
        rur, form = get_parametrization(vs, system)
    except Exception as e:
        if str(e).startswith("System has no solutions"):
            return -1, []
        raise

    R = PolynomialRing(QQ, u_)
    u_ = R(u_)

    P = sum(
        [QQ(c) * u_**i for (i, c) in enumerate(rur[0])]
    )

    Qs = [
        sum([QQ(c) * u_**i for (i, c) in enumerate(q)])
        for q in rur[1:]
    ]

    if return_linear_form:
        linear_form = -sum(
            [QQ(c) * vs[i] for (i, c) in enumerate(form)]
        )
        return P, Qs, linear_form
    return P, Qs