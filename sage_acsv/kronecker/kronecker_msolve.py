"""Functions related to computing the Kronecker representation of
a system of polynomials.
"""

from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from sage_acsv.backends.msolve import get_parametrization
from sage_acsv.data.exceptions import ACSVException


def _kronecker_representation_msolve(system, u_, vs, return_linear_form=False):
    r"""Computes the Kronecker Representation of a system of polynomials.

    Internal wrapper for processing an msolve kronecker representation output.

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
    

    EXAMPLES::

        sage: from sage_acsv.kronecker import kronecker_representation
        sage: var('x, y')
        (x, y)
        sage: kronecker_representation(
        ....:     [x**3+y**3-10, y**2-2],
        ....:     [x, y],
        ....:     linear_form=x + y
        ....: )  # indirect doctest
        (u_^6 - 6*u_^4 - 20*u_^3 + 36*u_^2 - 120*u_ + 100,
            [60*u_^3 - 72*u_^2 + 360*u_ - 600, 12*u_^4 - 72*u_^2 + 240*u_])
    """
    result = get_parametrization(vs, system)
    if result[0] > 0:
        raise ACSVException(
            "Issue with msolve parametrization - system does not have finitely many solutions"
        )
    elif result[0] == -1:
        return -1, []
    _, nvars, _, msvars, form, param = result[1]

    # msolve may reorder the variables, so order them back
    Qparams = param[1][2]
    vsExt = [str(v) for v in vs]
    # Check if no new variable was created by msolve
    # If so, the linear_form used is just zd
    # i.e. u_ = zd and Qd = zd * P'(zd)
    if nvars == len(vs):
        Pdz = [0] + [-c for c in param[1][1][1]]
        Qparams.append([[1, Pdz], 1])
    pidx = [msvars.index(v) for v in vsExt]
    Qparams = [Qparams[i] for i in pidx]

    R = PolynomialRing(QQ, u_)
    u_ = R(u_)

    P_coeffs = param[1][0][1]
    P = sum([c * u_**i for (i, c) in enumerate(P_coeffs)])

    Qs = []
    for Q_param in Qparams:
        Q_coeffs = Q_param[0][1]
        c_div = Q_param[1]
        Q = -sum([c * u_**i for (i, c) in enumerate(Q_coeffs)]) / c_div
        Qs.append(Q)

    if return_linear_form:
        linear_form = sum(form[pidx[i]] * vs[i] for i in range(len(vs)))
        if nvars != len(vs):
            # msolve introduces an auxiliary variable when no input variable
            # separates the solutions. Its form defines a homogeneous equation,
            # so solve that equation for the auxiliary parameter.
            auxiliary_indices = [i for i in range(nvars) if i not in pidx]
            linear_form = -linear_form / form[auxiliary_indices[0]]
        return P, Qs, linear_form
    return P, Qs