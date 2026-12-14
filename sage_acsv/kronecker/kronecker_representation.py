"""Functions related to computing the Kronecker representation of
a system of polynomials.
"""

from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from sage_acsv.data.exceptions import ACSVException
from sage_acsv.kronecker.kronecker_julia import _kronecker_representation_julia
from sage_acsv.kronecker.kronecker_msolve import _kronecker_representation_msolve
from sage_acsv.kronecker.kronecker_sage import _kronecker_representation_sage
from sage_acsv.debug import acsv_logger
from sage_acsv.settings import ACSVSettings

def _kronecker_representation(system, u_, vs, linear_form=None, return_linear_form=False):
    r"""Computes the Kronecker Representation of a system of polynomials

    Internal intermediate function for choosing the Kronecker backend implementation

    INPUT:

    * ``system`` -- A system of polynomials in ``d`` variables
    * ``u_`` -- Variable not contained in the variables in system
    * ``vs`` -- Variables of the system
    * ``linear_form`` -- (Optional) A linear combination of the
      input variables that separates the critical point solutions

    OUTPUT:

    A polynomial `P` and `d` polynomials `Q1, \ldots, Q_d` such that
    `z_i = Q_i(u)/P'(u)` for `u` ranging over the roots of ``P`` or
    -1, [] if the system has no complex solutions.
    """
    if ACSVSettings.get_default_kronecker_backend() == ACSVSettings.Kronecker.MSOLVE:
        if linear_form is not None:
            acsv_logger.warning(
                "msolve chooses its own linear form by default. The provided linear form will be dropped."
            )
        return _kronecker_representation_msolve(system, u_, vs, return_linear_form=return_linear_form)
    elif ACSVSettings.get_default_kronecker_backend() == ACSVSettings.Kronecker.JULIA:
        if linear_form is not None:
            acsv_logger.warning(
                "julia chooses its own linear form by default. The provided linear form will be dropped."
            )
        return _kronecker_representation_julia(system, u_, vs, return_linear_form=return_linear_form)

    for _ in range(ACSVSettings.MAX_MIN_CRIT_RETRIES):
        try:
            return _kronecker_representation_sage(
                system, u_, vs, linear_form=linear_form, return_linear_form=return_linear_form
            )
        except Exception as e:
            if isinstance(e, ACSVException) and e.retry:
                acsv_logger.info(
                    "Randomly generated linear form was not suitable, "
                    f"encountered error: {e}\nRetrying..."
                )
                continue
            else:
                raise e
    else:
        raise ACSVException(f"Could not find suitable linear form after {ACSVSettings.MAX_MIN_CRIT_RETRIES} attempts.")


def kronecker(system, vs, linear_form=None):
    acsv_logger.warning(
        "The kronecker function has been deprecated and will "
        "be removed in a future version. Please use the "
        "kronecker_representation function (same signature) instead.",
    )
    return kronecker_representation(system, vs, linear_form=linear_form)


def kronecker_representation(system, vs, linear_form=None, return_linear_form=False):
    r"""Computes the Kronecker Representation of a system of polynomials.

    INPUT:

    * ``system`` -- A system of polynomials in `d` variables defining a zero-dimensional (finite) variety
    * ``vs`` -- Variables of the system
    * ``linear_form`` -- (Optional) A linear combination of the
      input variables that separates the critical point solutions

    OUTPUT:

    A polynomial `P` and `d` polynomials `Q1, ..., Q_d` such that
    `z_i = Q_i(u)/P'(u)` for `u` ranging over the roots of `P` or
    -1, [] if the system has no complex solutions.

    EXAMPLES::

        sage: from sage_acsv.kronecker import kronecker_representation
        sage: var('x,y')
        (x, y)
        sage: kronecker_representation([x**3+y**3-10, y**2-2], [x,y], x+y)
        (u_0^6 - 6*u_0^4 - 20*u_0^3 + 36*u_0^2 - 120*u_0 + 100,
         [60*u_0^3 - 72*u_0^2 + 360*u_0 - 600, 12*u_0^4 - 72*u_0^2 + 240*u_0])
    """
    count = 0
    while any(f'u_{count}' == str(v) for v in vs):
        count += 1
    R, u_ = PolynomialRing(QQ, f"u_{count}").objgen()
    R = PolynomialRing(QQ, len(vs) + 1, list(vs) + [u_])
    system = [R(f) for f in system]
    vs = [R(v) for v in vs]
    u_ = R(u_)
    return _kronecker_representation(system, u_, vs, linear_form, return_linear_form)
