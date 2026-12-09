from sage.matrix.constructor import matrix
from sage.misc.misc_c import prod
from sage.rings.ideal import Ideal
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from sage_acsv.critical_points.data import CriticalPointProblem, CriticalPointSystem
from sage_acsv.helpers import (
    ACSVException,
)
from sage_acsv.debug import Timer
from sage_acsv.stratification.logarithmic_stratification import logarithmic_syzygys, meets_rank_criterion
from sage_acsv.whitney import whitney_stratification
from sage_acsv.groebner.functions import compute_primary_decomposition, compute_saturation

def build_logarithmic_critical_point_system(
    problem:CriticalPointProblem
):
    r"""Build one critical point system for all logarithmic strata of `V(H)`.
    The square-free part of `H` is used so that the system stays radical.

    INPUT:

    * ``problem`` -- A ``CriticalPointProblem`` object.

    OUTPUT:

    The matrix of logarithmic vector fields and a list of polynomials in the
    variables, the direction variables and ``problem.lambda_variable``.
    """
    H = problem.H_polynomial
    vs, r, lambda_ = problem.variables, problem.direction, problem.lambda_variable
    r_polys = problem.r_polynomials
    R = vs[0].parent()
    d = len(vs)

    H = prod(f for f, _ in H.factor())
    m = prod(vs)
    b = [r[i] * prod([vs[j] for j in range(d) if j != i]) for i in range(d)]
    # Passing the number of variables keeps the ring multivariate for d = 1,
    # which the Singular syzygy computation requires.
    pure_H = PolynomialRing(QQ, vs, d)
    A = logarithmic_syzygys(Ideal(pure_H(H)))
    if not meets_rank_criterion(Ideal(pure_H(H)), A):
        raise ACSVException("Logarithmic system invalid -- rank condition not met.")
    A = A.change_ring(R)

    system = [
        H, m*lambda_ - 1
    ] + [
        sum(row[i] * b[i] for i in range(d))
        for row in A
    ] + r_polys

    # A contraction can vanish identically. msolve reports a system that
    # contains the zero polynomial as positive-dimensional.
    return A, [f for f in system if f != 0]


def build_stratified_critical_point_systems(
    problem: CriticalPointProblem, whitney_strat=None
) -> dict[int, list[CriticalPointSystem]]:
    r"""Builds critical point systems for each smooth strata of `V(H)`.

    INPUT:

    * ``problem`` -- A ``CriticalPointProblem`` object.
    * ``whitney_strat`` -- (Optional) If known / precomputed, a
      Whitney Stratification of `V(H)`. The program will not check if
      this stratification is correct. Should be a list of length `d`, where
      the `k`-th entry is a list of tuples of ideal generators representing
      a component of the `k`-dimensional stratum.

    OUTPUT:

    A dictionary mapping dimension to all critical point systems in that dimension.
    """

    timer = Timer()

    H = problem.H_polynomial
    H = H.parent().prod(f for f, _ in H.factor())
    # Use H in top-stratum equations, derivatives and smoothness saturation.
    vs, r, lambda_ = problem.variables, problem.direction, problem.lambda_variable
    r_polys = problem.r_polynomials
    R = vs[0].parent()

    timer.checkpoint()
    pure_H = PolynomialRing(QQ, vs)
    if whitney_strat is None:
        whitney_strat = whitney_stratification(Ideal(pure_H(H)), pure_H)
    else:
        # Cast symbolic generators for provided stratification into the correct ring
        whitney_strat = [
            prod([Ideal([pure_H(f) for f in comp]) for comp in stratum]) if stratum else Ideal([pure_H.one()])
            for stratum in whitney_strat
        ]
    timer.checkpoint("Whitney Stratification")

    critical_point_ideals = {}
    for d, stratum in enumerate(whitney_strat):
        critical_point_ideals[d] = []
        for id in compute_primary_decomposition(stratum):
            id = id.change_ring(R)
            c = len(vs) - d
            M = matrix([[v * f.derivative(v) for v in vs] for f in id.gens()] + [r])
            # Create ideal of R containing extended critical point equations
            cpid = id + Ideal(R, M.minors(c + 1) + r_polys)

            if d == len(vs)-1:
                # We can filter for smooth points without doing a saturation
                cpid += Ideal(
                    [prod(vs) * prod(H.derivative(v) for v in vs) * lambda_ - 1]
                )
            else:
                cpid += Ideal([prod(vs) * lambda_ - 1])

            if d > 0 and d < len(vs)-1:
                # Saturate cpid by lower dimension stratum, if d > 0
                cpid = compute_saturation(
                    cpid, whitney_strat[d - 1].change_ring(R)
                )

            critical_point_ideals[d].append(
                CriticalPointSystem(
                    generators=cpid.gens(),
                    parent_ideal=id,
                    parent_dimension=d,
                    parent_stratum=(
                        stratum.change_ring(R),
                        whitney_strat[d-1].change_ring(R) if d > 0 else Ideal(R.one())
                    )
                )
            )
    timer.checkpoint("Critical Point Ideals")

    return critical_point_ideals

def build_smooth_critical_point_system(
        problem: CriticalPointProblem
) -> list[object]:
    r"""Builds a single critical point system for smooth `V(H)`.

    INPUT:

    * ``problem`` -- A ``CriticalPointProblem`` object.

    OUTPUT:

    A list of polynomials representing the critical point system.
    """
    H = problem.H_polynomial
    vs, r, lambda_ = problem.variables, problem.direction, problem.lambda_variable
    r_polys = problem.r_polynomials

    system = [H] + [
        r[-1] * vi * H.derivative(vi) - ri * vs[-1] * H.derivative(vs[-1])
        for vi, ri in zip(vs[:-1], r[:-1])
    ] + [prod(vs) * lambda_ - 1]
    system.extend(r_polys)

    return system