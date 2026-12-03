from sage.arith.misc import gcd, xgcd
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ

from sage_acsv.critical_points.data import CriticalPointProblem
from sage_acsv.critical_points.minimality import minimal_positive_root_indices
from sage_acsv.data.exceptions import ACSVException
from sage_acsv.helpers.utils import (
    _collapse_zero_part,
)
from sage_acsv.kronecker.components import split_kronecker_representation
from sage_acsv.kronecker.kronecker_representation import _kronecker_representation
from sage_acsv.settings import ACSVSettings

def _component_point(component, index, variables):
    r"""Return the exact point of ``component`` at the root with index ``index``."""
    point = component.point(index, variables)
    if component.degree() <= ACSVSettings.get_default_collapse_degree():
        point = [_collapse_zero_part(c) for c in point]
    return point


def solve_logarithmic_critical_point_problem(
    problem: CriticalPointProblem,
    u_,
    linear_form,
    critical_point_system,
    syzygy_matrix,
    filter_by_stratum=False,
    filter_pos_minimal=False
):
    r"""Solve the system built by
    :func:`~sage_acsv.critical_points.systems.build_logarithmic_critical_point_system`.

    The solutions are processed per irreducible factor of the Kronecker
    representation (see :mod:`sage_acsv.kronecker.components`). The stratum
    dimension of a solution is the rank of ``syzygy_matrix`` there, and
    minimality of a solution with positive coordinates is decided with the
    positive-ray test of :mod:`sage_acsv.critical_points.minimality`.

    INPUT:

    * ``problem`` -- A ``CriticalPointProblem`` object.
    * ``u_`` -- The variable of the Kronecker representation.
    * ``linear_form`` -- (Optional) A separating linear form, or ``None``.
    * ``critical_point_system`` -- The polynomial system, in the variables of
      ``problem``, the direction variables, and the inverse-product variable
      ``problem.lambda_variable``.
    * ``syzygy_matrix`` -- The matrix of logarithmic vector fields.
    * ``filter_by_stratum`` -- (Optional) Whether to group the points by the
      dimension of their stratum.
    * ``filter_pos_minimal`` -- (Optional) Whether to also return the minimal
      critical points with positive coordinates.

    OUTPUT:

    The critical points, as a list or, if ``filter_by_stratum`` is set, as a
    dictionary mapping a stratum dimension to a list. If ``filter_pos_minimal``
    is set, the minimal positive critical points follow in the same format.
    """
    vs = list(problem.variables)
    d = len(vs)
    lambda_ = problem.lambda_variable
    direction_values = list(problem.r_variable_values.items())

    # Rearrange variables so last (often separating) element has lower height
    system_variables = [lambda_] + [r_var for r_var, _ in direction_values] + vs

    # Collapse ``ring`` down to only variables used in the system
    ring = PolynomialRing(QQ, [str(v) for v in system_variables + [u_]])

    system_variables = [ring(v) for v in system_variables]
    vs = system_variables[-d:]
    direction_values = [(ring(r_var), value) for r_var, value in direction_values]

    P, Qs = _kronecker_representation(
        [ring(f) for f in critical_point_system], ring(u_), system_variables, linear_form
    )
    if P == -1:
        raise ACSVException("System has no solutions.")

    critical_points_by_stratum = {k: [] for k in range(d)}
    pos_minimals_by_stratum = {k: [] for k in range(d)}

    for component in split_kronecker_representation(P, Qs, system_variables):
        # Keep the solutions whose direction variables take the given values.
        indices = [
            k for k in range(len(component.roots()))
            if all(
                component.matches_value(k, r_var, value)
                for r_var, value in direction_values
            )
        ]
        if not indices:
            continue

        # The stratum dimension is Galois invariant, so one rank per factor
        # suffices. On a hypersurface it is at most d - 1.
        dimension = (
            component.matrix_rank(syzygy_matrix, max_rank=d - 1)
            if filter_by_stratum else d - 1
        )

        critical_points_by_stratum[dimension].extend(
            _component_point(component, k, vs) for k in indices
        )
        if filter_pos_minimal:
            pos_minimals_by_stratum[dimension].extend(
                _component_point(component, k, vs)
                for k in minimal_positive_root_indices(
                    component, ring(problem.H_polynomial), vs
                )
                if k in indices
            )

    if not filter_by_stratum:
        critical_points = [
            pt for pts in critical_points_by_stratum.values() for pt in pts
        ]
        if filter_pos_minimal:
            pos_minimals = [
                pt for pts in pos_minimals_by_stratum.values() for pt in pts
            ]
            return critical_points, pos_minimals
        return critical_points

    if filter_pos_minimal:
        return critical_points_by_stratum, pos_minimals_by_stratum
    return critical_points_by_stratum

def solve_stratified_critical_point_problem(
    problem: CriticalPointProblem,
    u_,
    linear_form,
    critical_point_systems,
    filter_by_stratum=False,
    filter_pos_minimal=False
):
    r"""Solve the systems built by
    :func:`~sage_acsv.critical_points.systems.build_stratified_critical_point_systems`.

    The solutions are processed per irreducible factor of the Kronecker
    representation (see :mod:`sage_acsv.kronecker.components`). A separate system
    is processed per stratum and minimality of a solution with positive coordinates is decided 
    with the positive-ray test of :mod:`sage_acsv.critical_points.minimality`.

    INPUT:

    * ``problem`` -- A ``CriticalPointProblem`` object.
    * ``u_`` -- The variable of the Kronecker representation.
    * ``linear_form`` -- (Optional) A separating linear form, or ``None``.
    * ``critical_point_system`` -- The polynomial system, in the variables of
        ``problem``, the direction variables, and the inverse-product variable
        ``problem.lambda_variable``.
    * ``filter_by_stratum`` -- (Optional) Whether to group the points by the
        dimension of their stratum.
    * ``filter_pos_minimal`` -- (Optional) Whether to also return the minimal
        critical points with positive coordinates.

    OUTPUT:

    The critical points, as a list or, if ``filter_by_stratum`` is set, as a
    dictionary mapping a stratum dimension to a list. If ``filter_pos_minimal``
    is set, the minimal positive critical points follow in the same format.
    """
    vs = list(problem.variables)
    d = len(vs)
    lambda_ = problem.lambda_variable
    direction_values = list(problem.r_variable_values.items())

    # Rearrange variables so last (often separating) element has lower height
    system_variables = [lambda_] + [r_var for r_var, _ in direction_values] + vs

    # Collapse ``ring`` down to only variables used in the system
    ring = PolynomialRing(QQ, [str(v) for v in system_variables + [u_]])

    system_variables = [ring(v) for v in system_variables]
    vs = system_variables[-d:]
    direction_values = [(ring(r_var), value) for r_var, value in direction_values]

    # Final minimal critical points with positive coordinates on each stratum
    critical_points_by_stratum = {}
    pos_minimals_by_stratum = {}
    for d, systems in reversed(critical_point_systems.items()):
        critical_points_by_stratum[d] = []
        pos_minimals_by_stratum[d] = []

        for system in systems:
            P, Qs = _kronecker_representation(
                [ring(f) for f in system.generators],
                u_, system_variables, linear_form)
            if P == -1:
                continue
            for component in split_kronecker_representation(P, Qs, system_variables):
                # Keep the solutions whose direction variables take the given values.
                indices = [
                    k for k in range(len(component.roots()))
                    if all(
                        component.matches_value(k, r_var, value)
                        for r_var, value in direction_values
                    )
                ]
                if not indices:
                    continue
        
                critical_points_by_stratum[d].extend(
                    _component_point(component, k, vs) for k in indices
                )
                if filter_pos_minimal:
                    pos_minimals_by_stratum[d].extend(
                        _component_point(component, k, vs)
                        for k in minimal_positive_root_indices(
                            component, problem.H_polynomial, vs
                        )
                        if k in indices
                    )

    if not filter_by_stratum:
        critical_points_flattened = [pt for pts in critical_points_by_stratum.values() for pt in pts]
        if filter_pos_minimal:
            pos_minimals_flattened = [pt for pts in pos_minimals_by_stratum.values() for pt in pts]
            return critical_points_flattened, pos_minimals_flattened
        else:
            return critical_points_flattened
    else:
        if filter_pos_minimal:
            return critical_points_by_stratum, pos_minimals_by_stratum
        else:
            return critical_points_by_stratum

def solve_smooth_critical_point_problem(
    problem: CriticalPointProblem,
    u_,
    linear_form,
    critical_point_system,
    filter_pos_minimal=False
):
    r"""Solve the system built by
    :func:`~sage_acsv.critical_points.systems.build_smooth_critical_point_system`.

    The solutions are processed per irreducible factor of the Kronecker
    representation (see :mod:`sage_acsv.kronecker.components`). A separate system
    is processed per stratum and minimality of a solution with positive coordinates is decided 
    with the positive-ray test of :mod:`sage_acsv.critical_points.minimality`.

    INPUT:

    * ``problem`` -- A ``CriticalPointProblem`` object.
    * ``u_`` -- The variable of the Kronecker representation.
    * ``linear_form`` -- (Optional) A separating linear form, or ``None``.
    * ``critical_point_system`` -- The polynomial system, in the variables of
        ``problem``, the direction variables, and the inverse-product variable
        ``problem.lambda_variable``.
    * ``filter_pos_minimal`` -- (Optional) Whether to also return the minimal
        critical points with positive coordinates.

    OUTPUT:

    The critical points as a list. If ``filter_pos_minimal``
    is set, the minimal positive critical points follow in the same format.
    """
    vs = list(problem.variables)
    d = len(vs)
    lambda_ = problem.lambda_variable
    direction_values = list(problem.r_variable_values.items())

    # Rearrange variables so last (often separating) element has lower height
    system_variables = [lambda_] + [r_var for r_var, _ in direction_values] + vs

    # Collapse ``ring`` down to only variables used in the system
    ring = PolynomialRing(QQ, [str(v) for v in system_variables + [u_]])

    system_variables = [ring(v) for v in system_variables]
    vs = system_variables[-d:]
    direction_values = [(ring(r_var), value) for r_var, value in direction_values]

    # Final minimal critical points with positive coordinates on each stratum
    P, Qs = _kronecker_representation(
        [ring(f) for f in critical_point_system],
        u_, system_variables, linear_form)

    critical_points = []
    pos_minimals = []
    for component in split_kronecker_representation(P, Qs, system_variables):
        indices = [
            k for k in range(len(component.roots()))
            if all(
                component.matches_value(k, r_var, value)
                for r_var, value in direction_values
            )
        ]
        critical_points.extend(_component_point(component, k, vs) for k in indices)
        if filter_pos_minimal:
            pos_minimals.extend(
                _component_point(component, k, vs)
                for k in minimal_positive_root_indices(component, problem.H_polynomial, vs)
                if k in indices
            )
    if filter_pos_minimal:
        return critical_points, pos_minimals
    return critical_points
