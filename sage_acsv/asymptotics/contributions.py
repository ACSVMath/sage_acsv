from copy import copy
from enum import Enum

from sage.misc.misc_c import prod
from sage.rings.asymptotic.asymptotic_ring import AsymptoticRing
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ
from sage.symbolic.constants import pi
from sage.symbolic.operators import add_vararg
from sage.symbolic.ring import SR
from sage_acsv.data.exceptions import ACSVException

from .data import ClassifiedPoint, LocalPointStrategy
from .point_contributions import (
    _compute_contribution_of_complete_hyperplane_point,
    _compute_contribution_of_complete_intersection_point,
    _compute_contribution_of_high_order_transverse_point,
    _compute_contribution_of_simple_transverse_point,
    _compute_contribution_of_smooth_point,
)
from sage_acsv.data.terms import Term
from sage_acsv.debug import Timer, acsv_logger
from sage_acsv.helpers.asymptotic_geometry import is_contributing
from sage_acsv.helpers.factorization import (
    compute_transverse_factorization_at_point,
    _find_parametrizing_order,
)
from sage_acsv.helpers.utils import (
    _collapse_zero_part,
    _dict_to_variable_order,
    _prepare_symbolic_fraction,
    _rational_function_reduce,
)
from sage_acsv.settings import ACSVSettings, OutputFormat

class PointsStrategy(Enum):
    """Options for computing asymptotic contributions of points
    based on local geometry.

    """

    TRANSVERSE = "transverse"
    HYPERPLANE = "hyperplane"
    SMOOTH = "smooth"

def compute_asymptotics_at_points(
    F,
    contributing_points,
    r=None,
    expansion_precision=1,
    output_format=None,
    *,
    next_contributing_points=None,
    strategy=None,
    return_used_points=False
):
    r"""Compute asymptotic contribution of points of a multivariate rational function `F=G/H`
    admitting a finite number of critical points. Currently, this function only supports
    the case where the singular variety is the transverse union of smooth varieties, with
    specialized strategies for hyperplane intersections and smooth varieties.

    This function assumes ``contributing_points`` are minimal contributing points for `F` in
    the direction `r` provided, and will not verify this for the user.

    INPUT:

    * ``F`` -- The rational function `G/H` in `d` variables.
    * ``contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``r`` -- (Optional) Length ``d`` vector of positive integers
    * ``expansion_precision`` -- (Optional) A positive integer value. This is the number
      of terms to compute in the asymptotic expansion. Defaults to 1, which
      only computes the leading term.
    * ``output_format`` -- (Optional) A string or :class:`.ACSVSettings.Output`
      specifying the way the asymptotic growth is returned. Allowed values
      currently are:

      - ``"tuple"``: the growth is returned as a list of
        tuples of the form ``(a, n^b, pi^c, d)`` such that the `r`-diagonal of `F`
        is the sum of ``a^n n^b pi^c d + O(a^n n^{b-1})`` over these tuples.
      - ``"symbolic"``: the growth is returned as an expression from the symbolic
        ring ``SR`` in the variable ``n``.
      - ``"asymptotic"``: the growth is returned as an expression from an appropriate
        ``AsymptoticRing`` in the variable ``n``.
      - ``None``: the default, which uses the default set for
        :class:`.ACSVSettings.Output` itself via
        :meth:`.ACSVSettings.set_default_output_format`. The default behavior
        is asymptotic output.
    * ``next_contributing_points`` -- (Optional) A list of ``d``-tuples of algebraic numbers
    * ``strategy`` -- (Optional) A string or :class:`.PointsStrategy` value specifying the computation
      strategy to use. Allowed values currently are

      - ``"transverse"``: The contributing points lie on one or more transversely intersecting
        hypersurfaces (default)
      - ``"hyperplane"``: The contributing points lie on one or more transversely intersecting
        hyperplanes
      - ``"smooth"``: The contributing points lie on a smooth surface
    * ``return_used_points`` -- (Optional) A boolean indicating whether to return the points used in the
      computation of leading asymptotics. Default is ``False``.

    OUTPUT:

    A representation of the asymptotic contributions from the ``contributing_points``
    of the coefficient array of `F` along the specified direction.

    EXAMPLES::

        sage: from sage_acsv import compute_asymptotics_at_points
        sage: var('x, y')
        (x, y)
        sage: compute_asymptotics_at_points(1/(1-x-y), [(1/2, 1/2)])
        1/sqrt(pi)*4^n*n^(-1/2) + O(4^n*n^(-3/2))

    Note that we do not check if the input points are actually contributing::

        sage: compute_asymptotics_at_points(1/(1-x-y), [(2/3, 1/3)])
        3/2/sqrt(pi)*(9/2)^n*n^(-1/2) + O((9/2)^n*n^(-3/2))

    An example with complex coordinates for the contributing point.

        sage: R.<x1, y1, x2, y2, x3, y3> = QQ[]
        sage: blk = lambda u, v: (1 - u - v + 3*u*v)^2 + (u*v)^2
        sage: F = 1/(blk(x1, y1)*blk(x2, y2)*blk(x3, y3))
        sage: T.<t> = QQ[]
        sage: rts = (10*t^4 - 12*t^3 + 10*t^2 - 4*t + 1).roots(QQbar, multiplicities=False)
        sage: p = sorted(sorted(rts, key=lambda rt: abs(rt))[:2], key=lambda rt: CDF(rt).imag())[0]
        sage: res1 = compute_asymptotics_at_points(1/blk(x1, y1), [(p, p)],  # long time
        ....:                                      r=[1, 1], output_format="tuple")
        sage: res3 = compute_asymptotics_at_points(F, [(p, p, p, p, p, p)],  # long time
        ....:                                      r=[1]*6, output_format="tuple")
        sage: c1, c3 = QQbar(res1[0][3]), QQbar(res3[0][3])  # long time
        sage: c3  # long time
        3.048436400357616? + 2.604341598696821?*I
        sage: c3 == c1^3  # long time
        True

    The asymptotic ring cannot represent exponentially smaller error, so we indicate this using `O(n^{-10000})`.

        sage: compute_asymptotics_at_points(1/((3-2*x-y)*(3-x-2*y)), [(1,1)])
        1/3 + O(n^(-10000))

    """
    if isinstance(r, dict):
        r = _dict_to_variable_order(F, r)

    contributing_points = [
        _dict_to_variable_order(F, cp) if isinstance(cp, dict) else cp for cp in contributing_points
    ]

    G, H, variable_map = _prepare_symbolic_fraction(F)
    vs = list(variable_map.values())

    if r is None:
        n = len(H.variables())
        r = [1 for _ in range(n)]

    try:
        r = [QQ(ri) for ri in r]
    except (ValueError, TypeError):
        r = [AA(ri) for ri in r]

    R, vs = PolynomialRing(QQ, vs, len(vs)).objgens()

    # Make sure G and H are coprime, and that H does not vanish at 0
    G, H = _rational_function_reduce(G, H)
    G, H = R(G), R(H)

    if H(*([R.base_ring().zero()] * R.ngens())) == 0:
        raise ValueError("Denominator vanishes at the Taylor expansion point")

    return _compute_asymptotic_contributions_at_points(
        G, H,
        vs,
        r,
        contributing_points,
        next_contributing_points,
        expansion_precision,
        output_format,
        return_used_points,
        strategy
    )


def _compute_asymptotic_contributions_at_points(
    G, H,
    vs,
    r,
    minimal_contributing_points,
    next_contributing_points,
    expansion_precision,
    output_format,
    return_used_points=False,
    strategy=None
):
    r"""Internal function for computing asymptotic contribution of points of a multivariate rational
    F = `G/H` admitting a finite number of critical points. Currently, this function only
    supports the case where the singular variety is the transverse union of smooth varieties, with
    specialized strategies for hyperplane intersections and smooth varieties.

    INPUT:

    * ``G, H`` -- Polynomials `d` variables.
    * ``vs`` -- a list of `d` variables.
    * ``r`` -- (Optional) Length ``d`` vector of algebraic numbers (typically integers).
    * ``minimal_contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``next_contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``expansion_precision`` -- (Optional) A positive integer value. This is the number
      of terms to compute in the asymptotic expansion. Defaults to 1, which
      only computes the leading term.
    * ``output_format`` -- (Optional) A string or :class:`.ACSVSettings.Output`
      specifying the way the asymptotic growth is returned. Allowed values
      currently are:

      - ``"tuple"``: the growth is returned as a list of
        tuples of the form ``(a, n^b, pi^c, d)`` such that the `r`-diagonal of `F`
        is the sum of ``a^n n^b pi^c d + O(a^n n^{b-1})`` over these tuples.
      - ``"symbolic"``: the growth is returned as an expression from the symbolic
        ring ``SR`` in the variable ``n``.
      - ``"asymptotic"``: the growth is returned as an expression from an appropriate
        ``AsymptoticRing`` in the variable ``n``.
      - ``None``: the default, which uses the default set for
        :class:`.ACSVSettings.Output` itself via
        :meth:`.ACSVSettings.set_default_output_format`. The default behavior
        is asymptotic output.
    * ``strategy`` -- A string or :class:`.PointsStrategy` value specifying the computation
      strategy to use. Allowed values currently are
      - ``"transverse"``: The contributing points lie on one or more transversely intersecting
        hypersurfaces (default)
      - ``"hyperplane"``: The contributing points lie on one or more transversely intersecting
        hyperplanes
      - ``"smooth"``: The contributing points lie on a smooth surface

    OUTPUT:

    A representation of the asymptotic contributions from the ``contributing_points``
    of the coefficient array of `F` along the specified direction.
    """
    if expansion_precision not in ZZ or expansion_precision < 1:
        raise ValueError("Expansion precision must be a positive integer")

    strategy = (
        PointsStrategy.TRANSVERSE
        if strategy is None
        else PointsStrategy(strategy)
    )

    match strategy:
        case PointsStrategy.SMOOTH:
            res, used_points = _compute_asymptotics_at_points_smooth(
                G, H,
                vs,
                r,
                minimal_contributing_points,
                expansion_precision,
                output_format
            ), minimal_contributing_points
        case PointsStrategy.HYPERPLANE:
            if next_contributing_points is None:
                next_contributing_points = []
            res, used_points = _compute_asymptotics_at_points_hyperplane(
                G, H,
                vs,
                r,
                minimal_contributing_points,
                next_contributing_points,
                expansion_precision,
                output_format
            )
        case _:
            res, used_points = _compute_asymptotics_at_points_transverse(
                G, H,
                vs,
                r,
                minimal_contributing_points,
                expansion_precision,
                output_format
            ), minimal_contributing_points

    if return_used_points:
        return res, used_points

    return res

def _compute_asymptotics_at_points_transverse(
    G, H,
    vs,
    r,
    contributing_points,
    expansion_precision,
    output_format,
    hyperplane=False
):
    r"""Compute contributing points of a combinatorial multivariate
    rational function `F=G/H` admitting a finite number of critical points where the singular variety is the transverse union of smooth varieties.

    Typically, this function is called as a subroutine of :func:`.diagonal_asymptotics_combinatorial`.

    INPUT:

    * ``G, H`` -- Coprime polynomials with ``F = G/H``
    * ``vs`` -- List of variables of ``G`` and ``H``
    * ``r`` -- (Optional) Length ``d`` vector of positive integers
    * ``contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``expansion_precision`` -- (Optional) A positive integer value. This is the number
      of terms to compute in the asymptotic expansion. Defaults to 1, which
      only computes the leading term.
    * ``output_format`` -- (Optional) A string or :class:`.ACSVSettings.Output`
      specifying the way the asymptotic growth is returned. Allowed values
      currently are:
      - ``"tuple"``: the growth is returned as a list of
        tuples of the form ``(a, n^b, pi^c, d)`` such that the `r`-diagonal of `F`
        is the sum of ``a^n n^b pi^c d + O(a^n n^{b-1})`` over these tuples.
      - ``"symbolic"``: the growth is returned as an expression from the symbolic
        ring ``SR`` in the variable ``n``.
      - ``"asymptotic"``: the growth is returned as an expression from an appropriate
        ``AsymptoticRing`` in the variable ``n``.
      - ``None``: the default, which uses the default set for
        :class:`.ACSVSettings.Output` itself via
        :meth:`.ACSVSettings.set_default_output_format`. The default behavior
        is asymptotic output.
    * ``as_symbolic`` -- (Optional) deprecated in favor of the equivalent
      ``output_format="symbolic"``. Will be removed in a future release.
    * ``hyperplane`` -- (Optional) whether this is being called as a subroutine of
     the hyperplane case (default is ``False``).

    OUTPUT:

    A representation of the asymptotic contributions from the ``contributing_points``
    of the coefficient array of `F` along the specified direction.
    """
    timer = Timer()
    timer.checkpoint()

    terms, vanishing_terms, error_degree, strip_error = _compute_transverse_terms(
        G, H, vs, r, contributing_points, expansion_precision, hyperplane
    )

    # A point whose exact contribution vanishes identically adds nothing. If every point
    # vanishes, the asymptotics come from smaller exponential scales that are not
    # computed here, so keep the zero terms to report a conservative error bound.
    if not terms and vanishing_terms:
        terms = vanishing_terms
        acsv_logger.warning(
            "The exact residues at all contributing points "
            f"{[tuple(cp) for cp in contributing_points]} vanish. The leading term comes "
            "from a smaller exponential scale whose contributing points are not certified, "
            "so only an error bound is returned."
        )

    timer.checkpoint("Final Asymptotics")

    return _format_output(
        terms,
        output_format,
        error_degree,
        strip_error
    )


def _compute_transverse_terms(
    G, H,
    vs,
    r,
    contributing_points,
    expansion_precision,
    hyperplane=False
):
    r"""Compute the asymptotic terms contributed by points where the singular variety is the
    transverse union of smooth varieties. Shared by :func:`._compute_asymptotics_at_points_transverse`
    and :func:`._compute_asymptotics_at_points_hyperplane`.

    INPUT:

    The same as :func:`._compute_asymptotics_at_points_transverse`, without ``output_format``.

    OUTPUT:

    A tuple ``(terms, vanishing_terms, error_degree, strip_error)``. Here ``terms`` are the
    nonzero contributions, ``vanishing_terms`` are the zero terms of points whose exact
    contribution vanishes identically, ``error_degree`` is the power of `n` in the error
    bound (or ``None``) and ``strip_error`` indicates that every contribution is exact.
    """
    d = len(vs)

    strip_error = False
    cps_data: list[ClassifiedPoint] = []
    vs_copy, r_copy = copy(vs), copy(r)
    for cp in contributing_points:
        vs, r = copy(vs_copy), copy(r_copy)

        # Save extra H factors that the contrib point does not lie on
        # They can keep their multiplicities.
        extra_factors = []

        # Determine if pt is a transverse multiple point of H and compute the factorization
        R = PolynomialRing(QQbar, len(vs), vs)
        G = R(SR(G))
        H = R(SR(H))
        vs = [R(SR(v)) for v in vs]
        subs_dict = {vs[i]: cp[i] for i in range(d)}

        # Compute factorization around the critical point
        unit, factors, multiplicities = compute_transverse_factorization_at_point(
            H, vs, cp, 2 if expansion_precision is None else 2 * expansion_precision + 1
        )
        s = len(factors)

        # Reorder so first d-s coordinates parametrize the remaining s
        vs, r, cp = _find_parametrizing_order(factors, vs, r, cp)

        local_strategy = None
        if s == d and all(f.degree() == 1 for f in factors):
            local_strategy = LocalPointStrategy.HYPERPLANE_COMPLETE
        elif s == d and (
            unit * prod(f**m for f, m in zip(factors, multiplicities)) == H
            or all(m == 1 for m in multiplicities)
        ):
            # Exact polynomial factors (not truncated local series), so the local
            # residue can be computed exactly.
            local_strategy = LocalPointStrategy.COMPLETE_INTERSECTION
        elif s == 1 and sum(multiplicities) == 1:
            local_strategy = LocalPointStrategy.SMOOTH
        elif all(p == 1 for p in multiplicities) and s != d:
            local_strategy = LocalPointStrategy.TRANSVERSE_SIMPLE
        else:
            local_strategy = LocalPointStrategy.TRANSVERSE_HIGHER_ORDER

        cps_data.append(
            ClassifiedPoint(
                strategy=local_strategy,
                codimension=s,
                direction=r,
                variables=vs,
                point=cp,
                substitutions=subs_dict,
                unit=unit,
                factors=factors,
                multiplicities=multiplicities,
                local_precision= (
                    1 if local_strategy == LocalPointStrategy.TRANSVERSE_HIGHER_ORDER 
                    else expansion_precision
                )
            )
        )

    if expansion_precision > 1 and any(
        data.strategy == LocalPointStrategy.TRANSVERSE_HIGHER_ORDER for data in cps_data
    ):
        acsv_logger.warning(
            "Higher order expansions are not supported for non-simple poles. " \
            "These points will have expansion_precision set to 1."
        )

    terms = []
    vanishing_terms = []
    error_degree = None
    for data in cps_data:
        s, r, vs, cp, subs_dict = (
            data.codimension, data.direction, data.variables, data.point, data.substitutions
        )
        unit, factors, multiplicities = (
            data.unit, data.factors, data.multiplicities
        )
        exponent = QQ((s - d) / 2 + sum(multiplicities) - s)
        vanishes_identically = False

        # If critical point lies on a single smooth component, we can compute asymptotics
        # like in the smooth case
        if data.strategy == LocalPointStrategy.SMOOTH:
            constant, expansion = _compute_contribution_of_smooth_point(
                G, H, data
            )
        # We now support higher order expansions for non-smooth non-complete intersections
        elif data.strategy == LocalPointStrategy.TRANSVERSE_SIMPLE:
            constant, expansion = _compute_contribution_of_simple_transverse_point(
                G, data
            )
        # When we have a complete intersection of hyperplanes, we know the degree of the polynomial expansion.
        elif data.strategy == LocalPointStrategy.HYPERPLANE_COMPLETE:
            constant, expansion, degree = _compute_contribution_of_complete_hyperplane_point(
                G, data
            )
            if degree is None:
                vanishes_identically = True
            else:
                exponent = QQ(degree)
        # The contribution of a complete intersection is an exact polynomial in n, so
        # vanishing leading coefficients lower the degree instead of hiding terms.
        elif data.strategy == LocalPointStrategy.COMPLETE_INTERSECTION:
            constant, expansion, degree = _compute_contribution_of_complete_intersection_point(
                G, data
            )
            if degree is None:
                vanishes_identically = True
            else:
                exponent = QQ(degree)
        else:
            constant, expansion = _compute_contribution_of_high_order_transverse_point(
                G, data
            )
            # Only the top power of n is computed at a non-simple pole. If it vanishes,
            # the first nonzero term needs the unsupported higher order expansion.
            try:
                leading_vanishes = QQbar(expansion).is_zero()
            except (ValueError, TypeError):
                leading_vanishes = SR(expansion).is_trivial_zero()
            if leading_vanishes:
                acsv_logger.warning(
                    f"The leading coefficient at the non-simple pole {tuple(subs_dict.values())} vanishes. "
                    "Higher order expansions are not supported for non-simple poles, so "
                    "only an error bound is returned for this point."
                )

        T = prod(SR(vs[i].subs(subs_dict)) ** r[i] for i in range(d))
        base = SR(1 / T)
        try:
            constant = QQbar(constant)
            if constant in QQ:
                constant = QQ(constant)
            base = QQbar(base)
        except (ValueError, TypeError):
            pass

        tail = False
        if vanishes_identically or (
            data.strategy in (LocalPointStrategy.COMPLETE_INTERSECTION, LocalPointStrategy.HYPERPLANE_COMPLETE)
            and data.local_precision > sum(multiplicities) - d
        ):
            tail = True
        if hyperplane and data.strategy == LocalPointStrategy.HYPERPLANE_COMPLETE:
            tail = degree is None or data.local_precision > degree
        term = Term(
            constant*expansion,
            (pi ** (s - d)).sqrt(),
            base,
            exponent,
            tail
        )
        if vanishes_identically:
            vanishing_terms.append(term)
        else:
            terms.append(term)

        if not tail:
            error_degree = max(error_degree, exponent - data.local_precision) # Note: max will always take a value over None

    if hyperplane:
        strip_error = all(t.tail for t in terms + vanishing_terms)
    return terms, vanishing_terms, error_degree, strip_error


def _point_height(pt, r):
    r"""Return `\prod_i |p_i|^{r_i}`, exactly in ``AA`` when the direction is rational."""
    try:
        return prod(AA(QQbar(c).abs()) ** QQ(ri) for c, ri in zip(pt, r))
    except (TypeError, ValueError):
        return prod(SR(abs(c)) ** ri for c, ri in zip(pt, r))


def _group_points_by_height(points, r):
    r"""Group points by equal height, from the largest exponential growth `1/h` down."""
    levels = []
    for pt, h in sorted(((pt, _point_height(pt, r)) for pt in points), key=lambda t: t[1]):
        if levels and h == levels[-1][0]:
            levels[-1][1].append(pt)
        else:
            levels.append((h, [pt]))
    return [pts for _, pts in levels]


def _is_generic_contributing_point(H_factors, vs, cp, r):
    r"""Whether ``cp`` is contributing with `r` strictly inside its log-normal cone, using
    the orientation of Baryshnikov, Melczer and Pemantle so that non-minimal points are allowed."""
    subs_dict = {v: c for v, c in zip(vs, cp)}
    factors = [f for f in H_factors if f.subs(subs_dict) == 0]
    try:
        return is_contributing(vs, cp, r, factors, len(factors), orient_by_origin=True)
    except ACSVException:
        # The direction lies on the boundary of the normal cone at this point.
        return False


def _compute_asymptotics_at_points_hyperplane(
    G, H,
    vs,
    r,
    minimal_contributing_points,
    next_contributing_points,
    expansion_precision,
    output_format,
):
    r"""Compute contributing points of a combinatorial multivariate
    rational function `F=G/H` admitting a finite number of critical points where the singular variety is a
    hyperplane arrangement.

    Typically, this function is called as a subroutine of :func:`.diagonal_asymptotics_hyperplane`.

    INPUT:

    * ``G, H`` -- Coprime polynomials with ``F = G/H``
    * ``vs`` -- List of variables of ``G`` and ``H``
    * ``r`` -- (Optional) Length ``d`` vector of positive integers
    * ``contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``next_contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``expansion_precision`` -- (Optional) A positive integer value. This is the number
        of terms to compute in the asymptotic expansion. Defaults to 1, which
        only computes the leading term.
    * ``output_format`` -- (Optional) A string or :class:`.ACSVSettings.Output`
        specifying the way the asymptotic growth is returned. Allowed values
        currently are:
        - ``"tuple"``: the growth is returned as a list of
        tuples of the form ``(a, n^b, pi^c, d)`` such that the `r`-diagonal of `F`
        is the sum of ``a^n n^b pi^c d + O(a^n n^{b-1})`` over these tuples.
        - ``"symbolic"``: the growth is returned as an expression from the symbolic
        ring ``SR`` in the variable ``n``.
        - ``"asymptotic"``: the growth is returned as an expression from an appropriate
        ``AsymptoticRing`` in the variable ``n``.
        - ``None``: the default, which uses the default set for
        :class:`.ACSVSettings.Output` itself via
        :meth:`.ACSVSettings.set_default_output_format`. The default behavior
        is asymptotic output.
    * ``as_symbolic`` -- (Optional) deprecated in favor of the equivalent
        ``output_format="symbolic"``. Will be removed in a future release.

    OUTPUT:

    A representation of the asymptotic contributions from the ``contributing_points``
    of the coefficient array of `F` along the specified direction. Also returns points used
    in the computation of leading asymptotics and error bounds. These points may not be minimal
    (see below).

    If the exact residues at all points of the dominant height vanish, those points add
    nothing. In a generic direction the contributing points at all heights together carry
    the Cauchy integral (Baryshnikov, Melczer and Pemantle, *Asymptotics of multivariate
    sequences IV*, Theorem 3.13), so the contributions of the next height of
    ``next_contributing_points`` are computed instead. This requires the direction to be
    generic at that height; otherwise only an error bound is returned.
    """
    timer = Timer()
    timer.checkpoint()
    d = len(vs)
    R = PolynomialRing(QQbar, len(vs), vs)
    G = R(SR(G))
    H = R(SR(H))
    vs = [R(SR(v)) for v in vs]

    current_points = minimal_contributing_points
    terms, vanishing_terms, error_degree, strip_error = _compute_transverse_terms(
        G, H, vs, r, current_points, expansion_precision, hyperplane=True
    )
    used_points = copy(current_points)

    lower_levels = _group_points_by_height(next_contributing_points, r)
    blocked_level = None # highest level where precise asymptotics cannot be computed
    H_factors_with_multiplicities = list(H.factor())
    H_factors = [f for f, _ in H_factors_with_multiplicities]
    while not terms and vanishing_terms and lower_levels:
        if not all(
            _is_generic_contributing_point(H_factors, vs, cp, r) for cp in lower_levels[0]
        ):
            blocked_level = lower_levels[0]
            break

        current_points = lower_levels.pop(0)
        terms, vanishing_terms, error_degree, strip_error = _compute_transverse_terms(
            G, H, vs, r, current_points, expansion_precision, hyperplane=True
        )
        used_points.extend(current_points)

    if not terms and vanishing_terms:
        terms = vanishing_terms
        if blocked_level is not None:
            acsv_logger.warning(
                "The exact residues at the contributing points "
                f"{[tuple(cp) for cp in current_points]} vanish. The points "
                f"{[tuple(cp) for cp in blocked_level]} of the next height are not certified "
                "as contributing with the direction strictly inside their normal cones, so "
                "only an error bound is returned."
            )
        else:
            acsv_logger.warning(
                "The exact residues vanish at every contributing point, down to "
                f"{[tuple(cp) for cp in current_points]}. No contributing points of smaller "
                "height remain, so the result has no leading term."
            )

    result = _format_output(terms, output_format, error_degree, strip_error)

    output_format = ACSVSettings.get_default_output_format() if output_format is None else ACSVSettings.Output(output_format)
    if output_format == OutputFormat.ASYMPTOTIC:
        n = result.parent().gen()
        for next_cp in (cp for level in lower_levels for cp in level):
            subs_dict = {vs[i]: next_cp[i] for i in range(d)}
            height = prod([abs(vi)**ri for (vi, ri) in zip(next_cp, r)])
            s = sum([f.subs(subs_dict) == 0 for f in H_factors])
            multiplicities = [p for f, p in H_factors_with_multiplicities if f.subs(subs_dict) == 0]
            result = result + (((1 / abs(height)) ** n) * (n ** (QQ((-s - d) / 2 + sum(multiplicities))))).O()

    timer.checkpoint("Final Asymptotics")

    return result, used_points

def _compute_asymptotics_at_points_smooth(
    G, H,
    vs,
    r,
    contributing_points,
    expansion_precision,
    output_format,
):
    r"""Compute contributing points of a combinatorial multivariate
    rational function `F=G/H` admitting a finite number of critical points where the singular variety is a smooth.

    Typically, this function is called as a subroutine of :func:`.diagonal_asymptotics_combinatorial_smooth`.

    INPUT:

    * ``G, H`` -- Coprime polynomials with ``F = G/H``
    * ``vs`` -- List of variables of ``G`` and ``H``
    * ``r`` -- (Optional) Length ``d`` vector of positive integers
    * ``contributing_points`` -- A list of ``d``-tuples of algebraic numbers
    * ``expansion_precision`` -- (Optional) A positive integer value. This is the number
      of terms to compute in the asymptotic expansion. Defaults to 1, which
      only computes the leading term.
    * ``output_format`` -- (Optional) A string or :class:`.ACSVSettings.Output`
      specifying the way the asymptotic growth is returned. Allowed values
      currently are:
      - ``"tuple"``: the growth is returned as a list of
        tuples of the form ``(a, n^b, pi^c, d)`` such that the `r`-diagonal of `F`
        is the sum of ``a^n n^b pi^c d + O(a^n n^{b-1})`` over these tuples.
      - ``"symbolic"``: the growth is returned as an expression from the symbolic
        ring ``SR`` in the variable ``n``.
      - ``"asymptotic"``: the growth is returned as an expression from an appropriate
        ``AsymptoticRing`` in the variable ``n``.
      - ``None``: the default, which uses the default set for
        :class:`.ACSVSettings.Output` itself via
        :meth:`.ACSVSettings.set_default_output_format`. The default behavior
        is asymptotic output.
    * ``as_symbolic`` -- (Optional) deprecated in favor of the equivalent
      ``output_format="symbolic"``. Will be removed in a future release.

    OUTPUT:

    A representation of the asymptotic contributions from the ``contributing_points``
    of the coefficient array of `F` along the specified direction.
    """

    timer = Timer()
    timer.checkpoint()

    rd = r[-1]
    d = len(vs)

     # Find exponential growth
    T = prod([SR(vs[i]) ** r[i] for i in range(d)])
    # Find constants appearing in asymptotics in terms of original variables
    C = SR(1 / T)

    # Compute constants at contributing singularities
    terms = []
    error_degree = None
    for cp in contributing_points:
        subs_dict = {v: value for v, value in zip(vs, cp)}
        constant, expansion = _compute_contribution_of_smooth_point(
            G,
            H,
            ClassifiedPoint(
                strategy=LocalPointStrategy.SMOOTH,
                codimension=1,
                direction=r,
                variables=vs,
                point=cp,
                substitutions=subs_dict,
                unit=1,
                factors=[H],
                multiplicities=[1],
                local_precision=expansion_precision
            )
        )
        base = C.subs(subs_dict)
        try:
            constant = QQbar(constant)
            if constant in QQ:
                constant = QQ(constant)
            base = QQbar(base)
        except (ValueError, TypeError):
            pass

        terms.append(
            Term(constant*expansion, (pi ** (ZZ.one() - d)).sqrt(), base, QQ(1-d)/2)
        )
        error_degree = max(error_degree, QQ(1-d)/2 - expansion_precision)

    timer.checkpoint("Final Asymptotics")

    return _format_output(terms, output_format, error_degree)

def _truncate_symbolic(expr, degree, n):
    r"""Helper function for truncating lower power terms of a symbolic series in `n` to a certain degree

    INPUT: 

    * ``expr`` -- A symbolic expression
    * ``degree`` -- A rational number or ``None``
    * ``n`` -- A symbolic variable
    """
    if degree is None:
        return expr

    expr = SR(expr).expand()
    pieces = expr.operands() if expr.operator() == add_vararg else (expr,)
    return sum((p for p in pieces if p.degree(n) > degree), SR.zero())

def _format_output(terms: list[Term], output_format, error_degree, strip_error=False):
    r"""
    Formats an asymptotic ``Term`` to the specified ``output_format``.

    INPUT:

        * ``terms`` -- List of ``Term``.
        * ``output_format`` -- A string or :class:`.ACSVSettings.Output`.
        * ``expansion_precision`` -- A positive integer value.
        * ``strip_error`` -- A boolean. Indicates if return value should have an error bound, in the case
        the output is in asymptotic form.
    """
    if output_format is None:
        output_format = ACSVSettings.get_default_output_format()
    else:
        output_format = ACSVSettings.Output(output_format)

    if error_degree is None and any(not term.tail for term in terms):
        raise ACSVException("Missing remainder degree for an unfinished expansion")

    if output_format in (ACSVSettings.Output.TUPLE, ACSVSettings.Output.SYMBOLIC):
        n = SR.var("n")
        result = [
            (term.base, n**term.power, term.pi_factor, term.coefficient)
            for term in terms
        ]
        if output_format == ACSVSettings.Output.SYMBOLIC:
            result = sum(
                [a**n * _truncate_symbolic(b * c * d, error_degree, n) for (a, b, c, d) in result]
            )

    elif output_format == ACSVSettings.Output.TERMS:
        result = [term for term in terms]

    elif output_format == ACSVSettings.Output.ASYMPTOTIC:
        AR = AsymptoticRing("QQbar^n * n^QQ", QQbar)
        n = AR.gen()
        try:
            result = sum(
                [  # bug in AsymptoticRing requires splitting out modulus manually
                    AR(term.coefficient)
                    * term.pi_factor
                    * abs(term.base) ** n
                    * _collapse_zero_part(term.base / abs(term.base)) ** n
                    * n**term.power
                    + (
                        (abs(term.base) ** n * n ** error_degree).O() 
                        if not term.tail else
                        (abs(term.base) ** n * n ** (-10000)).O() # Use O(n^-10000) to indicate exponentially smaller error
                    )
                    for term in terms
                ], start = AR.zero()
            )
        except ValueError:
            # Issue with Sage algebraic numbers equality checking
            for term in terms:
                term.base.simplify()
                term.coefficient.simplify()
            result = sum(
                [  # bug in AsymptoticRing requires splitting out modulus manually
                    term.coefficient
                    * term.pi_factor
                    * abs(term.base) ** n
                    * _collapse_zero_part(term.base / abs(term.base)) ** n
                    * n**term.power
                    + (
                        (abs(term.base) ** n * n ** error_degree).O() 
                        if not term.tail else 
                        (abs(term.base) ** n * n ** (-10000)).O() # Use O(n^-10000) to indicate exponentially smaller error
                    )
                    for term in terms
                ], start = AR.zero()
            )
        if strip_error:
            result = result.exact_part()
    else:
        raise NotImplementedError(f"Missing implementation for {output_format}")

    return result
