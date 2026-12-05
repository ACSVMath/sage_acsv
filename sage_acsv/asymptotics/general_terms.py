
from sage.algebras.weyl_algebra import DifferentialWeylAlgebra
from sage.arith.srange import srange
from sage.functions.log import log, exp
from sage.functions.other import factorial
from sage.matrix.constructor import matrix
from sage.misc.misc_c import prod
from sage.modules.free_module_element import vector
from sage.rings.imaginary_unit import I
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.power_series_ring import PowerSeriesRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ
from sage.symbolic.ring import SR

from sage_acsv.helpers import (
    ACSVException,
    compute_newton_series,
    compute_newton_series_general,
    compute_hessian,
    compute_implicit_hessian,
    transverse_leading_normalization,
)

def _general_term_asymptotics(G, Hs, unit, r, vs, cp, expansion_precision):
    r"""
    Compute coefficients of general (not necessarily leading) terms of
    the asymptotic expansion for a given critical
    point of a rational combinatorial multivariate rational function.

    Typically, this function is called as a subroutine of :func:`._compute_asymptotics_at_points`.

    INPUT:

    * ``G`` -- A polynomial in `vs`.
    * ``Hs`` -- A list of polynomials in `vs` such that `[G,Hs]` have no pairwise common factors.
    * ``unit`` -- A polynomial in `vs` that does not vanish at `cp`.
    * ``r`` -- The direction. A length `d` vector of positive algebraic numbers (usually
      integers).
    * ``vs`` -- Tuple of variables occurring in `G` and `Hs`.
    * ``cp`` -- A minimal critical point of `F` with coordinates specified in the
      same order as in ``vs``.
    * ``expansion_precision`` -- A positive integer value. This is the number of terms
      for which to compute coefficients in the asymptotic expansion.

    OUTPUT:

    List of coefficients of the asymptotic expansion.

    EXAMPLES::

        sage: from sage_acsv.asymptotics.general_terms import _general_term_asymptotics
        sage: R.<x, y, z> = QQ[]
        sage: _general_term_asymptotics(1, [1 - x - y], 1, [1, 1], [x, y], [1/2, 1/2], 5)
        [2, -1/4, 1/64, 5/512, -21/16384]
        sage: _general_term_asymptotics(1, [1 - x - y], 1-y, [1, 1], [x, y], [1/2, 1/2], 5)
        [4, -5/2, 73/32, -575/256, 18459/8192]
        sage: _general_term_asymptotics(1, [1-x-2*y-z, 1-2*x-y-z], 1, [1, 1, 1], [x, y, z], [2/9, 2/9, 1/3], 5)
        [27/2, -57/16, 1081/768, -106795/165888, 15808177/47775744]
        sage: _general_term_asymptotics(1, [1-x-2*y-z, 1-2*x-y-z], 1-x/2-y/2-z/2, [1, 1, 1], [x, y,z], [2/9, 2/9, 1/3], 3)
        [243/11, -70497/10648, 57642411/20614528]
    """

    d = len(vs)
    s = len(Hs)
    R = PolynomialRing(QQbar, vs)
    vs = R.gens()
    tvars = SR.var("t", d - s)
    G, Hs, unit = R(SR(G)), [R(SR(H)) for H in Hs], R(SR(unit))
    subs_dict = {vs[i]: cp[i] for i in range(d)}

    Gamma = matrix(
        [[(v * Q.derivative(v)) for v in vs] for Q in Hs]
        + [
            [v if vs.index(v) == i else 0 for i in range(d)]
            for v in vs[: d - s]
        ]
    )

    leading_term = (
        _general_term_asymptotics_smooth(G, prod(Hs + [unit]), r, vs, cp, 1)[0]
        if s == 1 else
        SR(G.subs(subs_dict)
           / transverse_leading_normalization(Hs, vs, r, cp))
        / unit.subs(subs_dict)
    )

    # Directly compute leading term
    if expansion_precision == 1:
        return [leading_term]

    # P and PsiTilde only need to be computed to order 2M
    N = 2 * expansion_precision + 1

    W = DifferentialWeylAlgebra(PolynomialRing(QQbar, tvars))
    TR = PowerSeriesRing(QQbar, tvars, default_prec=N)
    T = TR.gens()
    tvars = T
    D = list(W.differentials())

    # Function to apply differential operator dop on function f
    def eval_op(dop, f):
        if len(f.parent().gens()) == 1:
            return sum(
                prod([factorial(k) for k in E[0][1]]) * E[1] * f[E[0][1][0]]
                for E in dop
            )
        else:
            return sum(
                [prod([factorial(k) for k in E[0][1]]) * E[1] * f[E[0][1]] for E in dop]
            )

    Hess = compute_implicit_hessian(Hs, vs, r, subs_dict)
    Hessinv = Hess.inverse()
    v = matrix(W, [D[: d - s]])
    Epsilon = -(v * Hessinv.change_ring(W) * v.transpose())[0, 0]

    # Find series expansion of function g given implicitly by
    # H(w_1, ..., w_{d-s}, g_{d-s+1}, ..., g_{d}) = 0 up to needed order
    Hs_shift = [H.subs({v: v + subs_dict[v] for v in vs}) for H in Hs]
    gs = [g.subs({v: v-subs_dict[v] for v in vs}) + subs_dict[vs[d-s+i]] for i, g in enumerate(compute_newton_series_general(Hs_shift, vs, N))]

    # Polar change of coordinates
    tsubs = {v: subs_dict[v] * exp(I * t).add_bigoh(N) for v, t in zip(vs, tvars)}
    for i in range(s):
        tsubs[vs[d-s+i]] = gs[i].subs(tsubs)

    psi = sum([r[d-s+i]*log(g.subs(tsubs) / g.subs(subs_dict)) for i, g in enumerate(gs)]).add_bigoh(N)
    psi += I * sum([r[k] * tvars[k] for k in range(d - s)])
    v = matrix(TR, [tvars[k] for k in range(d - s)])
    psiTilde = psi - (v * Hess.change_ring(TR) * v.transpose())[0, 0] / 2
    PsiSeries = psiTilde.truncate(N)

    # Compute series expansion of P = G*z_1*...*z_{d-s}/Gamma up to needed order
    P_num = (G.subs(tsubs)*prod([tsubs[v] for v in vs[:d-s]])).add_bigoh(N)
    P_denom = (unit.subs(tsubs)*Gamma.determinant().subs(tsubs)).add_bigoh(N)
    PSeries = (P_num / P_denom).truncate(N)

    if len(tvars) > 1:
        PsiSeries = PsiSeries.polynomial()
        PSeries = PSeries.polynomial()

    # Precompute products used for asymptotics
    EE = [Epsilon**k for k in range(3 * expansion_precision - 2)]
    PP = [PSeries]
    for k in range(1, 2 * expansion_precision - 1):
        PP.append(PP[k - 1] * PsiSeries)

    # Function to compute constants appearing in asymptotic expansion
    def constants_clj(ell, j):
        extra_contrib = (-ZZ.one()) ** j / (
            2 ** (ell + j) * factorial(ell) * factorial(ell + j)
        )
        return extra_contrib * eval_op(EE[ell + j], PP[ell])

    res = [
        sum([constants_clj(ell, j) for ell in srange(2 * j + 1)])
        for j in srange(expansion_precision)
    ]
    try:
        for i in range(len(res)):
            if res[i].imag() == 0:
                res[i] = AA(res[i])
    except (TypeError, ValueError, NotImplementedError):
        pass

    orientation = Gamma.determinant().subs(subs_dict) / transverse_leading_normalization(Hs, vs, r, cp) / abs(prod([v for v in vs[: d - s]]).subs(subs_dict))
    assert orientation in [-1, 1] # for maintenence; this should never fail in practice

    return [orientation * term for term in res]



def _general_term_asymptotics_complete_intersection_hyperplane(G, Hs, exps, unit, r, vs, cp, expansion_precision):
    r"""
    Compute coefficients of general (not necessarily leading) terms of the asymptotic expansion for a given critical
    point of a rational combinatorial multivariate rational function lying on a complete intersection of hyperplanes.

    Typically, this function is called as a subroutine of :func:`._compute_asymptotics_at_points`.

    INPUT:

    * ``G`` -- A polynomial in ``vs``.
    * ``Hs`` -- A list of polynomials in `vs` such that `[G,Hs]` have no pairwise common factors.
    * ``exps`` -- A list of integers representing the multiplicity of each of the polynomials in ``Hs``.
    * ``unit`` -- A polynomial in ``vs`` where ``cp`` does not vanish.
    * ``r`` -- The direction. A length `d` vector of positive algebraic numbers (usually
      integers).
    * ``vs`` -- Tuple of variables occurring in ``G`` and ``Hs``.
    * ``cp`` -- A minimal critical point of ``F`` with coordinates specified in the
      same order as in ``vs``.
    * ``expansion_precision`` -- A positive integer value. This is the number of terms
      for which to compute coefficients in the asymptotic expansion.

    OUTPUT:

    List of coefficients of the asymptotic expansion.

    EXAMPLES::

        sage: from sage_acsv.asymptotics.general_terms import _general_term_asymptotics_complete_intersection_hyperplane
        sage: R.<x, y> = QQ[]
        sage: _general_term_asymptotics_complete_intersection_hyperplane(1, [3-2*x-y, 3-x-2*y], [2, 3], 1, [1, 1], [x, y], [1, 1], 2)
        [1/162, 0]
        sage: _general_term_asymptotics_complete_intersection_hyperplane(1, [3-2*x-y, 3-x-2*y], [2, 3], 1, [1, 1], [x, y], [1, 1], 5)
        [1/162, 0, -7/162, -1/27]
    """
    M = matrix(
        [
            [
                QQ(H.derivative(v)) if H.derivative(v) in QQ else QQbar(H.derivative(v))
                for v in vs
            ] for H in Hs
        ]
    )

    N = sum(exps) + expansion_precision + 1

    # Perform the change of variables z = cp + M^(-1)*t
    subs_dict = {vs[i]: cp[i] for i in range(len(vs))}
    tvars = SR.var("t", len(vs))
    Rt = PowerSeriesRing(QQbar, list(tvars) + [SR.var("n")], default_prec=N)
    tvars = Rt.gens()[:-1]
    n = Rt.gens()[-1]

    # Compute a power series expansion for G(z)/z^{nr} up to needed order
    # Take exp(log) for efficiency
    tsubs = {v: subs_dict[v] - (M.inverse() * vector(tvars))[i] for i, v in enumerate(vs)}
    unit_t = unit.subs(tsubs)
    GSeries = G.subs(tsubs) / (unit_t * prod([tsubs[v] for v in vs])).add_bigoh(N)
    log_series = sum([
        r[i]*n*log(tsubs[v]/cp[i]) for i, v in enumerate(vs)
    ]).add_bigoh(N)
    Pseries = GSeries / exp(log_series).truncate(N)

    # Differentiate given power series to the necessary order
    # Then, substitute t=0 to get polynomial part
    for i in range(len(exps)):
        Pseries = Pseries.derivative(tvars[i], exps[i]-1) / factorial(exps[i]-1)

    R = PolynomialRing(QQbar, 1, [n])
    n = R.gens()[0]
    Pseries = R(Pseries.subs({t: 0 for t in tvars}).polynomial())

    # helper function since getting coefficients is unreliable for sage versions <= 10.4
    def get_coefficient(P, n, deg):
        if deg == 0:
            return P.subs({n:0})
        return P.coefficient(n**deg)

    # Return the coefficients of the resulting power series in n
    return list(
        reversed(
            [
                (-1)**(sum(exps) + len(vs))*get_coefficient(Pseries, n, k) /
                (transverse_leading_normalization(Hs, vs, r, cp) / prod(cp))
                for k in range(sum(exps)-len(vs)+1)
            ]
        )
    )[:expansion_precision]


def _general_term_asymptotics_smooth(G, H, r, vs, cp, expansion_precision):
    r"""
    Compute coefficients of general (not necessarily leading) terms of
    the asymptotic expansion for a given critical
    point of a rational combinatorial multivariate rational function lying on a smooth point of `V(H)`.

    Typically, this function is called as a subroutine of :func:`._compute_asymptotics_at_points`.

    INPUT:

    * ``G, H`` -- Coprime polynomials with `F = G/H`.
    * ``r`` -- The direction. A length `d` vector of positive algebraic numbers (usually
      integers).
    * ``vs`` -- Tuple of variables occurring in `G` and `H`.
    * ``cp`` -- A minimal critical point of `F` with coordinates specified in the
      same order as in ``vs``.
    * ``expansion_precision`` -- A positive integer value. This is the number of terms
      for which to compute coefficients in the asymptotic expansion.

    OUTPUT:

    List of coefficients of the asymptotic expansion.

    EXAMPLES::

        sage: from sage_acsv.asymptotics.general_terms import _general_term_asymptotics_smooth
        sage: R.<x, y, z> = QQ[]
        sage: _general_term_asymptotics_smooth(1, 1 - x - y, [1, 1], [x, y], [1/2, 1/2], 5)
        [2, -1/4, 1/64, 5/512, -21/16384]
        sage: _general_term_asymptotics_smooth(1, 1 - x - y - z, [1, 1, 1], [x, y, z], [1/3, 1/3, 1/3], 4)
        [3, -2/3, 2/27, 14/729]

        sage: R.<x, y> = QQ[]
        sage: _general_term_asymptotics_smooth(1, 1 - x - y, [1, 1], [x, y], [1/2, 1/2], 11)
        [2, -1/4, 1/64, 5/512, -21/16384, -399/131072, 869/2097152, 39325/16777216, -334477/1073741824, -28717403/8589934592, 59697183/137438953472]
    """

    if expansion_precision == 1:
        A = SR(-G / vs[-1] / H.derivative(vs[-1]))
        subs_dict = {SR(v): V for (v, V) in zip(vs, cp)}
        return [A.subs(subs_dict)]

    # Convert everything to field of algebraic numbers
    d = len(vs)
    R = PolynomialRing(QQbar, vs)
    vs = R.gens()
    vd = vs[-1]
    tvars = SR.var("t", d - 1)
    G, H = R(SR(G)), R(SR(H))

    cp = {v: V for (v, V) in zip(vs, cp)}

    # P and PsiTilde only need to be computed to order 2M
    N = 2 * expansion_precision + 1

    W = DifferentialWeylAlgebra(PolynomialRing(QQbar, tvars))
    TR = PowerSeriesRing(QQbar, tvars, default_prec=N)
    T = TR.gens()
    tvars = T
    D = list(W.differentials())

    # Function to apply differential operator dop on function f
    def eval_op(dop, f):
        if len(f.parent().gens()) == 1:
            return sum(
                prod([factorial(k) for k in E[0][1]]) * E[1] * f[E[0][1][0]]
                for E in dop
            )
        else:
            return sum(
                [prod([factorial(k) for k in E[0][1]]) * E[1] * f[E[0][1]] for E in dop]
            )

    Hess = compute_hessian(H, vs, r, cp)
    Hessinv = Hess.inverse()
    v = matrix(W, [D[: d - 1]])
    Epsilon = -(v * Hessinv.change_ring(W) * v.transpose())[0, 0]

    # Find series expansion of function g given implicitly by
    # H(w_1, ..., w_{d-1}, g(w_1, ..., w_{d-1})) = 0 up to needed order
    g = compute_newton_series(H.subs({v: v + cp[v]for v in vs}), vs, N)
    g = g.subs({v: v - cp[v] for v in vs}) + cp[vd]

    # Polar change of coordinates
    tsubs = {v: cp[v] * exp(I * t).add_bigoh(N) for v, t in zip(vs, tvars)}
    tsubs[vd] = g.subs(tsubs)

    # Compute PsiTilde up to needed order
    psi = log(g.subs(tsubs) / g.subs(cp)).add_bigoh(N)
    psi += I * sum([r[k] * tvars[k] for k in range(d - 1)]) / r[-1]
    v = matrix(TR, [tvars[k] for k in range(d - 1)])
    psiTilde = psi - (v * Hess * v.transpose())[0, 0] / 2
    PsiSeries = psiTilde.truncate(N)

    # Compute series expansion of P = -G/(g*H_{z_d}) up to needed order
    P_num = -G.subs(tsubs).add_bigoh(N)
    P_denom = (g * H.derivative(vd)).subs(tsubs).add_bigoh(N)
    PSeries = (P_num / P_denom).truncate(N)

    if len(tvars) > 1:
        PsiSeries = PsiSeries.polynomial()
        PSeries = PSeries.polynomial()

    # Precompute products used for asymptotics
    EE = [Epsilon**k for k in range(3 * expansion_precision - 2)]
    PP = [PSeries]
    for k in range(1, 2 * expansion_precision - 1):
        PP.append(PP[k - 1] * PsiSeries)

    # Function to compute constants appearing in asymptotic expansion
    def constants_clj(ell, j):
        extra_contrib = (-ZZ.one()) ** j / (
            2 ** (ell + j) * factorial(ell) * factorial(ell + j)
        )
        return extra_contrib * eval_op(EE[ell + j], PP[ell])

    res = [
        sum([constants_clj(ell, j) for ell in srange(2 * j + 1)])
        for j in srange(expansion_precision)
    ]
    try:
        for i in range(len(res)):
            if res[i].imag() == 0:
                res[i] = AA(res[i])
    except (TypeError, ValueError, NotImplementedError):
        pass

    return res


def _general_term_asymptotics_complete_intersection(G, Hs, exps, unit, r, vs, cp):
    r"""
    Compute the exact contribution of a critical point where `d` smooth factors of the
    denominator intersect transversely in `d` variables.

    Near such a point the values `y_i = H_i(z)` of the factors are local coordinates,
    and the contribution of ``cp`` to the coefficients is a local residue. It equals
    ``cp^(-n*r)`` times a polynomial in `n` of degree at most ``sum(exps) - d``, which
    this function computes exactly by inverting `z \mapsto y` as a power series. Unlike
    :func:`._general_term_asymptotics_complete_intersection_hyperplane`, the factors
    do not need to be linear. All coefficients of the polynomial are computed, so the
    true leading term is found even when the numerator vanishes at ``cp``.

    Typically, this function is called as a subroutine of :func:`._compute_asymptotics_at_points`.

    INPUT:

    * ``G`` -- A polynomial in ``vs``.
    * ``Hs`` -- A list of `d` polynomials in ``vs`` that vanish at ``cp`` and have
      linearly independent gradients there.
    * ``exps`` -- A list of integers representing the multiplicity of each of the polynomials in ``Hs``.
    * ``unit`` -- A polynomial in ``vs`` that does not vanish at ``cp``, such that the
      rational function is `G / (\mathrm{unit} \cdot \prod_i H_i^{e_i})`.
    * ``r`` -- The direction. A length `d` vector of positive algebraic numbers (usually
      integers).
    * ``vs`` -- Tuple of variables occurring in ``G`` and ``Hs``.
    * ``cp`` -- A minimal contributing point of ``F`` with coordinates specified in the
      same order as in ``vs``.

    OUTPUT:

    The list of coefficients of `n^K, n^{K-1}, \ldots, n^0` in the polynomial, where
    `K` is ``sum(exps) - d``.

    EXAMPLES:

    For linear factors the result agrees with
    :func:`._general_term_asymptotics_complete_intersection_hyperplane`::

        sage: from sage_acsv.asymptotics.general_terms import _general_term_asymptotics_complete_intersection
        sage: R.<x, y> = QQ[]
        sage: _general_term_asymptotics_complete_intersection(1, [3-2*x-y, 3-x-2*y], [2, 3], 1, [1, 1], [x, y], [1, 1])
        [1/162, 0, -7/162, -1/27]

    In the direction `(2, 1)`, the coefficients of `(x - y)/((1-x)^2 (1-xy)^2)` are
    `-n` for `n \geq 1`. The numerator vanishes at the point `(1, 1)`, so the
    coefficient of `n^2` is zero::

        sage: _general_term_asymptotics_complete_intersection(x - y, [1-x, 1-x*y], [2, 2], 1, [2, 1], [x, y], [1, 1])
        [0, -1, 0]
    """
    d = len(vs)
    K = sum(exps) - d
    R = PolynomialRing(QQbar, vs)
    vs = R.gens()
    G, unit = R(SR(G)), R(SR(unit))
    Hs = [R(SR(H)) for H in Hs]
    cp = [QQbar(c) for c in cp]
    subs_dict = dict(zip(vs, cp))

    # Series in the local coordinates y_i = Hs[i](z), with n kept as an exact
    # parameter. Only the degree in the y_i is truncated, at the total degree K of
    # the residue monomial.
    S = PolynomialRing(QQbar, ["n"] + [f"y{i}" for i in range(d)])
    n, ys = S.gen(0), S.gens()[1:]

    def truncate(p):
        return S({e: c for e, c in p.dict().items() if sum(e[1:]) <= K})

    def truncated_power_sum(p, coefficients):
        # sum_k coefficients[k] * p^k, for p with no constant term in the y_i
        result, power = S.zero(), S.one()
        for k, c in enumerate(coefficients):
            if k > 0:
                power = truncate(power * p)
            result += c * power
        return result

    def evaluate_at(p, z):
        return truncate(R.hom(z, codomain=S)(p))

    A = matrix(QQbar, [[H.derivative(v).subs(subs_dict) for v in vs] for H in Hs])
    if A.determinant() == 0:
        raise ACSVException("Factors do not intersect transversely at the point.")
    A_S, A_inv_S = A.change_ring(S), A.inverse().change_ring(S)

    # Invert y = Hs(z) near cp by fixed point iteration on z = cp + delta. Each step
    # gains one order, starting from the linear approximation.
    y = vector(S, ys)
    delta = A_inv_S * y
    for _ in range(K):
        z = [c + e for c, e in zip(cp, delta)]
        nonlinear = vector(S, [evaluate_at(H, z) for H in Hs]) - A_S * delta
        delta = vector(S, [truncate(e) for e in A_inv_S * (y - nonlinear)])
    z = [c + e for c, e in zip(cp, delta)]

    # Residue of G / (unit * prod(H^e)) * z^(-n*r) dz / z at y = 0, in the y coordinates:
    # dz = dy / J(z), and z^(-n*r) = cp^(-n*r) * exp(-n * sum_j r_j log(z_j / cp_j)).
    J = matrix(R, [[H.derivative(v) for v in vs] for H in Hs]).determinant()
    denominator = S.one()
    for f in [evaluate_at(unit, z), evaluate_at(J, z)] + z:
        denominator = truncate(denominator * f)
    denominator_0 = denominator.constant_coefficient()
    inverse_denominator = truncated_power_sum(
        1 - denominator / denominator_0, [1] * (K + 1)
    ) / denominator_0

    log_series = sum(
        QQbar(ri) * truncated_power_sum(
            delta[j] / cp[j], [0] + [QQ((-1)**(k + 1)) / k for k in range(1, K + 1)]
        )
        for j, ri in enumerate(r)
    )
    exp_series = truncated_power_sum(
        -n * log_series, [QQ.one() / factorial(k) for k in range(K + 1)]
    )

    integrand = truncate(evaluate_at(G, z) * inverse_denominator)
    integrand = truncate(integrand * exp_series)
    target = tuple(e - 1 for e in exps)
    polynomial_in_n = [QQbar.zero()] * (K + 1)
    for e, c in integrand.dict().items():
        if tuple(e[1:]) == target:
            polynomial_in_n[e[0]] += c

    # Orient the residue like the integration torus. For s = d, the log-gradient matrix
    # divided by the phase-correct normalization is the sign (-1)^d * sign(det(V)) of the
    # outward-oriented log-normals V.
    Gamma = matrix(QQbar, [[cp[j] * A[i, j] for j in range(d)] for i in range(d)])
    orientation = Gamma.determinant() / transverse_leading_normalization(Hs, vs, r, cp)
    assert orientation in [-1, 1] # for maintenence; this should never fail in practice

    return [orientation * c for c in reversed(polynomial_in_n)]
