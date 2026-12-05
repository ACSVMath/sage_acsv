r"""Certify minimality of positive critical points with the positive-ray test.

Let `F = G/H` have a combinatorial expansion with `H(0) \neq 0`. A point `w`
with positive coordinates on `V(H)` is minimal exactly when `H(t w) \neq 0`
for `0 < t < 1` by the multivariate Pringsheim theorem.

In previous versions of sage_acsv, minimality was tested by adding `H(t x)` and
a variable `t` to the critical point system, which multiplies the number of
solutions by up to `\deg H` and makes the exact processing of the solutions far
more expensive.

For the solutions on one component of a Kronecker representation (see
:mod:`sage_acsv.kronecker.components`), the coordinates lie in the field
`K = \QQ[u]/(f)`, so `H(t x)` is a polynomial in `K[t]`. After removing the
factors `t - 1` and `t`, the remaining polynomial `g` is tested at each real
root of `f` with, in this order,

1. Descartes' rule of signs for `(1 + s)^n g(s/(1 + s))`, whose positive roots
   correspond to the roots of `g` in `(0, 1)`: no sign variation proves that
   there is no root, and an odd number proves that there is one;
2. a sign change of `g` between two rational points close to an approximate
   root, which proves that there is a root;
3. a Sturm sequence of `g`, computed once per component, which counts the
   roots exactly.

All signs are exact (see :meth:`~sage_acsv.kronecker.components.KroneckerComponent.sign`).
"""
from sage.arith.functions import lcm
from sage.arith.misc import gcd
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField
from sage_acsv.kronecker.components import KroneckerComponent


def _remove_content(p):
    r"""Divide ``p`` by the positive rational content of its coefficients.

    The coefficients of ``p`` lie in `\QQ[u]/(f)`. Dividing by a positive
    rational number changes no sign and keeps the coefficients small.
    """
    coefficients = [a for c in p for a in c.lift().list() if a]
    if not coefficients:
        return p
    content = gcd([a.numerator() for a in coefficients]) / lcm(
        [a.denominator() for a in coefficients]
    )
    return p / content


def _sign_variations(signs):
    r"""Return the number of sign changes in ``signs``, ignoring zeros."""
    signs = [s for s in signs if s]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def ray_polynomial(component: KroneckerComponent, H):
    r"""Return `g(t) \in K[t]` with `H(t x) = (t - 1)^k t^j g(t)` on the
    component and `g(0) g(1) \neq 0`, or ``None`` if `H(t x)` vanishes
    identically.

    Here `K` is the field `\QQ[u]/(f)` of the component (see
    :meth:`~sage_acsv.kronecker.components.KroneckerComponent.quotient_ring`).

    INPUT:

    * ``component`` -- A :class:`~sage_acsv.kronecker.components.KroneckerComponent`.
    * ``H`` -- A polynomial in the variables of ``component`` vanishing on it.

    EXAMPLES::

        sage: from sage_acsv.kronecker.components import split_kronecker_representation
        sage: from sage_acsv.critical_points.minimality import ray_polynomial
        sage: R.<x, y> = QQ[]
        sage: U.<u> = QQ[]
        sage: P = u - 1/2
        sage: [c] = split_kronecker_representation(P, [P.derivative()/2, P.derivative()/2], [x, y])
        sage: ray_polynomial(c, (1 - x - y)*(1 - 2*x - y/2))  # H(t/2, t/2) = (1 - t)(1 - 5t/4)
        5*t - 4
    """
    t = PolynomialRing(component.quotient_ring(), "t").gen()
    g = component.evaluate(H, scale=t)
    if g == 0:
        return None
    if g(1) != 0:
        raise ValueError("The polynomial does not vanish on the component.")
    # The factors t - 1 come from the point itself, and roots at t = 0 lie
    # outside the open interval (0, 1).
    while g(1) == 0:
        g //= t - 1
    while g(0) == 0:
        g //= t
    return _remove_content(g)


def _descartes_polynomial(g):
    r"""Return `(1 + s)^n g(s/(1 + s))` for `n = \deg g`.

    Its positive roots `s` correspond to the roots `t = s/(1 + s)` of `g` in
    `(0, 1)`.
    """
    s = g.parent().gen()
    n = g.degree()
    return sum(c * s**k * (1 + s)**(n - k) for k, c in enumerate(g))


def _has_certified_root(component: KroneckerComponent, g, index, bits=64):
    r"""Try to prove that `g` has a root in `(0, 1)` at the real root with
    index ``index`` from a sign change between two rational points. Returns
    ``False`` if no proof is found."""
    field = RealField(bits)
    approximation = PolynomialRing(field, "t")(
        [component.interval_at_root(c, index, bits).center() for c in g]
    )
    delta = QQ(2) ** (-(bits // 2))
    for r in approximation.roots(field, multiplicities=False):
        a, b = QQ(r) - delta, QQ(r) + delta
        if 0 < a and b < 1 and (
            component.sign(g(a), index) * component.sign(g(b), index) < 0
        ):
            return True
    return False


def _sturm_sequence(g):
    r"""Return a Sturm sequence of `g` that is valid at every real root of `f`.

    The remainders come from pseudo-division, which multiplies by a power of
    the leading coefficient of the divisor instead of dividing by it. An even
    power keeps the sign at every real root of `f`, where the leading
    coefficient does not vanish. Dividing in `K` instead makes the
    coefficients grow much faster: on the degree-53 factor of the photon
    quintic it took 113 s instead of 0.3 s.
    """
    if g.degree() < 1:
        return [g]
    sequence = [g, _remove_content(g.derivative())]
    while True:
        A, B = sequence[-2], sequence[-1]
        _, remainder = A.pseudo_quo_rem(B)
        if remainder == 0:
            return sequence
        # pseudo_quo_rem multiplies A by lc(B)^(deg A - deg B + 1).
        if (A.degree() - B.degree() + 1) % 2:
            remainder *= B.leading_coefficient()
        sequence.append(_remove_content(-remainder))


def _count_roots_in_unit_interval(component: KroneckerComponent, sequence, index):
    r"""Return the number of distinct roots in `(0, 1)`, at the real root with
    index ``index``, of the polynomial with Sturm sequence ``sequence``, which
    must not vanish at `0` or `1`."""
    at_zero = _sign_variations(component.sign(p(0), index) for p in sequence)
    at_one = _sign_variations(component.sign(p(1), index) for p in sequence)
    return at_zero - at_one


def minimal_positive_root_indices(component: KroneckerComponent, H, variables):
    r"""Return the indices of the real roots of ``component`` whose solution has
    positive coordinates in ``variables`` and is minimal for ``H``.

    Minimality uses the positive-ray test, which assumes that `H(0) \neq 0`
    and that the rational function has a combinatorial expansion.

    INPUT:

    * ``component`` -- A :class:`~sage_acsv.kronecker.components.KroneckerComponent`.
    * ``H`` -- A polynomial in ``variables`` vanishing on the component.
    * ``variables`` -- The variables of ``H``, among those of ``component``.

    EXAMPLES::

        sage: from sage_acsv.kronecker.components import split_kronecker_representation
        sage: from sage_acsv.critical_points.minimality import minimal_positive_root_indices
        sage: R.<x, y> = QQ[]
        sage: H = (1 - x - y)*(1 - 2*x - y/2)
        sage: U.<u> = QQ[]
        sage: P = (u - 1/2)*(u - 1/3)*(u - 2)
        sage: Pd = P.derivative()
        sage: Qs = [u*Pd, (1 - u)*Pd]  # the points (u, 1 - u)
        sage: [
        ....:     (c.real_roots(), minimal_positive_root_indices(c, H, [x, y]))
        ....:     for c in split_kronecker_representation(P, Qs, [x, y])
        ....: ]
        [([2], []), ([1/2], []), ([1/3], [0])]

    A double root on the ray causes no sign change, so the Sturm sequence
    decides this case::

        sage: H = (1 - x)*(2*x - 1)^2
        sage: P = u - 1
        sage: [c] = split_kronecker_representation(P, [P.derivative(), P.derivative()/2], [x, y])
        sage: minimal_positive_root_indices(c, H, [x, y])
        []
    """
    positive = [
        i for i in range(len(component.real_roots()))
        if all(s > 0 for s in component.coordinate_signs(i, variables))
    ]
    if not positive:
        return []
    g = ray_polynomial(component, H)
    if g is None:
        # H vanishes on the whole ray through each point.
        return []

    # The Descartes polynomial and the Sturm sequence do not depend on the
    # root, so they are computed once; only their signs are evaluated per root.
    descartes = _descartes_polynomial(g)
    sequence = None
    minimal = []
    for i in positive:
        variations = _sign_variations(component.sign(c, i) for c in descartes)
        if variations == 0:
            minimal.append(i)
            continue
        if variations % 2 == 1 or _has_certified_root(component, g, i):
            continue
        if sequence is None:
            sequence = _sturm_sequence(g)
        if _count_roots_in_unit_interval(component, sequence, i) == 0:
            minimal.append(i)
    return minimal
