r"""Exact processing of the solutions described by a Kronecker representation.

Groups the `P` polynomial of a Kronecker Representation by its irreducible factors.
On one component every coordinate is an element of the field `K = \QQ[u]/(f)`, 
computed in Sage as a quotient ring, so

* an expression in the coordinates vanishes at one root of `f` exactly when
  it is zero in `K`, and then it vanishes at every root of `f`;
* properties that are invariant under the Galois group, such as the rank of a
  matrix with rational polynomial entries, are shared by all roots of `f` and
  are computed once per component;
* the sign of a nonzero element of `K` at a real root of `f` follows from
  interval arithmetic, because a nonzero element of `K` does not vanish at
  any root of `f`.

Processing the solutions this way avoids building ``QQbar`` expressions such
as ``Q_i(u)/P'(u)`` root by root and exactifying or simplifying them, which is
very slow once `P` has an irreducible factor of large degree. The algebraic
numbers returned by :meth:`KroneckerComponent.point` are stored as elements of
a number field isomorphic to `K` with a fixed embedding. They are exact from
the start, and arithmetic among the coordinates of one point stays in that
field.

.. NOTE::
    The exact points are built from the ``QQbar`` classes ``AlgebraicGenerator``, 
    ``ANRoot`` and  ``ANExtensionElement``, which Sage documents as private. They 
    mirror what ``QQbar`` itself produces when it exactifies a number, but due to 
    Sage's algebraic number lazy evaluation, the first exact operation on it,
    such as a zero test, causes a cascading simplification which can hang the program. 
    On one particular degree-53 example that zero test took 70 s instead of 80 ms.
"""
from itertools import combinations

from sage.matrix.constructor import matrix
from sage.rings.complex_interval_field import ComplexIntervalField
from sage.rings.integer import Integer
from sage.rings.number_field.number_field import NumberField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import (
    AA,
    ANExtensionElement,
    ANRoot,
    AlgebraicGenerator,
    AlgebraicNumber,
    QQbar,
    clear_denominators,
)
from sage.rings.rational_field import QQ
from sage.rings.real_mpfi import RealIntervalField


class KroneckerComponent:
    r"""The solutions of a Kronecker representation whose parameter is a root
    of one irreducible factor `f` of `P`.

    Variables are identified by name, so they can be passed as generators of
    any polynomial ring or as strings. The solutions are indexed by the roots
    of `f`, real roots first; see :meth:`roots`.

    INPUT:

    * ``P_factor`` -- An irreducible factor `f` of `P` over `\QQ`.
    * ``Qs`` -- The polynomials `Q_1, \ldots, Q_n` of the representation.
    * ``Pd`` -- The derivative of `P`.
    * ``variables`` -- The variables `x_1, \ldots, x_n`, in the order of ``Qs``.

    EXAMPLES::

        sage: from sage_acsv.kronecker.components import split_kronecker_representation
        sage: R.<x, y> = QQ[]
        sage: U.<u> = QQ[]
        sage: P = (u - 1)*(u^2 - 2)
        sage: Qs = [u*P.derivative(), (u^2 + 1)*P.derivative()]
        sage: components = split_kronecker_representation(P, Qs, [x, y])
        sage: [c.degree() for c in components]
        [1, 2]
        sage: [c.points() for c in components]
        [[[1, 2]], [[-1.414213562373095?, 3], [1.414213562373095?, 3]]]
        sage: c = components[1]
        sage: c.rational_coordinate(x), c.rational_coordinate("y")
        (a, 3)
        sage: c.evaluate(x^2 - y)  # x^2 - y = -1 on this component
        -1
        sage: c.coordinate_signs(0)  # at the root -sqrt(2)
        [-1, 1]
    """

    def __init__(self, P_factor, Qs, Pd, variables):
        self.f = P_factor.monic()
        self.variable_names = [str(v) for v in variables]
        if len(self.variable_names) != len(Qs):
            raise ValueError("Expected one variable for each numerator.")
        self._K = self.f.parent().quotient(self.f, "a")
        self._derivative = self._K(Pd)
        if self._derivative == 0:
            raise ValueError("The parametrizing polynomial is not square-free.")
        self._Qs = {
            name: self._K(q) for name, q in zip(self.variable_names, Qs)
        }
        self._powers = {}
        self._inverse_derivative = None
        self._coordinates = {}
        self._roots = None
        self._real_count = None
        self._number_field_data = None
        self._field_coordinates = {}
        self._generators = {}

    def degree(self):
        r"""Return the degree of `f`."""
        return self.f.degree()

    def quotient_ring(self):
        r"""Return the field `K = \QQ[u]/(f)` as a quotient ring."""
        return self._K

    def _name(self, variable):
        name = str(variable)
        if name not in self._Qs:
            raise ValueError(f"{variable} is not a variable of this component.")
        return name

    def _names(self, variables):
        if variables is None:
            return self.variable_names
        return [self._name(v) for v in variables]

    def rational_coordinate(self, variable):
        r"""Return the coordinate `Q_i/P'` of ``variable`` as an element of
        :meth:`quotient_ring`.

        EXAMPLES::

            sage: from sage_acsv.kronecker.components import split_kronecker_representation
            sage: R.<x, y> = QQ[]
            sage: U.<u> = QQ[]
            sage: P = u^2 - 2
            sage: [c] = split_kronecker_representation(P, [u*P.derivative(), 3*P.derivative()], [x, y])
            sage: c.rational_coordinate(x), c.rational_coordinate("y")
            (a, 3)
        """
        name = self._name(variable)
        if name not in self._coordinates:
            if self._inverse_derivative is None:
                self._inverse_derivative = self._derivative.inverse()
            self._coordinates[name] = self._Qs[name] * self._inverse_derivative
        return self._coordinates[name]

    def _power(self, name, k):
        r"""Return `Q^k` for the numerator `Q` of ``name``, or `P'^k` if
        ``name`` is ``None``, as an element of :meth:`quotient_ring`."""
        powers = self._powers.setdefault(name, [self._K.one()])
        base = self._derivative if name is None else self._Qs[name]
        while len(powers) <= k:
            powers.append(powers[-1] * base)
        return powers[k]

    def _scaled_value(self, expression, degree):
        r"""Return `P'^D` times ``expression`` at the coordinates, where `D` is
        ``degree``, at least the total degree of ``expression``.

        The result is zero exactly when ``expression`` vanishes on the
        component. It is computed from `Q_i` and `P'`, whose coefficients are
        much smaller than those of the coordinates `Q_i/P'`.
        """
        names = [str(g) for g in expression.parent().gens()]
        total = self._K.zero()
        for exponents, coefficient in expression.dict().items():
            if isinstance(exponents, (int, Integer)):
                exponents = (exponents,)
            term = coefficient * self._power(None, degree - sum(exponents))
            for name, e in zip(names, exponents):
                if e:
                    term *= self._power(self._name(name), e)
            total += term
        return total

    def evaluate(self, expression, scale=None):
        r"""Return a polynomial expression evaluated at the coordinates.

        INPUT:

        * ``expression`` -- A polynomial whose variables are variables of this
          component.
        * ``scale`` -- (Optional) If given, ``expression`` is evaluated at
          ``scale`` times the coordinates instead. For instance, a generator
          `t` of `K[t]` gives `H(t x)`.

        OUTPUT:

        An element of :meth:`quotient_ring`, or of the parent of ``scale``.
        """
        target = self._K if scale is None else scale.parent()
        if expression in QQ:
            return target(QQ(expression))
        expression_variable_names = {self._name(v) for v in expression.variables()}
        values = []
        for v in expression.parent().gens():
            name = str(v)
            if name not in expression_variable_names:
                values.append(0)
            elif scale is None:
                values.append(self.rational_coordinate(name))
            else:
                values.append(scale * self.rational_coordinate(name))
        return target(expression(*values))

    def roots(self):
        r"""Return the roots of `f`: the real roots in increasing order as
        elements of ``AA``, followed by the non-real roots as elements of
        ``QQbar``.

        The index of a root in this list is the index of its solution in
        :meth:`point` and the other methods.
        """
        if self._roots is None:
            if self.degree() == 1:
                real = [AA(-self.f[0])]
            else:
                real = self.f.roots(AA, multiplicities=False)
            nonreal = []
            if len(real) < self.degree():
                # Root isolation gives real roots an exactly real interval,
                # so this test does not trigger exact computations.
                nonreal = [
                    rho for rho in self.f.roots(QQbar, multiplicities=False)
                    if not rho.imag().is_zero()
                ]
            self._roots = real + nonreal
            self._real_count = len(real)
        return self._roots

    def real_roots(self):
        r"""Return the real roots of `f`, the first entries of :meth:`roots`."""
        roots = self.roots()
        return roots[:self._real_count]

    def _is_real(self, index):
        r"""Return whether the root with index ``index`` is real."""
        return index < len(self.real_roots())

    def _interval_field(self, index, prec):
        r"""Return the real or complex interval field of precision ``prec``
        that suits the root with index ``index``."""
        if self._is_real(index):
            return RealIntervalField(prec)
        return ComplexIntervalField(prec)

    def interval_at_root(self, value, index, bits=53):
        r"""Return an interval containing ``value`` at the root with index
        ``index``.

        INPUT:

        * ``value`` -- An element of :meth:`quotient_ring`, or anything that
          converts to one, such as a polynomial in `u`.
        * ``index`` -- The index of a root of `f`; see :meth:`roots`.
        * ``bits`` -- (Optional) The precision of the result.

        OUTPUT:

        An element of ``RealIntervalField(bits)`` at a real root and of
        ``ComplexIntervalField(bits)`` otherwise. The interval is exactly zero
        if ``value`` is zero in :meth:`quotient_ring`, and otherwise excludes
        zero. Its real and imaginary parts are correct to about ``bits``
        bits relative to the absolute value of ``value``.

        EXAMPLES::

            sage: from sage_acsv.kronecker.components import split_kronecker_representation
            sage: R.<x> = QQ[]
            sage: U.<u> = QQ[]
            sage: P = u^3 - 2
            sage: [c] = split_kronecker_representation(P, [u*P.derivative()], [x])
            sage: c.interval_at_root(c.rational_coordinate(x)^2, 0, bits=20)  # 2^(2/3)
            1.58741?
            sage: c.interval_at_root(c.rational_coordinate(x), 1, bits=20)
            -0.629961? - 1.09113?*I
        """
        value = self._K(value).lift()
        if value.degree() <= 0:
            return self._interval_field(index, bits)(value[0])
        root = self.roots()[index]
        # The coefficients of ``value`` can have thousands of bits, so the
        # evaluation needs much more precision than the result.
        prec = max(128, 2 * bits)
        while True:
            result = value(root.interval_fast(self._interval_field(index, prec)))
            if self._is_real(index):
                error = result.absolute_diameter()
            else:
                error = max(
                    result.real().absolute_diameter(),
                    result.imag().absolute_diameter(),
                )
            magnitude = result.abs().lower()
            if magnitude > 0 and error <= magnitude >> (bits + 1):
                return self._interval_field(index, bits)(result)
            prec *= 2

    def sign(self, value, index):
        r"""Return the exact sign of ``value`` at the real root with index
        ``index``.

        ``value`` is zero at the root exactly when it is zero in
        :meth:`quotient_ring`; otherwise its sign comes from :meth:`interval`.
        """
        if not self._is_real(index):
            raise ValueError(f"The root with index {index} is not real.")
        return self.interval_at_root(value, index, bits=2).unique_sign()

    def coordinate_interval(self, variable, index, bits=53):
        r"""Return an interval containing the coordinate ``variable`` at the
        root with index ``index``, in the format of :meth:`interval`.

        It is computed as `Q_i/P'` from two intervals, which needs less
        precision than evaluating the coordinate in :meth:`quotient_ring`.
        """
        name = self._name(variable)
        numerator = self.interval_at_root(self._Qs[name], index, bits + 2)
        denominator = self.interval_at_root(self._derivative, index, bits + 2)
        return self._interval_field(index, bits)(numerator / denominator)

    def coordinate_signs(self, index, variables=None):
        r"""Return the exact signs of the coordinates at the real root with
        index ``index``.

        INPUT:

        * ``index`` -- The index of a real root of `f`.
        * ``variables`` -- (Optional) The coordinates to use. Defaults to all.
        """
        denominator_sign = self.sign(self._derivative, index)
        return [
            self.sign(self._Qs[name], index) * denominator_sign
            for name in self._names(variables)
        ]

    def _number_field(self):
        r"""Return the number field used for exact points, and the factor
        ``scale`` that maps a root of `f` to a root of its defining polynomial.

        Following the internal normalization of ``QQbar``, the field is defined
        by the monic integral polynomial whose roots are ``scale`` times the
        roots of `f`.
        """
        if self._number_field_data is None:
            scale, scaled = clear_denominators(self.f)
            scaled = PolynomialRing(QQ, "x")(scaled)
            field = NumberField(scaled, "a", check=False)
            self._number_field_data = (field, scale)
        return self._number_field_data

    def _generator(self, index):
        r"""Return the ``QQbar`` generator for the root with index ``index``.

        It is created once per root so that the coordinates of a point, also
        when requested repeatedly, share one generator.
        """
        if index not in self._generators:
            field, scale = self._number_field()
            roots, prec = self.roots(), 64
            while True:
                C = ComplexIntervalField(prec)
                boxes = [scale*a.interval_fast(self._interval_field(j, prec))
                        for j, a in enumerate(roots)]
                if all(j == index or not C(boxes[index]).overlaps(C(b))
                    for j, b in enumerate(boxes)):
                    break
                prec *= 2
            root = ANRoot(field.polynomial(), boxes[index])
            self._generators[index] = AlgebraicGenerator(field, root)

        return self._generators[index]

    def _field_coordinate(self, name):
        r"""Return the coordinate of ``name`` in the field of :meth:`_number_field`."""
        if name not in self._field_coordinates:
            field, scale = self._number_field()
            self._field_coordinates[name] = self.rational_coordinate(name).lift()(field.gen() / scale)
        return self._field_coordinates[name]

    def point(self, index, variables=None):
        r"""Return exact algebraic coordinates of the solution at the root with
        index ``index``. Coordinates at a real root are exactly real.

        INPUT:

        * ``index`` -- The index of a root of `f`; see :meth:`roots`.
        * ``variables`` -- (Optional) The coordinates to return. Defaults to all.

        OUTPUT:

        A list of elements of ``QQbar``.
        """
        point = []
        for name in self._names(variables):
            value = self.rational_coordinate(name).lift()
            if value.degree() <= 0:
                point.append(QQbar(value[0]))
                continue
            number = AlgebraicNumber(
                ANExtensionElement(self._generator(index), self._field_coordinate(name))
            )
            # The default enclosure of a number field element may be too wide to print legibly.
            # Refining it in QQbar (``interval_diameter``) works but still takes a couple seconds. 
            # Intersecting it with the cheap enclosure of Q_i/P' manually is safe, because both 
            # contain the same number.
            enclosure = number._value
            number._value = enclosure.intersection(enclosure.parent()(
                self.coordinate_interval(name, index, enclosure.prec())
            ))
            point.append(number)
        return point

    def real_points(self, variables=None):
        r"""Return exact coordinates of the solutions at the real roots."""
        return [self.point(k, variables) for k in range(len(self.real_roots()))]

    def points(self, variables=None):
        r"""Return exact coordinates of all solutions, real solutions first."""
        return [self.point(k, variables) for k in range(len(self.roots()))]

    def matches_value(self, index, variable, value):
        r"""Return whether the coordinate ``variable`` equals the algebraic
        number ``value`` at the root with index ``index``.

        EXAMPLES::

            sage: from sage_acsv.kronecker.components import split_kronecker_representation
            sage: R.<x, y> = QQ[]
            sage: U.<u> = QQ[]
            sage: P = u^2 - 2
            sage: [c] = split_kronecker_representation(P, [u*P.derivative(), P.derivative()], [x, y])
            sage: [c.matches_value(k, x, QQbar(2).sqrt()) for k in range(2)]
            [False, True]
            sage: [c.matches_value(k, y, 1) for k in range(2)]
            [True, True]
        """
        value = QQbar(value)
        name = self._name(variable)
        minpoly = value.minpoly()
        x = PolynomialRing(QQ, [name], 1).gen()
        if self._scaled_value(minpoly(x), minpoly.degree()) != 0:
            return False
        if minpoly.degree() == 1:
            return True
        # The coordinate is a conjugate of ``value``; isolate which one.
        conjugates = minpoly.roots(QQbar, multiplicities=False)
        bits = 32
        while True:
            field = ComplexIntervalField(bits)
            enclosure = field(self.coordinate_interval(name, index, bits))
            candidates = [
                c for c in conjugates if field(c.interval_fast(field)).overlaps(enclosure)
            ]
            if len(candidates) == 1:
                return candidates[0] == value
            bits *= 2

    def matrix_rank(self, M, max_rank=None):
        r"""Return the rank of a polynomial matrix evaluated at the solutions.

        The rank is the same at every root of `f`. It is the size of the
        largest minor that is nonzero in :meth:`quotient_ring`. The entries
        are scaled by a common power of `P'`, which keeps the rank and the
        coefficients small (see :meth:`_scaled_value`). The minors use
        division-free determinants.

        INPUT:

        * ``M`` -- A matrix whose entries are polynomials in the variables.
        * ``max_rank`` -- (Optional) A known upper bound for the rank.

        EXAMPLES::

            sage: from sage_acsv.kronecker.components import split_kronecker_representation
            sage: R.<x, y> = QQ[]
            sage: U.<u> = QQ[]
            sage: P = u^2 - 2
            sage: Qs = [u*P.derivative(), P.derivative()]  # the points (u, 1)
            sage: [c] = split_kronecker_representation(P, Qs, [x, y])
            sage: c.matrix_rank(matrix([[x^2 - 2, y - 1], [x, y]]))
            1
        """
        rows, cols = M.nrows(), M.ncols()
        bound = min(rows, cols)
        if max_rank is not None:
            bound = min(bound, max_rank)
        nonzero = [e for e in M.list() if e != 0]
        if not nonzero:
            return 0
        D = max(e.degree() for e in nonzero)
        # Entries are evaluated when a minor needs them, because the first
        # minors tried are usually nonzero.
        entries = {}

        def entry(i, j):
            if (i, j) not in entries:
                e = M[i, j]
                entries[(i, j)] = self._scaled_value(e, D) if e != 0 else self._K.zero()
            return entries[(i, j)]

        for k in range(bound, 0, -1):
            for row_set in combinations(range(rows), k):
                for col_set in combinations(range(cols), k):
                    minor = matrix(
                        self._K, [[entry(i, j) for j in col_set] for i in row_set]
                    )
                    if minor.determinant(algorithm="df") != 0:
                        return k
        return 0


def split_kronecker_representation(P, Qs, variables):
    r"""Split a Kronecker representation into components, one for each
    irreducible factor of `P` over `\QQ`.

    INPUT:

    * ``P`` -- A square-free univariate polynomial over `\QQ`.
    * ``Qs`` -- The numerator polynomials of the representation.
    * ``variables`` -- The variables corresponding to ``Qs``, as generators
      of a polynomial ring or as names.

    OUTPUT:

    A list of :class:`KroneckerComponent` objects, ordered by degree.
    """
    if P == -1:
        return []
    Pd = P.derivative()
    factors = sorted(
        (f.monic() for f, _ in P.factor()), key=lambda f: (f.degree(), list(f))
    )
    return [KroneckerComponent(f, Qs, Pd, variables) for f in factors]
