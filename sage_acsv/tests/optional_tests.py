r"""Extended unit tests for the package. These are not tested by default or via Github Actions. 
To run them locally, use the option `additional_tests` 
(for example, `sage -t --long --optional=additional_tests.`).

Use options `msolve`, `julia`, or `macaulay2` to include tests for the relevant backends.

# sage.doctest: optional - additional_tests

::

    sage: from sage_acsv import *
    sage: from sage_acsv.stratification import *

Test for the issue "A common error bound hides computable terms at other saddles." The complete intersection pole
at `(1,1)` no longer hides the higher-order precision obtained from the other critical points.

::

    sage: x, y = SR.var("x y")
    sage: F = 1/(1 - y*(1+x)**2/2 + x**2*y**2)
    sage: diagonal_asymptotics_combinatorial(F, r=[1,1], expansion_precision=2)
    0.7071067811865475? + ((0.3535533905932738? + 0.3535533905932738?*I)/sqrt(pi))*n^(-1/2)*(e^(I*arg(-I)))^n + ((0.3535533905932738? - 0.3535533905932738?*I)/sqrt(pi))*n^(-1/2)*(e^(I*arg(I)))^n + (-(0.2651650429449553? + 0.08838834764831844?*I)/sqrt(pi))*n^(-3/2)*(e^(I*arg(-I)))^n + (-(0.2651650429449553? - 0.08838834764831844?*I)/sqrt(pi))*n^(-3/2)*(e^(I*arg(I)))^n + O(n^(-5/2))

Test for the issue "An identically zero residue raises in the default formatter". A residue that is identically `0`
no longer raises an ``ArithmeticError`` in the output formatter.

::

    sage: x, y = SR.var('x y')
    sage: F = 1/(1-x)**2 + 1/(1-y)**2 + 1/((1-x/2)*(1-y))
    sage: diagonal_asymptotics_combinatorial(F)
    (1/2)^n + O((1/2)^n*n^(-1))
    sage: diagonal_asymptotics_hyperplane(F)
    (1/2)^n + O((1/2)^n*n^(-1))

Test for the issue "Symbolically equivalent expressions truncate differently". The same symbolic expression now
truncates consistently regardless of how it is represented.

::

    sage: n = SR.var('n')
    sage: from sage_acsv.asymptotics.contributions import _truncate_symbolic
    sage: _truncate_symbolic((1 + 1/n)/sqrt(n), -1, n)
    1/sqrt(n)
    sage: _truncate_symbolic(1/sqrt(n) + 1/(n*sqrt(n)), -1, n)
    1/sqrt(n)

Test for the issue "A supplied point bypasses the Taylor-germ check". The asymptotic contribution API should now reject
functions whose denominator vanishes at the origin.

::

    sage: x, y = SR.var('x y')
    sage: F = 1/((x+y)*(1-x-y))
    sage: compute_asymptotics_at_points(F, [(QQ(1)/2, QQ(1)/2)], r=[1,1])
    Traceback (most recent call last):
    ...
    ValueError: Denominator vanishes at the Taylor expansion point

Test for the issue "The standalone rank predicate fails on affine space". The rank check on the zero ideal should no longer
raise an ``Arithmetic Error``.

::

    sage: R = PolynomialRing(QQ, ['x', 'y', 'z'])
    sage: meets_rank_criterion(R.ideal(0))
    True

Test for the issue "The stratifier can certify different fields from those it uses". Computing a logarithmic stratification
now respects the syzygy matrix given by the user.

::

    sage: R.<x, y, z> = PolynomialRing(QQ, ['x', 'y', 'z'])
    sage: I = R.ideal(x**5, y*(y-x)*(y-2*x)*(y-z*x))
    sage: J = R.ideal(x,y)
    sage: A = logarithmic_syzygys(I)
    sage: meets_rank_criterion(I), meets_rank_criterion(J)
    (False, True)
    sage: logarithmic_stratification(I, A)
    Traceback (most recent call last):
    ...
    ACSVException: Cannot compute logarithmic stratification - rank condition not met.

Test for the issue "An irrelevant complex crossing aborts hyperplane asymptotics". An error is now given for
a non-real complex normal cone.

::

    sage: x, y = SR.var('x y')
    sage: F = 1/((1-x-y)*(1-y**3))
    sage: diagonal_asymptotics_hyperplane(F, r=[1,1])
    Traceback (most recent call last):
    ...
    ACSVException: Dominant complex normal cone needs a contour certificate

Test for the issue "Irrational rescaling can drop a tied geometric contributor". No longer supports hyperplane contributing
point routine when heights are not directly comparable, but will try to normalize first. Note: In the example below, 
normalization makes the exponent rational and no failure is reported.

::

    sage: R = PolynomialRing(QQ, names=("x", "y"))
    sage: x, y = R.gens()
    sage: H = (1-2*x-2*y)*(1+x+4*y)
    sage: s = AA(2).sqrt()
    sage: points, next = contributing_points_hyperplane(R.one(), H, [x,y], r=[s,s])
    sage: sorted(points), next
    ([[-1/2, -1/8], [1/4, 1/4]], [[1, -1/2]])

Test for "Projective Whitney stratification indexes a nonexistent layer". Computing a projective Whitney stratification on
an empty subscheme no longer raises an ``IndexError``.

::

    sage: P = ProjectiveSpace(QQ, 2, names=("u","v","w"))
    sage: whitney_stratification_projective(P.subscheme(1), P)
    []

Test for the issue "Macaulay2 transport fails for a genuine univariate Sage parent". Macaulay2 now correctly carries term
order for Groebner basis computations when supported, and throws an appropriate error otherwise.

::

    sage: # optional - macaulay2
    sage: from shutil import which
    sage: from sage_acsv.backends import macaulay2 as m2
    sage: ACSVSettings.set_macaulay2_path(which("M2"))
    sage: R = PolynomialRing(QQ, 2, names=("x","y"), order=TermOrder("wdeglex",(1,3)))
    sage: x,y = R.gens()
    sage: m2.compute_dimension(R.ideal(x-y))
    1
    sage: m2.compute_groebner_basis(R.ideal(x*y-1, x*x-y))
    Traceback (most recent call last):
    ...
    Macaulay2BackendError: Weighted degree lexicographic term order with weights (1, 3) order unsupported by Macaulay2 backend.

Test for the issue "A returned separating form can disagree with its parameter". The linear form returened by different
backends is now consistent

::

    sage: x, y= SR.var('x y')
    sage: ACSVSettings.set_default_kronecker_backend("julia") # optional - julia
    sage: P, Qs, L = kronecker_representation([2*x-1,7*y-3], [x,y], return_linear_form=True) # optional - julia
    sage: L # optional - julia
    y
    sage: ACSVSettings.set_default_kronecker_backend("msolve") # optional - msolve
    sage: P, Qs, L = kronecker_representation([2*x-1,7*y-3], [x,y], return_linear_form=True) # optional - msolve
    sage: L # optional - msolve
    y
    sage: ACSVSettings.set_default_kronecker_backend("sage_acsv")
    sage: P, Qs, L = kronecker_representation([2*x-1,7*y-3], [x,y], linear_form=y, return_linear_form=True)
    sage: L
    y

Test for the issue "Single-variable component evaluation treats an exponent as a tuple". Computing the matrix rank
for a single variable 1x1 matrix no longer raises ``TypeError``.

::

    sage: from sage_acsv.kronecker.components import split_kronecker_representation
    sage: R = PolynomialRing(QQ, "x")
    sage: U = PolynomialRing(QQ, "u")
    sage: x, u = R.gen(), U.gen()
    sage: C, = split_kronecker_representation(u**2-2, [2*u**2], ["x"])
    sage: C.matrix_rank(matrix(R, 1, 1, [x]))
    1

Test for the issue "Invalid directions and expansion precision reach the solver". Passing invalid direction variables
or an invalid expansion precision now correctly raises an error.

::

    sage: x, y = SR.var("x y")
    sage: z = SR.var("z")
    sage: F = 1/(1-x-2*y)
    sage: diagonal_asymptotics_combinatorial(F, r={x:1, y:1, z:2}, output_format="terms")
    Traceback (most recent call last):
    ...
    ValueError: Unknown direction variable provided in {x: 1, y: 1, z: 2}.
    sage: diagonal_asymptotics_combinatorial(F, expansion_precision=0)
    Traceback (most recent call last):
    ...
    ValueError: Expansion precision must be a positive integer

Test for the issue "Polynomial point APIs lose the caller's coordinate order". Note that, without passing a dict, the assumed
order for direction variables is what is given by ``H.variables()``.

::

    sage: R.<x,y> = PolynomialRing(QQ, ['x', 'y'])
    sage: x, y = R.gens()
    sage: H = 1-x-2*y
    sage: for vs, r in (([y,x],[1,2]), ([x,y],{x:2,y:1})):
    ....:    print(contributing_points_hyperplane(R.one(), H, vs, r=r))
    ([[1/3, 1/3]], [])
    ([[2/3, 1/6]], [])

Test for the issue "Exact local factors cause a zero-discrepancy lift to fail". The local factorization loop now stops when
an exact result is obtained.

::

    sage: R.<x,y> = PolynomialRing(QQ, ['x', 'y'])
    sage: from sage_acsv.helpers import compute_transverse_factorization_at_point
    sage: compute_transverse_factorization_at_point(x**2-2*y**2, [x,y], [0,0], 3)
    (1, [x + (-1.414213562373095?)*y, x + 1.414213562373095?*y], (1, 1))

Test for the issue "User variable names collide with homogenizing and solver variables". Public APIs should no longer have
variable collision issues.

::

    sage: from sage_acsv.helpers import is_transverse_at_point
    sage: R.<z0, y> = PolynomialRing(QQ, ['z0','y'])
    sage: is_transverse_at_point(y*y-z*z-z**3,[z,y],[0,0])
    True
    sage: kronecker_representation([z0-1,y-2], R.gens(), linear_form=z0+y)
    (u_0 - 3, [1, 2])

Test for the issue "Univariate Nullstellensatz decomposition calls an unavailable lift". THe error was caused by univariate
polynomial rings not having a ``lift`` attribute. Behaviour should now be consistent between the two rings.

::

    sage: from sage_acsv.decomposition import compute_nullstellensatz_decomposition
    sage: R.<x> = PolynomialRing(QQ, 'x')
    sage: compute_nullstellensatz_decomposition(R, R.one(), x*(x-1))
    [(-1, x), (1, x - 1)]

Test for the issue "Univariate cohomology reduction indexes an empty list of minors". The issue was caused by an incorrect
workaround to the univariate lift issue, which has now been fixed.

::

    sage: from sage_acsv.decomposition import compute_cohomology_decomposition
    sage: R.<x> = PolynomialRing(QQ, 'x')
    sage: compute_cohomology_decomposition(R,R.one(),(x-1)**2*(x+1))
    (-1/2, x^2 - 1)

Test for the issue "A constant denominator breaks algebraic-dependence decomposition". A constant denominator should now
no longer error.

::

    sage: R.<x, y> = PolynomialRing(QQ, ['x', 'y'])
    sage: from sage_acsv.decomposition import (compute_algebraic_dependence_decomposition, compute_leinartas_decomposition)
    sage: compute_algebraic_dependence_decomposition(R, R.one(), R(3))
    [(1/3, 1)]
    sage: compute_leinartas_decomposition(R, R.one(), R(3))
    [(1/3, 1)]

Test for the issue "Cohomology reduction misses cancellation and loses the numerator's parent". A non-reduced rational input
no longer raises an error.

::

    sage: R.<x, y> = PolynomialRing(QQ, ['x', 'y'])
    sage: from sage_acsv.decomposition import compute_cohomology_decomposition
    sage: g, h = compute_cohomology_decomposition(R, R.one(), x-1)
    sage: g.parent(), h.parent()
    (Multivariate Polynomial Ring in x, y over Rational Field,
     Multivariate Polynomial Ring in x, y over Rational Field)
    sage: q = x*x+y**3
    sage: compute_cohomology_decomposition(R, q, q**2)
    (1, y^3 + x^2)

    
Test for the issue "The logarithmic rank test rejects valid stratifications". Fixed a regression issue caused
by trying to determine a failed case early.

::

    sage: from sage_acsv.stratification.logarithmic_stratification import (
    ....:    logarithmic_syzygys, meets_rank_criterion, logarithmic_stratification)
    sage: R.<a,b,c,d> = PolynomialRing(QQ, ['a', 'b', 'c', 'd'])
    sage: f, g = a*a+b*b-1, c*c+d*d-1
    sage: I = R.ideal(f**2-g**3)
    sage: A = logarithmic_syzygys(I)
    sage: meets_rank_criterion(I)
    True
    sage: logarithmic_stratification(I)
    [Ideal (1) of Multivariate Polynomial Ring in a, b, c, d over Rational Field,
     Ideal (1) of Multivariate Polynomial Ring in a, b, c, d over Rational Field,
     Ideal (c^2 + d^2 - 1, a^2 + b^2 - 1) of Multivariate Polynomial Ring in a, b, c, d over Rational Field,
     Ideal (c^6 + 3*c^4*d^2 + 3*c^2*d^4 + d^6 - a^4 - 2*a^2*b^2 - b^4 - 3*c^4 - 6*c^2*d^2 - 3*d^4 + 2*a^2 + 2*b^2 + 3*c^2 + 3*d^2 - 2) of Multivariate Polynomial Ring in a, b, c, d over Rational Field]

Test for the issue "The global transversality shortcut misses d+1 concurrent sheets". Fixed a regression test that
caused the transversality shortcut loop to stop early.

::

    sage: from sage_acsv.helpers.asymptotic_geometry import has_global_transverse_factorization
    sage: R.<x,y> = PolynomialRing(QQ, ['x', 'y'])
    sage: has_global_transverse_factorization((x-1)*(y-1)*(x+y-2), [x,y])
    False

Test for the issue "Handle a simple univariate pole at higher precision". Check that univariate generating functions
don't break on the main public API.

::

    sage: x = SR.var('x')
    sage: diagonal_asymptotics_combinatorial(1/(1-x))
    1
    sage: diagonal_asymptotics_combinatorial(1/(1-x), expansion_precision=100)
    1

Test for the issue "Use the reduced divisor to locate critical points at repeated poles". Ensure critical points routine
uses square-free part of `H`.

::

    sage: x,y,z = SR.var("x y z")
    sage: H = prod(1-y-j*x for j in (1,2,3))*(1-y-(4+z)*x)
    sage: strata = [[(x, 1-y, z+4-j) for j in (1,2,3)],
    ....:  [(x, 1-y)] + [(1-y-j*x, z+4-j) for j in (1,2,3)],
    ....:  [(H,)]]
    sage: sorted(critical_points(1/H**2, r=[2,1,1], whitney_strat=strata))
    [[1/12, 1/3, 4], [2/9, 1/3, -1], [1/3, 1/3, -2], [2/3, 1/3, -3]]
"""
