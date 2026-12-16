"""Functions related to computing logarithmic stratifications."""

from sage.libs.singular.function import singular_function
from sage.matrix.constructor import matrix
from sage.matrix.special import block_diagonal_matrix
from sage.misc.misc_c import prod
from sage.rings.ideal import Ideal

from itertools import combinations

from sage_acsv.data.exceptions import ACSVException
from sage_acsv.groebner.functions import compute_dimension, compute_radical
from sage_acsv.helpers.asymptotic_geometry import has_global_transverse_factorization

def logarithmic_syzygys(IX):
    r"""Computes the syzygy matrix whose rows are coordinates of a logarithmic vector field
    of an ideal ``IX`` of a polynomial ring `R`.

    INPUT:

    * ``IX`` -- An ideal representation of an algebraic variety `X`.

    OUTPUT:

    A `k \times n` matrix of polynomials of `R`, where `k` is the dimension of `X` and `n` is the number of 
    variables of `R`.

    EXAMPLES::

        sage: from sage_acsv.stratification.logarithmic_stratification import logarithmic_syzygys
        sage: R.<x,y,z> = PolynomialRing(QQ, 3)
        sage: IX = Ideal(x*y - z^3)
        sage: logarithmic_syzygys(IX)
        [    0   3*y     z]
        [  3*x     0     z]
        [3*z^2     0     y]
        [    0 3*z^2     x]
    """
    R = IX.ring()
    Fs = list(IX.gens())
    jac = matrix(R, [f.gradient() for f in Fs])
    row = matrix(R, 1, len(Fs), Fs)
    M = jac.augment(block_diagonal_matrix([row] * len(Fs)))
    syz = matrix(R, singular_function("syz")(M))
    return syz.matrix_from_columns(range(R.ngens()))

def meets_rank_criterion(IX, A = None, restrict_to_torus=False):
    r"""Determines if the variety determined by the ideal ``IX`` meets the rank criterion.

    The rank criterion states that for every point `p` in the variety `X` defined by ``IX``,
    the dimension of `T_pX` is at most the rank of the logarithmic syzygys matrix 
    (see :meth:`logarithmic_syzygys`).

    When this criterion is met, a logarithmic stratification gives a (not necessarily canonical)
    Whitney stratification (see :meth:`logarithmic_stratification`).

    INPUT:

    * ``IX`` -- An ideal representation of the algebraic variety `X`.
    * ``A`` -- (Optional) The logarithmic syzygy matrix.
    * ``restrict_to_torus`` -- (Optional) Check rank criterion only on the torus `(C^*)^n`

    NOTE:

    The optional ``A`` matrix is provided to prevent recomputation. This function will not
    verify that it is a valid syzygy matrix for the ideal ``IX``.

    OUTPUT:

    A boolean.

    EXAMPLES::

        sage: from sage_acsv.stratification.logarithmic_stratification import meets_rank_criterion
        sage: R.<x,y,z> = PolynomialRing(QQ, 3)
        sage: IX = Ideal(x*y - z^3)
        sage: meets_rank_criterion(IX)
        True
    """

    if IX.is_zero():
        return True

    IX = compute_radical(IX)
    if A is None:
        A = logarithmic_syzygys(IX)

    R = IX.ring()
    coordinate_product = R.ideal(prod(R.gens()))
    def restrict(I):
        return I.saturation(coordinate_product)[0] if restrict_to_torus else I

    upper_dim = R.ngens()
    if len(IX.gens()) == 1:
        H = IX.gens()[0].radical()
        vs = H.variables()
        if has_global_transverse_factorization(H, vs):
            return True

        Sing = restrict(Ideal([H] + list(H.gradient())))
        upper_dim = max(0, compute_dimension(Sing))

    IX = compute_radical(restrict(IX))
    for k in range(max(0, upper_dim)):
        for rows in combinations(range(A.nrows()), k+1):
            block = A.matrix_from_rows(rows)
            D = restrict(IX + Ideal(R, block.minors(k+1)))
            if compute_dimension(D) <= k:
                break
        else:
            D = restrict(IX + Ideal(R, A.minors(k + 1)))
            if compute_dimension(D) > k:
                return False

    return True

def logarithmic_stratification(IX, A = None):
    r"""Computes a logarithmic stratification of the variety determined by the ideal ``IX``, assuming
    it meets the rank criterion.

    A logarithmic stratification gives a (not necessarily canonical) Whitney stratification 
    (see :meth:`logarithmic_stratification`).

    INPUT:

    * ``IX`` -- An ideal representation of the algebraic variety `X`.
    * ``A`` -- (Optional) The logarithmic syzygy matrix.

    OUTPUT:

    A list of ideals where the ``i``-th entry represent the `i`-dimensional stratum.

    NOTE:

    The optional ``A`` matrix is provided to prevent recomputation. This function will not
    verify that it is a valid syzygy matrix for the ideal ``IX``.

    EXAMPLES::

        sage: from sage_acsv.stratification.logarithmic_stratification import logarithmic_stratification
        sage: R.<x,y,z> = PolynomialRing(QQ, 3)
        sage: IX = Ideal(x*y - z^3)
        sage: logarithmic_stratification(IX)
        [Ideal (z, y, x) of Multivariate Polynomial Ring in x, y, z over Rational Field,
         Ideal (z, y, x) of Multivariate Polynomial Ring in x, y, z over Rational Field,
         Ideal (z^3 - x*y) of Multivariate Polynomial Ring in x, y, z over Rational Field]
    """

    R = IX.ring()
    if IX.is_zero():
        return [Ideal(R.one()) for _ in range(R.ngens())] + [Ideal(R.zero())]
    IX = compute_radical(IX)
    if A is None:
        A = logarithmic_syzygys(IX)
    if not meets_rank_criterion(IX, A):
        raise ACSVException("Cannot compute logarithmic stratification - rank condition not met.")

    return [compute_radical(Ideal(IX.gens() + A.minors(k+1))) for k in range(R.ngens())]
