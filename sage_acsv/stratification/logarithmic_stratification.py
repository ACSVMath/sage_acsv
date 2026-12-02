"""Functions related to computing Whitney stratifications."""

from sage.combinat.combination import Combinations
from sage.libs.singular.function import singular_function
from sage.matrix.constructor import matrix
from sage.matrix.special import block_diagonal_matrix
from sage.rings.ideal import Ideal
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.schemes.projective.projective_space import ProjectiveSpace

from sage_acsv.data.exceptions import ACSVException
from sage_acsv.groebner.functions import (
    compute_primary_decomposition,
    compute_groebner_basis,
    compute_saturation,
    compute_radical
)

def logarithmic_syzygys(IX):
    R = IX.ring()
    Fs = list(IX.gens())
    jac = matrix(R, [f.gradient() for f in Fs])
    row = matrix(R, 1, len(Fs), Fs)
    M = jac.augment(block_diagonal_matrix([row] * len(Fs)))
    syz = matrix(R, singular_function("syz")(M))
    return syz.matrix_from_columns(range(R.ngens()))

def meets_rank_criterion(IX):
    A = logarithmic_syzygys(IX)
    R = IX.ring()
    IX = IX.radical()
    for k in range(R.ngens()):
        ID_k = Ideal(IX.gens() + A.minors(k+1))
        if ID_k.dimension() > k:
            return False

    return True

def logarithmic_stratification(IX, A):
    R = IX.ring()
    IX = IX.radical()
    A = logarithmic_syzygys(IX)
    if not meets_rank_criterion(IX):
        raise ACSVException("Cannot compute logarithmic stratification - rank condition not met.")

    return [Ideal(IX.gens() + A.minors(k+1)) for k in range(R.ngens())]
