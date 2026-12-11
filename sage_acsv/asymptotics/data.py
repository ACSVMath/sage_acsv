
from dataclasses import dataclass
from enum import Enum

class LocalPointStrategy(Enum):
    """Strategy for computing asymptotic contribution of a point based on its local geometry.

    See also:

    - :func:`.compute_asymptotics_at_points`
    """
    SMOOTH = "smooth"
    TRANSVERSE_SIMPLE = "transverse_simple"
    HYPERPLANE_COMPLETE = "hyperplane_complete"
    COMPLETE_INTERSECTION = "complete_intersection"
    TRANSVERSE_HIGHER_ORDER = "transverse_higher_order"

@dataclass(frozen=True)
class ClassifiedPoint:
    r"""A dataclass for storing critical point information used for computing
    asymptotic contributions. Here, `d` is the dimension of the ambient space.

    INPUT:

    * ``strategy`` -- A ``LocalPointStrategy``
    * ``codimension`` -- Codimension of the stratum that the point lies.
    * ``direction`` -- A list of `d` algebraic numbers (typically integers).
    * ``variables`` -- A list of `d` variables.
    * ``point`` -- A list of `d` algebraic numbers.
    * ``substitutions`` -- A dictionary mapping variables to point values.
    * ``unit`` -- A polynomial in ``variables`` for which ``point`` does not vanish.
    * ``factors`` -- A list of ``codimension`` polynomials for which ``point`` vanishes.
    * ``multiplicities`` -- A list of positive integers.
    * ``local_precision`` -- A integer indicating precision to compute asymptotics to.

    OUTPUT:

    A dataclass with the given attributes.
    """
    strategy: LocalPointStrategy
    codimension: object
    direction: object
    variables: object
    point: object
    substitutions: object
    unit: object
    factors: object
    multiplicities: object
    local_precision: object