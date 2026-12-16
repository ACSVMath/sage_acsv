from dataclasses import dataclass, field
from enum import Enum

class ContributingPointStrategy(Enum):
    """Strategy for computing contributing points.
    """

    SMOOTH = "smooth"
    HYPERPLANE = "hyperplane"
    TRANSVERSE = "transverse"

@dataclass(frozen=True)
class CriticalPointSystem:
    """A dataclass for storing context regarding a stratified critical point system of equations.

    INPUT:

    * ``generators`` -- A list of polynomials representing the critical point system.
    * ``parent_ideal`` -- The ideal describing the component on which the system lies.
    * ``parent_dimenson`` -- The dimension of the parent stratum.
    * ``parent_stratum`` -- A tuple describing the parent stratum. The first entry is the ideal of the closure
      of the parent stratum, and the second entry describes the points to remove.

    OUTPUT:

    A dataclass with the given attributes.

    """
    generators: object
    parent_ideal: object
    parent_dimension: object
    parent_stratum: tuple[object, object]

@dataclass(frozen=True)
class CriticalPointProblem:
    r"""A dataclass for storing information relevant to a critical point computation.
    Here, `d` is the dimension of the ambient space.

    INPUT:

    * ``require_minimal`` -- A boolean indicating whether minimality checking is required.
    * ``require_contributing`` -- A boolean indicating whether cone condition for contributing
      points is required.
    * ``H_polynomial`` -- A polynomial in `d` variables.
    * ``variables`` -- A list of `d` variables.
    * ``lambda_variable`` -- Auxiliary variables.
    * ``direction`` -- A list of `d` algebraic numbers (typically integers).
    * ``r_polynomials`` -- Minimal polynomials of non-rational direction values.
    * ``r_variable_values`` -- A dictionary mapping variables appearing in ``r_polynomials`` to 
     the respective ``direction`` value.

    OUTPUT:

    A dataclass with the given attributes.
    """
    require_minimal: bool
    require_contributing: bool
    H_polynomial: object
    variables: object
    lambda_variable: object
    direction: object
    r_polynomials: list[object] = field(default_factory=list)
    r_variable_values: dict[object, object] = field(default_factory=dict)
