from server.math_creator.domains.algebra import GENERATORS as ALGEBRA
from server.math_creator.domains.calculus import GENERATORS as CALCULUS
from server.math_creator.domains.combinatorics import GENERATORS as COMBINATORICS
from server.math_creator.domains.complex_plane import GENERATORS as COMPLEX
from server.math_creator.domains.discrete import GENERATORS as DISCRETE
from server.math_creator.domains.geometry import GENERATORS as GEOMETRY
from server.math_creator.domains.linear_algebra import GENERATORS as LINEAR_ALGEBRA
from server.math_creator.domains.ml_math import GENERATORS as ML_MATH
from server.math_creator.domains.number_theory import GENERATORS as NUMBER_THEORY
from server.math_creator.domains.optimization import GENERATORS as OPTIMIZATION
from server.math_creator.domains.probability import GENERATORS as PROBABILITY
from server.math_creator.domains.series import GENERATORS as SERIES
from server.math_creator.domains.rlhf_math import GENERATORS as RLHF_MATH
from server.math_creator.domains.sota_math import GENERATORS as SOTA_MATH

GENERATORS = [
    *ALGEBRA,
    *CALCULUS,
    *LINEAR_ALGEBRA,
    *PROBABILITY,
    *NUMBER_THEORY,
    *COMBINATORICS,
    *DISCRETE,
    *GEOMETRY,
    *OPTIMIZATION,
    *ML_MATH,
    *SERIES,
    *COMPLEX,
    *SOTA_MATH,
    *RLHF_MATH,
]
