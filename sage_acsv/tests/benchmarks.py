r"""Extended performance benchmark tests for the package. These are not 
tested by default or via Github Actions. To run them locally, use the option
`benchmarks` (for example, `sage -t --long --optional=benchmarks,msolve .`).

# sage.doctest: optional - benchmarks

NOTE::

Passing both `julia` and `msolve` will default to the `julia` backend.
You must have the relevant packages already installed.
It is highly recommended to use at least one of these backends, as the default
Kronecker backend will likely not finish.

::

    sage: from sage_acsv import diagonal_asymptotics_combinatorial, ACSVSettings
    sage: kronecker_backend = ACSVSettings.Kronecker.SAGE_ACSV
    sage: kronecker_backend = ACSVSettings.Kronecker.MSOLVE  # optional - msolve
    sage: kronecker_backend = ACSVSettings.Kronecker.JULIA   # optional - julia
    sage: ACSVSettings.set_default_kronecker_backend(kronecker_backend)
    sage: w, x, y, z, s, t, u, q = SR.var('w x y z s t u q')

A diagonistic test of a simple higher-order complete intersection case.

::

    sage: F = 1/((1-x)^3*(1-y)^3)
    sage: diagonal_asymptotics_combinatorial(F)
    1/4*n^4 + O(n^3)
    sage: diagonal_asymptotics_combinatorial(F, expansion_precision=3)
    1/4*n^4 + 3/2*n^3 + 13/4*n^2 + O(n)

Lattice triangles by two smallest widths. Involves computing contributions of a complete intersection of a higher
order pole, which is newly supported as of version 0.4.0.

::

    sage: F = (-t^4*s^7 + t^3*s^6 + t^3*s^4 - t^2*s^5 + t^2*s^2 - t*s^3 - t*s + 1) / (-t^4*s^7 + t^4*s^6 +
    ....:  t^4*s^5 + 2*t^3*s^6 - t^4*s^4 - 2*t^3*s^5 - 2*t^3*s^4 + 2*t^3*s^3 - 2*t*s^4 + 2*t*s^3 + 2*t*s^2 +
    ....:  s^3 - 2*t*s - s^2 - s + 1)
    sage: diagonal_asymptotics_combinatorial(F, r=[2,1], expansion_precision=2)
    1/2*n^2 + 3/4*(e^(I*arg(-1)))^n + O(1)

Two-part partitions of integer pairs. An issue with orientation resulted in certain asymptotic expansion terms
yielding incorrect signs in older versions.

::

    sage: F = (1+x*y)/((1-x)^2*(1-y)^2*(1+x)*(1+y))
    sage: diagonal_asymptotics_combinatorial(F, expansion_precision=3)
    1/2*n^2 + n + 1/4*(e^(I*arg(-1)))^n + 3/4

Quadrant walk with interacting boundaries example. This example once again relies on careful computation of the
orientation to ensure the correct signs.

::

    sage: F = ((1 - 4*t^2)^2) / ((1 - 4*t^2*(1 + x))*(1 - 4*t^2 - 2*y*t))
    sage: r = {x: 1, y: 1, t: 5}
    sage: diagonal_asymptotics_combinatorial(F, r)
    0.5773502691896258?/sqrt(pi)*216^n*n^(-1/2) + O(216^n*n^(-3/2))
    sage: diagonal_asymptotics_combinatorial(F, r, expansion_precision=2)
    0.5773502691896258?/sqrt(pi)*216^n*n^(-1/2) - 0.05613127617121362?/sqrt(pi)*216^n*n^(-3/2) + O(216^n*n^(-5/2))

A photon quintic example. This example requires local transverse factorization and is computationally heavy, only
becoming feasible due to recent improvements using the logarithmic critical point method, optimizing the processing 
of numerical Kronecker representations, and use of minimality checking heuristics.

::

    sage: H = (
    ....: -3125*x^5
    ....: + x^4*(210438 - 30420*y)
    ....: + x^3*(-96190*y^2 + 1389384*y - 4829760)
    ....: + x^2*(-111820*y^3 + 2705220*y^2 - 20542464*y + 48978432)
    ....: + x*(-41685*y^4 + 1641096*y^3 - 21750336*y^2 + 117780480*y - 220962816)
    ....: - 4760*y^5 + 274662*y^4 - 5650560*y^3 + 52835328*y^2 - 226934784*y + 358318080
    ....: + z*(
    ....:     -19253*x^4
    ....:     + x^3*(1010880 - 141004*y)
    ....:     + x^2*(-299262*y^2 + 4534560*y - 16566336)
    ....:     + x*(-197452*y^3 + 5116032*y^2 - 41309568*y + 104758272)
    ....:     - 34229*y^4 + 1399968*y^3 - 19448640*y^2 + 110979072*y - 220962816
    ....: )
    ....: + z^2*(
    ....:     -44928*x^3
    ....:     + x^2*(1708128 - 229968*y)
    ....:     + x*(-288288*y^2 + 4587840*y - 17604864)
    ....:     - 84816*y^3 + 2312928*y^2 - 19616256*y + 52379136
    ....: )
    ....: + z^3*(-49536*x^2 + x*(1202688 - 156672*y) - 88128*y^2 + 1465344*y - 5868288)
    ....: + z^4*(-25920*x - 38016*y + 300672)
    ....: - 5184*z^5
    ....: )
    sage: F = 31850496 / H
    sage: diagonal_asymptotics_combinatorial(F, expansion_precision=4)
    3.464101615137755?/sqrt(pi)*(1/8)^n*n^(-1/2) - 1.086541131599921?/sqrt(pi)*(1/8)^n*n^(-3/2) + 0.4769070257433693?/sqrt(pi)*(1/8)^n*n^(-5/2) - 0.2249456967486615?/sqrt(pi)*(1/8)^n*n^(-7/2) + O((1/8)^n*n^(-9/2))

Weighted walks in three dimensions. Another example affected by orientation.

::

    sage: P = -(x - 2)*(x + 2)*(y + 1)*(4*z - 1)*(4*z + 1)
    sage: Q = (
    ....:    4*(x - 1)*(z - 1)*(2*t*x^2*y*z + 4*t*x*y^2*z + 16*t*x*y*z^2 + t*x*y +
    ....:    4*t*x*z + 8*t*y*z - 1)
    ....: )
    sage: F = SR(P).expand() / SR(Q).expand()
    sage: diagonal_asymptotics_combinatorial(F)
    O(26^n*n^(-2))
    sage: diagonal_asymptotics_combinatorial(F, expansion_precision=2)
    169/6/pi*26^n*n^(-2) + O(26^n*n^(-3))

Compositions by congruence successions (m=2, r=0). A stress test on a large example that timed out in older versions.

::

    sage: F = (x^3*y^2*q^2 + x^4*y*q - 2*x^3*y^2*q - x^4*y + x^3*y^2 + x^3*y*q + x^4 - x^3*y - x^2*y*q + x^2*y - x*y*q - 2*x^2 + x*y + 1) / (x^3*y^2*q^2 + x^4*y*q - x^3*y^2 + x^3*y*q + x^4 - x^2*y*q - x*y*q - 2*x^2 + 1)
    sage: r = {x: 3, y: 2, q: 1}
    sage: diagonal_asymptotics_combinatorial(F, r)
    -0.1757582524810741?/pi*6.386636015332733?^n*n^(-1)*(e^(I*arg(-1)))^n + 0.804824393591925?/pi*6.386636015332733?^n*n^(-1) + O(6.386636015332733?^n*n^(-2))

Unordered decompositions into two three-dimensional vectors. Another large example.

::

    sage: F = (x*y + x*z + y*z + 1)/(
    ....:  x^3*y^3*z^3 - x^3*y^3*z^2 - x^3*y^2*z^3 - x^2*y^3*z^3
    ....:  - x^3*y^3*z + x^3*y^2*z^2 + x^2*y^3*z^2 - x^3*y*z^3 + x^2*y^2*z^3 - x*y^3*z^3
    ....:  + x^3*y^3 + x^3*y^2*z + x^2*y^3*z + x^3*y*z^2 - x^2*y^2*z^2 + x*y^3*z^2 + x^3*z^3 + x^2*y*z^3 + x*y^2*z^3 + y^3*z^3
    ....:  - x^3*y^2 - x^2*y^3 + x^3*y*z - x^2*y^2*z + x*y^3*z - x^3*z^2 - x^2*y*z^2 - x*y^2*z^2 - y^3*z^2 - x^2*z^3 + x*y*z^3 - y^2*z^3
    ....:  - x^3*y + x^2*y^2 - x*y^3 - x^3*z - x^2*y*z - x*y^2*z - y^3*z + x^2*z^2 - x*y*z^2 + y^2*z^2 - x*z^3 - y*z^3
    ....:  + x^3 + x^2*y + x*y^2 + y^3 + x^2*z - x*y*z + y^2*z + x*z^2 + y*z^2 + z^3 - x^2 + x*y - y^2 + x*z + y*z - z^2 - x - y - z + 1
    ....: )
    sage: r = {x:2, y:1, z:3}
    sage: terms, points = diagonal_asymptotics_combinatorial(F, r=r, return_points=True, expansion_precision=1, output_format="terms")
    sage: sorted(terms)
    [Term(coefficient=1/16, pi_factor=1, base=-1, power=0, tail=False),
     Term(coefficient=1/16, pi_factor=1, base=-1, power=0, tail=False),
     Term(coefficient=1/16, pi_factor=1, base=-1, power=0, tail=False),
     Term(coefficient=1/16, pi_factor=1, base=-1, power=0, tail=False),
     Term(coefficient=1/16, pi_factor=1, base=1, power=0, tail=True),
     Term(coefficient=1/16, pi_factor=1, base=1, power=0, tail=False),
     Term(coefficient=1/16, pi_factor=1, base=1, power=0, tail=False),
     Term(coefficient=3, pi_factor=1, base=1, power=3, tail=False)]
    sage: sorted(points)
    [[-1, -1, -1],
     [-1, -1, 1],
     [-1, 1, -1],
     [-1, 1, 1],
     [1, -1, -1],
     [1, -1, 1],
     [1, 1, -1],
     [1, 1, 1]]

An Aztec diagonal example has a transverse local factorization at the point (1,1). Since the complete residue is simple, we can
compute higher-order terms.

::

    sage: F = 1/(1 - y*(1+x)^2/2 + x^2*y^2)
    sage: diagonal_asymptotics_combinatorial(F, r=[1,1], expansion_precision=2)
    0.7071067811865475? + ((0.3535533905932738? + 0.3535533905932738?*I)/sqrt(pi))*n^(-1/2)*(e^(I*arg(-I)))^n + ((0.3535533905932738? - 0.3535533905932738?*I)/sqrt(pi))*n^(-1/2)*(e^(I*arg(I)))^n + (-(0.2651650429449553? + 0.08838834764831844?*I)/sqrt(pi))*n^(-3/2)*(e^(I*arg(-I)))^n + (-(0.2651650429449553? - 0.08838834764831844?*I)/sqrt(pi))*n^(-3/2)*(e^(I*arg(I)))^n + O(n^(-5/2))
"""
