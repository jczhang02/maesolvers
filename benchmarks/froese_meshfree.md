# Meshfree monotone scheme of Froese 2017: published versus ours

The scheme `Meshfree` under `Newton` (the preset `FDMeshfree`) against B. D. Froese, "Convergent approximation of non-continuous surfaces of prescribed Gaussian curvature", arXiv 1601.06315v4 (2017), Table 1 (`sources.md`).
The examples are those of its Section 6.4 on the half of the unit disc where $x > 0$: the Lipschitz surface of curvature $0$ (T59), the unit hemisphere of curvature $1$ (T60), and the hemisphere with Dirichlet data that it does not attain.

This file is written in two steps.
The reading of the paper below was fixed and committed before any run of Table 1, so that it does not depend on the errors; the results, the levels and the findings follow the runs.

## Reading of the paper, fixed before the runs

The defaults of `Meshfree` are the reading; the level of each column is judged on them alone, and any other reading is reported as a labelled sensitivity, not as the result.

- Directions: the paper takes the frames $\{(\cos j\,d\theta, \sin j\,d\theta), (-\sin j\,d\theta, \cos j\,d\theta)\}$, $j = 1, \dots, \pi / (2\,d\theta)$, "where we take $d\theta \approx 2\pi h^{1/4}$" (Section 6.1, p. 22).
  Read literally this leaves no frame for any $h$ of Table 1, since $2\pi h^{1/4} > \pi/2$ for $h \le 2^{-3}$.
  We take $K = \lceil h^{-1/4} \rceil$ frames and $d\theta = \pi / (2K)$: $K = 2, 2, 3, 3, 4$ at $h = 2^{-3}, \dots, 2^{-7}$.
  The search radius is the paper's $\delta = h(1 + \cos(d\theta/2)\cot(d\theta/2) + \sin(d\theta/2))$, the minimum of the second differences $\lambda_1^h$ is over the $2K$ directions $i\,d\theta$, $i = 1, \dots, 2K$.
- Points: the grid points $(0, -1) + h k$, $k \in \mathbb{Z}^2$, in the open half disc and at distance at least $h/2$ from its boundary (`clearance=0.5`); on the boundary, with $M = \lceil 4 h^{-3/2} \rceil + 2$, $M$ equally spaced points on the straight side, ends included, and $2M - 1$ more on the arc, equally spaced in angle (`boundary_density=4.0`).
  At $h = 2^{-3}$ this gives the $81$ grid points and the $93$ and $187$ boundary points (the arc's count with its two ends) that we count in Figure 3; the text says "approximately $4/h^{3/2}$ points on the boundary", $91$ at $h = 2^{-3}$.
  A grid point whose stencil finds no neighbour in a quadrant within $\delta$ is left out, and the search repeated, as Froese 2018 (Numer. Math. 138, Section 4.1) does; the paper does not say what it does with such a point.
- Stencils, weights and the upwind gradient: the paper's Section 6.1 as printed (pp. 23 and 24), in `Meshfree`'s docstrings.
- Discrete equation: eq. (24) at the grid points and the Dirichlet data at the boundary points, eq. (25).
  The paper solves it by an explicit iteration; we solve the same equations by Newton's method to a residual of $10^{-10}$ times the scale of the right-hand side, so the discrete solution is the same up to the stopping test.
- Errors: $\lVert u - u^h \rVert_\infty$ is the maximum over the points of the cloud (zero at the boundary points on T59 and T60).
  The paper does not define its $L^1$ norm; we take $h^2 \sum \lvert u - u^h \rvert$ over the grid points.
- The non-continuous example has no survey id; `run_froese_meshfree.py` builds it from T60 with the data $g = -\sqrt{1 - x^2 - y^2} + x/4$.
