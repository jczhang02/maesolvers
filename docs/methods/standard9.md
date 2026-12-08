# Standard 9-point scheme

The standard 9-point scheme is the plainest finite-difference discretisation of $\det D^2 u = f$ in two dimensions.
maesolvers ships it as the scheme `Standard9` under two iterations, `PoissonIteration` and `Newton`, and as the presets `FDPoisson` and `FDNewton` for these two pairs (ADR 0004).
The two iterations solve the same discrete equations but can reach different discrete solutions, so they count as two methods.
Reproduction: [`benchmarks/standard_fd.md`](../../benchmarks/standard_fd.md); the curved-boundary checks: [`benchmarks/shortley_weller.md`](../../benchmarks/shortley_weller.md).

## The scheme

The domain is a box $[x_0, x_1] \times [y_0, y_1]$ with $n$ cells per side, so the spacing is $h_x = (x_1 - x_0)/n$ and $h_y = (y_1 - y_0)/n$ ($h = 1/n$ on the unit square, ADR 0001), and the grid has $(n + 1)^2$ nodes.
The unknowns are the values at the $(n - 1)^2$ interior nodes; the boundary nodes carry the Dirichlet data $g$.
At an interior node the second derivatives are the centred differences

$$
D_{xx} u = (u_{i+1,j} - 2 u_{i,j} + u_{i-1,j}) / h_x^2
$$

$$
D_{yy} u = (u_{i,j+1} - 2 u_{i,j} + u_{i,j-1}) / h_y^2
$$

$$
D_{xy} u = (u_{i+1,j+1} - u_{i+1,j-1} - u_{i-1,j+1} + u_{i-1,j-1}) / (4 h_x h_y)
$$

nine points together, and the discrete equation is

$$
(D_{xx} u)(D_{yy} u) - (D_{xy} u)^2 = f \quad \text{at every interior node.}
$$

The scheme is consistent and second order for a smooth solution.
It is not monotone, and its equation does not see the sign of the Hessian: a concave or saddle-shaped grid function can satisfy it as well as the convex one.
Which root a solve reaches is decided by the iteration (branch selection).

Off the nodes, the solution is a tensor spline of degree `spline_degree` through the node values (degree $n$ on a grid with fewer cells per side; `Result.info["interpolant"]` names it); `Result.node_hessian` holds $D_{xx}$, $D_{yy}$ and $D_{xy}$ at the interior nodes and NaN at the boundary nodes.
The difference operators are the pure functions `difference_operators`, `monge_ampere` and `monge_ampere_jacobian` in `maesolvers.classical.schemes`.
On a box the grid is `BoxGrid(problem.domain, n)` and `difference_operators` is the 2D case of `second_differences` in `maesolvers.classical.grid`, which builds the centred differences on a box of any dimension.

## Curved boundaries (Shortley-Weller)

On a `Disk`, an `Ellipse`, the `CutQuarterDisk` of T6 or the `DiskUnionSquare` of T39 and T40 the grid covers the domain's bounding box with $n$ cells per side, so $h = 2/n$ on the unit disk of T8 and on `DiskUnionSquare`, and $h = 1/n$ on a domain whose bounding box is the unit square.
The nodes in the open domain carry the unknowns; the nodes outside it are dropped.
At a node $P$ the scheme takes a second difference along each of four grid directions $v$: the axes $(h_x, 0)$, $(0, h_y)$ and the diagonals $(h_x, h_y)$, $(h_x, -h_y)$.
When the neighbour $P + v$ (or $P - v$) is in the open domain the difference uses it; otherwise it uses the point $P + a v$ (or $P - b v$), $0 \lt a, b \le 1$, where the segment towards that neighbour leaves the domain, and the Dirichlet data $g$ there.
Through the three values at $-b v$, $0$ and $a v$ the difference is the second derivative of the interpolating parabola (Shortley-Weller 1938):

$$
D_v u = \frac{2}{a b (a + b)} \bigl( b \thinspace u(P + a v) - (a + b) u(P) + a \thinspace u(P - b v) \bigr)
$$

$$
u_{xx} = D_{(1,0)} u / h_x^2
$$

$$
u_{yy} = D_{(0,1)} u / h_y^2
$$

$$
u_{xy} = (D_{(1,1)} u - D_{(1,-1)} u) / (4 h_x h_y)
$$

With $a = b = 1$ these are the nine-point stencils above, so away from the boundary nothing changes, and on a `Box` the code path is the one of the section above, bit for bit.
Next to the boundary the differences are first-order consistent but exact for quadratics, and the error at the nodes stays second order (`benchmarks/shortley_weller.md`).

Six details make the stencils robust:

- The crossings are found by bisection on `domain.interior`, so the scheme needs only the `Domain` protocol; $g$ is evaluated at the end of the bisection bracket, a point on the boundary to rounding.
- A node of the open domain closer than $10^{-6}$ steps to the boundary along a grid direction joins the boundary and takes the data $g$ at itself.
  Rounding puts nodes that lie on the boundary in exact arithmetic, such as $(15/17, 8/17)$ on the unit circle at $n = 34$, on either side of it, and such a node would otherwise get weights of order $10^{15} / h^2$.
- A node outside the closed domain closer than $10^{-6}$ steps to it along a grid direction joins the boundary too, such as $(0.6, 0.8)$ on the unit circle at $n = 10$; each of its neighbours in the open domain would otherwise add a copy of it as a crossing.
  Points closer than about $10^{-5}$ steps can remain (T6 at $n = 70$ and $100$); Qhull then leaves one of them out of the triangulation, which is harmless: the interpolant reads gradients only at vertices of the hull, and the point left out is not one.
- A node on an edge of the bounding box joins the boundary if the closed domain contains it, even when rounding puts it in the open domain: the box only touches the domain there, and such a node would otherwise have no neighbour on one side.
- The weights grow like $1 / t$, $t$ the smallest of the node's step fractions $a$ and $b$, and the rounding error of its equation grows with them.
  `Standard9.residual` therefore returns $t ((D_{xx} u)(D_{yy} u) - (D_{xy} u)^2 - f)$, with $t = 1$ on a box and at every node whose stencil is full.
  Scaling an equation changes neither the discrete solution nor a Newton direction; it keeps Newton's residual tolerance within reach of rounding (without it, Newton stalls unconverged on the ellipse and on T6 at $n = 128$, Finding 2 of `benchmarks/shortley_weller.md`), at the price of a tolerance looser by $1 / t$ at the cut nodes.
  `Result.info["residual_max"]` reports this scaled residual, and `Result.info["min_step"]` the smallest $t$.
- Off the nodes, the solution is the piecewise cubic Clough-Tocher interpolant (scipy) through the unknowns and the boundary points, and `spline_degree` is not used (`Result.info["interpolant"]` is `"clough_tocher"`).
  The domain reaches past the convex hull of these points: along a smooth boundary in slivers of width $O(h^2)$ between consecutive boundary points, and at a corner that is not a grid node, such as the two ends of T6's straight cut, in a wedge of width $O(h)$.
  A point $q$ there is extrapolated to first order from its projection $p$ on the nearest hull edge, $u(p) + \nabla u(p) \cdot (q - p)$, with $u$ linear along the edge and $\nabla u$ linear between the gradients the Clough-Tocher interpolant estimates at the edge's ends; the error stays $O(h^2)$ in the wedges as in the slivers.

`Result.nodes` lists the nodes with unknowns, then the boundary points, with `Result.interior` True at the first; `Result.node_hessian` is NaN at the boundary points.
The pure function `shortley_weller_operators(domain, n)` in `maesolvers.classical.schemes` returns them as the named tuple `ShortleyWellerOperators`: the nodes, the mask, the three operators and the smallest step fraction $t$ of each stencil.
`shortley_weller_nodes(domain, n)` returns the nodes and the mask alone, which `SemiLagrangian` triangulates (`docs/methods/feng_jensen2017.md`).

On T8 the stencils are exact for the solution $(\lvert x \rvert^2 - 1)/2$, so the convex root of the discrete equation is the exact solution at the nodes, and so is its mirror image, the concave root $(1 - \lvert x \rvert^2)/2$.
`FDNewton` starts from $\Delta u = 2 \sqrt{f} = 2$, which here is already the convex root, and stops after one step; from $\Delta u = -2$ it reaches the concave root.
`FDPoisson` cannot reach the concave root: every iterate solves $\Delta u = \text{a non-negative right-hand side}$ with $g = 0$, so by the discrete maximum principle of the Shortley-Weller Laplacian it is $\le 0$, while the concave root is positive inside.

## The Poisson iteration

The Poisson iteration (M2) of Benamou, Froese and Oberman (2010) solves one Poisson problem per step:

$$
\Delta u_0 = \sqrt{2 f}
$$

$$
\Delta u_{k+1} = \sqrt{(D_{xx} u_k)^2 + (D_{yy} u_k)^2 + 2 (D_{xy} u_k)^2 + 2 f}
$$

with the Dirichlet data at the boundary nodes, where $\Delta$ is $D_{xx} + D_{yy}$, factorised once by sparse LU.
For a convex solution the right-hand side equals its Laplacian, since $(u_{xx} + u_{yy})^2 = u_{xx}^2 + u_{yy}^2 + 2 u_{xy}^2 + 2 f$, and it is never negative, so the iteration selects the convex branch in practice (Froese-Oberman 2011, Section 8.1).
It stops when two successive iterates differ by at most `tol` at every node; the measure in `Result.info["history"]` is that difference (`update`).
The number of steps grows with the singularity of the problem: about $50$ on T1 at every $n$, about $n^2$ on T7, $5.3 n^2$ to $6.1 n^2$ on T40, whose $f$ is $0$ (Finding 2 of "T39 and T40 on `DiskUnionSquare`" below).

`PoissonIteration` declares neither of the equation forms `rhs_u` and `rhs_gradient` (ADR 0009), so `FDPoisson`, and `Newton` with `start=PoissonIteration(...)`, refuse a problem whose `f` is an `RHS` $F(x, u, \nabla u)$, naming the form, although `Standard9` declares both (#101).
Lagging $F$, with $F(x, u_k, D u_k)$ for $f$ in the step from $u_k$, would keep the fixed points, the roots of the scheme, but each change of $u_k$ would feed back into the right-hand side, and the iteration may stop contracting where $F_u$ or $F_p$ is large; nothing here measures where.
`FDNewton` takes both forms (below).

## Newton's method

`Newton` takes damped Newton steps on the residual $(D_{xx} u)(D_{yy} u) - (D_{xy} u)^2 - f$ with its sparse Jacobian $\operatorname{diag}(D_{yy} u) D_{xx} + \operatorname{diag}(D_{xx} u) D_{yy} - 2 \operatorname{diag}(D_{xy} u) D_{xy}$.
It starts from $\Delta u_0 = 2 \sqrt{f}$, a lower bound for the Laplacian of the convex solution: $u_{xx} + u_{yy} \ge 2 \sqrt{f}$ by the inequality of arithmetic and geometric means on the Hessian's eigenvalues.
A step of length $t$ is halved until it cuts the max residual by the factor $1 - 10^{-4} t$; when $40$ halvings do not, the solve stops unconverged.
It stops when the max residual is at most `tol` $\cdot \max (1, \max \lvert f \rvert)$; the measure is that residual (`residual`).
On T1 it needs $3$ steps at $n = 8$ and $16$, and $4$ at every $n$ tried from $24$ to $361$.
Nothing in the iteration prefers the convex root, so on a singular problem it may converge to a non-convex one.

## A right-hand side in $u$ and $\nabla u$

`Standard9` and `Newton` declare the equation forms `rhs_u` and `rhs_gradient` (ADR 0009), so `FDNewton` solves $\det D^2 u = F(x, u, \nabla u)$ when `problem.f` is an `RHS`; `PoissonIteration`, and so `FDPoisson`, declares neither and refuses it.
The equation at an interior node is $(D_{xx} u)(D_{yy} u) - (D_{xy} u)^2 = F(x, u, D_x u, D_y u)$, with first differences on the same arms as the second ones.
On a box they are the centred differences

$$
D_x u = (u_{i+1,j} - u_{i-1,j}) / (2 h_x)
$$

and on a curved domain, through the values at $-b v$, $0$ and $a v$ along an axis $v$, the derivative at $0$ of the parabola of the Shortley-Weller section:

$$
D^1_v u = \frac{b^2 \thinspace u(P + a v) - (b^2 - a^2) u(P) - a^2 \thinspace u(P - b v)}{a b (a + b)}
$$

with $u_x = D^1_{(1,0)} u / h_x$ and $u_y = D^1_{(0,1)} u / h_y$; it is the centred difference at $a = b = 1$, exact for quadratics, and second-order consistent at every node.
`shortley_weller_first_differences(domain, n)` and `first_difference_operators(n, hx, hy)` in `maesolvers.classical.schemes` return the operators; the scheme builds them only for an `RHS`, so on a right-hand side of $x$ alone it runs the code of the sections above, bit for bit.

Newton's Jacobian gains the derivatives of $F$, row-scaled by $t$ like the rest of the equation:

$$
J = \operatorname{diag}(D_{yy} u) D_{xx} + \operatorname{diag}(D_{xx} u) D_{yy} - 2 \operatorname{diag}(D_{xy} u) D_{xy} - \operatorname{diag}(F_u) - \operatorname{diag}(F_{p_x}) D_x - \operatorname{diag}(F_{p_y}) D_y
$$

with $F_u$ and $F_p$ from `RHS.derivative_u` and `RHS.derivative_p`, or from central differences of $F$ when they are not given (`RHS.derivatives`).
Newton needs one $F$ before it has an iterate, for its start $\Delta u_0 = 2 \sqrt{F}$ and the scale $\max (1, \max \lvert F \rvert)$ of its tolerance: `Standard9.rhs` returns $F$ at the discrete harmonic function with the Dirichlet data and at its first differences, which `Grid.f` holds.
The residual and the Jacobian evaluate $F$ at the current iterate at every step.

On test problems 2 and 3 of #97, the sphere $u = -\sqrt{R^2 - \lvert x \rvert^2}$ written with $F = (1 + \lvert p \rvert^2)^2 / R^2$ on the unit square and with $F = (-u)^{-4}$ on the disk of radius $0.5$, `FDNewton` converges at second order, the order it shows on T1; at $R = \sqrt 2$, T2's solution, it reaches a non-convex discrete root whose error does not fall with $n$, as on T2, with errors $1.1$ to $2.5$ times T2's (`benchmarks/equation_forms_rhs.md`, Finding 1).

## T39 and T40 on `DiskUnionSquare`

`DiskUnionSquare`, the union of the unit disk and the unit square $(0, 1)^2$, carries the two problems of Feng-Jensen 2017: T39, $u = \lvert x \rvert^4$ with $f = 48 \lvert x \rvert^4$, which vanishes at the origin, and T40, $u = \lvert x_1 \rvert$ with $f = 0$, whose solution has a kink along $x_1 = 0$.
The grid covers $[-1, 1]^2$, so $h = 2/n$, and for even $n$ T40's kink runs along a grid column.
No paper runs the standard 9-point scheme on these problems, so there is nothing to reproduce, and the shared specification does not define them yet, so they are not in the comparison table; the semi-Lagrangian scheme's results on them are in `benchmarks/feng_jensen2017.md`.
The probe `benchmarks/run_standard9_disk_union_square.py` ran both presets at their defaults for $n = 8$ to $256$ on a100server at commit d905e79, with a clean checkout and one thread per solve; each solve is an MLflow run named `diagnostic-n=<n>` in `maesolvers-fdnewton-T39`, `maesolvers-fdnewton-T40`, `maesolvers-fdpoisson-T39` or `maesolvers-fdpoisson-T40` (log `/jczhang02/maesolvers-data/logs/w4-disk-union-square-probe2.log` on a100server).
A first run at ec79d1c, the same `src/` without the metric `nonconvex_radius`, gave the same numbers; its runs carry the same names in the same experiments, told apart by the commit tag.
Below, an unknown is non-convex when the smallest eigenvalue of its node Hessian is below $-10^{-6}$, the probe's metric `nonconvex_1e-6`: T40's exact Hessian is zero off the kink, so `evaluate`'s `nonconvex_fraction`, the share of eigenvalues below $0$, counts rounding there.
The errors are the max errors at the nodes:

| $n$ | T39, `FDPoisson` | steps | T39, `FDNewton` | steps | non-convex | T40, `FDPoisson` | steps | T40, `FDNewton` | steps | non-convex |
|---|---|---|---|---|---|---|---|---|---|---|
| $8$ | $6.51 \times 10^{-2}$ | $51$ | $6.51 \times 10^{-2}$ | $14$ | $0$ | $7.92 \times 10^{-5}$ | $351$ | $0.645$ | $7$ | $61$% |
| $16$ | $1.68 \times 10^{-2}$ | $59$ | $1.99 \times 10^{-2}$ | $12$ | $1.0$% | $1.21 \times 10^{-5}$ | $1470$ | $0.653$ | $12$ | $53$% |
| $32$ | $4.11 \times 10^{-3}$ | $62$ | $4.68 \times 10^{-3}$ | $8$ | $0.7$% | $1.69 \times 10^{-6}$ | $6252$ | $0.644$ | $13$ | $49$% |
| $64$ | $1.03 \times 10^{-3}$ | $64$ | $1.49 \times 10^{-3}$ | $12$ | $0.6$% | $2.24 \times 10^{-5}$, not converged | $10000$ | $0.646$ | $19$ | $50$% |
| $128$ | $2.55 \times 10^{-4}$ | $65$ | $6.04 \times 10^{-4}$ | $11$ | $0.5$% | $1.46 \times 10^{-3}$, not converged | $10000$ | $0.640$ | $24$ | $50$% |
| $256$ | $6.35 \times 10^{-5}$ | $65$ | $4.75 \times 10^{-4}$ | $15$ | $0.5$% | $3.17 \times 10^{-3}$, not converged | $10000$ | $0.645$ | $22$ | $50$% |

Finding 1: on T40 `FDNewton` converges to a non-convex root, at every $n$.
Its scaled residual meets the tolerance after $7$ to $24$ steps ($2.3 \times 10^{-11}$ at most), but the root lies on or above $\lvert x_1 \rvert$ at every node, by up to $0.640$ to $0.653$, the most on the kink line $x_1 = 0$ near the centre, and about half of the unknowns are non-convex, with eigenvalues down to $-4.5$ at $n = 8$ and $-110$ at $n = 256$.
The error does not fall with $n$.
Newton starts from $\Delta u_0 = 2 \sqrt{f} = 0$, the discrete harmonic function with T40's data, and with $f = 0$ nothing in the iteration prefers the convex root, as on T2 (Finding 2 of `benchmarks/standard_fd.md`).

Finding 2: on T40 `FDPoisson` reaches the convex root, but its steps grow like $n^2$.
At $n = 8$, $16$ and $32$ it converges after $351$, $1470$ and $6252$ steps, about four times more each time $h$ halves, with errors from $7.9 \times 10^{-5}$ down to $1.7 \times 10^{-6}$, every node at or below the exact solution, and no non-convex unknown.
From $n = 64$ on, the default `max_iter` $= 10000$ stops it unconverged, with errors of $2.2 \times 10^{-5}$, $1.5 \times 10^{-3}$ and $3.2 \times 10^{-3}$ at $n = 64$, $128$ and $256$, and $1.9$%, $0.9$% and $3.1$% of the unknowns non-convex.
The default stays.
With `max_iter=200_000` (the runs `diagnostic-n=<n>-max_iter=200000` in `maesolvers-fdpoisson-T40` at d905e79, log `w4-disk-union-square-budget2.log`; a first run at 4eced8d gave the same numbers) it converges after $24386$ steps at $n = 64$ and $86375$ at $n = 128$, so from $n = 8$ to $128$ the steps are $5.3 n^2$ to $6.1 n^2$, with errors of $2.2 \times 10^{-7}$ and $2.9 \times 10^{-8}$ and no non-convex unknown.

Finding 3: on T39 the two iterations converge to different roots, and Newton's is non-convex next to the origin.
`FDPoisson` converges at second order (observed orders $1.96$ to $2.03$ between successive $n$) in $51$ to $65$ steps, with no non-convex unknown.
`FDNewton` meets its tolerance in $8$ to $15$ steps; at $n = 8$ it has Poisson's error and no non-convex unknown, but from $n = 16$ on it reaches a root with $0.5$% to $1.0$% of the unknowns non-convex, all with $\lvert x \rvert \le 0.131$, next to the origin where $f = 48 \lvert x \rvert^4$ vanishes, with eigenvalues down to $-0.11$ to $-0.44$; its max error lies there too.
Its error falls at the observed orders $2.09$, $1.65$, $1.30$ and $0.35$ from $n = 16$ to $256$, and is $7.5$ times Poisson's at $n = 256$.
On both problems, report `FDPoisson`.

## Source papers

- J.-D. Benamou, B. D. Froese, A. M. Oberman, "Two numerical methods for the elliptic Monge-Ampere equation", ESAIM: M2AN 44 (2010) 737-758, doi 10.1051/m2an/2010017: the scheme and the Poisson iteration (M2); Table 7 is reproduced on T7.
- B. D. Froese, A. M. Oberman, "Fast finite difference solvers for singular solutions of the elliptic Monge-Ampere equation", J. Comput. Phys. 230 (2011) 818-834, doi 10.1016/j.jcp.2010.10.020: the "Standard" column of Table 3, reproduced on T1 and T2, and the report (Section 8.1) that Newton on this scheme fails on T2.
- G. H. Shortley, R. Weller, "The numerical solution of Laplace's equation", J. Appl. Phys. 9 (1938) 334-348, doi 10.1063/1.1710426: the unequal-spacing differences at the boundary, there for Laplace's equation; it prints no table for the Monge-Ampere equation, so the curved-boundary results are sanity checks, not a reproduction.

`benchmarks/sources.md` transcribes the tables and their conventions.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `Standard9` | `n` | $64$ | cells per side of the grid over the bounding box, at least $2$ |
| `Standard9` | `spline_degree` | $3$ | degree of the spline off the nodes on a box, $1$ to $5$, at most $n$ in effect; not used on a curved domain |
| `PoissonIteration` | `max_iter` | $10000$ | most steps |
| `PoissonIteration` | `tol` | $10^{-12}$ | largest change at a node between two iterates |
| `Newton` | `max_iter` | $50$ | most steps |
| `Newton` | `tol` | $10^{-10}$ | largest residual, relative to $\max (1, \max \lvert f \rvert)$, $f$ the reference `Standard9.rhs` for an `RHS` |

The presets take the scheme's parameters flat: `FDPoisson(n=128, tol=1e-10)` is `PoissonIteration(scheme=Standard9(n=128), tol=1e-10)`, and `FDNewton(n=128)` is `Newton(scheme=Standard9(n=128))`.

## Known limits

- Only 2D Dirichlet problems on a `Box`, `Disk`, `Ellipse`, `CutQuarterDisk` or `DiskUnionSquare`: `solve` raises `UnsupportedProblemError` for a transport boundary (T12) or a box in 3D or 4D (T9, T10).
  Which schemes support which dimensions: `Standard9`, `Hybrid` and `Filtered` are 2D only (`dims = (2,)`); `Monotone17` with `stencil=19` is the 3D monotone scheme (`docs/methods/monotone17.md`, "In three dimensions").
  The grid under them (`BoxGrid`: nodes, boundary ring, Dirichlet data, the centred Hessian and the tensor spline onto the shared evaluation grid) works in any dimension (issue #25, `docs/guide.md`, "Grids in any dimension"); a 3D standard scheme, the determinant of a $3$ by $3$ Hessian and its Jacobian, is not written, and comes with multigrid (#30).
- On a curved domain the crossings are looked for only on the segment from a node to an outside neighbour, so a boundary that crosses one grid segment twice (a non-convex domain with features finer than the grid) is not resolved; the domains `Standard9` declares are convex.
- On a curved domain the interpolant's error on the shared grid (`max_grid`) falls at the rate of the node error, corners off the grid included, but is $7$ to $10$ times it on a disk and on T6 and up to $18$ times on a stretched grid, against about the same on a box with the cubic spline: the Clough-Tocher interpolant estimates its gradients to $O(h)$ only (`benchmarks/shortley_weller.md`).
- `FDNewton` reaches a non-convex discrete solution on T2 at every $n$ and on T7 from $n = 40$ on: its residual converges, but its error does not decrease with $n$ (Finding 2 of `benchmarks/standard_fd.md`).
  Report `FDPoisson`, not `FDNewton`, as the literature's "standard finite differences".
  On T2, which non-convex root Newton reaches depends on rounding (Finding 4).
  Written with $F(p) = (1 + \lvert p \rvert^2)^2 / 2$, T2's solution fares worse: non-convex from $n = 16$ on, with errors up to $2.5$ times those on T2 (Finding 1 of `benchmarks/equation_forms_rhs.md`).
  On T40 ($f = 0$) its root is non-convex at every $n$, with a max error of about $0.64$, and on T39 non-convex next to the origin, where $f$ vanishes (Findings 1 and 3 of "T39 and T40 on `DiskUnionSquare`").
- Newton's default `tol` $= 10^{-10}$, relative to $\max f$, meets the rounding floor of the nine-point stencil near $n = 512$: on T1 it still converges on the box, by $10$ percent, but not on the inscribed disk, whose $\max f$ is half as large (Finding 3 of `benchmarks/shortley_weller.md`); pass a larger `tol` there.
  With an `RHS` the scale is the reference $\max (1, \max \lvert F \rvert)$, often $1$: at $n = 512$ Newton stops unconverged on test problem 2 of #97, whose reference $F$ is below $1$, with errors still of order $2$ (Finding 2 of `benchmarks/equation_forms_rhs.md`).
- The Poisson iteration converges slowly on problems whose solution is singular at the boundary: T7 at $n = 140$ needs about $15000$ steps, more than the default `max_iter`, so pass `max_iter=100_000` there.
  On T40, whose $f$ is $0$, it needs $5.3 n^2$ to $6.1 n^2$ steps, more than the default from $n = 64$ on (Finding 2 of "T39 and T40 on `DiskUnionSquare`").
- On T2 the error converges at about order $h^{0.5}$, against $h^2$ on T1, and the spline overshoots near the corner, so `max_grid` exceeds the node error at coarse $n$.

## Reproduction

At the levels of ADR 0002, as `benchmarks/standard_fd.md` states them:

| Problem | Source | `FDPoisson` | `FDNewton` |
|---|---|---|---|
| T1 | Froese-Oberman 2011, Table 3 | exact at $N = 31$ to $127$, not run beyond | exact, against the column of the Poisson and Gauss-Seidel iterations, whose discrete solution it reaches |
| T2 | Froese-Oberman 2011, Table 3 | exact | mismatch (Finding 2) |
| T7 | Benamou-Froese-Oberman 2010, Table 7 | exact | mismatch from $N = 41$ (Finding 2) |

`tests/test_reproduction.py` pins the published numbers; the full comparison and the findings are in [`benchmarks/standard_fd.md`](../../benchmarks/standard_fd.md).
