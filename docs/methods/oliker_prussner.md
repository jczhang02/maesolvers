# Oliker-Prussner discretisation

The discretisation of Oliker and Prussner (1988) is the first one of $\det D^2 u = f$ built on the Monge-Ampere measure: a convex function given by its values at a finite set of nodes is the lower convex envelope of those values, a piecewise linear function, and its Monge-Ampere measure at a node is the area of its subdifferential there, the polygon of the gradients of the faces around the node.
The equation asks that area to equal the mass of $f$ at the node.
A discrete solution is convex by construction, and the nodes need not form a grid.
maesolvers ships it as the scheme `OlikerPrussner`, solved by `Newton`, by `NodalSweep` (the paper's first algorithm, runs of local solves) or by `SweepNewton` (Newton, with runs where it fails, after the paper's second algorithm), and as the preset `OlikerPrussnerNewton`, `SweepNewton` on the scheme (ADR 0004).
Reproduction: [`benchmarks/oliker_prussner.md`](../../benchmarks/oliker_prussner.md).

```python
from maesolvers import T1, T8, T34, NodalSweep, OlikerPrussner, OlikerPrussnerNewton
from maesolvers.metrics import evaluate

result = OlikerPrussnerNewton(n=64).solve(T1)  # the preset, on a lattice
exact = OlikerPrussnerNewton(n=64).solve(T8)  # |x|^2 / 2 on a disk
print(evaluate(exact)["max"])  # rounding level
rings = OlikerPrussner(n=8, layout="rings")  # the paper's 25 nodes of Fig. 2
first = NodalSweep(scheme=rings, max_iter=200).solve(T34)  # the first algorithm
```

## The scheme

The nodes are $x_1, \dots, x_M$ in a convex 2D domain, the boundary nodes on its boundary with the Dirichlet data $g$, the interior ones carrying the unknowns $z_i$.
With the data, the values stand for their lower convex envelope $\Gamma(z)$, the largest convex function below them; on the convex hull of the nodes its graph is the lower part of the convex hull of the lifted points $(x_i, z_i)$, a set of planar faces, triangles once every flat polygon is split.
At an interior node the subdifferential of $\Gamma(z)$ is the convex polygon whose corners are the gradients of the faces around the node, counterclockwise, and its area is

$$
g_i(z) = \tfrac12 \sum_j p_j \times p_{j+1}, \qquad p_j = \nabla \Gamma(z) \text{ on the } j\text{-th face around } x_i,
$$

eq. (2.2), the shoelace formula; it is $0$ where the node lies above the envelope or inside a flat face.
The equation at an interior node is $g_i(z) = \mu_i$ (eq. (2.1)), with the masses $\mu_i = f(x_i) \lvert V_i \rvert$ by default, $V_i$ the Voronoi cell of $x_i$ among all the nodes, or the `masses` given.
The default is the rule of the paper's last example (p. 292): $f$ at the node times the area of a polygon $\omega_i \ni x_i$ of a partition of $\Omega$.
`OlikerPrussner.residual` divides by $\lvert V_i \rvert$, so it reads as a discrete $\det D^2 u - f$, and `Newton`'s stopping rule on it is the one of every other scheme.

For $\tfrac12 \lvert x \rvert^2$ the lower hull of the lifted nodes is their Delaunay triangulation, the face gradients are the circumcentres, and the subdifferential at a node is its Voronoi cell, so $g_i = \lvert V_i \rvert = \mu_i$ with $f = 1$: the scheme is exact on $\tfrac12 \lvert x \rvert^2$, and so on every $c \lvert x \rvert^2$, on any nodes.
On a lattice, away from the boundary, it is exact on every quadratic (Nochetto-Zhang 2019).

`OlikerPrussner.nodes(problem)` returns the nodes and the boundary mask.
`layout="lattice"` (the default) takes `lattice_nodes(domain, n)`: on a `Box` the $(n + 1)^2$ nodes of `BoxGrid(box, n)`, $h = 1/n$ on the unit square (ADR 0001); on a `Disk` or a `ConvexPolygon` the nodes of the grid of $n$ cells per side of the bounding box farther than $h/2$ from the boundary, then nodes on the boundary at most $h$ apart (every corner of a polygon).
`layout="rings"` takes `ring_nodes(polygon, n)`, the paper's nodes: the centroid and the corners of $\lceil n/2 \rceil$ homothetic copies of a convex polygon, at $k / \lceil n/2 \rceil$ of the way out, $k = 1, \dots, \lceil n/2 \rceil$; on the hexagon of T34, $n = 4$ gives the $13$ nodes of the paper's Fig. 1 and $n = 8$ the $25$ of Fig. 2.
`Result.nodes` holds these nodes, of shape $(M, 2)$, and `Result.values` the envelope's values there; `Result.u` evaluates the envelope, the largest of the planes of its faces, off the nodes.
The solution has no Hessian (`Result.node_hessian` and `Result.hessian` are None).

The parts are functions of `maesolvers.classical.oliker_prussner` on any nodes: `lower_hull(nodes, values, boundary)` (the faces, their gradients and their neighbours), `convex_envelope`, `subgradient_measure`, `measure_jacobian`, `local_solves` and `sweep`.

## The first algorithm: runs of local solves

Section 3 solves $g(z) = \mu$ by a monotone iteration from the envelope of the boundary data, where every measure is $0$.
In one run every interior node is lowered at once, with all the other nodes held at their old values, until the measure of the lower hull of the node and its neighbours equals its mass (Theorem 3.4, `newz()` of Appendix A); a node whose measure already reaches its mass stays.
With its neighbours $y_1, \dots, y_k$ held and the node lowered by $\delta$, the gradients of the faces $(x_i, y_j, y_{j+1})$ are affine in $\delta$, so the local area is a quadratic $a_0 + a_1 \delta + a_2 \delta^2$ while the neighbours stay on the hull; a neighbour leaves it where the jump of the gradient across its edge falls to $0$, and between two such depths the quadratic is solved (3.4.2 (c) and (f)).
The neighbours (Section 2.4) of a node that is a strict corner of the envelope are the nodes joined to it by a true edge, between two faces that are not coplanar; of a node inside a flat face, or on an edge between two, the corners of that polygon or of the two.
With `adjacency="triangulation"` they are instead the node's neighbours in a triangulation of the envelope with every node a corner, each flat polygon split by Delaunay's rule; the two differ only where faces are coplanar.

The paper's `main` stores the new values at the end of a run as they are (step S3), and the next run first lowers them onto their envelope: its step S1 calls `find_adj()`, which moves a value that does not lie on the envelope onto it ("if $b_i$ does not lie on $S$, then $b_i(z)$ is changed so it does", p. 288).
`local_solves` does the same: it lowers the values it is given onto their envelope, then returns the new values without lowering them.
`sweep`, which `OlikerPrussner.sweep` and `NodalSweep` use, also lowers them onto their envelope at the end of each run, which changes no value of the fixed point; the runs decrease monotonically to the discrete solution (Theorem 3.5, p. 281), at least linearly (Theorem 3.6, p. 283).
`NodalSweep(scheme, max_iter=10_000, tol=1e-10, until_strict=False)` takes runs from the scheme's `initial` unknowns, the envelope of the boundary data, and stops when a run changes no unknown by more than `tol`, or, with `until_strict`, once every interior node is a strict corner of the envelope (`OlikerPrussner.strict`; a node with mass $0$ counts as strict).

The runs converge slowly: on the paper's examples the error falls by a factor of about $1.5$ per run with $13$ nodes and $1.1$ to $1.2$ with $25$ (`benchmarks/oliker_prussner.md`), and the factor tends to $1$ as the nodes are refined.

## Newton's method

The derivative of the measure (Lemma 4.1) at a strictly convex envelope is

$$
\frac{\partial g_i}{\partial z_j} = \frac{\lvert p_f - p_{f'} \rvert}{\lvert x_i - x_j \rvert}, \qquad \frac{\partial g_i}{\partial z_i} = -\sum_{j \ne i} \frac{\partial g_i}{\partial z_j},
$$

for the neighbours $x_j$ of $x_i$ across an edge between faces $f$ and $f'$, the length of the dual edge of the subdifferential over the length of the edge (`measure_jacobian`).
At $\tfrac12 \lvert x \rvert^2$ this is the Voronoi finite-volume Laplacian.
Where a node has measure $0$, or lies in a flat face, its row vanishes and the matrix is singular (Lemma 4.3 needs every $g_i > 0$).
`OlikerPrussner.jacobian` adds `jacobian_floor` ($10^{-3}$ by default) times the Voronoi Laplacian, the Jacobian at $\tfrac12 \lvert x \rvert^2$, and divides by $\lvert V_i \rvert$; the floor keeps the matrix invertible and minus an M-matrix, and changes the steps, not the solution.
`solve_laplace` solves the Voronoi finite-volume Poisson problem, so `Newton`'s Poisson start $\Delta u_0 = 2 \sqrt f$ works on any nodes.

The paper's second algorithm (Appendix A) takes runs until every value lies on the envelope of the values, then plain Newton steps; Newton gives up when the matrix is singular, when the error between successive approximations increases, or after a predetermined number of steps, and then the first algorithm runs a predetermined number of times before Newton is attempted again.
`SweepNewton` keeps that structure with `Newton`'s own parts.
It takes `Newton`'s damped steps (the step halved until the max residual decreases) from the Poisson start, or from `start`; if they stop unconverged, after `max_iter` steps or where the line search finds no decrease, it takes runs of `NodalSweep` from the last iterate (each run first lowers the values onto their envelope, where the paper's runs start) until every unknown is strict or for `sweeps` runs, and takes Newton's steps again, at most `fallbacks` times.
`Result.info["newton_rounds"]` lists the Newton steps of each round and `info["fallback_sweeps"]` the runs of each fallback.

`OlikerPrussnerNewton(n=64)` is `SweepNewton(scheme=OlikerPrussner(n=64), max_iter=100, sweeps=500, fallbacks=1)`.
With the defaults at $n = 361$, Newton converges from the Poisson start without a fallback on T1 ($12$ steps), T20 ($70$ steps) and T8 ($1$ step, the solution $(\lvert x \rvert^2 - 1) / 2$ being exact for the masses).
Where the Poisson start lies well above the envelope it fails at the first step: on T2, where $f$ grows towards the corner $(1, 1)$, from $n = 64$ on (Newton alone converges in $27$ steps at $n = 32$); at $n = 64$ the start lies above its envelope at $88$ nodes, all with $x_1, x_2 \ge 0.84$ (MLflow runs `diagnostic-poisson-start n=<n>` and `diagnostic-above n=64` in `maesolvers-oliker_prussner-T2`; `benchmarks/oliker_prussner.md`, Receipts).
The fallback runs then make every node strict, after which Newton converged in $6$, $5$ and $5$ steps at $n = 64$, $128$ and $256$ ($7$, $26$ and $93$ runs; MLflow runs `diagnostic-poisson-start n=64` and `n=128` and `diagnostic-fallback n=256` in `maesolvers-oliker_prussner-T2`), but at $n = 361$ ($142$ runs) its $100$ damped steps leave the max residual at $210$ ($359$ after the first), and the solve stops unconverged with an error of $6.33 \times 10^{-3}$ (`benchmarks/oliker_prussner.md`, the section on the shared test set).

## Source paper

- V. I. Oliker, L. D. Prussner, "On the numerical solution of the equation $\frac{\partial^2 z}{\partial x^2} \frac{\partial^2 z}{\partial y^2} - \left(\frac{\partial^2 z}{\partial x \partial y}\right)^2 = f$ and its discretizations, I", Numer. Math. 54 (1988) 271-293: the measure (eqs. (2.1), (2.2)), the neighbours (Section 2.4), the first algorithm (Theorem 3.4), the Jacobian (Lemmas 4.1 and 4.3), the algorithms of Appendix A and the examples of Appendix B, Tables 1 and 2, on the hexagonal nodes of Figs. 1 and 2 (T34 and T34b).
- R. H. Nochetto, W. Zhang, "Pointwise rates of convergence for the Oliker-Prussner method for the Monge-Ampere equation", Numer. Math. 141 (2019) 253-288: the analysis of the discretisation on translation-invariant nodes, among them its exactness on quadratics there; it prints no table that we reproduce.

`benchmarks/sources.md`, section 16, transcribes the tables.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `OlikerPrussner` | `n` | $64$ | cells per side of the domain's bounding box, at least $2$ |
| `OlikerPrussner` | `layout` | `"lattice"` | `"lattice"` (`lattice_nodes`) on a box, a disk or a convex polygon; `"rings"` (`ring_nodes`), the paper's nodes, on a convex polygon |
| `OlikerPrussner` | `masses` | `None` | one mass per interior node in node order; `None` for $f(x_i) \lvert V_i \rvert$ |
| `OlikerPrussner` | `adjacency` | `"edges"` | the neighbours of a run: `"edges"` (Section 2.4) or `"triangulation"` |
| `OlikerPrussner` | `jacobian_floor` | $10^{-3}$ | the weight of the Voronoi Laplacian added to the Jacobian; $0$ for Lemma 4.1's matrix alone |
| `NodalSweep` | `max_iter` | $10000$ | most runs |
| `NodalSweep` | `tol` | $10^{-10}$ | stop when a run changes no unknown by more than this |
| `NodalSweep` | `until_strict` | `False` | also stop, converged, once every unknown is strict |
| `SweepNewton` | `max_iter` | $100$ | most Newton steps in each round |
| `SweepNewton` | `tol` | $10^{-10}$ | largest residual, relative to $\max(1, \max \lvert f \rvert)$ |
| `SweepNewton` | `start` | `None` | as in `Newton`; `None` for the Poisson start (the preset has no `start`) |
| `SweepNewton` | `sweeps` | $500$ | most runs in a fallback |
| `SweepNewton` | `fallbacks` | $1$ | most fallbacks; $0$ for `Newton` alone |

The preset takes the scheme's parameters flat, all but `masses`: `OlikerPrussnerNewton(n=128, jacobian_floor=1e-2, sweeps=200)` is `SweepNewton(scheme=OlikerPrussner(n=128, jacobian_floor=1e-2), sweeps=200, max_iter=100)`.

## Known limits

- Only 2D, with a `Dirichlet` boundary, on a `Box`, a `Disk` or a `ConvexPolygon`: the domain must be convex, and the boundary data convex along each straight piece of the boundary, as the trace of a convex solution is; elsewhere the envelope passes below the data.
  `solve` raises `UnsupportedProblemError` for a transport boundary (T12), a box in 3D (T9) or a non-convex domain; the scheme declares no equation form beyond $f(x)$ (ADR 0009).
- The masses $f(x_i) \lvert V_i \rvert$ make the scheme exact only on $c \lvert x \rvert^2$ and, at the lattice nodes away from the boundary, on quadratics; elsewhere they carry a consistency error, and the comparison table in the README gives the errors at $n = 361$.
- The paper's masses for its examples are not printed: its errors fall to $5 \times 10^{-5}$ and on, so its discrete solutions are the exact nodal values, which they are only with the masses of the exact nodal values, `subgradient_measure(nodes, u(nodes), boundary)`; with the default masses on T34b the runs stop at an error of $0.43$ ($13$ nodes) and $0.20$ ($25$ nodes) (`benchmarks/oliker_prussner.md`, Finding 2).
- Where $f$ vanishes on a region (T20), the nodes there have mass $0$ and a singular row of Lemma 4.1's matrix; the floor keeps Newton going, and from the Poisson start it converges on T20 in $22$ steps at $n = 64$, $35$ at $n = 128$ and $70$ at $n = 361$ (`benchmarks/oliker_prussner.md`, Finding 6 and the section on the shared test set).
  The runs alone do not make every node strict there: some nodes just outside the flat disk, at $r$ from $0.200$ to $0.210$ with $f$ from $4.9 \times 10^{-4}$ to $4.9 \times 10^{-2}$, have a positive mass and measure $0$ after each run, since the Jacobi runs flatten them again (`benchmarks/oliker_prussner.md`, Finding 6).
- The cost is the 3D convex hull of the lifted nodes at every residual and every run, $O(M \log M)$ but with a large constant, and the runs need many sweeps on fine grids: at $n = 361$ ($129600$ unknowns) the preset takes $342$ s on T1, $1032$ s on T20 and $3503$ s on T2, where the fallback takes $142$ runs, on one thread (`benchmarks/oliker_prussner.md`, the section on the shared test set).
- On T2 at $n = 361$ the preset stops unconverged, at an error of $6.33 \times 10^{-3}$ (above).
- No GPU path: the scheme is numpy and scipy (`scipy.spatial.ConvexHull`, `scipy.sparse`).
