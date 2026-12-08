# Semi-Lagrangian scheme

The semi-Lagrangian scheme of Feng and Jensen (2017) writes $\det D^2 u = f$ as a Hamilton-Jacobi-Bellman (HJB) equation, whose solutions are convex without a convexity constraint, and discretises it with wide stencils whose ends fall anywhere in the domain and take the value of the piecewise linear interpolant there.
The scheme is monotone, its discrete solution is unique, and Howard's algorithm finds it from any start.
maesolvers ships it as the scheme `SemiLagrangian`, the iteration `Howard`, and the preset `FDSemiLagrangian` for that pair (ADR 0004).
Reproduction: [`benchmarks/feng_jensen2017.md`](../../benchmarks/feng_jensen2017.md).

```python
from maesolvers import T39, FDSemiLagrangian, Howard, SemiLagrangian
from maesolvers.metrics import evaluate

result = FDSemiLagrangian(n=80, stencil_factor=4).solve(T39)  # the preset
same = Howard(scheme=SemiLagrangian(n=80, stencil_factor=4)).solve(T39)  # its parts
print(evaluate(result)["max"] / 4)  # 7.6e-3, relative to max |u| = 4
```

## The equation in HJB form

For a symmetric matrix $A$ and $f \ge 0$ (Feng-Jensen 2017, Section 3; the paper writes the right-hand side as $(f/d)^d$, so its $f$ is $2 \sqrt{f}$ here):

$$
H(A, f) = \sup_{B \ge 0, \enspace \operatorname{tr} B = 1} \left( -B : A + 2 \sqrt{f} \sqrt{\det B} \right).
$$

$H(A, f) = 0$ holds exactly when $A$ is positive semidefinite and $\det A = f$ (their Lemma 3.2), and the viscosity solutions of $H(D^2 u, f) = 0$ are the convex viscosity solutions of $\det D^2 u = f$ (Theorems 3.3 and 3.5).
Convexity comes from the operator: $-B : D^2 u \le 0$ for every $B$ forces $D^2 u \ge 0$.

Write $B = a s_1 s_1^T + (1 - a) s_2 s_2^T$ for an orthonormal frame $(s_1, s_2)$ and $0 \le a \le 1$.
Then $B : D^2 u = a d_1 + (1 - a) d_2$, with $d_1$, $d_2$ the second derivatives along the frame, and the supremum over $a$ has a closed form (Cauchy-Schwarz, with $a = (1 + s) / 2$):

$$
\sup_{a} \left( -(a d_1 + (1 - a) d_2) + 2 \sqrt{f} \sqrt{a (1 - a)} \right) = \sqrt{\left( \frac{d_1 - d_2}{2} \right)^2 + f} - \frac{d_1 + d_2}{2}.
$$

It is at most zero exactly when $d_1 d_2 \ge f$ and $d_1 + d_2 \ge 0$, the condition of the monotone scheme of Froese and Oberman with the convexity built in (`frame_values`).
The maximising split is $a = (1 - (d_1 - d_2) / (2 r)) / 2$, $r$ the square root above (`frame_weights`); where $r = 0$ every split attains it and $a = 1/2$.

## The scheme

The frames are those of `directions` unit vectors at the angles $i \pi / \mathrm{directions}$, $0 \le i \lt \mathrm{directions}$ (`stencil_directions`); with an even count, direction $i$ and direction $i + \mathrm{directions} / 2$ form a frame.
The paper's $64$ rotation angles with $a \lt 1/2$, plus $B = \mathrm{Id} / 2$, are the $32$ frames of the $64$ directions with $a$ in $[0, 1]$.

Along each direction $s$ the second derivative at a node $x$ is the semi-Lagrangian difference

$$
d_s u(x) = \frac{I u(x + k s) - 2 u(x) + I u(x - k s)}{k^2},
$$

with $I u$ the continuous piecewise linear interpolant of the nodal values (`semi_lagrangian_operators`, `linear_weights`).
The interpolation weights are nonnegative, so the scheme is monotone.
At every unknown the discrete equation is

$$
\max_{\text{frames}} \left( \sqrt{\left( \frac{d_1 - d_2}{2} \right)^2 + f} - \frac{d_1 + d_2}{2} \right) = 0,
$$

and at a root $d_1 d_2 \ge f$, $d_1 \ge 0$, $d_2 \ge 0$ in every frame: the discrete solution is convex along every stencil direction.

### Nodes and stencil size

The paper works on a quasi-uniform unstructured triangulation.
`SemiLagrangian` uses the nodes of the finite-difference family instead: a uniform grid with $n$ cells per side over the domain's bounding box ($h = 1/n$ on the unit square, ADR 0001), the grid nodes in the open domain carrying the unknowns, and as boundary points the grid nodes on the boundary and the points where grid lines and diagonals cross it, as `shortley_weller_nodes` places them; the Dirichlet data are imposed there.
A grid node closer than $10^{-3} h$ to the boundary of the nodes' convex hull carries the Dirichlet data at its position instead of an unknown (`clear_of_hull`), as `shortley_weller_nodes` itself does with a node within $10^{-6}$ steps of the boundary along a grid line: its stencil, cut to that distance, would have second differences of order $1 / k^2$ that rounding swamps.
On `CutQuarterDisk`, whose $x$ spacing $(1 + \sqrt{7}) / (4 n)$ is irrational, grid nodes come arbitrarily close to the hull: on T6 one lies $3.6 \times 10^{-6} h$ from it at $n = 100$ and $200$, where `evaluate` gave `eigmin` $= -1.4 \times 10^{4}$ at $n = 100$ ($-1.6$ at $n = 99$) and Howard stopped with a residual of $0.125$ at $n = 200$ ($3.0 \times 10^{-5}$ at $n = 199$), and at $n = 2205$ one lay on the hull to rounding, which `discretize` rejected.
No node of the receipts' grids lies that close (their smallest stencil is $0.0023 h$), so the floor leaves them unchanged.
The method `place_nodes(domain)` returns the nodes, so a subclass that overrides it puts the scheme on other nodes, as long as their triangulation spans the domain and the nodes it marks as unknowns lie strictly inside its convex hull (`discretize` raises `ValueError` otherwise).
The interpolant lives on the Delaunay triangulation of these nodes, whose union is a polygon $\Omega_h$ inscribed in the domain; every supported domain is convex, so $\Omega_h$ is their convex hull.

The stencil size is $k =$ `stencil_factor` $\cdot h$ (the paper's $k = m h$, with $h$ the larger spacing), reduced near the boundary to the distance from the node to the boundary of $\Omega_h$, so that both ends stay in the triangulation (the paper's Remark 4.1 and Section 8).
Near the boundary $k$ can fall below $h$; there the difference is no longer consistent, which the paper's analysis allows (its consistency holds on compact subsets).
Convergence needs $k -\gt 0$ and $h / k -\gt 0$: for a fixed $m$ the error stops falling once the interpolation error, of order $(h / k)^2$, dominates, so the paper's best $m$ grows with the refinement (from $2$ to $16$ on T39, $4$ to $64$ on T40).

### Solution

`solution` returns the nodal values, the piecewise linear interpolant as $u$ (outside $\Omega_h$, in slivers of width $O(h^2)$ along a curved boundary, the value at the nearest point of $\Omega_h$'s boundary, the paper's constant extension along the normal, its Figure 1), and as `node_hessian` at each unknown the least-squares fit of a symmetric matrix to its second differences along every direction (`fit_hessian`).
The fit can be indefinite where every second difference is nonnegative (Known limits), so `evaluate`'s `nonconvex_fraction` and `eigmin` measure the fit, not the convexity of the solution.
`info` holds $h$, `residual_max`, `min_reach` (the smallest stencil size over $h$) and `interpolant` (`"linear"`).

## Howard's algorithm

`Howard` starts from $\Delta u = 2 \sqrt{f}$, which for this scheme is the equation of the control $B = \mathrm{Id} / 2$ (the paper's start $B_0 = \mathrm{Id} / d$), and takes full Newton steps $v - J^{-1} r(v)$, stopping when a step changes no unknown by more than `tol` (the paper's $10^{-6}$).
`SemiLagrangian.jacobian` differentiates the maximising frame with its split $a$ (Danskin's theorem): it is the linear part $L^B$ of the maximising control, an M-matrix (Lemma 5.1).
Because the equation of each control is affine in $u$, a Newton step solves the equation of the control that maximises at the current iterate: this is Howard's policy iteration (Algorithm 1), which converges from any start, monotonically decreasing and superlinearly (Theorem 5.2).
`PolicyIteration`, the iteration of the mixed scheme (`docs/methods/chen_wan_lin2018.md`), is the same algorithm for a scheme that returns each policy's system (`policy_system`) and stops on the residual; `Howard` works from the scheme's `residual` and `jacobian` and stops on the step, the paper's rule.
In the reproduction it takes $4$ to $7$ steps on T39 and $2$ to $9$ on T40, against $4$ to $16$ in the paper's Figure 8; on T40 turned off the grid, more where the stencil is narrow, up to $37$ at $m = 2$ (`benchmarks/feng_jensen2017.md`).

The linear systems are wide-stencil M-matrices, which a sparse LU factorisation fills in ($35$ s at $n = 121$, $m = 32$, against $0.01$ s for the Krylov solve), so the scheme solves them itself: `SemiLagrangian.solve_linear`, which `Howard` and `Newton` call, and the start's `solve_laplace` run BiCGSTAB preconditioned with the diagonal, then restarted GMRES from its last iterate, then the LU factorisation where a Krylov method stops short of a relative residual of $10^{-8}$: BiCGSTAB for at most `KRYLOV_BUDGET` $= 2000$ steps, GMRES for at most $41$ restarts of $50$, $2050$ steps.
The Krylov methods need fewer steps the wider the stencil, since the condition number grows like $(\operatorname{diam} / k)^2$; the budget was chosen by timing the narrowest stencils on the finest grid, where they need the most (`benchmarks/feng_jensen2017.md`, The Krylov budget).

`Howard` takes any scheme with `residual`, `jacobian` and `solve_laplace`, so `Howard(scheme=Standard9(n))` is undamped Newton, solved by LU since `Standard9` has no `solve_linear`; and `Newton(scheme=SemiLagrangian(n))` solves the semi-Lagrangian scheme too, with a line search, reaching the same (unique) root through the same linear solves.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `SemiLagrangian` | `n` | $64$ | cells per side of the grid over the bounding box, at least $2$ |
| | `stencil_factor` | $4.0$ | $m$ in $k = m h$, positive |
| | `directions` | $64$ | stencil directions over $[0, \pi)$, even and at least $4$; the paper's $64$ |
| `Howard` | `max_iter` | $50$ | most steps |
| | `tol` | $10^{-6}$ | largest change of an unknown in the last step; the paper's |

`FDSemiLagrangian(n, stencil_factor, directions, max_iter, tol)` is `Howard(scheme=SemiLagrangian(n, stencil_factor, directions), max_iter, tol)`.
The default $m = 4$ is the paper's best $m$ on T39 around $5{,}000$ nodes; on a nonsmooth problem a wider stencil does better at fine grids.

## Known limits

- Structured nodes by default, not the paper's unstructured grid; the triangulation is a Delaunay triangulation of the grid nodes and boundary points, and the 0.3 finite-element infrastructure will bring meshes.
  The alignment matters: T40's kink $x_1 = 0$ runs along the grid columns and along the stencil direction $(0, 1)$, so the interpolant of $\lvert x_1 \rvert$ solves the scheme and the error at the nodes is at the rounding level for every $n$ (`benchmarks/feng_jensen2017.md`, Finding 1).
- Convex 2D domains only (`Box`, `Disk`, `Ellipse`, `CutQuarterDisk`, `DiskUnionSquare`) with a Dirichlet boundary.
- The accuracy depends on `stencil_factor`, and the best value depends on the grid and the problem; the error at a fixed $m$ levels off as $h$ falls.
- Memory and setup grow with `directions`: the scheme stores $7$ entries per unknown and direction, and locates $2$ `directions` stencil ends per unknown in the triangulation; a solve at $n = 1280$ with $64$ directions holds about $10$ GB, and peaked at $16.6$ GB where the LU factorisation runs at $m = 2$ (T40; $23.7$ GB with a budget of $500$, where the start is factorised too; `benchmarks/feng_jensen2017.md`, Rerun); the receipt's solves of T40 turned, at the budget of $2000$, which factorise at $m = 2$ and $4$, logged no memory.
- Time grows with $n$ at a fixed `stencil_factor`, since the Krylov methods need more steps the smaller $k / \operatorname{diam}$: on a100server, one thread, a solve of T40 turned off the grid at $m = 2$ took $83$ s at $n = 320$ ($25$ Howard steps), $1456$ s at $n = 640$ ($27$) and $15{,}576$ s at $n = 1280$ ($37$; `benchmarks/feng_jensen2017.md`, Receipt), $421$ s a step, where most steps run BiCGSTAB to its $2000$ steps and GMRES to its $2050$ and then factorise (The Krylov budget there).
  The budget is a constant, `KRYLOV_BUDGET` in `maesolvers.classical.semilagrangian`, which JC accepted on 2026-12-08 (#72), chosen on that grid as the smallest of $500$, $2000$ and $8000$ that solves all the timed solves: the start's system needs up to $1595$ BiCGSTAB steps there, and a step at $m = 8$ up to $1219$.
  It is not the fastest everywhere: with $500$, T40 turned at $n = 1280$, $m = 2$ took $7638$ s, and at $m = 4$ the old budget of $10$ times the system's size, which let the Krylov methods converge, took $3.6$ hours against $4.3$.
- Where both Krylov methods stop short, the LU factorisation can fail on a wide stencil: at $n = 1280$ with a budget of $500$ it ran out of memory on the start at $m = 4$ ($61.5$ GB) and failed on a step of T39 at $m = 8$ after $5200$ s ($55$ GB).
  With $2000$ every solve of the receipt finishes, but a finer grid may need more than $2000$ steps and reach the same failure.
- `node_hessian` is a least-squares fit, and a fit to nonnegative second differences can be indefinite: one unit difference and the others $0$ fit the eigenvalues $-1/D$ and $3/D$ for $D$ directions.
  It is worst where the differences are nearly all $0$, in flat regions and next to kinks: on T40 the solution is exact to rounding, yet the fit gives a quarter of the nodes an eigenvalue below $-10^{-6}$ at $n = 80$, $m = 16$, down to $-2.3$; on T20 the comparison table's $8.8$% of non-convex nodes comes mostly from the fit: at the $95$% of the nodes where every second difference is at least $-10^{-8}$, $4$% still have a fitted eigenvalue below $-10^{-6}$, down to $-2.5 \times 10^{-2}$, while the smallest second difference, a trace of Howard's tolerance, is $-8.1 \times 10^{-4}$ ([`benchmarks/feng_jensen2017.md`](../../benchmarks/feng_jensen2017.md), Finding 3).
  So `evaluate`'s `nonconvex_fraction` and `eigmin` measure the fit for this scheme, and the result reports the fit: JC ruled on #73 to keep it.
  The Hessian of the maximising frame, whose eigenvalues are the frame's second differences, was measured in the same checks and not adopted: its `eigmin` is the smallest second difference, a faithful measure, but its `nonconvex_fraction` counts rounding-level negatives, $87$% and $89$% of the nodes on T40 and $70$% on T40 turned, since `evaluate`, frozen by ADR 0007, has no tolerance.
  Where $k \lt h$ next to the boundary the second differences behind the fit are not consistent either.
- T39 and T40 have no published results for another method; `FDNewton` and `FDPoisson` run on them too since #74: `FDPoisson` converges at second order on T39 and to the convex root of T40, though on T40 from $n = 64$ on only with more steps than its default `max_iter`, and `FDNewton` reaches a non-convex root of T40 ([`standard9.md`](standard9.md), "T39 and T40 on `DiskUnionSquare`").
- On T39 the $L^2$ error of the piecewise linear solution is $3.8$ to $6.0$ times the paper's Figure 6 value at the same best $m$, while the max and $H^1$ errors are within a factor $1.6$; our error is a broad bias, the paper's looks concentrated, and our $L^2$ error divided by $\lVert u \rVert_{H^1}$ instead of $\lVert u \rVert_{L^2}$ comes within a factor $1.5$ of the paper's values ($0.93$ to $1.49$ times, growing with the refinement), a normalisation the paper does not state ([`benchmarks/feng_jensen2017.md`](../../benchmarks/feng_jensen2017.md), Finding 4).
