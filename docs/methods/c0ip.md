# C0 interior penalty method

The $C^0$ interior penalty method of Brenner, Gudi, Neilan and Sung (2011) discretises $\det D^2 u = f$, $u = g$ on $\partial \Omega$, with continuous Lagrange finite elements, so that the discrete linearisation at the solution is Nitsche's method for the linearised operator $-\nabla \cdot (\operatorname{cof}(D^2 u) \nabla \cdot)$; Brenner and Neilan (2012) carry it over to 3D.
maesolvers ships it as the scheme `C0IP`, solved by the iteration `MomentNewton`, and as the preset `FEC0IP` for that pair (ADR 0004), behind the `fem` extra (scikit-fem, ADR 0006).
Reproduction: [`benchmarks/c0ip.md`](../../benchmarks/c0ip.md).

```python
from maesolvers import T1, T3, T8, C0IP, FEC0IP, MomentNewton
from maesolvers.metrics import evaluate

result = FEC0IP(n=32).solve(T1)  # the preset: quadratic elements, sigma = 100
parts = MomentNewton(scheme=C0IP(n=32, degree=2)).solve(T1)  # its parts
cubic = FEC0IP(n=16, degree=3).solve(T3)  # cubic elements, 2D only
disk = FEC0IP(n=16, curved=True).solve(T8)  # boundary cells curved along the circle
print(evaluate(result)["max"], result.info["stages"])
```

## The scheme

The mesh is the one `maesolvers.fem.domain_mesh` makes: $n$ cells per side of the domain's bounding box ($h = 1/n$ on the unit square or cube, ADR 0001), each square split into $2$ triangles or each cube into $6$ tetrahedra, and on a disk rings $2R/n$ apart, a polygon inscribed in the circle, or with `curved=True` the same cells with each boundary cell's outer edge the parabola through three points of the circle (Curved cells on a disk, below).
The space $V_h$ is the continuous Lagrange elements of degree $k$ on it, $k = 2, 3, 4$ in 2D and $k = 2$ in 3D (scikit-fem 12 has no tetrahedron of higher degree); every degree of freedom is an unknown, and the Dirichlet data enter weakly.

With $D_h^2$ the Hessian on each cell, $\{\!\{\cdot\}\!\}$ the average over an interior facet $e$ and $[\![ \cdot ]\!]$ the jump of the normal component, $[\![ w ]\!] = w^+ \cdot n^+ + w^- \cdot n^-$, the discrete equations are, for every $v \in V_h$ (eq. (2.7) of the 2D paper, (3.10) of the 3D one),

$$
F_h(u_h)[v] = \int_\Omega (f - \det D_h^2 u_h) v + \sum_{e \in \mathcal{E}_h^i} \int_e [\![ \{\!\{ \operatorname{cof} D_h^2 u_h \}\!\} \nabla u_h ]\!] v - \sum_{e \in \mathcal{E}_h^b} \int_e (\operatorname{cof}(D_h^2 u_h) \nabla v \cdot n) (u_h - g) + \sum_{e \in \mathcal{E}_h^b} \frac{\sigma}{h_e} \int_e (u_h - g) v = 0,
$$

with $h_e$ the facet's diameter and the penalty $\sigma$.
The jump term makes the method consistent: for the exact solution $\nabla u$ is continuous and it vanishes.
Since $\det$ is a polynomial of degree $d$, the linearisation at $u$ is $-\int \operatorname{cof}(D^2 u) : D^2 w \, v$ plus the facet terms, and after integration by parts on every cell it is the symmetric Nitsche form $\int \operatorname{cof}(D^2 u) \nabla w \cdot \nabla v - \int_{\partial \Omega} (\operatorname{cof} \nabla w \cdot n) v + (\operatorname{cof} \nabla v \cdot n) w + \sigma/h_e \int_{\partial \Omega} w v$ (Remark 2.2), which a test checks at quadratic solutions.

The Hessians come from the elements themselves: scikit-fem's Lagrange elements give values and gradients only, so `maesolvers.fem.penalty` adds the exact second derivatives of each reference basis function, from the inverse of the element's Vandermonde matrix at its nodes in rational arithmetic, pulled back by the affine map of each cell, and on a curved cell by the chain rule through its map.

`C0IP(n=32, degree=2, penalty=None, curved=False, poisson_solver="auto", poisson_rtol=1e-10, newton_solver="direct", newton_rtol=1e-10)`: `penalty=None` takes the papers' $\sigma$, $100$ in 2D and $150$ in 3D.
`poisson_solver` is the linear solve of the Poisson start, the `solver` of `maesolvers.fem.poisson` (#113): `"auto"` solves directly in 2D and up to $10^5$ degrees of freedom in 3D, and by conjugate gradients with a Jacobi preconditioner above; `"direct"`, `"cg-jacobi"` and `"cg-ilu"` choose one, and `poisson_rtol` is the relative residual at which conjugate gradients stop.
A result started from the Poisson solution records the solve in `info["poisson"]`.
`newton_solver` is the linear solve of each Newton step, through the scheme's `solve_linear(grid, matrix, rhs)`, which `MomentNewton` calls (#159): `"direct"`, the default, factors the Jacobian with SciPy's SuperLU in COLAMD order with partial pivoting, as every Newton step did before the option, and `"gmres-lu"` runs SciPy's GMRES preconditioned by SuperLU's factors in the minimum degree order of $A^T + A$ without pivoting (The linear solve of a Newton step, below); `newton_rtol` is the relative residual at which GMRES stops.
The preset `FEC0IP` does not take these four options, as JC ruled on #113 and #159; `MomentNewton(scheme=C0IP(..., poisson_solver="cg-ilu", newton_solver="gmres-lu"))` passes them.
It supports Dirichlet problems on a 2D or 3D `Box` and on a `Disk`, in a dimension that has the degree, and declares no equation form beyond $f(x)$ (ADR 0009).
$f$ is read at the cells' quadrature points only, so a right-hand side that is infinite at a vertex (T3, T28) is no obstacle.

### Curved cells on a disk

On a disk the cells are straight by default, so the mesh is the inscribed polygon and $g$ is read on its edges; `curved=True` takes the curved cells of `domain_mesh(disk, n, curved=True)` (#112), as the 2D paper's curved elements on its Example 2 (T26b) do (#157).
There the paper uses "polynomial functions of degree $\le k$ in the curvilinear coordinates for $T$, which in this case, are isoparametric/subparametric finite elements" (Section 4.2, p. 1993), and does not state the degree of its maps.
A curved cell is the image of the reference triangle under the quadratic map $F$ through its vertices and the nodes of its edges, the node of a boundary edge on the circle at the middle of the edge's arc; the elements of degree $k$ are mapped by $F$ at every $k$, isoparametric for $k = 2$ and subparametric for $k = 3$ and $4$.
A basis function is $\varphi = \Phi \circ F^{-1}$ there, and its Hessian follows by the chain rule,

$$
D^2 \varphi = DF^{-T} \Big( D^2 \Phi - \sum_c \partial_c \varphi \, D^2 F_c \Big) DF^{-1},
$$

whose second term, the map's own second derivatives, does not vanish on a curved cell; the normals and the measure of a curved boundary facet are those of its parabola, from scikit-fem's isoparametric mapping, and its $h_e$ is its diameter, the chord between its end points.
On a curved cell a quadratic of $x$ is a quartic of the reference coordinates, so P2 and P3 hold the affine functions there and P4 the quadratics too; tests check the Hessians against the chain rule of `maesolvers.fem.functions`, and the facets' normals and measures against the divergence theorem.
On a box the mesh is the same either way.
The straight cells read $g$ on the polygon, which is exact when $g$ is the solution continued inside, as for T26b, and errs by $O(h^2)$ when it is not, as for T8's $g = 0$; the curved cells remove that error ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 5).

## The iteration

`MomentNewton` follows Section 4 of the 2D paper.
The vanishing moment method approximates $\det D^2 u = f$ by $-\varepsilon \Delta^2 u^\varepsilon + \det D^2 u^\varepsilon = f$; with the $C^0$ interior penalty form of the biharmonic operator,

$$
A_h(v, w) = \int_\Omega D_h^2 v : D_h^2 w - \sum_{e \in \mathcal{E}_h^i} \int_e \{\!\{ \partial_{nn} v \}\!\} [\![ \nabla w ]\!] + [\![ \nabla v ]\!] \{\!\{ \partial_{nn} w \}\!\} - \frac{\sigma}{h_e} [\![ \nabla v ]\!] [\![ \nabla w ]\!],
$$

it solves $\varepsilon A_h u + F_h(u) = 0$ (eq. (4.3)) by full Newton steps (eq. (4.4)) for each $\varepsilon$ of a schedule, each stage from the last iterate of the one before.
The schedule is the papers': $10^{-2}, 10^{-4}, 10^{-6}, 0$ in 2D and $10^{-1}, 10^{-3}, 10^{-5}, 10^{-7}, 0$ in 3D; the last stage, at $\varepsilon = 0$, solves the scheme's own equations.
$A_h$ is symmetric and positive semidefinite with the affine functions as its kernel, and $A_h(u, v) = \int \Delta^2 u \, v$ for smooth $u$ and $v$ away from the boundary; tests check both.

The first iterate is the one deviation from the papers.
They start from the interpolant of $\lvert x \rvert^2$; `MomentNewton` starts from the solution of $\Delta u = d f^{1/d}$ with $u = g$ at the boundary nodes, the Poisson start of the finite-difference Newton solvers, which meets the data.
From $\lvert x \rvert^2$ the full Newton steps of the first stage converge at most on the coarsest mesh run: not on T1 from $n = 16$, the 2D paper's Example 3 (T3) from $h = 1/16$, the 3D paper's Example 3 (T28, its Table 5) from $h = 1/4$, or its Example 1 (T9) on any mesh run, where the Poisson start converges on every mesh run of T1, T3 and T28 and on T9 at $h = 1/4$ ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 1).
`start="quadratic"` restores the papers' start.

A stage stops when the relative step $\max \lvert \delta \rvert / \max(1, \max \lvert u \rvert)$ is at most `tol` or after `max_iter` steps, and hands its iterate on either way; the run stops as diverged when a linear solve is singular or not finite.
`result.info["stages"]` lists each stage's $\varepsilon$, steps and convergence, and `result.info["stop"]` says why the run ended.

### The linear solve of a Newton step

`MomentNewton` solves each Newton system by the scheme's `solve_linear` where it has one, as `Newton` does on the finite-difference schemes (#72), and `C0IP`'s follows `newton_solver`.
By default it is SciPy's SuperLU in COLAMD order, SciPy's default, with partial pivoting ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 6).
The matrices have a symmetric pattern, and the minimum degree order of $A^T + A$ (`MMD_AT_PLUS_A`) suits it, but partial pivoting exchanges rows and spoils it: with pivoting that order filled six times as much as COLAMD on T2 at $n = 64$.
`newton_solver="gmres-lu"` takes that order with the diagonal as the pivot wherever it is nonzero (`diag_pivot_thresh=0`), and since factors without pivoting can be inaccurate, it runs GMRES from zero with them as the preconditioner, restarted every `GMRES_RESTART` $= 10$ steps and at most `GMRES_STEPS` $= 30$ in all, until the residual is at most `newton_rtol` times the right-hand side; the static pivoting of SuperLU_DIST is followed by iterative refinement for the same reason.
A GMRES solution whose relative residual is above `ACCEPT` $= 100$ times `newton_rtol`, or a factorisation that finds the matrix exactly singular, are set aside with a `RuntimeWarning` and the system is solved directly, so a singular Jacobian still stops the run as diverged.
Each such solve is recorded in `result.info["newton_solves"]`, one dict per Newton step with `iterations` (the GMRES steps), `residual` and `direct` (whether it fell back); a run with the default solve has no such entry.
The incomplete LU factorisation that #159 proposed, which drops small entries, is not offered, since at the settings tried it was slower than `gmres-lu` in 2D and at best as fast as the direct solve in 3D ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 6).
At drop tolerance $10^{-6}$ and fill factor $30$ it left GMRES far from the tolerance after $300$ steps on T2 at $n = 361$ and T9 at $n = 20$, on T2 after a factorisation that took longer than the complete one; on T9 at $n = 20$ drop tolerance $10^{-7}$ with fill factor $100$ reached the tolerance, in as long as the direct solve took.

### `MomentNewton` and `MomentContinuation`

`MomentContinuation`, the iteration of the vanishing moment method on Argyris elements ([`feng_neilan.md`](feng_neilan.md)), also runs undamped Newton's method continued in $\varepsilon$, each stage from the last iterate of the one before.
The two stay apart, each the algorithm of its own paper (#139), and differ in five places:

| | `MomentNewton` (`FEC0IP`) | `MomentContinuation` (`FEVanishingMoment`) |
|---|---|---|
| The regularised equations | the scheme's $F_h(u) + \varepsilon A_h u$, with $A_h$ the scheme's `moment(grid)` (eq. (4.3)) | the scheme's own `residual(grid, v, eps)` and `jacobian(grid, v, eps)` |
| The last $\varepsilon$ | the last entry of `epsilons`, $0$ by default: the scheme's own equations | the scheme's target, `regularization(grid)`: $h^2$ by default for `ArgyrisMoment` |
| A stage that does not converge | hands its last iterate on to the next | stops the run |
| A stage has converged when | $\max \lvert \delta u \rvert \le \mathrm{tol} \cdot \max(1, \max \lvert u \rvert)$, `tol` $10^{-10}$ by default | no scaled unknown, the values and the derivatives times $h$ or $h^2$, changes by more than `tol`, $10^{-8}$ by default |
| The first iterate | `start="poisson"`, the scheme's `poisson(grid)`, or `"quadratic"`, the interpolant of $\lvert x \rvert^2$ | the scheme's `start(grid)` |

Their `Result.info` differs too.
`FEC0IP` holds `stages`, one entry per $\varepsilon$ with its `epsilon`, `iterations` and `converged`, and `stop`, whose `"max_iter"` says that the last stage ran out of steps.
`FEVanishingMoment` holds `levels`, one entry per level with its `epsilon`, `iterations` and `converged`.
It also holds `epsilon`, the target $\varepsilon$, `mesh_size`, the $h$ of the mesh, and `stop`, whose `"max_iter"` says that the level the run stopped at ran out of steps.
Both hold `time`, `iterations`, `history`, `converged` and `unknowns`.
The callbacks see each Newton step's `update`, and under `MomentContinuation` its level's `epsilon` beside it; only `MomentContinuation` has a method that yields each level's result, `levels`.

## Parameters

`FEC0IP` takes the flat parameters of both parts:

| Parameter | Default | Meaning |
|---|---|---|
| `n` | $32$ | cells per side of the bounding box |
| `degree` | $2$ | the degree $k$ of the elements: $2$ to $4$ in 2D, $2$ in 3D |
| `penalty` | None | $\sigma$; None for $100$ in 2D and $150$ in 3D |
| `curved` | False | whether a disk's boundary cells follow the circle (Curved cells on a disk) |
| `epsilons` | None | the schedule of $\varepsilon$; None for the papers' in each dimension |
| `start` | `"poisson"` | the first iterate, `"poisson"` or the papers' `"quadratic"` |
| `max_iter` | $20$ | Newton steps per stage, at most |
| `tol` | $10^{-10}$ | tolerance on the relative step |

`C0IP`'s `poisson_solver`, `poisson_rtol`, `newton_solver` and `newton_rtol` are not parameters of `FEC0IP`; the preset builds `C0IP` with their defaults (The scheme).

The default degree is $2$, the one degree every table of both papers prints and the only one that runs in both dimensions; the papers' analysis needs $k \ge 3$.
For $k = 2$ the result carries the Hessian, constant on each straight cell and varying over a curved one, averaged at each vertex over its cells, a curved cell's taken at the vertex through its map (`maesolvers.fem.solution`), so `evaluate` reports the convexity measures; for $k > 2$ it does not.

## Known limits

- Newton's method does not converge on every problem the papers solve.
  On the 2D paper's Examples 1 and 2 (T26, T26b), whose Hessians have eigenvalues up to about $400$ on T26's square, at $(1, 1)$, and up to $159$ on T26b's disk, it converges at $\sigma = 100$ from neither start on any mesh run, on T26b on straight or curved cells; started from the interpolant of the exact solution it converges for $k = 3$ and $4$ on fine enough meshes, and for $k = 2$ only with $\sigma = 1000$ ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 2).
  Nor does it converge on the 3D paper's Example 1 (T9) from $h = 1/8$, where the stage at $\varepsilon = 10^{-3}$ diverges from either start, on T2, whose Hessian is unbounded at the corner $(1, 1)$, or on T23, the anisotropic quadratic with condition number $100$; a test pins T2.
  At $n = 361$ the comparison finds the same on T2, and on T20, whose $f$ vanishes on a disk, the last stage stops at `max_iter` with an error of $1.22 \times 10^{-2}$ ([`benchmarks/comparison.md`](../../benchmarks/comparison.md), Finding 17).
  The papers used COMSOL's Newton solver, whose damping and tolerance they do not state.
- One tolerance serves every stage, and on fine meshes the stages with $\varepsilon > 0$, fourth-order problems, can stop at `max_iter` without meeting it (on T3 the first stage takes $20$ steps at $h = 1/128$); the run still converges if the last stage does, but the cost grows ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 7).
- The mesh is not the papers': they used COMSOL's unstructured meshes, which at the same $h$ have more cells (in 3D, $943$ tetrahedra at $h = 1/4$ against our $384$), so errors at equal $h$ are larger here: on our meshes the interpolant of the exact solution already has larger $H^1$ and $H^2$ errors than the papers' discrete solutions ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 3).
- On a disk the cells are straight unless `curved=True`, and the curved cells are quadratic at every degree (Curved cells on a disk); T27, on an ellipsoid, is refused, since there are no curved tetrahedra, and no domain but a box or a disk is meshed (#158).
- No cubic or quartic tetrahedra, so the 3D paper's $k = 3$ rows are not computed (#158).
- The factorisation bounds the size: each Newton step factors the Jacobian anew, and by default a step took $235$ s to $307$ s on the shared server in 2D at $n = 361$, from $394{,}219$ unknowns on the disk (T8) to $522{,}729$ on the square (T1), a comparison row's time over its steps, and the solve of one step $324.0$ s in 3D at $n = 20$ ($68{,}921$ unknowns, T9), the largest meshes run here; a run of $20$ or more steps there takes hours ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 6).
  `newton_solver="gmres-lu"` (#159) cuts the cost in 2D, one step on T2 at $n = 361$ from $288.9$ s to $56.0$ s and the whole solves of T1 and T3 at $n = 128$ by half, but not in 3D, where its factorisation of T9 at $n = 20$ took $367.8$ s against $324.0$ s for the direct solve; SciPy's incomplete LU, at the settings tried, was slower than `gmres-lu` in 2D and at best as fast as the direct solve in 3D, where on T9 at $n = 20$ drop tolerance $10^{-7}$ with fill factor $100$ took $323.6$ s against $327.1$ s for the direct solve of the same run ([`benchmarks/c0ip.md`](../../benchmarks/c0ip.md), Finding 6).
  The Poisson system of the start can take conjugate gradients through `poisson_solver` since #172 (#113).
