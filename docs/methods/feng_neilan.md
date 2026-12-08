# Vanishing moment method

The vanishing moment method of Feng and Neilan approximates $\det D^2 u = f$ by the fourth-order equation $-\varepsilon \Delta^2 u^\varepsilon + \det D^2 u^\varepsilon = f$, with $u^\varepsilon = g$ and the extra boundary condition $\Delta u^\varepsilon = \varepsilon$ on $\partial\Omega$, and solves it with $C^1$ finite elements; $u^\varepsilon \to u$ as $\varepsilon \to 0$.
maesolvers ships the Galerkin form of the 2011 paper on Argyris elements as the scheme `ArgyrisMoment`, solved by `MomentContinuation`, Newton's method with continuation in $\varepsilon$, and the preset `FEVanishingMoment` for that pair (ADR 0004).
They need the `fem` extra (scikit-fem, ADR 0006): `import maesolvers` works without it, and a solve raises `ImportError` with the install line.
Reproduction: [`benchmarks/feng_neilan.md`](../../benchmarks/feng_neilan.md).

```python
from maesolvers import T1, ArgyrisMoment, FEVanishingMoment, MomentContinuation
from maesolvers.metrics import evaluate

result = FEVanishingMoment(n=12).solve(T1)  # the preset, eps = h^2
parts = MomentContinuation(scheme=ArgyrisMoment(n=12)).solve(T1)  # its parts
print(evaluate(result)["max"], result.info["levels"][-1])
galerkin = FEVanishingMoment(n=12, epsilon=0.0).solve(T1)  # eps = 0: det D^2 u = f
```

## The scheme

The domain is a 2D box with $n$ cells per side, each split along a diagonal (`box_mesh`), $h = 1/n$ on the unit square (ADR 0001).
On it $V_h$ is the space of Argyris elements: piecewise quintics, $C^1$ across the edges, with $21$ degrees of freedom per triangle, $u$, $u_x$, $u_y$, $u_{xx}$, $u_{xy}$, $u_{yy}$ at each vertex and the normal derivative $u_n$ at each edge midpoint.
$V_0^h$ holds those that vanish on $\partial\Omega$, and $V_g^h$ those that equal (an approximation of) $g$ there.
The scheme finds $u_h^\varepsilon \in V_g^h$ with (eq. (2.5))

$$
-\varepsilon (\Delta u_h^\varepsilon, \Delta v_h) + (\det D^2 u_h^\varepsilon, v_h) = (f, v_h) - \varepsilon \left\langle \varepsilon, \frac{\partial v_h}{\partial \nu} \right\rangle_{\partial\Omega} \qquad \text{for all } v_h \in V_0^h,
$$

whose last term carries $\Delta u = \varepsilon$: integrating $-\varepsilon \Delta^2 u\, v$ by parts twice leaves $\varepsilon \langle \Delta u, \partial v / \partial \nu \rangle$ on the boundary when $v = 0$ there.
`ArgyrisMoment.discretize(problem, laplacian=phi)` replaces $\Delta u = \varepsilon$ by $\Delta u = \phi$, as the paper's Test 2 does to manufacture an exact $u^\varepsilon$.
At $\varepsilon = 0$ the form is the Galerkin form of $\det D^2 u = f$ itself, with no condition on $\Delta u$.
The cell quadrature integrates polynomials of degree $11$ exactly, so $(\det D^2 u_h, v_h)$ is exact; $(f, v_h)$ is exact for $f$ of degree at most $6$.

On a boundary edge the trace of an Argyris function is the quintic fixed by $u$, $u_t$ and $u_{tt}$ at its two end vertices, $t$ the tangent.
So on a box the unknowns are every degree of freedom but $u$ at the boundary vertices, $u_x$ and $u_{xx}$ at the vertices of the sides parallel to $x$, and $u_y$ and $u_{yy}$ at those parallel to $y$ (`trace_dofs`); at a corner all five but $u_{xy}$ are fixed, and every $u_n$ is free.
The fixed ones take the $L^2$ projection of $g$ on the boundary onto those traces (`project_trace`): the paper does not say how $g$ enters $V_g^h$ when it is not a piecewise quintic, and for a $g$ that is one the projection is $g$.

### The element

scikit-fem's `ElementTriArgyris` builds each cell's basis from the global monomials $x^a y^b$, $a + b \le 5$, inverting per cell the $21 \times 21$ matrix of its degrees of freedom on them, which grows worse conditioned as the cell shrinks: the basis loses digits on fine meshes (`benchmarks/feng_neilan.md`, Finding 1).
`ArgyrisElement` subclasses it and uses the same degrees of freedom in the scaled local coordinates $(x - c)/s$ of each cell, $c$ its centroid and $s$ its longest edge, dividing a derivative of order $k$ by $s^k$.
Each cell's coefficients are computed once per mesh, so one element instance serves the bases of one mesh only.
`argyris_basis(mesh)` makes the cell basis, `argyris_solution(basis, dofs)` the `Solution`.

The degrees of freedom of order $k$ (a value, a first or a second derivative) differ in size by $h^{-k}$, and so do the rows of the Galerkin system.
The scheme's unknowns are the free degrees of freedom times $h^k$, and its residual and Jacobian are scaled to match ($D r$ and $D J D$, $D = \operatorname{diag}(h^{-k})$), so that Newton's update and its stopping rule compare like with like.

## Newton's method with continuation

The paper solves the nonlinear system by Newton's method and reports that for $\varepsilon \in (0, 1)$ large it converges from any start, while as $\varepsilon \to 0$ it needs "a guess very close to the exact solution"; it starts each $\varepsilon$ from the solution at the previous, larger one, "needing only 1-3 Newton iterations at the finer level" (p. 321).
`MomentContinuation` does that: it solves at each $\varepsilon$ of `schedule` above the target, from largest to smallest, then at the target, each level from the one before; the first level starts from the scheme's `start`, the Poisson start $\Delta u = 2 \sqrt{\max(f, 0)}$ with the boundary data on the same elements.
The default schedule is the $\varepsilon$ list of the paper's Table 1, $0.75$, $0.5$, $0.1$, $0.075$, $0.05$, $0.025$, $0.0125$, $0.005$, $0.0025$, $0.00125$, $0.0005$.
At each level the Newton step is undamped, the sparse Jacobian of the scaled residual factorised by SuperLU, and the level has converged when no scaled unknown changes by more than `tol`.
The levels stop at the first one that does not converge; `Result.info` holds the target `epsilon`, one entry per level (`epsilon`, `iterations`, `converged`) and `stop` (`converged`, `max_iter`, or `diverged` for a step that is not finite).
The callbacks see every Newton step, numbered across the levels, with its `update` and `epsilon`; `MomentContinuation.levels` yields each level's result, which the paper's Table 1 needs.

The default $\varepsilon$ is $h^2$, the relation $h = \sqrt{\varepsilon}$ that the paper's Tests 3 and 4 find best.
Then $u_h^\varepsilon$ differs from $u$ by a multiple of $\varepsilon$ in $L^\infty$ (the paper's Table 3).
`epsilon=0.0` targets the Galerkin form of $\det D^2 u = f$ itself, whose error is that of the quintic elements where Newton reaches it: on T1 it does at $n = 12$ and $24$ from the schedule's last level, and at $n = 111$ only after three more levels, $10^{-4}$, $10^{-5}$ and $10^{-6}$ (`benchmarks/feng_neilan.md`, Finding 3).

`MomentNewton`, the iteration of the $C^0$ interior penalty method ([`c0ip.md`](c0ip.md)), runs the same kind of continuation; the two stay apart, each the algorithm of its own paper (#139), and `c0ip.md` tabulates their five differences.
`MomentContinuation` solves the scheme's own `residual` and `jacobian` at each $\varepsilon$, where `MomentNewton` adds $\varepsilon A_h u$ to the scheme's equations.
It ends at the scheme's target, $h^2$ by default, where `MomentNewton` ends at the last entry of its `epsilons`, $0$ by default.
It stops at the first level that does not converge, where `MomentNewton` hands that stage's iterate on to the next.
It stops a level when no scaled unknown changes by more than `tol`, where `MomentNewton` stops a stage when $\max \lvert \delta u \rvert \le \mathrm{tol} \cdot \max(1, \max \lvert u \rvert)$.
It starts from the scheme's `start`, where `MomentNewton` takes its own `start`, the scheme's Poisson start or the interpolant of $\lvert x \rvert^2$.
`Result.info` holds `epsilon`, `levels` and `mesh_size` here and `stages` there, both beside `stop`, `time`, `iterations`, `history`, `converged` and `unknowns`.

## Source paper

- X. Feng, M. Neilan, "Analysis of Galerkin methods for the fully nonlinear Monge-Ampere equation", J. Sci. Comput. 47 (2011) 303-327, DOI 10.1007/s10915-010-9439-1: the regularised problem (eqs. (1.7) to (1.9)), the Galerkin form (2.5) and the error analysis of Section 4, and Section 5, Tables 1 to 3, on T1 (Test 1a and Test 4), T25 (Test 1b and Test 3a) and the manufactured Tests 2a and 2b.

`benchmarks/sources.md`, section 15, transcribes the tables.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `ArgyrisMoment` | $n$ | $32$ | cells per side, at least $2$ |
| `ArgyrisMoment` | `epsilon` | `None` | the $\varepsilon$ of the regularised equation, at least $0$; `None` for $h^2$ |
| `MomentContinuation` | `schedule` | the paper's Table 1 list | the larger $\varepsilon$ solved first, strictly decreasing and positive; `()` for the target alone |
| `MomentContinuation` | `max_iter` | $20$ | most Newton steps at each $\varepsilon$ |
| `MomentContinuation` | `tol` | $10^{-8}$ | largest change of a scaled unknown at the last step of a level |

The preset takes the scheme's parameters flat: `FEVanishingMoment(n=64, epsilon=1e-3, tol=t)` is `MomentContinuation(scheme=ArgyrisMoment(n=64, epsilon=1e-3), tol=t)`.

## Known limits

- Only a 2D box with a `Dirichlet` boundary whose sides are parallel to the axes: `solve` raises `UnsupportedProblemError` for a disk (T8), a transport boundary (T12) or a box in 3D (T9, T10); no equation form beyond $f(x)$ (ADR 0009).
- $u_h^\varepsilon$ solves the regularised equation, not $\det D^2 u = f$: at $\varepsilon > 0$ its error against $u$ is of order $\varepsilon$ in $L^\infty$ (the paper's Table 3), so the default $\varepsilon = h^2$ bounds the accuracy by a multiple of $h^2$ even for a smooth $u$, which the quintic elements alone would approximate far better.
- The continuation can fail at its last step: at $n = 111$ Newton at $\varepsilon = 0$ does not converge from the level $\varepsilon = 5 \times 10^{-4}$, on T1 as on T25, where the paper's Table 1 prints $\varepsilon = 0$ errors of $3.66 \times 10^{-9}$ and $1.69 \times 10^{-15}$ in $L^2$; from the $L^2$ projection of the exact solution it converges in one step, and on T1, not on T25, after three more levels, `schedule=PAPER_SCHEDULE + (1e-4, 1e-5, 1e-6)` with `PAPER_SCHEDULE` from `maesolvers.fem.moment` (`benchmarks/feng_neilan.md`, Finding 3).
- The continuation can fail before the target: on T2, whose $f$ blows up at a corner, Newton diverges at $\varepsilon = 1.25 \times 10^{-3}$ on $n = 111$ (`benchmarks/comparison.md`, Finding 14).
  The paper takes $f > 0$ and smooth data (its abstract: $\det D^2 u^0 = f\ (> 0)$), so neither T2 nor T25, whose $f = 24 x^2$ vanishes on the side $x = 0$, is covered by its analysis.
- Cost: on $n$ cells per side the system has about $9 n^2$ unknowns ($111109$ at $n = 111$), and each Newton step factorises the Jacobian afresh; the comparison table runs the preset at $n = 111$, not $361$ (`benchmarks/comparison.py`, `GRIDS`).
- $f$ is evaluated at the quadrature points, inside the cells: a right-hand side that blows up on the boundary (T2) enters through its values there, unbounded as $h \to 0$.
- `Result.values` are the vertex values, `Result.node_hessian` the vertex Hessian degrees of freedom, and `u` and `hessian` evaluate the piecewise quintic, $C^1$ but not $C^2$ across the edges; a point outside the mesh takes the quintic of the nearest cell.
