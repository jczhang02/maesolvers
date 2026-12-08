# Dean-Glowinski mixed finite elements

Dean and Glowinski (2006) solve $\det D^2 u = f$ in 2D with continuous piecewise linear elements and a discrete Hessian at the vertices, by two iterations on the same discrete equation: an augmented Lagrangian method (Sections 3 to 6) and a least-squares method integrated in pseudo-time by operator splitting (Section 7).
maesolvers ships the discretisation as the part `MixedP1` and the two iterations as `AugmentedLagrangian` and `LeastSquaresSplitting`, with the presets `FEAugmentedLagrangian` and `FELeastSquares` (ADR 0004); a solve needs the `fem` extra (scikit-fem), for the mesh and the result.
Source: E. J. Dean, R. Glowinski, "Numerical methods for fully nonlinear elliptic equations of the Monge-Ampere type", Comput. Methods Appl. Mech. Engrg. 195 (2006) 1344-1386.
Reproduction: [`benchmarks/dean_glowinski.md`](../../benchmarks/dean_glowinski.md).

```python
from maesolvers import (
    T1,
    T32,
    AugmentedLagrangian,
    FEAugmentedLagrangian,
    FELeastSquares,
    MixedP1,
)
from maesolvers.metrics import evaluate

result = FEAugmentedLagrangian(n=64).solve(T1)  # the preset
same = AugmentedLagrangian(mixed=MixedP1(n=64)).solve(T1)  # its parts
print(evaluate(result)["max"], result.info["iterations"], result.info["gap"])
print(evaluate(FELeastSquares(n=64, tau=1.0).solve(T32))["max"])
```

## The discretisation

The domain is meshed by `maesolvers.fem.domain_mesh` with $n$ cells per side of its bounding box ($h = 1/n$ on the unit square, ADR 0001).
On a box this is the paper's Fig. 2: each square of side $h$ cut by its diagonal from the lower left to the upper right corner; a disk gets the ring mesh of `disk_mesh`.
The unknowns are the values $u(P_k)$ at the $N_0$ interior vertices; the boundary vertices carry the Dirichlet data $g$.

At an interior vertex $P_k$, with hat function $w_k$ and $A_k$ the area of the triangles around it, Green's formula with the trapezoidal rule on its left side defines the discrete Hessian (eqs. (55)-(56)):

$$
D^2_{h, ij} u (P_k) = -\frac{3}{A_k} \int_\Omega \frac12 \left( \partial_i u \, \partial_j w_k + \partial_j u \, \partial_i w_k \right) dx .
$$

On the uniform triangulation these are the finite differences (59)-(61): the usual second differences for $D^2_{h, 11}$ and $D^2_{h, 22}$, and for $D^2_{h, 12}$ the stencil of the diagonal $(1, 1)$, exact on quadratics.
`hessian_operators(vertices, triangles, interior)` builds the three sparse operators for any triangulation.
The inner products are the lumped ones (68)-(69), $(v, w)_h = \sum_k \frac{A_k}{3} v(P_k) w(P_k)$, with the Frobenius product for matrix fields, and the norm $\lVert v \rVert_h$ (70) is the one the paper's tables print.

Both iterations start from the discrete Poisson problem $\Delta_h u = s \sqrt f$ with the lumped load and $u = g$ on the boundary (eq. (76), (128)), where $s = +1$ for `start="convex"` and $s = -1$ for `start="concave"`, the paper's $-\Delta \varphi = \sqrt f$.
The paper writes its tests with concave solutions where it can (its sphere, $\det D^2 u = 1$ on the square), and for those $u \to -u$ maps its iterates onto the convex ones from $s = +1$.

## The augmented Lagrangian

`AugmentedLagrangian(mixed, max_iter=1000, r=1.0, tol=1e-6, start="convex")` is the algorithm ALG2 (72)-(75) on the problem $\min \frac12 \lVert \Delta_h \psi \rVert_h^2$ subject to $D^2_h \psi = p$, $\det p = f$.
From $\lambda^0 = 0$ and the Poisson start $\psi^{-1}$, each step

1. projects (73): at each interior vertex, $p^n$ is the positive semidefinite matrix with $\det p^n = f$ closest in the Frobenius norm to $D^2_h \psi^{n - 1} + \lambda^n / r$ (`maesolvers.core.projections.monge_ampere_projection`, eqs. (34)-(37));
2. solves (74): $\psi^n$ minimises $\frac12 \lVert \Delta_h \psi \rVert_h^2 + \frac{r}{2} \lVert D^2_h \psi - p^n \rVert_h^2 + ((\lambda^n, D^2_h \psi))_h$ with the Dirichlet data, a discrete biharmonic problem whose matrix does not change during a solve and is factorised once;
3. updates the multiplier (75), $\lambda^{n + 1} = \lambda^n + r (D^2_h \psi^n - p^n)$.

It stops when $\lVert D^2_h \psi^n - p^n \rVert_h \le$ `tol`, the paper's rule (93) with $10^{-6}$, the measure `gap`; `tol=0` runs `max_iter` steps.
The set $\det q = f > 0$ of (73) also holds the negative definite matrices, the Hessians of concave functions; the projection onto the positive component keeps the iterates on the branch of the convex solution, and from the paper's concave start ($s = -1$) on a convex problem it pulls them there in the first step.
`info` holds `residual`, $\lVert \det D^2_h \psi - f \rVert_h$, `gap`, and `multiplier`, $\lVert \lambda \rVert_h$.

## The least-squares splitting

`LeastSquaresSplitting(mixed, max_iter=2000, tau=0.01, tol=1e-6, start="convex")` follows the flow $\frac{dp}{dt} + j_0'(p) + \partial I(p) = 0$ of the least-squares functional $j_0(p) = \frac12 \lVert \det p - f \rVert_h^2$ on the discrete Hessians, by the Marchuk-Yanenko scheme (129)-(131) with time step $\tau$.
From $p^0 = D^2_h \psi^0$ (127), each step

1. solves (132) at each interior vertex, one backward Euler step of $\frac{dq}{dt} = -(\det q - f) \operatorname{cof} q$: $q + \tau (\det q - f) \operatorname{cof} q = p^n$, with $\operatorname{cof} q = (\operatorname{tr} q) I - q$, so $q$ shares the eigenvectors of $p^n$ and its eigenvalues solve two cubic equations, solved by Newton's method from those of $p^n$ with a line search (`least_squares_step`);
2. solves (134): $\psi^{n + 1}$ minimises $\lVert D^2_h \psi - p^{n + 1/2} \rVert_h$ with the Dirichlet data, again with one factorisation, and $p^{n + 1} = D^2_h \psi^{n + 1}$.

The paper prints no stopping rule for it.
The measure, `rate`, is $\lVert \psi^{n + 1} - \psi^n \rVert_h / \tau$, the speed of the flow in pseudo-time, which vanishes at its fixed points whatever $\tau$; it stops when the measure is at most `tol`.
The paper's second column, $\lVert D^2_h \psi^{n + 1} - p^{n + 1/2} \rVert_h$, is `info["gap"]`; it says how far the local step's field is from a discrete Hessian, not how far the iterate is from a fixed point, and can be small far from one: stopped on it at $10^{-6}$, the splitting ends on T8 at $n = 361$ after $382$ steps with max error $3.79 \times 10^{-4}$, and on the speed after $719$ steps with $3.01 \times 10^{-6}$ (`benchmarks/dean_glowinski.md`, Finding 7).
The paper's Table 7 nevertheless stops where it falls below $10^{-3}$.
`info` holds `residual` and `gap`.

## Presets

- `FEAugmentedLagrangian(n=64, max_iter=1000, r=1.0, tol=1e-6, start="convex")` is `AugmentedLagrangian(mixed=MixedP1(n=n), ...)`: the paper's $r = 1$ and rule (93).
- `FELeastSquares(n=64, max_iter=2000, tau=0.01, tol=1e-6, start="convex")` is `LeastSquaresSplitting(mixed=MixedP1(n=n), ...)`: $\tau = 0.01$, the first step of the paper's Table 5, stopped when $\psi$ changes by at most $10^{-8}$ in a step.

Both run on a 2D `Box` or `Disk` with Dirichlet data and refuse every other problem; `f` must be finite and non-negative at the interior vertices, so T3 and T33, infinite at a corner, run.
The default start is `"convex"`, not the paper's: on a convex problem the augmented Lagrangian reaches the same solution from both, but the least-squares splitting, which no constraint keeps convex, settles from the paper's start at a stationary point that is not convex at $1$% to $8.5$% of the vertices, with errors $50$ to $400$ times those from the convex start (`benchmarks/dean_glowinski.md`, Finding 3).

## Parameters

- `MixedP1.n`: cells per side of the bounding box, at least $2$.
- `r`: the augmentation parameter, positive; the paper takes $1$ and does not tune it.
- `tau`: the pseudo-time step, positive.
  Each step changes $\psi$ by about $\tau$ times the speed of the flow, so a small $\tau$ needs many steps; a root of the discrete equation is a fixed point for every $\tau$.
- `tol`, `max_iter`, `start`: as above.

## Known limits

- 2D only: the operators and the local steps are $2 \times 2$.
- The augmented Lagrangian needs $\psi \in H^2$: on T2, the sphere through the corner $(1, 1)$, it stops at $1000$ steps with the gap at $2.59$ (`benchmarks/comparison.md`, Finding 13), and the paper reports it divergent for $R = \sqrt 2$ and $\sqrt 2 + 10^{-2}$; on T20 it stops there too, with the gap at $0.149$.
  On problems without a classical solution (T7, $\det D^2 u = 1$ on the square) $\psi$ settles while the gap falls slowly and the multiplier keeps growing, so (93) is not reached in `max_iter` steps; at $h = 1/128$ the gap turns back up after $4000$ steps (`benchmarks/dean_glowinski.md`, Finding 6).
  The paper reads such a result as a solution in the least-squares sense of its Section 4.2.
- The least-squares splitting has no convexity constraint and settles at a non-convex stationary point from the paper's start on T1, T3 and T33; `evaluate`'s `nonconvex_fraction`, computed from $D^2_h \psi$ at the interior vertices, shows it.
  The augmented Lagrangian keeps $p$ positive semidefinite, but $D^2_h \psi$ can still be non-convex at a few vertices: $3$ of $129600$ on T2, and $2$% to $4.5$% on the fourth test at $h = 1/64$ and $1/128$.
- The linear steps are factorised by SuperLU, not the paper's conjugate gradient with fast Poisson preconditioning; the solution of each step is the same.
- The local least-squares step (132) starts Newton's method from $p^n$, as the paper says, but shifts each Newton matrix to positive definite and halves a step until it descends (an Armijo rule), so it finds a local minimiser of $\lvert m - b \rvert^2 / 2 + \tau (m_1 m_2 - f)^2 / 2$, $m$ and $b$ the eigenvalues of $q$ and $p^n$; where (132) has several roots, that need not be the root the paper's plain Newton converges to.
