# Spline element method

The spline element method of Awanou (2015, [Source paper](#source-paper)) discretises $\det D^2 u = f$ with piecewise polynomials of degree $d$ in Bernstein-Bezier form on a simplicial mesh, $C^0$ or $C^1$ across the facets, and solves the discrete equations by Newton's method for the vanishing moment problem or by the subharmonicity preserving iterations.
maesolvers ships the space as the scheme `SplineSpace`, the two iterations as `VanishingMomentNewton` and `SubharmonicIteration`, and the preset `SplineElement`, the natural iteration on $C^0$ quintics, the configuration of the paper's Table 2 (ADR 0004).
They live in `maesolvers.fem.splines`, need numpy and scipy, and scikit-fem (the `fem` extra) to mesh; the classes import without it.
Reproduction: [`benchmarks/awanou_splines.md`](../../benchmarks/awanou_splines.md).

```python
from maesolvers import T1, T35, SplineElement, SplineSpace, VanishingMomentNewton

result = SplineElement(n=2).solve(T1)  # the preset: Table 2 at h = 1/2
print(result.u.errors(T1.exact)["l2"])  # 3.48e-06
parts = VanishingMomentNewton(scheme=SplineSpace(n=2, degree=5), epsilon=0.0)
print(parts.solve(T35).info["iterations"])  # Newton on C^1 quintics in 3D: 4
```

## The space

The box is meshed with $n$ cells per side ($h = 1/n$ on the unit box, ADR 0001): in 2D each square is split into two triangles by a diagonal, in 3D each cube into the six tetrahedra around its diagonal from the lowest to the highest corner (Kuhn's subdivision), the paper's Domain 1 at $n = 1$; its $T_2$ is $n = 2$.
On a simplex $T$ with barycentric coordinates $\lambda$, a polynomial of degree $d$ is $\sum_{\lvert \alpha \rvert = d} c_\alpha B_\alpha$, $B_\alpha = \frac{d!}{\alpha!} \lambda^\alpha$, one coefficient per domain point $\xi_\alpha = \sum_k \alpha_k v_k / d$.
Cells that share a domain point share its coefficient, which makes the space $C^0$ (`smoothness=0`, the Lagrange elements of the paper's Tables 1 and 2).
`smoothness=1` adds, across each interior facet $F$ between $T_1$ and $T_2$, the conditions of Lai-Schumaker 2007 (Theorem 2.28): for each domain point at distance one from $F$ in $T_2$,

$$
c^{T_2}_{(1, \beta)} = \sum_j b_j\, c^{T_1}_{(0, \beta) + e_j},
$$

$b$ the barycentric coordinates of the vertex of $T_2$ opposite $F$ with respect to $T_1$.
The conditions are linear constraints $C c = r$ on the coefficients, many of them redundant around the interior vertices; the paper does not eliminate them but solves the saddle point problem $[K\ C^T; C\ 0]$ by an augmented Lagrangian iteration (Section 4.1).
`SplineSpace` does the same, as an iterative refinement of the saddle point problem through one factorisation of $K + C^T C / \mu$: each correction step shrinks the constraint residual by about $\mu / (\mu + s)$, $s$ the smallest eigenvalue of $C K^{-1} C^T$, and the limit does not depend on $\mu$.
`penalty` is $\mu$ relative to the largest diagonal entry of $K$; the default $10^{-9}$ needs three steps where $10^{-5}$, the order the paper quotes in its own scaling, needs sixty at $n = 32$, $d = 5$.

Integrals over a cell use the collapsed Gauss-Jacobi rule exact for polynomials of degree $\max(3d - 4, 2d) + 2$; the error norms use degree $2d + 6$.
The rule integrates Newton's term $(\operatorname{cof} D^2 u^k\, \nabla u^{k+1}) \cdot \nabla v$ exactly in 2D, where it has degree $3d - 4$, and in 3D only for $d \le 4$: there it has degree $4d - 6$, $14$ and $18$ for $d = 5$ and $6$ against the rule's $13$ and $16$.
The eight 3D solves with $d \ge 5$ that the review of #127 reran with a rule exact to that degree changed in no printed digit but one $H^2$ error, in its fifth ($8.6465 \times 10^{-3}$ against $8.6464 \times 10^{-3}$; log `rev127-mutants.log`, run Q, in `/jczhang02/maesolvers-data/logs/` on a100server).
The load $\int f v$ and the nonlinear right-hand sides take $f$ itself at the quadrature points, not the spline interpolant of $f$ that the paper's Section 4.1 prints in the load $M F$; with the interpolant the tables come no closer overall ([`benchmarks/awanou_splines.md`](../../benchmarks/awanou_splines.md), Finding 1).

### The boundary data

The paper imposes $u_h = g_h$ on the boundary with $g_h$ "the natural interpolant in $V_h$ of a smooth extension of $g$".
`boundary="fit"`, the default, takes for $g_h$ the spline of the space nearest to $g$ in the least-squares sense at the domain points of every cell, $g$ evaluated inside the box as its own smooth extension; for $C^0$ that is the Lagrange interpolant.
`boundary="interpolant"` takes the Lagrange interpolant of $g$ at the boundary domain points and imposes it with the $C^1$ conditions as one system $R c = G$, which is inconsistent for $C^1$ (the interpolant is only $C^0$ along the boundary); the augmented Lagrangian iteration with $M = I$ then converges to the solution with $G$ replaced by its projection on the range of $R$, which `SplineSpace` computes once.
Its solutions are not quite $C^1$: `info["smoothness_residual"]` reports the largest residual of the conditions.
It matches the paper's 3D tables where the fit does not, and on T2 in 2D Newton's method does not converge with it in $30$ steps at any $h$ from $1/2$ to $1/16$ ([`benchmarks/awanou_splines.md`](../../benchmarks/awanou_splines.md), Finding 3).

## The iterations

`SubharmonicIteration` is the Galerkin form of the paper's (21) in the space:

$$
\int \nabla u^{k+1} \cdot \nabla v = -\int \left( (\Delta u^k)^n + a (f - \det D^2 u^k) \right)^{1/n} v
$$

for every $v$ that vanishes on the boundary, $u^{k+1} = g_h$ there, $n$ the dimension, with the Laplacian and the Hessian of $u^k$ taken cell by cell.
`a=None` is $a = n^n$, the natural iteration (22); `a=2` in 2D the BFO iteration (24) after Benamou-Froese-Oberman 2010; `a=9` in 3D the paper's (26).
Since $n^n \det D^2 v \le (\Delta v)^n$ for a convex $v$, the right-hand side keeps $\Delta u^{k+1} \ge 0$; in even dimension the root is of the positive part.
The start solves $\Delta u = w f^{1/n}$ with $w = n^n$ as the paper's Section 4.3 prints it (`start_weight`); $w = n$ would solve $f = 1$ exactly with a quadratic.
The iteration stops when no coefficient changes by more than `tol`; the Bernstein basis is a partition of unity, so the iterates then differ by at most `tol` everywhere.

`VanishingMomentNewton` is Newton's method (3) for the vanishing moment problem $-\varepsilon \Delta^2 u + \det D^2 u = f$ with $u = g$ and $\Delta u = \varepsilon^2$ on the boundary, on $C^1$ splines only:

$$
\varepsilon \int \Delta u^{k+1} \Delta v + \int (\operatorname{cof} D^2 u^k\, \nabla u^{k+1}) \cdot \nabla v = -\int f v + \varepsilon^3 \int_{\partial \Omega} \frac{\partial v}{\partial n} + \frac{n - 1}{n} \int (\operatorname{cof} D^2 u^k\, \nabla u^k) \cdot \nabla v,
$$

from the solution of $-\varepsilon \Delta^2 u + \Delta u = n f^{1/n}$ with the same boundary conditions.
`epsilon=0` is undamped Newton's method for $\det D^2 u = f$ from the Poisson start, as in the paper's Tables 4 to 6.
Each step assembles and factorises a new matrix.

Both iterations record why they stopped in `info["stop"]`: `"converged"`, `"max_iter"`, or `"diverged"` for an iterate that is not finite or whose largest coefficient exceeds $10^{12}$ times the largest boundary coefficient (at least $1$); the result is then the last iterate before it.

## Parameters

- `SplineSpace(n=16, degree=5, smoothness=1, diagonal="positive", boundary="fit", penalty=1e-9)`: `degree` at least $2$, and $3$ for $C^1$; `diagonal="negative"` splits each square by the other diagonal, as the paper's Section 4.4 prints (2D only).
- `SubharmonicIteration(scheme, a=None, start_weight=None, max_iter=1000, tol=1e-10)`.
- `VanishingMomentNewton(scheme, epsilon=0.0, max_iter=100, tol=1e-10)`.
- `SplineElement(n=16, degree=5, smoothness=0, a=None, start_weight=None, max_iter=1000, tol=1e-10)` is `SubharmonicIteration(scheme=SplineSpace(n=n, degree=degree, smoothness=smoothness), ...)` with the default diagonal and boundary data.

The result's `u` is a `SplineFunction`: it evaluates the spline, its gradient and its Hessian at any points (outside the box with the polynomial of the nearest boundary cell) and its `errors(exact, gradient, hessian)` integrates the $L^2$, $H^1$ and $H^2$ errors cell by cell, the $H^m$ norms full norms as in the paper.
`nodes` are the mesh vertices, `node_hessian` the cell Hessians averaged at each vertex, weighted by volume.

## Source paper

- G. Awanou, "Spline element method for Monge-Ampere equations", BIT Numer. Math. 55 (2015) 625-646, doi 10.1007/s10543-014-0524-y; arXiv 1012.1775 (v2, 2013): the discrete problem (2) and Newton's method in the vanishing moment methodology (3) (Section 1), the full $H^m$ norms (Section 2), the spline element method with its constraints and augmented Lagrangian iteration (Section 4.1), the subharmonicity preserving iterations (21), (22), (24) and (26) (Section 4.2), the starts (Section 4.3), Tables 1 to 4 on its Tests 1 and 2, the catalogue's T1 and T2 (Section 4.4), and Tables 5 to 7 on its Test 3, T35 (Section 4.5).
- M.-J. Lai, L. L. Schumaker, *Spline Functions on Triangulations*, Cambridge University Press (2007): the $C^1$ conditions across a facet (Theorem 2.28).

`benchmarks/sources.md`, section 14, transcribes Tables 1 to 7.

## Known limits

- Dirichlet problems on 2D and 3D boxes only; the forms of ADR 0009 beyond $f(x)$ are refused.
- Every linear solve is a sparse LU factorisation; $C^1$ quintics at $n = 64$ in 2D are about $10^5$ coefficients, and 3D beyond $n = 4$ is slow.
- Newton's method ($\varepsilon = 0$) does not converge on T2 at $h = 1/16$ and $1/32$, one grid before it blows up in the paper's Table 4; the vanishing moment term with $\varepsilon = 10^{-2}$ converges at every $h$ to $1/64$, to an error of order $\varepsilon$, and with $\varepsilon = 10^{-3}$ it does not at $h = 1/8$ and $1/16$.
- The paper's numbers depend on choices it does not state (the stopping rule, $\mu$ and $M$, the mesh in 3D) and on one it states that its tables contradict (the diagonal); its start $\Delta u = n^n f^{1/n}$ is kept as printed; see the findings of the reproduction.
