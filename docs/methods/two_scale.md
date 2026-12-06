# Two-scale method

The two-scale method of Nochetto, Ntogkas and Zhang (2019) discretises $\det D^2 u = f$ with continuous piecewise linear (P1) elements on a mesh of size $h$, and takes the second differences that enter the equation at a coarser scale $\delta$, so the stencil is wide in space but not tied to the grid: its ends lie anywhere in the mesh and take the value of the P1 function there.
maesolvers ships the discretisation as `TwoScale`, a `Scheme` part in the sense of ADR 0004, solved by `Newton`, and as the preset `FETwoScale` for that pair (ADR 0004); both live in `maesolvers.fem` and need the `fem` extra (scikit-fem) to solve, though they import without it.
Reproduction: [`benchmarks/two_scale.md`](../../benchmarks/two_scale.md).

```python
import math

from maesolvers import T1, T20, FETwoScale, Newton, TwoScale
from maesolvers.metrics import evaluate

result = FETwoScale(n=64).solve(T1)  # the preset, delta = h^(1/2)
same = Newton(scheme=TwoScale(n=64), max_iter=200).solve(T1)  # its parts
print(evaluate(result)["max"])  # 3.17e-03

h = 1 / 128  # the constants of the paper's Table 1 (bottom)
delta = 6.45 * 2**-7 * (h / 2**-7) ** 0.8
solver = FETwoScale(n=128, delta=delta, theta=(math.sqrt(2) * h) ** 0.4)
print(evaluate(solver.solve(T20))["max"])  # 9.05e-04, printed 9.0e-04
```

## The discretisation

The unknowns are the values of a P1 function $u_h$ at the interior vertices of `domain_mesh(domain, n)`, $n$ cells per side of the domain's bounding box ($h = 1/n$ on the unit square, ADR 0001); the boundary vertices carry the Dirichlet data $g$.
On a box each square of the grid is cut along its diagonal from the lower to the upper corner, the mesh of the paper's Figure 2; a disk is meshed by rings, its boundary vertices on the circle.

At an interior vertex $x_i$ the second difference at the coarse scale $\delta$ along a unit vector $v$ is (2.1)

$$
\nabla^2_\delta u_h(x_i; v) = \frac{u_h(x_i + \rho \delta v) - 2 u_h(x_i) + u_h(x_i - \rho \delta v)}{\rho^2 \delta^2},
$$

where $0 < \rho \le 1$ is the largest number with $x_i \pm \rho \delta v$ in the meshed domain $\Omega_h$ for every direction, so $\rho \delta = \min(\delta, \operatorname{dist}(x_i, \partial \Omega_h))$, one value per vertex.
The value of $u_h$ at an end is the barycentric combination of the vertices of the triangle that holds it (`barycentric_weights`, through scikit-fem's element finder); `two_scale_operators` assembles all these differences into one sparse matrix, built once per mesh.
On a disk, $\partial \Omega_h$ is the inscribed polygon, as in the paper, which requires the boundary vertices to lie on $\partial \Omega$.

The directions come in orthogonal frames $(v, v^\perp)$: `two_scale_directions(theta)` takes $v_k = (\cos k \theta, \sin k \theta)$ for $k = 0, \dots, D - 1$, $D = \lceil (\pi / 2) / \theta \rceil$, so the frames step by $\theta$ from the axis and the last one stops short of $90^\circ$, the construction of the paper's Figure 2 (`benchmarks/sources.md`, section 11).
A vertex then uses $4 D$ points; the paper's $P = 4 (D - 1)$ counts $4$ fewer (`benchmarks/two_scale.md`, Finding 1).

With $a$, $b$ the second differences along a frame, the equation at $x_i$ is (2.4)

$$
T_\varepsilon[u_h](x_i) = \min_{(v, v^\perp)} \big( a^+ b^+ - a^- - b^- \big) = f(x_i), \qquad a^+ = \max(a, 0), \ a^- = -\min(a, 0)
$$

(`two_scale_values`).
The value is nondecreasing in $a$ and $b$ and the interpolation weights are nonnegative, so the discretisation is monotone (the paper's Lemma 2.3), it has a discrete comparison principle (Lemma 2.4), and its solution exists and is unique (Lemma 3.1).
Where $T_\varepsilon \ge 0$ every second difference is nonnegative (Lemma 2.2), so a solution is discretely convex: convex along every direction of the stencil, at the coarse scale, which is weaker than convexity of $u_h$ itself.
The paper proves uniform convergence to the viscosity solution as $\delta \to 0$, $h / \delta \to 0$ and $\theta \to 0$, and its reference [30] (Nochetto-Ntogkas-Zhang, "Two-scale method for the Monge-Ampere equation: pointwise error estimates", IMA J. Numer. Anal., doi 10.1093/imanum/dry026) proves rates that pick $\delta$ and $\theta$ as powers of $h$ according to the regularity of $u$.

## Newton's method

`Newton` solves the discrete equations as the paper does (Section 6.1), by a semi-smooth Newton method: at each vertex its `jacobian` differentiates the frame that attains the minimum (Danskin's theorem) with the slant derivatives of the positive and negative parts, $1$ for a strictly positive difference and $-1$ for a nonpositive one (`two_scale_slopes`), so the row of $a^+ b^+ - a^- - b^-$ is $b^+ \partial a$ where $a > 0$ and $\partial a$ where $a \le 0$, and likewise in $b$.
Each partial derivative is nonnegative, and $\partial a$ is a negative centre plus nonnegative weights summing to the same, so $-J$ is an M-matrix: positive diagonal, nonpositive off-diagonal, diagonally dominant.
Its rows reach $\delta / h$ cells away, where a sparse LU factorisation fills in, so `TwoScale.solve_linear` solves each step by BiCGSTAB with Jacobi scaling (`solve_m_matrix`, at most `KRYLOV_BUDGET` $= 2000$ steps, then restarted GMRES, then LU); `Newton` calls a scheme's `solve_linear` where the scheme has one and `spsolve` otherwise, so no other scheme changes.
The steps are halved until the max residual decreases, and Newton stops when it is at most `tol` $\cdot \max(1, \max \lvert f \rvert)$.
It starts from the P1 Galerkin solution of $\Delta u_0 = 2 \sqrt f$ with the Dirichlet data, the load integrated by the vertex rule (`TwoScale.solve_laplace`).

The paper's solver differs in four ways: it starts from $\Delta u_0 = (d! f)^{1/d} = \sqrt{2 f}$, and on its examples with a smooth and a discontinuous Hessian only on the coarsest mesh, interpolating the previous mesh's solution on the finer ones; it damps the step until the $L^2$ norm of the residual decreases; it stops when that norm has fallen by $10^{-8}$; and it solves the linear systems by MATLAB's backslash.
Since the discrete solution is unique, these change the number of Newton steps, not the error (`benchmarks/two_scale.md`, Finding 4).

## Source paper

- R. H. Nochetto, D. Ntogkas, W. Zhang, "Two-scale method for the Monge-Ampere equation: convergence to the viscosity solution", Math. Comp. 88 (2019) 637-664, doi 10.1090/mcom/3353: the second differences (2.1), the discrete equation (2.4), discrete convexity, monotonicity and the comparison principle (Lemmas 2.2 to 2.4), existence and uniqueness (Lemma 3.1), the semi-smooth Newton method (Section 6.1), and Tables 1 and 2 on the smooth T1, T20 with its discontinuous Hessian, and T2 with its unbounded $f$.
- R. H. Nochetto, D. Ntogkas, "Convergent two-scale filtered scheme for the Monge-Ampere equation", SIAM J. Sci. Comput. 41 (2019) B295-B319, doi 10.1137/18M1191634: the same operator as $T_{\varepsilon,m}$ (1.4), whose columns of Tables 1 and 4 repeat the Math. Comp. tables and add $h = 2^{-9}$ on T1 and T20.

`benchmarks/sources.md`, sections 11 and 12, transcribes the tables and the constants we read from them.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `TwoScale` | `n` | $64$ | cells per side of the mesh over the bounding box, at least $2$ |
| `TwoScale` | `delta` | `None`: $h^{1/2}$ | the coarse scale $\delta$ of the second differences |
| `TwoScale` | `theta` | `None`: $(\pi / 2) (\sqrt 2 h)^{1/2}$ | the angle between consecutive frames, below $\pi / 2$ |
| `Newton` | `max_iter` | $50$ (`FETwoScale`: $200$) | most steps |
| `Newton` | `tol` | $10^{-10}$ | largest residual, relative to $\max(1, \max \lvert f \rvert)$ |

The defaults are the rates of the paper's smooth example, $\delta, \theta \approx h^{1/2}$: $\delta = h^{1/2}$ is its literal "$\delta = h^\alpha$", and $\theta$ takes the constant that gives the paper's number of points at $h = 2^{-5}$ to $2^{-8}$, since the literal $\theta = h^{1/2}$ gives twice as many (`benchmarks/two_scale.md`, Finding 5); $\sqrt 2 h$ is the diameter of the triangles.
For its example with a discontinuous Hessian the paper takes $\delta = O(h^{4/5})$ and $\theta = O(h^{2/5})$; pass them as `delta` and `theta`, as `benchmarks/run_two_scale.py` does.
`FETwoScale(n=n, delta=d, theta=t, tol=e)` is `Newton(scheme=TwoScale(n=n, delta=d, theta=t), max_iter=200, tol=e)`; it takes no `start`.
`Result.info` holds `h`, `delta`, `theta`, `frames` ($D$), `points` ($4 D$), `residual_max` and `min_reach`, the smallest $\rho \delta / h$.

## Known limits

- Only 2D, on a `Box` or a `Disk`, with a `Dirichlet` boundary: `solve` raises `UnsupportedProblemError` for a transport boundary (T12), a box in 3D (T9) or another domain such as an ellipse.
  The paper's method is defined in any dimension; the frames of `two_scale_directions` and the distance to the boundary are 2D here.
- The paper's literal scales, $\delta = h^\alpha$ and $\theta = h^\beta$, contradict its own number of points and Figure 2, so the constant of $\theta$, and of $\delta$ on T20, are read off those, and the error depends on them: on T20 the literal $\delta = h^{4/5}$, a stencil $2$ to $3$ cells long, gives errors up to $3.5$ times those with the constant read off Figure 2, and moving that constant by $0.15$% moves one of four errors off the printed digits (`benchmarks/two_scale.md`, Findings 2 and 5).
  So T20 is at the order-of-magnitude level, exact at the constant read off Figure 2, $\delta = 6.45 h$ at $h = 2^{-7}$, and a mismatch at the $\delta / h \approx 7$ the paper's text states (Finding 2).
  The defaults suit smooth solutions; there is no rule that picks the constants from the problem.
- `Result.node_hessian` is not a quantity of the method: P1 has no Hessian, so at an interior vertex it is the least-squares fit to the second differences along the $2 D$ directions (`fit_hessian` of the semi-Lagrangian scheme), NaN at the boundary vertices.
  On a convex function those differences overestimate the curvature between vertices ($I_h w \ge w$), so the fit can be off even on a quadratic, and where they are nearly all $0$ it can be indefinite; `evaluate`'s `nonconvex_fraction` and `eigmin` measure the fit.
- $f$ must be finite and nonnegative at the interior vertices; `discretize` raises `ValueError` otherwise.
  On T2, where $f$ is infinite at the corner $(1, 1)$, a boundary vertex, the method runs, but the error falls at orders $0.53$ to $0.61$ and the Newton steps grow, to $33$ at $h = 2^{-8}$ (`benchmarks/two_scale.md`, Finding 3).
- The cost is in locating the $4 D$ stencil ends of every vertex in the mesh, which `discretize` does once, and in the Newton steps' Krylov solves; a solve on T1 takes about $17$ s at $h = 2^{-8}$ and $2$ minutes at $2^{-9}$ on one thread of a loaded server (`benchmarks/two_scale.csv`).
  The second differences are stored as a sparse matrix of $2 D (n - 1)^2$ rows and up to $7$ nonzeros each.
- The accurate operator and the filtered two-scale scheme of Nochetto and Ntogkas (SIAM J. Sci. Comput. 41 (2019) B295-B319) are not implemented; issue #130 proposes them.
- On T1 at $h = 2^{-9}$ the error keeps falling at order $1$, where the SISC paper's saturates at $6.4 \times 10^{-4}$ (`benchmarks/two_scale.md`, Finding 6).
