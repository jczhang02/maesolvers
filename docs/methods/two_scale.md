# Two-scale method

The two-scale method of Nochetto, Ntogkas and Zhang (2019) discretises $\det D^2 u = f$ with continuous piecewise linear (P1) elements on a mesh of size $h$, and takes the second differences that enter the equation at a coarser scale $\delta$, so the stencil is wide in space but not tied to the grid: its ends lie anywhere in the mesh and take the value of the P1 function there.
maesolvers ships the discretisation as `TwoScale`, a `Scheme` part in the sense of ADR 0004, solved by `Newton`, and as the preset `FETwoScale` for that pair (ADR 0004); both live in `maesolvers.fem` and need the `fem` extra (scikit-fem) to solve, though they import without it.
The accurate operator and the filtered scheme of Nochetto and Ntogkas (2019), which build on it, are the scheme parts `TwoScaleAccurate` and `TwoScaleFiltered` and the preset `FETwoScaleFiltered`, in the same module family (`maesolvers.fem.two_scale_filtered`; below, "The accurate operator and the filtered scheme").
Reproduction: [`benchmarks/two_scale.md`](../../benchmarks/two_scale.md).

```python
import math

from maesolvers import (
    T1,
    T20,
    FETwoScale,
    FETwoScaleFiltered,
    Newton,
    TwoScale,
    TwoScaleAccurate,
)
from maesolvers.metrics import evaluate

result = FETwoScale(n=64).solve(T1)  # the preset, delta = h^(1/2)
same = Newton(scheme=TwoScale(n=64), max_iter=200).solve(T1)  # its parts
print(evaluate(result)["max"])  # 3.17e-03

h = 1 / 128  # the constants read off Table 1 (bottom)'s P and Figure 2
delta = 6.45 * 2**-7 * (h / 2**-7) ** 0.8
solver = FETwoScale(n=128, delta=delta, theta=(math.sqrt(2) * h) ** 0.4)
print(evaluate(solver.solve(T20))["max"])  # 9.05e-04, printed 9.0e-04

# The accurate operator alone, and the filtered scheme with Table 3's filter scale
accurate = Newton(scheme=TwoScaleAccurate(n=64), max_iter=200).solve(T1)
filtered = FETwoScaleFiltered(n=64, tau=0.62 * (1 / 64) ** 0.4).solve(T20)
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

## The accurate operator and the filtered scheme

Nochetto and Ntogkas (SIAM J. Sci. Comput. 41 (2019)) keep the unknowns, the values $\mathbf{U}$ at the vertices of the P1 mesh, and read them as two functions: $u^1$, the P1 function on the mesh $\mathcal{T}_h$ of size $h$, and $u^2$, the continuous piecewise quadratic (P2) function on the mesh $\mathcal{T}_{2h}$ of $n / 2$ cells per side whose red refinement is $\mathcal{T}_h$, so that the vertices and edge midpoints of $\mathcal{T}_{2h}$ are the vertices of $\mathcal{T}_h$ and the two functions have the same number of degrees of freedom (the paper's Section 3.1).
The monotone operator $T_{\varepsilon,m}$ (1.4) is `TwoScale` above, on $u^1$, at its scale $\delta_m$ and angle step $\theta_m$.

The accurate operator $T_{\varepsilon,a}$ (1.6), `TwoScaleAccurate`, takes the same min over frames of $a^+ b^+ - a^- - b^-$, of the five-point second differences (1.5) of $u^2$,

$$
\nabla^2_{\delta_a} u^2(x_i; v) = \frac{-u^2(x_i + r v) + 16 u^2(x_i + \tfrac{r}{2} v) - 30 u^2(x_i) + 16 u^2(x_i - \tfrac{r}{2} v) - u^2(x_i - r v)}{3 r^2}, \qquad r = \min(\delta_a, \operatorname{dist}(x_i, \partial \Omega)),
$$

along the frames of `two_scale_directions` at its own angle step $\theta_a$; a vertex uses $8 D$ points, which the paper counts as $P = 8 (D - 1)$.
The value of $u^2$ at an end is the combination of the six nodes of the coarse triangle that holds it, with the quadratic Lagrange weights $\lambda (2 \lambda - 1)$ and $4 \lambda_i \lambda_j$ (`p2_weights`); on a box the triangles are found by arithmetic, not by search, and `five_point_operators` assembles all the differences into one sparse matrix, built once per mesh.
The paper's quadratic elements are isoparametric at a curved boundary; on a box they are affine (its Section 3.1), so P2 Lagrange elements on $\mathcal{T}_{2h}$ are the paper's elements there, and that is why only a `Box` is supported.
The difference is exact on quadratics and of order $r^4$ plus the interpolation error over $r^2$ on smooth functions (Lemma 5.8), so $T_{\varepsilon,a}$ is consistent to higher order than $T_{\varepsilon,m}$, with $\delta_a = h^{1/2}$ the optimal choice for a smooth $u$ (Remark 5.9).
Its weights have both signs, so $T_{\varepsilon,a}$ is not monotone and the paper proves no convergence for it.

The filtered scheme $T_{\varepsilon,f}$ (1.7), `TwoScaleFiltered`, combines the two:

$$
T_{\varepsilon,f}[\mathbf{U}](x_i) = T_{\varepsilon,m}[u^1](x_i) + \tau F\Big(\frac{T_{\varepsilon,a}[u^2](x_i) - T_{\varepsilon,m}[u^1](x_i)}{\tau}\Big) = f(x_i),
$$

with the filter $F_\sigma$ (2.2), the identity on $[-1, 1]$, $0$ beyond $1 + \sigma$ in absolute value and linear in the band between, where $f > 0$, and the nonsymmetric $\widetilde F_\sigma$ (2.5), equal to $F_\sigma$ for $s \le 0$ and to $0$ for $s > 0$, where $f$ touches zero, so that $T_{\varepsilon,m}[u^1] \ge 0$ and $u^1$ stays discretely convex (`two_scale_filter`).
At $\sigma = 1$, $F_\sigma$ is the filter of Froese and Oberman (`filter_function`, `docs/methods/filtered.md`); the paper takes $\sigma = 10^{-4}$, so the band is thin and the filter all but switches.
So $T_{\varepsilon,f}$ is $T_{\varepsilon,a}$ where the two operators differ by at most $\tau$, and $T_{\varepsilon,m}$ where they differ by more than $(1 + \sigma) \tau$; the paper calls the vertices where the filter is not the identity the active set, where "the monotone operator dominates".
Since $\lvert T_{\varepsilon,f} - T_{\varepsilon,m} \rvert \le \tau$, the scheme is almost monotone, a solution exists (Lemma 6.2, for $\tau < f_0 \le \min f$ with $F_\sigma$, for any $\tau > 0$ with $\widetilde F_\sigma$) and, on a uniformly convex domain, solutions converge uniformly to the viscosity solution as $\varepsilon = \varepsilon(h) \to 0$, with $\varepsilon$ the mesh size and the scales of both operators (Theorem 6.7); they need not be unique (Remark 6.3), and two of them differ by an amount that the filter scale $\tau$ controls (Lemma 6.4).
The filter scale $\tau$ is the paper's choice per example: $6 e^2 h$ on T1, $0.62\, h^{2/5}$ on T20 and $13 e^2 h^{2/5}$ on T2, sized to the consistency error of $T_{\varepsilon,m}$.

`Newton` solves both schemes, with semi-smooth Jacobians: `TwoScaleAccurate.jacobian` differentiates the frame that attains the minimum, as `TwoScale.jacobian` does, but its rows have entries of both signs, so it is not an M-matrix; `TwoScaleFiltered.jacobian` is $\operatorname{diag}(1 - F') J_m + \operatorname{diag}(F') J_a$, with the slope $F'$ of the filter, $1$ on the identity, $0$ beyond the band and $-1 / \sigma$ inside it (`two_scale_filter_slope`); a corner takes the piece nearer the identity, the paper's "treat all the corners of the filter $F_\sigma$ similarly to the min and max functions" (Section 4.1).
Both solve each step's system by BiCGSTAB with Jacobi scaling, then GMRES, then LU (`solve_m_matrix`); the paper names only "an iterative method like conjugate gradient" for very fine meshes, and says that the worse sparsity pattern of $T_{\varepsilon,a}$, a wider bandwidth with more nonzeros, makes a direct solver "a less favorable option" there (Section 3.2, p. B302).
The start is the P1 Galerkin solution of $\Delta u_0 = 2 \sqrt f$, as for `TwoScale`; the paper starts its smooth and discontinuous examples from $\Delta u_0 = \sqrt{2 f}$ on the coarsest mesh and from the previous mesh's $u^2$ on the finer ones, which `benchmarks/run_two_scale_filtered.py` does.

`FETwoScaleFiltered(n, delta, theta, delta_a, theta_a, tau, sigma, symmetric, max_iter, tol)` is `Newton(scheme=TwoScaleFiltered(monotone=TwoScale(n=n, delta=delta, theta=theta), accurate=TwoScaleAccurate(n=n, delta=delta_a, theta=theta_a), tau=tau, sigma=sigma, symmetric=symmetric), max_iter=200, tol=tol)`; it takes no `start`.
The solution of either scheme is $u^2$: `Result.nodes` are all vertices of $\mathcal{T}_h$, `values` the vertex values, `u` the quadratic function and `hessian` its Hessian, constant on each coarse triangle, with `node_hessian` its average over the coarse triangles at a vertex.
`Result.info` holds, for `TwoScaleAccurate`, `h`, `delta`, `theta`, `frames` ($D$), `points` ($8 D$), `residual_max` and `min_reach`, and for `TwoScaleFiltered`, `h`, the scales and frames of both parts (`delta_m`, `theta_m`, `frames_m`, `delta_a`, `theta_a`, `frames_a`), `tau`, `sigma`, `symmetric`, `active` (the vertices where the filter is not the identity), `band` (those inside the band), `residual_max` and `min_reach`.

## Source paper

- R. H. Nochetto, D. Ntogkas, W. Zhang, "Two-scale method for the Monge-Ampere equation: convergence to the viscosity solution", Math. Comp. 88 (2019) 637-664, doi 10.1090/mcom/3353: the second differences (2.1), the discrete equation (2.4), discrete convexity, monotonicity and the comparison principle (Lemmas 2.2 to 2.4), existence and uniqueness (Lemma 3.1), the semi-smooth Newton method (Section 6.1), and Tables 1 and 2 on the smooth T1, T20 with its discontinuous Hessian, and T2 with its unbounded $f$.
- R. H. Nochetto, D. Ntogkas, "Convergent two-scale filtered scheme for the Monge-Ampere equation", SIAM J. Sci. Comput. 41 (2019) B295-B319, doi 10.1137/18M1191634: the same operator as $T_{\varepsilon,m}$ (1.4), whose columns of Tables 1 and 4 repeat the Math. Comp. tables and add $h = 2^{-9}$ on T1 and T20; the accurate operator $T_{\varepsilon,a}$ (1.5), (1.6), the filters (2.2) and (2.5), the filtered scheme (1.7), its consistency (Lemma 5.8, Remark 5.9), existence and convergence (Lemma 6.2, Theorem 6.7), and Tables 1 to 4 on T1, T20 and T2.

`benchmarks/sources.md`, sections 11 and 12, transcribes the tables and the constants we read from them.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `TwoScale` | `n` | $64$ | cells per side of the mesh over the bounding box, at least $2$ |
| `TwoScale` | `delta` | `None`: $h^{1/2}$ | the coarse scale $\delta$ of the second differences |
| `TwoScale` | `theta` | `None`: $(\pi / 2) (\sqrt 2 h)^{1/2}$ | the angle between consecutive frames, below $\pi / 2$ |
| `TwoScaleAccurate` | `n` | $64$ | cells per side of the box, even, at least $2$ |
| `TwoScaleAccurate` | `delta` | `None`: $h^{1/2}$ | the coarse scale $\delta_a$ of the five-point differences |
| `TwoScaleAccurate` | `theta` | `None`: $3.5 h^{2/3}$ | the angle step $\theta_a$, below $\pi / 2$ |
| `TwoScaleFiltered` | `monotone` | required | a `TwoScale`, the monotone operator |
| `TwoScaleFiltered` | `accurate` | required | a `TwoScaleAccurate` with the same `n` |
| `TwoScaleFiltered` | `tau` | `None`: $6 e^2 h$ | the filter scale $\tau$ |
| `TwoScaleFiltered` | `sigma` | $10^{-4}$ | the width $\sigma$ of the filter's band |
| `TwoScaleFiltered` | `symmetric` | `None`: $F_\sigma$ if $f > 0$ at every unknown, else $\widetilde F_\sigma$ | the filter, (2.2) or (2.5) |
| `Newton` | `max_iter` | $50$ (`FETwoScale`, `FETwoScaleFiltered`: $200$) | most steps |
| `Newton` | `tol` | $10^{-10}$ | largest residual, relative to $\max(1, \max \lvert f \rvert)$ |

The defaults are the rates of the paper's smooth example, $\delta, \theta \approx h^{1/2}$: $\delta = h^{1/2}$ is its literal "$\delta = h^\alpha$", and $\theta$ takes the constant that gives the paper's number of points at $h = 2^{-5}$ to $2^{-8}$, since the literal $\theta = h^{1/2}$ gives twice as many (`benchmarks/two_scale.md`, Finding 5); $\sqrt 2 h$ is the diameter of the triangles.
For its example with a discontinuous Hessian the paper takes $\delta = O(h^{4/5})$ and $\theta = O(h^{2/5})$; pass them as `delta` and `theta`, as `benchmarks/run_two_scale.py` does.
`FETwoScale(n=n, delta=d, theta=t, tol=e)` is `Newton(scheme=TwoScale(n=n, delta=d, theta=t), max_iter=200, tol=e)`; it takes no `start`.
`Result.info` holds `h`, `delta`, `theta`, `frames` ($D$), `points` ($4 D$), `residual_max` and `min_reach`, the smallest $\rho \delta / h$.
`FETwoScaleFiltered` takes the fields of both parts flat: `n`, `delta` and `theta` of `TwoScale`, `delta_a` and `theta_a` of `TwoScaleAccurate`, `tau`, `sigma` and `symmetric` of `TwoScaleFiltered`, then `max_iter` and `tol`.
The accurate operator's defaults are those of the paper's smooth example: $\delta_a = h^{1/2}$ is Remark 5.9's, and $\theta_a = 3.5 h^{2/3}$ gives the paper's $P = 56$, $88$, $144$, $224$ at $h = 2^{-6}$ to $2^{-9}$ (Table 1), where the $\theta_a = h$ that the consistency estimate suggests would give $P = 800$ at $h = 2^{-6}$; the paper prints neither $\delta_a$ nor $\theta_a$.
On T20 the paper's $P$ are those of the monotone rules at $2 h$, $\delta_a = 6.45 h_7 (2 h / h_7)^{4/5}$ and $\theta_a = (2 \sqrt 2 h)^{2/5}$, which `run_two_scale_filtered.py` passes (`benchmarks/two_scale.md`).

## Known limits

- Only 2D, on a `Box` or a `Disk`, with a `Dirichlet` boundary: `solve` raises `UnsupportedProblemError` for a transport boundary (T12), a box in 3D (T9) or another domain such as an ellipse.
  The paper's method is defined in any dimension; the frames of `two_scale_directions` and the distance to the boundary are 2D here.
- The paper's literal scales, $\delta = h^\alpha$ and $\theta = h^\beta$, contradict its own number of points and Figure 2, so the constant of $\theta$, and of $\delta$ on T20, are read off those, and the error depends on them: on T20 the literal $\delta = h^{4/5}$, a stencil $2$ to $3$ cells long, gives errors up to $3.5$ times those with the constant read off Figure 2, and moving that constant by $0.15$% moves one of four errors off the printed digits (`benchmarks/two_scale.md`, Findings 2 and 5).
  So T20 is at the order-of-magnitude level, exact at the constant read off Figure 2, $\delta = 6.45 h$ at $h = 2^{-7}$, and a mismatch at the $\delta / h \approx 7$ the paper's text states (Finding 2).
  The defaults suit smooth solutions; there is no rule that picks the constants from the problem.
- `Result.node_hessian` is not a quantity of the method: P1 has no Hessian, so at an interior vertex it is the least-squares fit to the second differences along the $2 D$ directions (`fit_hessian` of the semi-Lagrangian scheme), NaN at the boundary vertices.
  On a convex function those differences overestimate the curvature between vertices ($I_h w \ge w$), so the fit can be off even on a quadratic, and where they are nearly all $0$ it can be indefinite; `evaluate`'s `nonconvex_fraction` and `eigmin` measure the fit.
  JC ruled on #73 to keep this fit for the semi-Lagrangian scheme, whose Hessian of the maximising frame was measured as the alternative and not adopted (`feng_jensen2017.md`, Known limits); that alternative was not measured for `TwoScale`, and `FETwoScale` keeps the fit too.
- $f$ must be finite and nonnegative at the interior vertices; `discretize` raises `ValueError` otherwise.
  On T2, where $f$ is infinite at the corner $(1, 1)$, a boundary vertex, the method runs, but the error falls at orders $0.53$ to $0.61$ and the Newton steps grow, to $33$ at $h = 2^{-8}$ (`benchmarks/two_scale.md`, Finding 3).
- The cost is in locating the $4 D$ stencil ends of every vertex in the mesh, which `discretize` does once, and in the Newton steps' Krylov solves; a solve on T1 takes about $17$ s at $h = 2^{-8}$ and $2$ minutes at $2^{-9}$ on one thread of a loaded server (`benchmarks/two_scale.csv`).
  The second differences are stored as a sparse matrix of $2 D (n - 1)^2$ rows and up to $7$ nonzeros each.
- `TwoScaleAccurate`, `TwoScaleFiltered` and `FETwoScaleFiltered` take only a 2D `Box` with a `Dirichlet` boundary and the equation form $f(x)$, and an even `n`: the quadratic elements live on the mesh of $n / 2$ cells per side, whose red refinement is the P1 mesh, and they are affine only on a polygon.
  The comparison table runs `FETwoScaleFiltered` at $n = 360$ for that reason.
- $T_{\varepsilon,a}$ is not monotone, and the paper proves nothing for it alone; its Jacobian has entries of both signs, so it is not an M-matrix, and the Krylov solvers of `solve_linear` have no guarantee on it.
- The filtered scheme can have several solutions (the paper's Remark 6.3), and `Newton` reaches different ones from different starts: on T1 at $h = 2^{-6}$ two of them have max errors $1.34 \times 10^{-3}$ and $9.37 \times 10^{-4}$ (`benchmarks/two_scale.md`, Finding 8).
- `Newton` can stop short of its tolerance on $T_{\varepsilon,f}$, when no halved step decreases the max residual, often with vertices in the filter's band, where its slope is $-1 / \sigma = -10^4$: on T1 from each start at one $h$ or two of $2^{-6}$ to $2^{-9}$, and at $n = 360$ in the comparison table, and on T2 at $h = 2^{-8}$ from the paper's start, at a max residual of $13.3$ (Finding 9).
  On $T_{\varepsilon,a}$ at $h = 2^{-9}$ on T1 the default tolerance, $10^{-10} \max(1, \max f)$, is below the level where the residual stalls, $7.3 \times 10^{-9}$, which an estimate puts near the rounding error of the five-point differences at the vertices next to the boundary.
- On T1 our $T_{\varepsilon,f}$ error is $2.6$ to $6.0$ times the SISC paper's (Table 2), with an active set $1.75$ to $3.17$ times as large, in the boundary layer where $T_{\varepsilon,m}$ is far from $f$; on T2 it is no better than $T_{\varepsilon,m}$ and $2.4$ to $2.5$ times the paper's at the coarse meshes; on T20 it is $0.92$ to $0.99$ times the paper's from $h = 2^{-6}$ on, but its first order, from $2^{-5}$, misses the paper's by $0.35$ (Findings 7, 10 and 11).
- A solve costs more than one of `TwoScale`: on one thread at $h = 2^{-9}$, $6$ to $14$ minutes for either scheme on T1 and T20, against $2$ to $3$ for $T_{\varepsilon,m}$ alone; each vertex stores $8 D_a$ points of the quadratic function, each a combination of six nodes.
- On T1 at $h = 2^{-9}$ the error keeps falling at order $1$, where the SISC paper's saturates at $6.4 \times 10^{-4}$, and its largest error lies in the interior, $9 \delta$ from the boundary, not in the boundary layer where the paper finds its own (`benchmarks/two_scale.md`, Finding 6).
