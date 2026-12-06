# Meshfree monotone scheme of Froese 2017

The meshfree scheme of Froese (2017) solves the prescribed Gaussian curvature equation $\det D^2 u = \kappa(x) (1 + \lvert \nabla u \rvert^2)^2$ in 2D, and with it $\det D^2 u = f(x)$, by a monotone finite-difference scheme on a point cloud: a uniform grid inside the domain and many more points on its boundary.
Its second differences are wide-stencil differences along a finite set of directions, each built from one neighbour in each quadrant around the direction, so they need no grid point on the line; the gradient is the upwind approximation of the eikonal equation on the same stencils.
maesolvers ships it as the scheme `Meshfree`, solved by `Newton`, and the preset `FDMeshfree` (ADR 0004).
It declares the equation form `rhs_gradient` (ADR 0009), so it solves a problem whose `f` is an `RHS` of $\nabla u$, such as T60.
Reproduction: [`benchmarks/froese_meshfree.md`](../../benchmarks/froese_meshfree.md).

```python
from maesolvers import T1, T59, T60, FDMeshfree, Meshfree, Newton
from maesolvers.metrics import evaluate

result = FDMeshfree(n=64).solve(T60)  # the unit hemisphere, curvature 1
print(result.info["frames"], result.info["boundary_points"])
kink = FDMeshfree(n=64).solve(T59)  # a Lipschitz surface of curvature 0
smooth = Newton(scheme=Meshfree(n=64, frames=4), max_iter=200).solve(T1)
print(evaluate(smooth)["max"])
```

## The scheme

The points (`point_cloud(domain, n, clearance, boundary_density)`): the grid points $x_0 + h k$ over the bounding box, with $n$ cells across its shorter side ($h = 1/n$ on the unit square and on the half disc, ADR 0001), that lie in the open domain at least `clearance` $\times h$ from its boundary; and boundary points, with $M = \lceil c h^{-3/2} \rceil + 2$ for `boundary_density` $c$: on a straight side $M$ points per length $2$, ends included, and on a circle $4M$ points equally spaced in angle.
On the half disc $x > 0$, $\lvert x \rvert < 1$, at $h = 2^{-3}$ this is the cloud of the paper's Figure 3: $81$ grid points, $93$ points on the side and $187$ on the arc, the arc's two ends shared with the side, $278$ boundary points in all.
The grid points carry the unknowns; the boundary points carry the Dirichlet data, the paper's eq. (25).

The directions: $K$ frames, $K = \lceil h^{-1/4} \rceil$ unless `frames` is given, $d\theta = \pi / (2K)$, and the $2K$ directions $\nu_m$ at the angles $m\,d\theta$, $m = 1, \dots, 2K$; frame $j$ is $\lbrace \nu_j, \nu_{j+K} \rbrace$, two directions a right angle apart, and the last frame is the axes.

The stencil (`quadrant_neighbours`): around a grid point $x_0$ and a direction $\nu$, the neighbours within the search radius $\delta = h(1 + \cos(d\theta/2) \cot(d\theta/2) + \sin(d\theta/2))$ have the coordinates $C = (x - x_0) \cdot \nu$, $S = (x - x_0) \cdot \nu^\perp$; in each quadrant, $[0, \pi/2)$ to $[3\pi/2, 2\pi)$ from $\nu$, the neighbour with the least $\sin^2$ of its angle to the line is chosen, the nearest on a tie.
A grid point with an empty quadrant for some direction leaves the cloud, and the search is repeated (the meshfree preprint below, Section 4.1).

The second difference (`second_difference_weights`) is $D_{\nu\nu} u(x_0) = \sum_{j=1}^4 a_j (u(x_j) - u(x_0))$, with the paper's coefficients: $a_j \ge 0$, so it is monotone, and $\sum a_j C_j = \sum a_j S_j = 0$, $\tfrac12 \sum a_j C_j^2 = 1$, so it is exact on linear functions and on $\tfrac12 (x \cdot \nu)^2$.
Where the neighbour of the first quadrant lies on the line, that of the fourth has weight $0$, and likewise the second where the third lies on the line; on the grid, away from the boundary, the difference along an axis or a diagonal is the centred 3-point one.

The gradient (`gradient_weights`, `upwind_gradient`): along each axis $e_i$, the stencil of $e_i$ gives two one-sided differences with weights $b_j \le 0$, one ahead, exact for $-\partial_i u$ on linear functions, and one behind, exact for $\partial_i u$.
The upwind approximation of $\lvert \partial_i u \rvert$ is the largest of the two and $0$, the monotone approximation of the eikonal equation, and $p_i$ takes the sign of the branch that attains it, so $\lvert p \rvert^2$ is the paper's $\lvert D^h u \rvert^2$ and $p$ is exact on linear functions.

The discrete equation at a grid point is the paper's eq. (24) with its sign turned:

$$
\min\left( \det{}^h - F(x, p^h),\ \lambda_1^h \right) = 0, \qquad \det{}^h = \min_{j} \Phi(D_{\nu_j \nu_j} u, D_{\nu_{j+K} \nu_{j+K}} u), \qquad \lambda_1^h = \min_m D_{\nu_m \nu_m} u,
$$

with $\Phi(a, b) = a^+ b^+ + \kappa (\min(a, 0) + \min(b, 0))$, the frame value of `Monotone17` (`frame_values`), $\kappa = \sqrt{\max(f, \bar f, 1)}$.
The paper's determinant is $\min_j a^+ b^+$; the continuation below zero changes no root, since a root needs $\lambda_1^h \ge 0$, where every second difference is nonnegative and $\Phi(a, b) = a^+ b^+$; but it keeps the residual strictly increasing in a negative second difference, where the paper's product is flat, so that the Jacobian there is not zero and Newton's steps have a direction.
`residual` is this expression; `jacobian` is the derivative of its active branch: on the determinant branch, the active frame's coefficients of `monotone_jacobian` minus $F_p$ times the derivative of the active branch of the gradient, and on the other branch the second difference that attains $\lambda_1^h$.
Minus the Jacobian has the sign pattern of an M-matrix, a positive diagonal and nonpositive entries off it, where $F$ does not decrease as any $\lvert p_i \rvert$ grows, as for prescribed curvature.
`rhs(grid)`, the reference of `Newton`'s start and stopping test, is $f$ for a `Field` and, for an `RHS`, $F$ at the discrete harmonic function with the boundary data; `solve_laplace` solves with the axis frame, the 5-point Laplacian away from the boundary.

`Result.nodes` holds the grid points, then the boundary points, `Result.values` the solution there, `Result.interior` which are grid points; `Result.u` is the Clough-Tocher interpolant through them, and there is no Hessian.
`Result.info` holds `h`, `frames`, `dtheta`, `radius`, `boundary_points`, `dropped` (grid points left out for want of a stencil) and `residual_max`.

## Source paper

- B. D. Froese, "Convergent approximation of non-continuous surfaces of prescribed Gaussian curvature", arXiv 1601.06315v4 (2017): the equation and its weak Dirichlet problem, the scheme of Section 6.1 (eq. (24)) with the strong boundary condition (25), and the examples of Section 6.4, Table 1, on the half disc (T59, T60 and a third with data the solution does not attain).
- B. D. Froese, "Meshfree finite difference approximations for functions of the eigenvalues of the Hessian", arXiv 1512.06287v1 (2015), the paper's reference [17]: the meshfree stencils (Section 3, eqs. (7) and (10)), their existence within the search radius (Lemma 10), consistency and monotonicity, and the removal of points without a stencil (Section 4.1).

`benchmarks/sources.md`, section 19, transcribes the table.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `Meshfree` | `n` | $64$ | cells across the shorter side of the bounding box, at least $2$ |
| `Meshfree` | `frames` | `None` | the number $K$ of frames, $2K$ directions $\pi / (2K)$ apart; `None` for $\lceil h^{-1/4} \rceil$ |
| `Meshfree` | `clearance` | $0.5$ | the least distance from a grid point to the boundary, in units of $h$ |
| `Meshfree` | `boundary_density` | $4$ | the $c$ of $M = \lceil c h^{-3/2} \rceil + 2$ boundary points on a straight side of length $2$ |
| `Meshfree` | `jacobian_floor` | $10^{-12}$ | the floor of the factors in the Jacobian, times $1 / (2 h^2)$ |
| `Newton` | `max_iter` | $50$ ($200$ in the preset) | most Newton steps |
| `Newton` | `tol` | $10^{-10}$ | largest residual, relative to $\max(1, \max \lvert f \rvert)$ |

The preset takes the scheme's parameters flat: `FDMeshfree(n=128, frames=5)` is `Newton(scheme=Meshfree(n=128, frames=5), max_iter=200)`.

## Known limits

- Only 2D, with a `Dirichlet` boundary, on a `Box`, a `Disk` or a `HalfDisk`; `solve` raises `UnsupportedProblemError` for a transport boundary (T12), a 3D box (T9) or another domain.
- It declares `rhs_gradient` and not `rhs_u`: the scheme is monotone in $u$ only where $F$ does not depend on $u$.
  For an $F$ of $\nabla u$ that decreases as some $\lvert p_i \rvert$ grows, the scheme is consistent but not monotone.
- The directions are few, $2K$ with $K = \lceil h^{-1/4} \rceil$ ($K = 5$ at $n = 361$ on the unit square), and a second difference along a direction that no grid line follows takes neighbours off its line.
  On the smooth T1 at $n = 361$ its max error is $5.72 \times 10^{-4}$, next to `FDMonotone`'s $4.40 \times 10^{-4}$ and about $1000$ times the standard 9-point scheme's; on the quadratic T8 it is $1.70 \times 10^{-9}$ at its points ([`benchmarks/comparison.md`](../../benchmarks/comparison.md), Finding 18).
- Every Newton step factors a new Jacobian of the wide stencils: at $n = 361$ the runs on the unit square took $2074$ s to $3157$ s on one thread.
- The boundary is resolved at a spacing of order $h^{3/2}$, so the boundary has more points than the grid at coarse $h$: $278$ against $81$ at $h = 2^{-3}$.
