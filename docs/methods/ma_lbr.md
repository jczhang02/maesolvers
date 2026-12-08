# MA-LBR scheme

The MA-LBR scheme (Monge-Ampere using lattice basis reduction) of Benamou, Collino and Mirebeau (2016) discretises $\det D^2 u = f$ in 2D so that the discrete operator is both monotone (degenerate elliptic) and consistent, without the trade-off between the width of the stencil and its angular resolution that the monotone wide-stencil scheme of Froese and Oberman makes.
maesolvers ships it as the scheme `MALBR`, solved by `Newton`, and as the preset `FDMALBR` for that pair (ADR 0004).
The paper's own solver is there as parts, with no preset: `PositiveNewton`, Newton's method damped so that the operator stays positive (footnote 2), from `ConvexExtension`, a strictly convex start built from the boundary data alone (Remark 4.1).
Reproduction: [`benchmarks/ma_lbr.md`](../../benchmarks/ma_lbr.md).

```python
from maesolvers import T23, T24, FDMALBR, FDMonotone, MALBR, Newton
from maesolvers import ConvexExtension, PositiveNewton
from maesolvers.metrics import evaluate

result = FDMALBR(n=100).solve(T24)  # the preset
parts = Newton(scheme=MALBR(n=100), start=FDMonotone(n=100), max_iter=200)
same = parts.solve(T24)  # its parts
print(evaluate(result)["max"])  # 7.34e-05
print(evaluate(FDMALBR(n=30).solve(T23))["max"])  # 8.9e-16: exact up to rounding

start = ConvexExtension(scheme=MALBR(n=100))  # Remark 4.1
paper = PositiveNewton(scheme=MALBR(n=100), start=start, max_iter=200)  # footnote 2
```

## The scheme

The domain is a square with $n$ cells per side, spacing $h$ ($h = 1/n$ on the unit square, ADR 0001); the unknowns are the values at the $(n - 1)^2$ interior nodes, and the boundary nodes carry the Dirichlet data $g$.

A superbase of the lattice $\mathbb{Z}^2$ is a triple $(e_0, e_1, e_2)$ of integer vectors with $e_0 + e_1 + e_2 = 0$ and $\lvert \det(e_1, e_2) \rvert = 1$.
For a symmetric positive definite $M$, Selling's formula writes $\det M$ through the three values $\langle e_i, M e_i \rangle$ of an $M$-obtuse superbase, one with $\langle e_i, M e_j \rangle \le 0$ for $i \ne j$; the paper extends it to every superbase with the function

$$
h(a, b, c) = \begin{cases} b c & \text{if } a \ge b + c, \text{ and likewise for } b, c, \cr \tfrac12 (a b + b c + c a) - \tfrac14 (a^2 + b^2 + c^2) & \text{otherwise,} \end{cases}
$$

(eq. (1.8)), so that $\det M = \min_{\text{superbases}} h(\langle e_0, M e_0 \rangle, \langle e_1, M e_1 \rangle, \langle e_2, M e_2 \rangle)$, the minimum attained exactly at the obtuse ones (Proposition 2.2).
$h$ is $C^1$ and nondecreasing in each argument on the nonnegative orthant (Lemma 3.6), and $h \le \min(a b, b c, c a)$.

The scheme replaces $\langle e, D^2 u\, e \rangle$ by the second difference along the lattice vector $e$,

$$
\Delta_e u(x) = \frac{u(x + h e) - 2 u(x) + u(x - h e)}{h^2},
$$

and takes the smallest value over the superbases of a stencil $V(x)$ (eq. (1.7)):

$$
D u(x) = \min_{(e, -f, -g) \in V(x),\ e = f + g} h(\Delta_e^+ u(x), \Delta_f^+ u(x), \Delta_g^+ u(x)) = f(x).
$$

An arm $x \pm h e$ that leaves the square is shortened to the boundary and takes the Dirichlet data there, with the first-order difference for unequal arms (eq. (1.3)); `directional_difference` of the monotone scheme computes it.
Since $h$ is nondecreasing, the scheme is monotone, and it is exact on every quadratic $\tfrac12 \langle x, M x \rangle$ whose $M$-obtuse superbase the stencil holds (Theorem 1.9).
For an anisotropic $M$ that superbase can be long: for T23, $M$ of condition number $100$ along $\theta = \pi/3$, it is $(2, 3), (-1, -1), (-1, -2)$.

### Stencil refinement (Algorithm 2)

Every superbase in the upper half-plane is reached from one of the two superbases $(1, 1) = (1, 0) + (0, 1)$ and $(-1, 1) = (0, 1) + (-1, 0)$ of the 8-point stencil $V_8$ by the Stern-Brocot tree: the children of $e = f \oplus g$ are $f + e = f \oplus e$ and $e + g = e \oplus g$.
`stern_brocot_stencil(width)` lists the tree's superbases with $\max(\lvert e_1 \rvert, \lvert e_2 \rvert) \le$ `width`, parents first: $2$ for width $1$ (the 8-point stencil), $22$ for width $4$, which with the two axes are the $24$ directions, up to sign, of the 48-point stencil.

The scheme does not fix the stencil in advance.
At every evaluation, from each superbase of the node's initial stencil, Algorithm 2 descends the tree and adds the child superbase with $e = f + g$ while

- the six arms $x \pm h e$, $x \pm h f$, $x \pm h g$ end at interior nodes (the extended stencil $V_\Omega(x)$), and
- $\Delta_e u(x) < \Delta_f u(x) + \Delta_g u(x)$ (the refinement test).

On a quadratic the test holds exactly where the superbase is not yet $M$-obtuse, so the descent follows Selling's lattice basis reduction.
Theorem 1.21: where the operator is positive, the minimum over the refined stencil equals the minimum over every superbase of the extended stencils $V(x) \cup V_\Omega(x)$, at a cost close to that of the initial stencil.
`MALBR` runs the descent breadth first over all nodes at once (vectorised in numpy); the set of superbases it visits at a node is the subtree of the paper's depth-first walk, so the minimum is the same, and a test checks it against the brute-force minimum over every superbase that fits.
The initial stencil is the paper's (Section 4): $V_8$ at every node, and the 48-point stencil on the layer of $4$ nodes along the boundary, where the extended stencils are short and the refinement mostly ineffective (`boundary_layer` and `boundary_width`).

### Below zero

$h$ vanishes as soon as one argument does, so the paper's operator is flat wherever a second difference is negative, as the bare monotone scheme is.
`MALBR` continues each superbase's value below zero with the slope $\kappa = \sqrt{\max(f, \operatorname{mean} f, 1)}$ of the monotone scheme:

$$
h(a^+, b^+, c^+) + \kappa (\min(a, 0) + \min(b, 0) + \min(c, 0)).
$$

This leaves the value of every grid function with nonnegative second differences unchanged and keeps the scheme monotone; a root has no negative second difference in a superbase of the minimum.
The paper keeps its Newton iterates where the operator is positive instead (footnote 2).

## Newton's method

`Newton` solves the scheme as it solves `Monotone17`: damped Newton steps on the residual, the step halved until the max residual decreases, stopping when it is at most `tol` $\cdot \max(1, \max \lvert f \rvert)$.
`FDMALBR` starts it from the root of `FDMonotone`, the monotone 17-point scheme on the same grid, as `FDHybrid` does.
That root is close to the solution, so Newton takes fewer steps on `MALBR` than from its own start, and on T23, T24 and T2 the refinement descends at most $4$ levels instead of up to $49$ (`benchmarks/ma_lbr.md`, Finding 2).
It does not keep the operator positive.
Where the operator is not positive at a node, a superbase that the refinement visits there has a nonpositive second difference (Proposition 1.22), and the monotone root has such nodes: at $n = 30$ to $100$, $4.1$% to $15$% of the nodes on T23 and $0.95$% to $2.45$% on T24, none on T2.
So along the first Newton steps (on the flat test of Section 4, along nearly all of them) the operator is not positive at some nodes, and the iterates leave the set where Theorem 1.21 makes the refined operator equal to the extensive one; the final iterate is positive at every node in every row of `benchmarks/ma_lbr_checks.csv`, so there the two operators agree.
The scheme's `jacobian` differentiates the superbase that attains the minimum (Danskin's theorem) with the derivatives of $h$,

$$
\partial_a h = \tfrac12 (b + c - a), \ \ldots \quad \text{inside}, \qquad (\partial_a h, \partial_b h, \partial_c h) = (0, c, b) \quad \text{where } a \ge b + c,
$$

$\kappa$ for a negative second difference, and every derivative kept at least `jacobian_floor` $/ (2 h^2)$; the refinement test is held fixed.
So `Newton` on this scheme is a semi-smooth Newton method, and $-J$ is an M-matrix pattern (positive diagonal, nonpositive off-diagonal, diagonally dominant).

The paper's solver differs in three ways (Section 4, footnote 2 and Remark 4.1): it starts from the convex envelope of the boundary data (a 3D convex hull) plus $\varepsilon \lVert x \rVert^2$; it damps the step by powers of $0.7$, taking the smallest power at which the operator stays positive and the residual is a local minimum in the power; and it does not state its stopping rule.
`ConvexExtension` is that start; its $\varepsilon$ is half the largest value at which $g - \varepsilon \lVert x \rVert^2$ is convex at the samples of every side, and the operator is positive at every node of the start.
`PositiveNewton` is that damping, with `Newton`'s stopping rule; it takes the smallest positive power $k$ with $r(k) \le r(k + 1)$, waiving the left comparison of a two-sided minimum where the operator is not positive at $k - 1$, since the two-sided minimum admits no step from the start on T24 (`benchmarks/ma_lbr.md`, Finding 6).
`PositiveNewton(scheme=MALBR(n=n), start=ConvexExtension(scheme=MALBR(n=n)), max_iter=200)` reaches `FDMALBR`'s root wherever it converges: on every grid of T24 and T2, in $7$ to $23$ steps on T24 against the paper's $7$ to $13$, and in $5$ to $7$ on T2, one more than the paper from $n = 70$ on (`benchmarks/ma_lbr.md`, Finding 7).
On the flat test it runs out of its $200$ steps on $20$ of the $44$ grids, where it must shrink the step to $0.7^{37}$ to $0.7^{70}$ of Newton's to keep the operator positive at nodes where $f = 10^{-12}$ (`benchmarks/ma_lbr.md`, Finding 8).
`FDMALBR` keeps `Newton`'s line search and its start, the monotone root, so its step counts are not the paper's, and its iterates are not kept positive.

`Newton`'s own start, the Poisson start $\Delta u_0 = 2 \sqrt{f}$, is not convex enough for this scheme.
From it the iterates have negative second differences at most nodes, where the refinement test keeps passing: the refinement descends tens of levels into the tree and the operator has kinks where a difference changes sign or the minimising superbase changes.
On T24 at $n = 200$ the line search then stalls with a max residual near $1$, and on T23 at $n = 100$ one evaluation of the operator generates up to $140$ times as many child superbases as one at the solution (`benchmarks/ma_lbr.md`, Finding 2).
The Jacobian is right there: wherever the minimising superbase and the signs of its differences do not change within a step, it matches the difference quotient (`tests/test_malbr.py`).

## Source paper

- J.-D. Benamou, F. Collino, J.-M. Mirebeau, "Monotone and consistent discretization of the Monge-Ampere operator", Math. Comp. 85 (2016) 2743-2775, doi 10.1090/mcom/3080: the operator (eqs. (1.7), (1.8)), the boundary differences (eq. (1.3)), Algorithm 2 and Theorem 1.21, and Section 4, Figures 7 and 8, compared on the quadratic T23, the smoothed cone T24, the flat test (twice T20's solution plus $\tfrac{\varepsilon}{2} \lVert x - x_0 \rVert^2$, no T id) and the singular T2.

`benchmarks/sources.md`, section 10, transcribes the figures' curves.

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `MALBR` | $n$ | $64$ | cells per side, at least $2$ |
| `MALBR` | `boundary_layer` | $4$ | interior nodes within this many steps of the boundary start from the wide stencil; $0$ for none |
| `MALBR` | `boundary_width` | $4$ | width of the wide stencil: $4$ is the 48-point stencil, $1$ the 8-point one |
| `MALBR` | `jacobian_floor` | $10^{-12}$ | the derivatives of $h$ in the Jacobian are at least `jacobian_floor` $/ (2 h^2)$ |
| `MALBR` | `spline_degree` | $3$ | degree of the spline off the nodes, $1$ to $5$; degree $n$ if $n$ is smaller |
| `Newton` | `max_iter` | $50$ (`FDMALBR`: $200$) | most steps on `MALBR` |
| `Newton` | `tol` | $10^{-10}$ | largest residual, relative to $\max(1, \max \lvert f \rvert)$, on `MALBR` and on the start |
| `Newton` | `start` | `None` (`FDMALBR`: `FDMonotone(n=n)`) | the solver whose final iterate Newton starts from; `None` for the Poisson start |
| `PositiveNewton` | `damping` | $0.7$ | the factor $\delta$ of footnote 2; the step is $\delta^k v$ |
| `PositiveNewton` | `max_iter`, `tol`, `start` | $50$, $10^{-10}$, `None` | as for `Newton`; the paper's start is `ConvexExtension` |
| `ConvexExtension` | `epsilon_fraction` | $1/2$ | $\varepsilon$ is this fraction of the largest value at which $g - \varepsilon \lvert x \rvert^2$ is convex at the samples of every side |
| `ConvexExtension` | `subdivisions` | $12$ | samples of $g$ per cell along each side; $12$ holds every end of an arm of the 48-point stencil that leaves the square |

The preset takes the scheme's parameters flat: `FDMALBR(n=100, boundary_width=2, tol=t)` is `Newton(scheme=MALBR(n=100, boundary_width=2), start=FDMonotone(n=100, tol=t), tol=t, max_iter=200)`; the start shares `n`, `jacobian_floor`, `spline_degree` and `tol`, and keeps `FDMonotone`'s budget of $200$ steps.

## Known limits

- Only a 2D square (a `Box` with equal sides) with a `Dirichlet` boundary: `solve` raises `UnsupportedProblemError` for a rectangle, a disk (T8), a transport boundary (T12) or a box in 3D (T9).
  The lattice basis reduction is specific to 2D; Mirebeau's 3D extension is not implemented.
- The refinement needs room: a superbase enters only if its six arms end at interior nodes, so on a coarse grid, or next to the boundary beyond the wide stencil, a long obtuse superbase is out of reach and the consistency error returns.
- `Result.node_hessian` is the centred 9-point Hessian of the node values (`centred_hessian`), not a quantity of the scheme; `info["superbase_width"]` is the widest superbase that attains a minimum.
- Where $f$ vanishes on a region, `Newton`'s halving line search on the max residual can stall: on the flat test of the paper ($f = 10^{-12}$ on a disk) it stopped unconverged on $7$ of $44$ grids, twice with a max residual of order $10^{-2}$ and an error about $5$ times the trend (`benchmarks/ma_lbr.md`, Finding 4); on T20 at $n = 361$ it stops after $23$ steps, with the smallest error of the comparison table, $4.19 \times 10^{-6}$ (`benchmarks/comparison.md`, Finding 10).
  The stalls depend on the start: from `ConvexExtension`, `Newton` converges on those $7$ grids and on T20 at $n = 361$, in $163$ steps to the same error, but stalls on $4$ other grids of the flat test and on T24 at $n = 70$ and $100$ (`benchmarks/ma_lbr.md`, Finding 8).
  The paper's damping does not help there: `PositiveNewton` from `ConvexExtension` runs out of its $200$ steps on $20$ of the $44$ grids of the flat test, and on T20 at $n = 361$, where its error, $3.22 \times 10^{-5}$, is $7.7$ times the root's: to keep the operator positive where $f$ nearly or exactly vanishes it shrinks the step to $0.7^{37}$ to $0.7^{70}$ of Newton's.
  Whether the vanishing derivatives of $h$ there or the long superbases at the edge of the region cause the stalls is open.
  The paper assumes $f > 0$ (its $\rho$, eq. (1.1)): Theorem 1.21's identity of the refined and the extensive operator needs the operator positive at every node, and at a root the operator is $f$, so where $f$ vanishes the identity is not guaranteed at the solution itself.
  Its solver assumes it too: the method "does not work satisfactorily if the density $\rho$ vanishes" (p. 2754), and p. 2768 adds that then "the Jacobian of the system (1.5) vanishes as well at the problem solution, which makes Newton's method non-applicable".
  `MALBR` accepts $f \ge 0$, so T20, where $f = 0$ on a disk, lies outside both; the flat test's $f = 10^{-12}$ on its disk is positive, but barely.
- Most of the cost of `FDMALBR` on a smooth problem is its start: in the logged run on T1 at $n = 361$ the first of the $3$ steps on `MALBR` ends $502.6$ s after the run opens, and the other two take $22.6$ s and $24.8$ s (`benchmarks/comparison.md`, Finding 10).
  On T20, where $f$ vanishes on a disk, the $23$ steps on `MALBR` take most of its $3598$ s instead.
- On fine grids the rounding floor of the residual, about $\epsilon \lvert u \rvert / h^2$ times the derivatives of $h$, can exceed `tol`: on T23 at $n = 200$ Newton stops unconverged at a max residual of $1.26 \times 10^{-10}$ with the error at $1.3 \times 10^{-15}$; so can its start, `FDMonotone`, on an anisotropic problem such as T23.
