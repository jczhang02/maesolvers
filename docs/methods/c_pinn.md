# C-PINN

C-PINN, the Cordes physics-informed neural network of Hu, Jin and Li (2026), solves $\det D^2 u = f$ with Dirichlet data by successive Newton linearisations.
Each linearisation is a linear equation in non-divergence form, $A : D^2 u = \tilde f$, and the network is trained on it with a loss scaled by the Cordes multiplier of $A$, which makes the operator close to the Laplacian.
maesolvers ships it as the preset `CPINN`, a `NeuralSolver` composed of four parts (ADR 0004), trained on the shared loop of ADR 0008.
Reproduction: [`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md).

## The method

The ansatz is

$$
u(x) = G(x) + D(x) N(x)
$$

where $N$ is the trained network, $D$ vanishes on the boundary, and $G$ equals the boundary data $g$ there (`TransfiniteDirichlet`).
$D$ is the polynomial of the paper's Table A.1, $D(x) = \prod_i (x_i - a_i)(b_i - x_i)$ on the box $\prod_i (a_i, b_i)$, $x_1 (1 - x_1) x_2 (1 - x_2)$ on the unit square.
The paper's ansatz, eq. (4.1), is $u = D N$, which has zero boundary values, and it does not say how it meets the nonzero data of its Monge-Ampere example; $G$ is ours.
It is the transfinite (Coons) interpolation of the data on the four edges of the rectangle,

$$
G = (1 - s_1) g_W(s_2) + s_1 g_E(s_2) + (1 - s_2) g_S(s_1) + s_2 g_N(s_1) - B(s),
$$

where $s \in [0, 1]^2$ is the point in the rectangle's own coordinates, $g_W$, $g_E$, $g_S$, $g_N$ the data on the edges $s_1 = 0$, $s_1 = 1$, $s_2 = 0$, $s_2 = 1$, and $B$ the bilinear interpolant of the data at the four corners.
$G$ equals each edge function on its edge.
Each edge function is the Chebyshev interpolant of $g$ of degree `lift_degree` $= 32$ at the Chebyshev-Lobatto points of the edge, which include the corners, so $G$ is a polynomial, smooth, and the data are read at $4 \times 33$ points only.
For data analytic on each edge, as on T1, the interpolant equals $g$ to rounding: `result.info["network"]["lift_boundary_misfit"]`, the largest $\lvert G - g \rvert$ at $1025$ points per edge, is about $10^{-14}$ there.
$G$ and $D$ have no parameters, so $u$ meets the data on the boundary up to that misfit, whatever $N$ is.
$N$ is a feed-forward network of five hidden layers of $64$ SiLU units ($\sigma(z) = z / (1 + e^{-z})$, the paper's Section 2) and a linear output, $16897$ parameters in 2D, with Xavier normal weights and zero biases at the start (`MLP(width=64, depth=5, activation="silu", init="xavier")`).

The Newton step (eqs. (3.5) and (3.6)) linearises the equation at the network $u^{(k)}$ of the moment:

$$
A^{(k)} : D^2 u = \tilde f^{(k)}, \qquad A^{(k)} = \operatorname{cof}(D^2 u^{(k)}), \qquad \tilde f^{(k)} = f - \det D^2 u^{(k)} + A^{(k)} : D^2 u^{(k)},
$$

by Jacobi's formula: the cofactor matrix is the derivative of the determinant (`functional.cofactor`).
The coefficients $A^{(k)}$ and $\tilde f^{(k)}$ are computed once at the collocation points and frozen; the loss (eq. (3.7)) over the $M$ interior points is then

$$
L^{(k)} = \frac{1}{M} \sum_j \left( \frac{\operatorname{tr} A^{(k)}(x_j)}{\operatorname{tr}((A^{(k)}(x_j))^2) + \delta} \left( A^{(k)}(x_j) : D^2 u(x_j) - \tilde f^{(k)}(x_j) \right) \right)^2
$$

with $\delta = 10^{-8}$ (`CordesLoss`, `functional.cordes_weight`); the multiplier sits inside the square, as eq. (3.7) prints it.
$D^2 u$ is the Hessian of the whole ansatz, by automatic differentiation.
The loss also reports the mean square of $\det D^2 u - f$ as the term `"equation"`, for monitoring; it is not trained on.

The schedule: a warm-up of `warmup_steps` $= 1000$ steps, then a new linearisation, at the network of that moment, every `newton_steps` $= 1000$ steps until the training ends.
The warm-up trains on the Poisson equation $\Delta u = 2 \sqrt{f}$ ($A = I$, $\tilde f = d f^{1/d}$ in $d$ dimensions), whose right-hand side bounds the Laplacian of the convex solution from below by the inequality of the arithmetic and geometric means; its solution is the usual start of Newton's method for this equation (the Poisson start of `FDNewton`).
The paper has a "global warm-up" in its Figure 3.2 and gives neither its equation nor its length: both are ours.
`CordesLoss.linearisation(step)` says which equation a step trains on: $0$ for the warm-up, $k$ for the $k$-th linearisation.
The frozen coefficients live in the training batch: the shared loop calls the loss's `prepare(u, batch, step)` at the start of every step, and `CordesLoss` returns the batch with `frozen` set at the first step and at every linearisation, the batch unchanged otherwise.

The collocation points are $10000$ uniform random points inside the domain, drawn from the seed (`UniformSampler(interior_points=10_000, boundary_points=0)`); the ansatz meets the boundary data, so the loss has no boundary term and no boundary points are drawn.
The optimizer is Adam with learning rate $3 \times 10^{-4}$ (`Adam(lr=3e-4)`, the paper's Section 4.1), one full-batch step per training step; Adam's moments carry over from one linearisation to the next.
The training stops after `max_steps` $= 40000$ steps, the budget of the paper's tables ("within 40,000 epochs", note to Table 4.1).
The gradient of a frozen linearisation is small, about $10^{-8}$ late in the training, so `tol` $= 10^{-14}$ stops a training only when it has truly converged; in practice it runs to `max_steps`.
It runs on the CPU unless `accelerator` says otherwise.

## Source paper

B. Hu, L. Jin, Z. Li, "C-PINN: a neural network framework based on the Cordes condition for solving linear and fully nonlinear equations in non-divergence form and its applications", arXiv 2604.25606 (v2, 2026-06-24, the version read here).
Section 3.2 defines the method for the Monge-Ampere equation; Example 4.6 (Section 4.7) runs it on T1 and reports Table 4.8, the epochs, Newton iterations and seconds to reach four $\ell^2$ errors, with the $\ell^2$ and $\ell^\infty$ errors there; Figures 4.16 and 4.17 show the error and the training dynamics.
Example 5.1 solves an optimal transport problem (T16), with figures only; `CPINN` does not support transport problems.

## Parameters

| Part | Parameter | Default | Meaning, and where it comes from |
|---|---|---|---|
| `CPINN` | `width`, `depth` | $64$, $5$ | units per hidden layer and hidden layers of $N$; the paper does not give them, so we take the MLP baseline of the same authors' KAN paper on the same T1 (Hu, Jin, Li, arXiv 2504.05022, Table 4.1) |
| `CPINN` | `lift_degree` | $32$ | degree of each edge's Chebyshev interpolant in $G$; ours |
| `CPINN` | `warmup_steps`, `newton_steps` | $1000$, $1000$ | steps of the warm-up and of each linearisation; inferred from Table 4.8, whose Newton iterations are $\lfloor \text{epochs} / 1000 \rfloor$ in all four rows |
| `CPINN` | `delta` | $10^{-8}$ | $\delta$ of eq. (3.7), "a small threshold ensuring numerical stability"; its value is not given |
| `CPINN` | `interior_points` | $10000$ | collocation points inside the domain, the paper's Section 4.2 |
| `CPINN` | `lr` | $3 \times 10^{-4}$ | Adam's learning rate, the paper's Section 4.1 |
| `NeuralSolver` | `max_steps` | $40000$ (preset), $1000$ | most training steps; the note to Table 4.1 |
| `NeuralSolver` | `tol` | $10^{-14}$ (preset), $10^{-5}$ | largest gradient component at which the training stops, converged |
| `NeuralSolver` | `seed` | $0$ | seeds the collocation points and the initial network |
| `NeuralSolver` | `accelerator` | `"cpu"` | `"cpu"`, `"gpu"`, or `"auto"` (a GPU when there is one) |
| `MLP` | `activation`, `init` | `"silu"`, `"xavier"` (preset) | the paper's SiLU; Xavier normal weights and zero biases, since the paper does not say how it initialises |
| `UniformSampler` | `boundary_points` | $0$ (preset) | no boundary term; the paper draws $1000$ boundary points, which its hard-constraint loss does not use |

The preset takes the parameters of its parts flat: `CPINN(width=32, seed=3)` is `NeuralSolver(network=TransfiniteDirichlet(network=MLP(width=32, depth=5, activation="silu", init="xavier"), lift_degree=32), loss=CordesLoss(warmup_steps=1000, newton_steps=1000, delta=1e-8), sampler=UniformSampler(interior_points=10_000, boundary_points=0), optimizer=Adam(lr=3e-4), max_steps=40_000, tol=1e-14, seed=3)`.
`docs/guide.md` shows the composition and how a loss uses `prepare`.

## Differences from the paper

- The paper does not say how its ansatz $u = D N$ meets nonzero boundary data; ours adds the transfinite lift $G$.
- The equation and the length of the warm-up are not given; ours is $1000$ steps on $\Delta u = 2 \sqrt f$.
- The schedule of the linearisations is not given; one every $1000$ steps after a $1000$-step warm-up is our reading of Table 4.8, where the Newton iterations are $\lfloor \text{epochs} / 1000 \rfloor$, the current linearisation counted (the HJB rows of Table 4.7 count the same way, without a warm-up).
  Figure 4.17 does not settle it: the gradient norm of C-PINN jumps at irregular epochs, not every $1000$.
- The width, depth and initialisation of $N$ and the value of $\delta$ are not given (see the table above).
- maesolvers trains in float64 (ADR 0008); the paper ran PyTorch 2.3.0 on an RTX 4090 and does not state its precision, PyTorch's default being float32.
- Whether Adam's moments are reset at each linearisation is not said; ours carry over.
- The paper does not define an epoch.
  We take one epoch to be one training step, one full-batch Adam step on the $10000$ collocation points; this is our assumption, and every comparison of our steps with the paper's epochs rests on it.

## Known limits

- 2D only, Dirichlet only, and only on a `Box`: the lift is built for rectangles, and `solve` raises `UnsupportedProblemError` on every other problem.
- Nothing keeps $u$ convex.
  The linearised operator is elliptic only where $\operatorname{cof}(D^2 u^{(k)})$ is positive definite, that is where $u^{(k)}$ is strictly convex; where $f = 0$ on a set (T20) the Poisson start has a zero Laplacian there and the operator can degenerate.
  `evaluate` reports the non-convex fraction of the trained network.
- The lift interpolates $g$ by polynomials, so data that are not smooth along an edge are met only approximately; `result.info["network"]["lift_boundary_misfit"]` says by how much, and that misfit stays in $u$ on the boundary.
- The cost: every step takes the Hessian of the ansatz at $10000$ points.
  On a100server one step takes about $2$ s on one CPU thread, $0.047$ s on an A100 to itself, and $0.18$ to $0.31$ s on an A100 shared by ten runs, where it is bound by kernel launches, not by the GPU, so $40000$ steps take two to three and a half hours on a GPU shared by ten runs and $21.5$ to $24.3$ hours on one CPU thread ([`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md), Cost).
  The comparison table therefore trains it on a GPU, and its times there are GPU times.
- It fails on T2, whose gradient blows up at the corner $(1, 1)$: in the comparison table every seed ends with a max error of $0.11$ to $0.93$ and non-convex on $48$% to $96$% of the grid, on the GPU as on the CPU ([`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md), The comparison table's runs).
  Its lift is already non-convex on $28$% of the grid, and the Poisson warm-up leaves the network non-convex on $76$% to $97$% of it, so the linearisations start from a cofactor that is not positive definite at most collocation points ([`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md), Finding 4).
- Adam at a fixed learning rate does not settle: from about epoch $8500$ on, the error spikes by more than ten times every few hundred epochs and recovers, so the error after the last step depends on the time since the last spike ([`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md), Finding 2).
- The training is deterministic only on one machine with one torch thread count and one device; `result.info` records `device` and `threads`.
  Even there a GPU run is not always repeated bit for bit: on an A100 the first training of seed $0$ in a fresh process, without the benchmark's probe, repeated the comparison run, but a second training in the same process departed from it within the first $34$ steps, on T1 as on T2, and so did a first training whose module the probe had evaluated on the CPU before the training; we have not established why ([`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md), Finding 4).

## Reproduction

At the levels of ADR 0002, as [`benchmarks/c_pinn.md`](../../benchmarks/c_pinn.md) states them:

| Problem | Source | Level | Ours over seeds $0$ to $9$, median $[5, 95]$% |
|---|---|---|---|
| T1 | Hu-Jin-Li 2026, Table 4.8: epochs, Newton iterations and seconds to four $\ell^2$ errors, with the $\ell^2$ and $\ell^\infty$ errors there | mismatch, in the better direction | $2125$ $[2010, 2348]$ epochs and $2$ linearisations to $\ell^2 \le 5 \times 10^{-5}$, against $28590$ and $28$; max error after $40000$ steps $1.66 \times 10^{-6}$ $[1.02 \times 10^{-6}, 4.85 \times 10^{-5}]$ on the shared grid |

The first linearisation after the Poisson warm-up takes the error from about $5.8 \times 10^{-3}$ to a few $10^{-4}$ in $50$ steps, which takes the paper about ten linearisations; without the warm-up the targets come as early, since the lift alone is a convex function within $2 \times 10^{-2}$ of the solution, a start from which Newton's method needs one or two steps.
The paper gives neither its warm-up nor how it meets the boundary data, and we did not tune ours toward the table (`benchmarks/c_pinn.md`, Finding 1).
No value is pinned in `tests/test_reproduction.py`: a mismatch gives no number to pin.
