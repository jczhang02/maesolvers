# Legendre Kolmogorov-Arnold network (Legendre-KAN)

The Legendre-KAN of Hu, Jin and Li (2025) solves the Dirichlet problem of $\det D^2 u = f$ with a Kolmogorov-Arnold network whose edge functions are Legendre series, trained by Adam on a weighted residual plus a boundary misfit.
maesolvers ships it as the network part `LegendreKAN`, the loss `PINNLoss`, the sampler `GridSampler` and the preset `DirichletKAN`, a `NeuralSolver` composed of four parts (ADR 0004), trained on the shared loop of ADR 0008.
Reproduction: [`benchmarks/kan.md`](../../benchmarks/kan.md).

## The method

A Kolmogorov-Arnold network (KAN) puts the trained functions on the edges: a layer with $n_\mathrm{in}$ inputs and $n_\mathrm{out}$ outputs maps $x$ to

$$
y_j = \sum_{i = 1}^{n_\mathrm{in}} \phi_{ij}(x_i), \quad j = 1, \dots, n_\mathrm{out},
$$

where each $\phi_{ij}$ is a function of one variable with its own coefficients.
The spline KAN of Liu et al. (2024) takes for $\phi_{ij}$ a SiLU plus a cubic B-spline (the paper's eqs. (2.4) to (2.6)); the Legendre-KAN takes a Legendre series of the input mapped into $(-1, 1)$ by $\tanh$ (eqs. (2.10), (2.11)):

$$
\phi_{ij}(x_i) = \sum_{n = 0}^{N} c_{ijn} P_n(\tanh x_i),
$$

with the Legendre polynomials $P_n$ computed by the three-term recurrence $(n + 1) P_{n + 1}(z) = (2n + 1) z P_n(z) - n P_{n - 1}(z)$, $P_0 = 1$, $P_1 = z$ (eq. (2.8)).
Every layer, the first included, applies $\tanh$ to its own inputs, so a hidden layer's output may leave $(-1, 1)$ and the next layer maps it back.
The network stacks such layers from the $d$ coordinates through `depth` hidden layers of `width` units to one output, $u_\theta(x)$.
It has no SiLU branch and no bias: eq. (2.11) has neither, and $P_0 = 1$ gives each edge its constant.
With Table 4.1's two hidden layers of $8$ units and degree $N = 6$, it has $(2 \cdot 8 + 8 \cdot 8 + 8 \cdot 1) \cdot 7 = 616$ parameters in 2D, $(3 \cdot 8 + 64 + 8) \cdot 7 = 672$ in 3D and $728$ in 4D.
The network is smooth, so its Hessian, and so $\det D^2 u_\theta$, comes from automatic differentiation, as for every network of the library.
Nothing makes it convex: like the penalty MLP's network, it can represent a non-convex $u$, and its loss has no convexity term.

The loss (Section 3.2) over the interior collocation points $x_1, \dots, x_M$ and the boundary points $y_1, \dots, y_K$ is

$$
L = \lambda \frac{1}{M} \sum_{i} (\det D^2 u_\theta(x_i) - f(x_i))^2 + \frac{1}{K} \sum_{k} (u_\theta(y_k) - g(y_k))^2
$$

(eqs. (3.4), (3.6), (3.7)), with $\lambda = 10^{-5}$ (Table 4.1): a mean squared residual, weighted down, plus a mean squared boundary misfit.
This is `PINNLoss(equation_weight=1e-5, boundary_weight=1.0)`, its terms logged as `equation` and `boundary`.

The collocation points are the nodes of a $100 \times 100$ grid on the closed square, our reading of the "$100 \times 100$ sampling points" of Table 4.1: the $396$ nodes on the sides are the boundary points, the other $9604$ the interior points (`GridSampler(points_per_side=100)`).
Section 3.2 calls the points random, Figure 3.1 draws a lattice on the square; the preset follows the figure (below).
The grid does not depend on the seed, so the seed changes only the initial network.
The optimizer is Adam with learning rate $0.01$ (Table 4.1), one full-batch step per training step, the paper's "epoch", and torch's other defaults ($\beta = (0.9, 0.999)$, $\epsilon = 10^{-8}$).
The paper trains a fixed number of epochs, $10000$ for Table 4.2, so the preset runs `max_steps = 10000` steps with a stopping tolerance, `tol = 1e-12`, that Adam never meets.

Every coefficient starts from the normal distribution with mean $0$ and standard deviation $1 / (n_\mathrm{in} (N + 1))$ for a layer of $n_\mathrm{in}$ inputs, the rule of the Chebyshev KAN that the paper cites as its ref. [39] for orthogonal-polynomial KANs; the paper does not give its own.

## Source paper

B. Hu, L. Jin, Z. Li, "Solving the fully nonlinear Monge-Ampère equation using the Legendre-Kolmogorov-Arnold Network method", arXiv 2504.05022 (v1, 2025-04-07, the version read here); journal Commun. Nonlinear Sci. Numer. Simul. 152 (2026) 109388, not compared.
Section 2.3 defines the network, Section 3.2 the loss, Section 3.3 an adaptive sampling (below), and Section 4 runs it on seven problems with an exact solution, Tables 4.2 to 4.8, and on one without (Example 4.5, a figure).
Table 4.1 gives the 2D settings; the 3D and 4D examples give only their point counts.
The spline KAN is Z. Liu, Y. Wang, S. Vaidya et al., "KAN: Kolmogorov-Arnold Networks", arXiv 2404.19756 (the paper's ref. [32]); the Chebyshev KAN of the initialisation is S. Sidharth, R. Gokul, "Chebyshev polynomial-based Kolmogorov-Arnold networks: an efficient architecture for nonlinear function approximation", arXiv 2405.07200 (ref. [39]).

## Parameters

| Part | Parameter | Default | Meaning |
|---|---|---|---|
| `DirichletKAN` | `width`, `depth` | $8$, $2$ | units per hidden layer and hidden layers of the network (`LegendreKAN`, Table 4.1) |
| `DirichletKAN` | `degree` | $6$ | the highest degree $N$ of the Legendre series on each edge (`LegendreKAN`, Table 4.1) |
| `DirichletKAN` | `equation_weight` | $10^{-5}$ | $\lambda$, the weight of the mean squared residual (`PINNLoss`, Table 4.1), positive |
| `PINNLoss` | `boundary_weight` | $1$ | the weight of the mean squared boundary misfit, positive; not a field of the preset, which keeps eq. (3.7)'s $1$ |
| `DirichletKAN` | `points_per_side` | $100$ | grid nodes per side, the ends included (`GridSampler`, Table 4.1) |
| `DirichletKAN` | `lr` | $0.01$ | Adam's learning rate (Table 4.1) |
| `NeuralSolver` | `max_steps` | $10000$ (preset), $1000$ | training steps, one Adam step each (Table 4.2's last epoch) |
| `NeuralSolver` | `tol` | $10^{-12}$ (preset), $10^{-5}$ | largest gradient component at which the training stops, converged; the preset's is below what Adam reaches, so it runs its `max_steps` |
| `NeuralSolver` | `seed` | $0$ | seeds the initial network; the grid is the same for every seed |
| `NeuralSolver` | `accelerator` | `"cpu"` | `"cpu"`, `"gpu"`, or `"auto"` (a GPU when there is one) |

The preset takes the parameters of its parts flat: `DirichletKAN(degree=4, seed=3)` is `NeuralSolver(network=LegendreKAN(degree=4), loss=PINNLoss(equation_weight=1e-5), sampler=GridSampler(points_per_side=100), optimizer=Adam(lr=0.01), max_steps=10_000, tol=1e-12, seed=3)`.
The parts compose with the others: `LegendreKAN` and `PINNLoss` work in any dimension and on any domain whose boundary the sampler samples, so the paper's 3D and 4D examples and its disk and hexagon are `NeuralSolver` with the same network, loss and optimizer and `GridSampler(points_per_side=50)`, `GridSampler(points_per_side=25)` or `UniformSampler(...)`, as `benchmarks/run_kan.py` builds them.
`docs/guide.md` shows how to swap a part or write one.

## Differences from the paper

- The paper's Section 3.3 adds points during the training where $\lvert u_\theta - u \rvert$, the error against the exact solution, is largest, and its Figure 3.1 shows such points for the examples; it gives none of the settings (the threshold $\varepsilon$, the perturbation $\delta$, the increment, how often).
  The preset trains on the fixed grid, and the reproduction does too (`benchmarks/kan.md`, Conventions that differ).
- Section 3.2 calls both point sets random: below eq. (3.4) the interior points are "the randomly sampled points in the domain", below eq. (3.6) the boundary points "the randomly sampled points on the boundary".
  Figure 3.1 draws a lattice on the unit square for Examples 4.1 and 4.3, with the boundary points along its sides, and random points in the disk of Example 4.2.
  The paper does not say how the "$100 \times 100$ sampling points" of Table 4.1 split into interior and boundary points.
  The preset follows the figure, not the text: it takes the closed $100 \times 100$ grid, its $396$ side nodes the boundary points, as do the reproduction's runs on the square.
  The runs on the 3D and 4D cubes take closed grids too, $50^3$ and $25^4$ nodes, with no figure behind them: Figure 3.1 is 2D only, and the reading rests on the counts (`benchmarks/kan.md`, Conventions that differ).
- The paper gives no initialisation (above) and no data type; the training is in float64, as every neural solver of the library (ADR 0008).

## Known limits

- `DirichletKAN` is 2D, on a box, with Dirichlet data: `solve` raises `UnsupportedProblemError` elsewhere, as Table 4.1 gives the settings of a 2D example on the unit square.
  The parts are not limited: compose `NeuralSolver` with `LegendreKAN`, `PINNLoss` and a sampler of the domain for 3D, 4D, a disk or a polygon.
- The adaptive sampling of Section 3.3 is not implemented: it needs the exact solution during the training, which a solver of a problem without one does not have; a sampler that refines by the residual would be a separate variant (ADR 0008).
  A diagnostic in `benchmarks/run_kan.py` adds points by the paper's criterion, $\lvert u_\theta - u \rvert$, with settings of ours, since the paper gives none: on T1 and T3b it reshuffles the seeds and lowers the best seed's error, but the median errors stay $5.5$ and $345$ times the paper's ($5.7$ and $289$ times without), so it does not explain the mismatch (`benchmarks/kan.md`, Finding 6).
- The boundary condition is a penalty, so $u_\theta$ meets it only approximately.
- Nothing keeps the network convex, and in 2D and 4D a concave or partly concave function also solves the equation at points, so the loss does not tell it from the convex solution: on T3b, T3c and T10, $9$, $7$ and $5$ seeds of $10$ end non-convex on a fifth or more of the grid, with the largest errors (`benchmarks/kan.md`, Finding 3).
  The median errors there are $13$ to $943$ times the paper's, and the nearly convex seeds still miss its max error by $3.3$ to $24$ times.
  `evaluate` reports the non-convex fraction of the shared grid; on T1 and the 3D T9 nearly every seed stays convex.
- A right-hand side that is not square integrable, such as T3c's $(9/8) \lvert x \rvert^{-1}$, makes the mean squared residual depend on the few collocation points nearest its singularity (`benchmarks/kan.md`, Finding 4).
- On the smooth T1, the paper's own example, the trained network's median errors are about $6$ times those of Table 4.2 (`benchmarks/kan.md`).
- With a fixed number of Adam steps at learning rate $0.01$, the final error depends on where the last steps land: errors jump between printed epochs by up to $43$ times on T1 and $56$ times on T10 ($90$ times for the paper's MLP on T1), and the paper's own Table 4.5 has a larger error at epoch $20000$ than at $16000$ (`benchmarks/kan.md`, Finding 5).
- On a grid that does not depend on the seed, the seeds differ only in the initial network, so the spread over seeds understates the spread over point sets.
- The training is deterministic only on one machine with one torch thread count; `result.info` records `device` and `threads`.
