# Deep Ritz splitting with adaptive sampling

The adaptive Deep Ritz framework of Caboussat, Leclercq and Peruso (2026) solves $\det D^2 u = f$ as a sequence of linear problems.
A least-squares splitting alternates a local projection of the Hessian onto the constraint with a global step that fits a network's Hessian to the projected field, and the global step is a Deep Ritz training.
An adaptive sampling redraws the collocation points of each training where the local loss is large.
maesolvers ships the method as `SplittingSolver`, a `NeuralSolver` with three more parts (ADR 0004), and the preset `DeepRitzSplitting` for 2D Dirichlet problems.
Reproduction: [`benchmarks/deep_ritz_splitting.md`](../../benchmarks/deep_ritz_splitting.md).

## The method

The splitting of Caboussat, Glowinski and Sorensen (2013) writes the equation as $D^2 u = P$ with $\det P = f$, $P$ symmetric positive definite, and alternates two steps from a start $u^0$ (the paper's eqs. (2.4) and (2.5)):

$$
\begin{aligned}
P^n(x) &= \arg\min_{Q} \lvert Q - D^2 u^n(x) \rvert_F \quad \text{over } Q = Q^T,\ Q \succeq 0,\ \det Q = f(x), \text{ at each } x \cr
u^{n+1} &= \arg\min_{v} \int_\Omega \lvert D^2 v - P^n \rvert_F^2 \, dx \quad \text{with } v = g \text{ on } \partial\Omega
\end{aligned}
$$

The first step is local, one $2 \times 2$ problem per point: `MongeAmpereProjection`.
The constraint depends on the eigenvalues only, so the closest $Q$ shares the eigenvectors of $H = D^2 u^n(x)$.
With the eigenvalues $\mu_1 \le \mu_2$ of $H$, the eigenvalues of $Q$ are $\sqrt f / t$ and $\sqrt f \, t$ with the $t \ge 1$ that minimises $(1/t - \mu_1/\sqrt f)^2 + (t - \mu_2/\sqrt f)^2$: $t = 1$ or a real root of the quartic $t^4 - (\mu_2/\sqrt f) t^3 + (\mu_1/\sqrt f) t - 1$, whichever gives the smaller value.
`monge_ampere_projection` finds the roots from the companion matrices and polishes the chosen one with a few safeguarded Newton steps; where $f = 0$ it keeps $\max(\mu_2, 0)$ and sets the other eigenvalue to $0$.
A test checks it against a brute-force search over all such $Q$.
The paper takes this step from the local solvers of its references [26, 30]; ours solves the same minimisation, not with their algorithm.

The second step is a biharmonic problem in variational form.
Its Deep Ritz form (eq. (4.1)) trains a network $v$ on the Monte Carlo loss

$$
E(v) = \frac{1}{M} \sum_{j=1}^{M} \lvert D^2 v(x_j) - P^n(x_j) \rvert_F^2 + \frac{C}{K} \sum_{k=1}^{K} (v(y_k) - g(y_k))^2
$$

over $M$ interior points $x_j$ and $K$ boundary points $y_k$, with $C = 100$: `RitzLoss`.
Each training starts from the network of the last, so a late iteration needs few epochs.
The start $u^0$ solves the Poisson problem $\Delta u^0 = 2 \sqrt f$ (eq. (2.6)), exact where the two eigenvalues of $D^2 u$ agree, by the Deep Ritz energy $\frac{1}{M} \sum_j (\tfrac12 \lvert \nabla v(x_j) \rvert^2 + 2 \sqrt{f(x_j)} \, v(x_j))$ plus the same boundary penalty: `PoissonRitzLoss`.

The network is the input convex network of `docs/methods/icnn.md` (`ICNN`), with $4$ hidden layers of $10$ units and the softplus (Section 5), so every iterate is convex.

The adaptive sampling (Section 4.3) is `VoronoiResampler`.
Before an epoch where it is due, it draws $S$ seeds $X_s$ uniformly in the domain, which split it into Voronoi cells $C_s$, and evaluates the loss density $d(X_s) = \lvert D^2 v(X_s) - P^n(X_s) \rvert_F^2$ at the seeds with the network $v$ being trained.
Cell $s$ gets $n_s = M d(X_s) / \sum_j d(X_j)$ of the $M$ interior points, rounded to integers by largest remainder, drawn uniformly in the cell, and each of them the weight $\lvert C_s \rvert / n_s$, so that the weighted sum $\sum_s (\lvert C_s \rvert / n_s) \sum_i \lvert D^2 v(X_{s,i}) - P^n(X_{s,i}) \rvert^2$ replaces the mean of $E$ (the paper's $\tilde L_{PDE}$).
The volumes $\lvert C_s \rvert$ are the shares of a uniform pool of $30000$ points in each cell, divided by the pool, so the weights sum to $1$ (the losses are means over the domain, not integrals).
$P^n$ is projected anew at the new points from the frozen $u^n$; the boundary points never change.

A solve is one `run` of the solver lifecycle (ADR 0003): the start's training, then `iterations` splitting iterations, each training one call of the shared training loop of ADR 0008 with its own loss, optimizer and step budget.
Every training has `epochs` epochs: Adam (`pretrain`) takes one step per epoch first, then L-BFGS takes `epoch_steps` steps per epoch for its share, which falls from `refine_epochs` epochs in the start to `last_refine_epochs` in the last iteration, linearly, rounded down (Section 5).
The step count goes on across the trainings, so a callback sees one solve, and `Result.info["splitting"]` holds one record per training with the network's parameters after it, from which a benchmark reloads every iterate.

## Source paper

A. Caboussat, M. Leclercq, A. Peruso, "An adaptive Deep Ritz framework for fully nonlinear PDEs", arXiv 2604.27731 (v2, the version read here; v1 has no Table 2).
Section 2 gives the splitting, Section 4 the Deep Ritz form and the adaptive sampling, Section 5 the implementation, Table 1 the L-BFGS configuration, Section 6.1 and Table 2 the first exponential case (T1 and T1b), Section 6.2 the second (T2b), Section 6.3 the branch selection (T8).
The splitting is that of A. Caboussat, R. Glowinski, D. C. Sorensen, "A least-squares method for the numerical solution of the Dirichlet problem for the elliptic Monge-Ampere equation in dimension two", ESAIM: COCV 19 (2013) 780-810.
The Deep Ritz method is that of W. E, B. Yu, "The Deep Ritz method", Commun. Math. Stat. 6 (2018) 1-12.

## Parameters

| Part | Parameter | Default | Source | Meaning |
|---|---|---|---|---|
| `DeepRitzSplitting` | `width`, `depth` | $10$, $4$ | Section 5 | units per hidden layer and hidden layers of the `ICNN` |
| `DeepRitzSplitting` | `init_std` | $1$ | ours, as `DirichletICNN` | standard deviation of every initial parameter |
| `DeepRitzSplitting` | `boundary_weight` | $100$ | Section 6.1 ($\lambda$) | $C$, the weight of the boundary penalty in the start and every iteration |
| `DeepRitzSplitting` | `interior_points`, `boundary_points` | $3000$, $300$ | Section 6.1, Figure 10 | collocation points inside and on the boundary (`UniformSampler`) |
| `DeepRitzSplitting` | `cells` | $30$ | Table 2 | $S$, the seeds of the resampling; $0$ keeps the sampler's points (the table's "Deep Ritz") |
| `DeepRitzSplitting` | `every` | $10$ | v1, Section 6.1 | epochs between two resamplings |
| `DeepRitzSplitting` | `pool` | $30000$ | ours | uniform points that estimate the cell volumes |
| `DeepRitzSplitting` | `adam_lr` | $10^{-3}$ | ours | learning rate of Adam |
| `DeepRitzSplitting` | `history_size` | $25$ | Table 1 | curvature pairs of L-BFGS (strong Wolfe line search) |
| `SplittingSolver` | `iterations` | $16$ | Figures 3, 4, 8 | splitting iterations after the start |
| `SplittingSolver` | `epochs` | $200$ | Figures 3, 4, 8 | epochs of every training |
| `SplittingSolver` | `refine_epochs`, `last_refine_epochs` | $70$, $4$ | Section 5 | L-BFGS epochs of the start and of the last iteration |
| `SplittingSolver` | `epoch_steps` | $20$ | Table 1 | L-BFGS iterations per epoch ("max iterations / call") |
| `NeuralSolver` | `tol` | $10^{-7}$ | Table 1 | a training stops when its largest gradient component is at most this |
| `NeuralSolver` | `seed` | $0$ | | seeds the points, the initial network and the resampling |
| `NeuralSolver` | `accelerator` | `"cpu"` | | `"cpu"`, `"gpu"` or `"auto"` |

The figures put a marker at the end of each splitting iteration, every $200$ epochs, $17$ markers in all: the start and $16$ iterations, on an axis that runs to $3500$ epochs.
That fixes `epochs` and `iterations`; the split of the $200$ epochs between Adam and L-BFGS, and what an Adam epoch is, the paper does not give.
We count one Adam step as an epoch, full batch, so the start has $130$ Adam steps and $70 \times 20$ L-BFGS steps, and the last iteration $196$ and $4 \times 20$: $15484$ steps in all.

The preset takes the parameters of its parts flat: `DeepRitzSplitting(cells=0, seed=3)` is `SplittingSolver(network=ICNN(width=10, depth=4), loss=RitzLoss(boundary_weight=100.0), sampler=UniformSampler(interior_points=3000, boundary_points=300), optimizer=LBFGS(history_size=25), projection=MongeAmpereProjection(), start=PoissonRitzLoss(boundary_weight=100.0), resampler=None, pretrain=Adam(lr=1e-3), tol=1e-7, seed=3)`.
`SplittingSolver` composes with other parts: `start=None` with `IdentityStart` starts a transport problem from $\nabla u^0 = x$, and `RitzLoss` takes the Hausdorff terms of eq. (4.3) on a transport problem.
`docs/guide.md` shows how to swap a part or write one.

## Differences from the paper

- The paper does not give the epochs per training, the Adam schedule, the learning rate, the initial parameters, the volume pool or the iteration count; the defaults above read the first and the last from its figures and choose the rest.
- Each iteration's training starts from the sampler's fixed points, the same in every iteration; v1 (Section 6.1) says the points of each iteration are "initialized randomly uniformly", which may mean a fresh draw.
- The resampling does not reset L-BFGS: its curvature pairs from before a resampling stay in its memory, as nothing in the paper says otherwise.
- The splitting has no convergence test, as in the paper: it always makes `iterations` iterations, and `Result.info["converged"]` is False.

## Known limits

- The reproduction of Table 2 is a mismatch (`benchmarks/deep_ritz_splitting.md`).
  On T1 the splitting reaches a relative Hessian error below $5$% in $8$ or $9$ of $10$ seeds, against $10$ of $10$, and without resampling it follows the paper's own no-resampling curve; on T1b ($\alpha = 4$) no seed reaches it in $16$ iterations, against $6$ to $10$ of $10$.
- The adaptive sampling, with $P^n$ projected from the frozen $u^n$ as eq. (2.4) reads, barely changes the iterates: every resampled loss estimates the same integral, so on T1 `cells=30`, $60$ and $150$ end within a percentage point of `cells=0`, seed for seed, and none gives a speed-up (Finding 1 there).
  Projecting from the network being trained instead gives the paper's adaptive curve on T1 (Finding 2 there); the preset keeps eq. (2.4).
- On T1b the Deep Ritz start is far from the solution (median relative Hessian error $45$%, one seed $265$%), and the splitting stagnates from there (Finding 3 there).
- 2D Dirichlet problems only for the preset: the projection is the $2 \times 2$ one, and the Poisson start needs Dirichlet data.
  `SplittingSolver` takes a transport problem with `start=None` and an `IdentityStart` network, but its accuracy there is not measured (`benchmarks/deep_ritz_splitting.md`, Not compared).
- No target density (ADR 0009): a `SplittingSolver` handles an equation form only if its loss, its start and its projection all declare it, and none of the shipped ones does.
- The paper's Table 2 times its runs on its own hardware; ours run on a shared server, so the wall times and their speed-ups are recorded, not judged.
- The boundary condition is a penalty, as in `DirichletICNN`, so $u$ meets it only approximately.
- A long solve: $15484$ steps, $16$ projections and, with resampling, $19$ resamplings per iteration (before epochs $11, 21, \dots, 191$).
- The training is deterministic only on one machine with one torch thread count; `result.info` records `device` and `threads`.
