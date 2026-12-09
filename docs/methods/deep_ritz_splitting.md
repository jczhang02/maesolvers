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
$P^n$ is projected anew at the new points from the frozen $u^n$, as eq. (2.4) reads (`target="frozen"`, the default); with `target="live"` the target at the new points is instead the projection of the Hessian of the network being trained at that moment, so each resampling is also a step of the splitting, while the density $d$ that places the points stays the misfit to $P^n$.
The boundary points never change.

A solve is one `run` of the solver lifecycle (ADR 0003): the start's training, then `iterations` splitting iterations, each training one call of the shared training loop of ADR 0008 with its own loss, optimizer and step budget.
Training $k$ ($0$ the start, $n$ iteration $n$) has `epochs[k]` epochs: Adam (`pretrain`) takes one step per epoch first, then L-BFGS takes `epoch_steps` steps per epoch for the last `refine_epochs[k]` (Section 5); an integer for `epochs` or `refine_epochs` gives every training the same.
The step count goes on across the trainings, so a callback sees one solve, and `Result.info["splitting"]` holds one record per training with the epochs of the schedule up to its end and the network's parameters after it, from which a benchmark reloads every iterate.

## Source paper

A. Caboussat, M. Leclercq, A. Peruso, "An adaptive Deep Ritz framework for second-order fully nonlinear partial differential equations", arXiv 2604.27731 (v2, the version read here, Zotero item MTP6LCPI; v1 has no Table 2).
Section 2 gives the splitting, Section 4 the Deep Ritz form and the adaptive sampling, Section 5 the implementation, Table 1 the L-BFGS configuration, Section 6.1 and Table 2 the first exponential case (T1 and T1b), Section 6.2 the second (T2b), Section 6.3 the unit disk with its curved boundary (T8).
The splitting is that of A. Caboussat, R. Glowinski, D. C. Sorensen, "A least-squares method for the numerical solution of the Dirichlet problem for the elliptic Monge-Ampere equation in dimension two", ESAIM: COCV 19 (2013) 780-810.
The Deep Ritz method is that of W. E, B. Yu, "The Deep Ritz method", Commun. Math. Stat. 6 (2018) 1-12.

## Parameters

| Part | Parameter | Default | Source | Meaning |
|---|---|---|---|---|
| `DeepRitzSplitting` | `width`, `depth` | $10$, $4$ | Section 5 | units per hidden layer and hidden layers of the `ICNN` |
| `DeepRitzSplitting` | `init_std` | $1$ | ours, as `DirichletICNN` | standard deviation of every initial parameter |
| `DeepRitzSplitting` | `boundary_weight` | $100$ | ours, from Section 6.1 | $C$, the weight of the boundary penalty in the start and every iteration; Section 6.1's "$3000$ collocation points and $\lambda = 100$" may give it to the PINN baseline only, though $\lambda$ is the symbol of $C$ in eq. (4.1) (Finding 4 of the benchmark), and Section 6.4 (p. $16$) sets $\lambda = 1000$ for the same loss on Pucci's equation, the only weight the paper gives unambiguously for its own loss; at $\alpha = 4$, $C = 1000$ gives Table 2's Deep Ritz row ($6/10$) and $C = 10000$ its row $S = 30$ ($10/10$), both at a cost of runs on T1 (Finding 3); whether the preset should take $C = 1000$ is open (#186) |
| `DeepRitzSplitting` | `interior_points`, `boundary_points` | $3000$, $300$ | Section 6.1, Figure 10 | collocation points inside and on the boundary (`UniformSampler`) |
| `DeepRitzSplitting` | `cells` | $30$ | Table 2 | $S$, the seeds of the resampling; $0$ keeps the sampler's points (the table's "Deep Ritz") |
| `DeepRitzSplitting` | `every` | $10$ | v1, Section 6.1 | epochs between two resamplings |
| `DeepRitzSplitting` | `pool` | $30000$ | ours | uniform points that estimate the cell volumes |
| `DeepRitzSplitting` | `adam_lr` | $10^{-3}$ | ours | learning rate of Adam |
| `DeepRitzSplitting` | `history_size` | $25$ | Table 1 | curvature pairs of L-BFGS (strong Wolfe line search) |
| `SplittingSolver` | `iterations` | $25$ | Figures 3(b), 4, 8 | splitting iterations after the start |
| `SplittingSolver` | `epochs` | $226$, $192$ ($\times 6$), $135$, $117$, $110$ ($\times 17$) | Figures 3(b), 4, 8 | epochs of each training, the start's first; $3500$ in all |
| `SplittingSolver` | `refine_epochs` | $70$ ($\times 7$), $24$, $9$, $4$ ($\times 17$) | ours, from Section 5 | L-BFGS epochs of each training; Adam takes the rest |
| `SplittingSolver` | `epoch_steps` | $20$ | Table 1 | L-BFGS iterations per epoch ("max iterations / call") |
| `SplittingSolver` | `target` | `"frozen"` | eq. (2.4) | the network a resampling projects the target at the new points from: `"frozen"`, $u^n$, or `"live"`, the network being trained (Finding 2 of the benchmark); without a resampler the two give the same solve |
| `NeuralSolver` | `tol` | $10^{-7}$ | Table 1 | a training stops when its largest gradient component is at most this |
| `NeuralSolver` | `seed` | $0$ | | seeds the points, the initial network and the resampling |
| `NeuralSolver` | `accelerator` | `"cpu"` | | `"cpu"`, `"gpu"` or `"auto"` |

The figures put a marker at the end of each training, on an axis of epochs that runs from the start's marker to $3500$; `benchmarks/deep_ritz_splitting.md` transcribes their positions, read in the pixels of Figures 4(b), 4(c), 8(b) and 8(c) (Figure 3(b) has the same).
The start's marker is at epoch $226$, the next six $192$ apart, then $135$ and $117$, and the last $17$ are $110$ apart, the last at $3500$: $25$ iterations after the start, each position to within about $2$ epochs.
That fixes `iterations` and `epochs`, and matches Section 4.2: "the number of epochs used for each Deep Ritz solve is reduced as the iterations progress".
How a training's epochs split between Adam and L-BFGS, and what an Adam epoch is, the paper does not give; Section 5 says only that the first iterations take "up to $70$ L-BFGS epochs", "progressively decreased to as few as $4$".
We put that fall where the epochs fall: $70$ L-BFGS epochs in the start and the first six iterations, $4$ from iteration $9$ on, and $24$ and $9$ in iterations $7$ and $8$, in proportion to their epochs ($4 + 66 \times 25/82$ and $4 + 66 \times 7/82$, rounded down).
So Adam takes $156$ epochs of the start, $122$ of each of the first six iterations, $111$ and $108$ of the next two and $106$ of the rest, an almost constant share; a linear fall of the L-BFGS epochs under these totals would instead make the Adam epochs rise and fall from one iteration to the next.
We count one Adam step as an epoch, full batch, and an L-BFGS epoch as `epoch_steps` steps: $14729$ steps in all.

The preset takes the parameters of its parts flat: `DeepRitzSplitting(cells=0, seed=3)` is `SplittingSolver(network=ICNN(width=10, depth=4), loss=RitzLoss(boundary_weight=100.0), sampler=UniformSampler(interior_points=3000, boundary_points=300), optimizer=LBFGS(history_size=25), projection=MongeAmpereProjection(), start=PoissonRitzLoss(boundary_weight=100.0), resampler=None, pretrain=Adam(lr=1e-3), tol=1e-7, seed=3)`.
`SplittingSolver` composes with other parts: `start=None` with `IdentityStart` starts a transport problem from $\nabla u^0 = x$, and `RitzLoss` takes the Hausdorff terms of eq. (4.3) on a transport problem.
`docs/guide.md` shows how to swap a part or write one.

## Differences from the paper

- The paper does not give the epochs per training, the iteration count, the split of each training between Adam and L-BFGS, the learning rate, the initial parameters or the volume pool; the defaults above read the first two from the markers of its figures, the split from Section 5 as described, and choose the rest.
- Each iteration's training starts from the sampler's fixed points, the same in every iteration; v1 (Section 6.1) says the points of each iteration are "initialized randomly uniformly", which may mean a fresh draw.
- The start trains on the sampler's points without resampling, our reading: the paper does not say whether the adaptive sampling runs during the start, and its adaptive starts sit above its uniform ones in Figures 4(c) and 8(c), so it may.
- The resampling does not reset L-BFGS: its curvature pairs from before a resampling stay in its memory, as nothing in the paper says otherwise.
- The paper does not say which network a resampling projects the target from; `target` takes either reading, eq. (2.4) by default.
- The splitting has no convergence test, as in the paper: it always makes `iterations` iterations, and `Result.info["converged"]` is False.

## Known limits

- The reproduction of Table 2 is a mismatch (`benchmarks/deep_ritz_splitting.md`); only its PINN rows, `DirichletICNN` at its defaults, reproduce, at the statistical level (Finding 4 there).
  On T1 the splitting reaches a relative Hessian error below $5$% in $9$ of $10$ seeds in every setting, against $10$ of $10$, and without resampling it follows the paper's own no-resampling curve, on the paper's epochs; on T1b ($\alpha = 4$) no seed reaches it in $25$ iterations, against $6$ to $10$ of $10$.
- The adaptive sampling, with $P^n$ projected from the frozen $u^n$ as eq. (2.4) reads, barely changes the iterates: every resampled loss estimates the same integral, so on T1 `cells=30`, $60$ and $150$ end within $1.3$ percentage points of `cells=0`, seed for seed, and none gives a speed-up (Finding 1 there).
  Projecting from the network being trained instead, `target="live"`, gives the paper's adaptive curve on T1 (Finding 2 there); the preset keeps eq. (2.4) by default.
- On T1b the Deep Ritz start is far from the solution (median relative Hessian error $42$%, two seeds above $100$%) and changes much from one schedule to another, and the splitting stagnates from there (Finding 3 there).
  The boundary weight $C = 100$ holds the boundary too loosely at $\alpha = 4$: with $C = 1000$ or $10000$ the start's median error halves and $6$ to $10$ of $10$ seeds reach $5$% over the whole schedule, the paper's $6/10$ without resampling at $C = 1000$ and its $10/10$ with $S = 30$ at $C = 10000$, but on T1 only $7$ or $8$ of $10$ do, against $9$ at $C = 100$; of the other settings of the start, Adam's rate, its epochs, the initial spread, the scale of the solution and the points of the measure, none brings T1b's median start below $30$%, and none but the scale removes the starts far off (Finding 3 there).
  The preset keeps $C = 100$; Section 6.4 of the paper sets $\lambda = 1000$ for the same loss on Pucci's equation, which leaves open whether Section 6.1's $\lambda = 100$ is the splitting's weight at all; JC ruled on 2026-12-08 to keep $C = 100$, the reading fixed before the runs, since taking $1000$ after seeing them would tune toward the paper (ADR 0002, #186).
- 2D Dirichlet problems only for the preset: the projection is the $2 \times 2$ one, and the Poisson start needs Dirichlet data.
  The preset takes a `ConvexPolygon`, as its sampler and resampler draw points in one, and since #169 the `DiskUnionSquare` of T39 and T40, but its accuracy on either is not measured.
  `SplittingSolver` takes a transport problem with `start=None` and an `IdentityStart` network, but its accuracy there is not measured (`benchmarks/deep_ritz_splitting.md`, Not compared).
- No target density (ADR 0009): a `SplittingSolver` handles an equation form only if its loss, its start and its projection all declare it, and none of the shipped ones does.
- The paper's Table 2 times its runs on its own hardware; ours run on a shared server, so the wall times and their speed-ups are recorded, not judged.
- The boundary condition is a penalty, as in `DirichletICNN`, so $u$ meets it only approximately.
- A long solve: $14729$ steps, $25$ projections and, with resampling, $308$ resamplings: $19$ in each of the first six iterations (before epochs $11, 21, \dots, 191$), $13$ and $11$ in the next two and $10$ in each of the last $17$.
- The training is deterministic only on one machine with one torch thread count; `result.info` records `device` and `threads`.
