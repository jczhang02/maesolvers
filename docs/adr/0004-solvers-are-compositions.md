# Solvers are compositions of parts, with presets for the common ones

A classical solver is a scheme (grid, difference operators, residual, Jacobian) plus an iteration, for example `Newton(scheme=Standard9(n=64))` or `Newton(scheme=Monotone17(n=64))`, which Newton solves with the scheme's generalised Jacobian.
A neural solver is a network (MLP, ICNN), a loss (penalty, QS), a collocation sampler and an optimizer, run by the shared training loop.
The reason is that the parts vary independently and the literature compares them that way: the standard 9-point scheme picks a non-convex root under Newton but the convex one under the Poisson iteration (`benchmarks/standard_fd.md`, Finding 2), and ICNN differs from the penalty MLP in its network and its loss (and in its optimizer, `benchmarks/icnn.md`), not in the training loop.
Presets name the common pairs (`FDPoisson` is `Standard9` with `PoissonIteration`) and are what the `SOLVERS` registry and the comparison tables list, so the simple call `FDPoisson(n=64).solve(T1)` stays.
Difference operators and losses are pure functions, testable without a solver.
Not every pair is valid; an iteration checks in `check` that its scheme provides what it needs (for example, a Jacobian).

## Addendum (December 2026)

The adaptive Deep Ritz splitting of Caboussat-Leclercq-Peruso 2026 (#109, issue #47) is a neural solver with more parts.
`SplittingSolver`, a subclass of `NeuralSolver`, keeps the network, the loss, the sampler and the optimizer, and adds three part slots: `projection` (base `Projection`, the local step of the least-squares splitting, `MongeAmpereProjection`), `start` (the `Loss` of the start's training, `PoissonRitzLoss`, or `None` to start from the network as built) and `resampler` (base `Resampler`, which redraws the interior collocation points during a training, `VoronoiResampler`, or `None`).
A second optimizer part, `pretrain`, or `None`, takes the first epochs of every training before `optimizer`.
The schedule's parameters (`iterations`, `epochs`, `refine_epochs`, `epoch_steps`) are not parts; they give the step budget, so `max_steps` is not a parameter of this solver.
The loss of the linear step is a loss part like any other (`RitzLoss`); it reads the projected Hessians and the resampler's quadrature weights from two optional fields of `Batch`, `hessian_target` and `weights`, which the other losses ignore.
`supports` asks the three new parts too, and the preset `DeepRitzSplitting` names the parts of the paper (`docs/methods/deep_ritz_splitting.md`).
