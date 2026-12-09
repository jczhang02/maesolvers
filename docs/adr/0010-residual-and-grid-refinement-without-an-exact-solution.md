# A problem without an exact solution is judged by the residual next to convexity and by grid refinement

Status: accepted by JC on 2026-12-08 (#102).

`evaluate` (ADR 0007) takes its errors from the problem's exact solution, so for a problem without one it reports convexity, cost and the problem's observables, and no error.
That leaves without a measure the users ADR 0009 is for, who solve problems of their own, and it is what ADR 0009 left open.
So `maesolvers.metrics` gains two functions beside `evaluate`, which stays as ADR 0007 freezes it: an equation residual, which reports convexity with it, and a grid-refinement check.
Neither proves a solution right; with convexity they catch the failures the catalogue problems with an exact solution show, each some that the others miss (the table below).

## The equation residual

`equation_residual(result)` returns `equation_residual_max` and `equation_residual_rms`, the max absolute value and the root mean square of

$$r = \det H - F$$

over the points where `evaluate` measures convexity, with the same Hessian $H$: the method's node Hessian at its interior nodes (`Result.interior`, else the nodes inside the domain), else its callable Hessian on the shared evaluation grid.
$F$ is the right-hand side of the problem's equation on the result: $f(x)$; $F(x, u, \nabla u)$ for an `RHS`; and $f(x) / g(\nabla u)$ for a transport problem with a target density $g$, whose second boundary condition the residual does not check.
$u$ is the result's node values at its nodes and `result.u` on the grid; $\nabla u$ is `gradient_fd` of `result.u`, since a `Result` carries no gradient.
Points where the problem's data $f(x)$ is not finite are left out, such as T2's corner $(1, 1)$, which is on the shared grid; a non-finite Hessian at any point gives NaN, as it does for convexity, and so does a non-finite $F$, infinite or NaN, at a point left in, so a broken result never passes.
An `RHS` has no data apart from the result, so all its points are left in: a singularity that $f(x)$ would leave out gives NaN in an `RHS`, and so does a target density that vanishes or is NaN at $\nabla u$.
A result without a Hessian has no residual, as it has no convexity, and the function returns an empty dict.

The residual comes in one dict with `evaluate`'s convexity fields at the same points (`nonconvex_fraction`, `eigmin`, and `eigmin_exact` when the problem has an exact solution), because the equation does not see the sign of the Hessian.
`FDNewton` on T2 reaches a non-convex discrete root at every $n$ from $32$ to $256$, non-convex at $0.3$% to $1.2$% of the interior nodes, with a max error of $0.017$ to $0.021$ at the nodes that does not fall, and a residual of at most $6.0 \times 10^{-8}$; T8's concave solution $(1 - \lvert x \rvert^2) / 2$ has residual $0$.

What the residual measures depends on the Hessian a method reports.
For the standard 9-point scheme, whose node Hessian is the one it solves with, it is the scheme's own residual, near the solver's tolerance once Newton converged, and says only that.
Where $F$ depends on $\nabla u$, it also holds the difference between $F$ at the scheme's gradient and at the interpolant's: on test problem 2 of #97 at $R = 2$ it falls from $1.6 \times 10^{-3}$ at $n = 16$ to $1.1 \times 10^{-5}$ at $n = 256$.
For the monotone schemes, which report the centred Hessian, it is the consistency error of their root measured by that Hessian, and it is what shows that `FDMonotone`'s solutions converge to a limit off the solution: on T1 it rises from $0.34$ at $n = 16$ to $0.43$ at $n = 256$, while the refinement check below sees second order.
Where the solution is not classical the residual need not fall: on T7, which has no classical solution at the corners, `FDMonotone`'s grows from $26$ at $n = 16$ to $1960$ at $n = 128$, and its centred Hessian is non-convex at $7$% to $10$% of the nodes, while its solutions settle at first order (refinement orders $1.10$ and $1.04$ in the max norm); there the residual and convexity say that the solution is not classical, and cannot tell a failure of the method from the problem's own singularity.
At $n = 256$ its Newton iteration stops after $40$ of its $200$ iterations without converging: its max residual reaches $1.40 \times 10^{-10}$ at the $39$th and $1.36 \times 10^{-10}$ at the $40$th, above the tolerance of $10^{-10}$, and `Newton` stops short of `max_iter` only when no halving of its next step decreases the residual enough (the residuals of the MLflow run `diagnostic-metrics-n=256` in `maesolvers-fdmonotone-T7`); that solve is left out here.

## The grid-refinement check

`grid_refinement(results, ratio=2.0)` takes two or three results of one method on one problem object at $n$, $\rho n$ and $\rho^2 n$ cells per side, coarse to fine, $\rho$ being `ratio`.
With $d_k$ the difference of the solutions $k$ and $k + 1$ on the shared evaluation grid, through `result.u`, each side's mean subtracted first for a transport problem as in `evaluate`, it returns `refinement_max` and `refinement_rms`, the max absolute and RMS values of the last difference, and with three results `refinement_order_max` and `refinement_order_rms`,

$$p = \frac{\log(d_1 / d_2)}{\log \rho}$$

in each norm, NaN unless both differences are positive and finite.
A `Result` records no grid size and no method, so the caller supplies the refinement and the function checks only that the results share the problem object.

When a method's error at $n$ is $C n^{-p}$ times a fixed function, $d_1$ is $1 - \rho^{-p}$ times that error, and the observed order is $p$; the triangle inequality bounds $d_1$ by the sum of the two errors in any case.
On T1 `FDNewton`'s difference of $n = 32$ and $64$ is $0.750$ times the error at $n = 32$ on the shared grid, and the order over $16$, $32$, $64$ is $1.992$, where the error's is $1.998$.
The shared grid is the one place all methods share, so the interpolant's error enters: on T8 the 9-point scheme is exact at the nodes (to $1.1 \times 10^{-13}$), and the check follows the Clough-Tocher interpolant's error, whose shape changes with $n$, so that $d_1$ is $1.09$ times the error at $n = 32$, with orders $1.97$, $1.93$ and $2.06$ against the error's $1.92$, $1.93$ and $2.14$.

The check sees whether the solutions settle, not whether they settle on the solution.
It catches `FDNewton`'s non-convex roots on some grids only.
On T2 their orders over the triples from $n = 16$ to $256$ are $0.01$, $0.90$ and $0.35$, against $0.52$, $0.56$ and $0.98$ for the convex, convergent `FDPoisson`, so at $32$, $64$, $128$ the wrong roots show the higher order; the shared grid does not help there, since up to $n = 64$ its error is the interpolant's at the corner, the same for both solvers ($0.063$, $0.044$, $0.026$).
On T7 the orders of `FDNewton`'s roots over the same triples are $-1.16$, $0.68$ and $1.01$, against $0.99$, $1.00$ and $1.00$ for the convex `FDPoisson`, so over $64$, $128$, $256$ the roots show the order of the convex solutions.
But `FDMonotone`, whose 17-point stencil has an angular error that does not fall with $h$ (`docs/methods/monotone17.md`), converges at second order to a limit off the solution: on T1 its difference of $n = 128$ and $256$ is $1.4 \times 10^{-5}$, with the order $1.98$, while its error stays at $4.4 \times 10^{-4}$; on T20 the difference is $8.4 \times 10^{-6}$, with the order $2.15$, against an error of $6.6 \times 10^{-4}$.
A method that reaches the same wrong solution at every grid, such as T8's concave solution, passes it too.

| Failure | Residual | Convexity | Refinement |
|---|---|---|---|
| A non-convex root (`FDNewton` on T2 and T7) | passes | catches | on some grids only |
| A limit off the solution (`FDMonotone` on T1) | catches: does not fall | passes | passes |
| The same on T20, where $f = 0$ on a disk | catches: does not fall | flags every solver there | passes |
| The concave branch (T8) | passes | catches | passes |

`nonconvex_fraction` counts every negative eigenvalue, so where $f$ vanishes it flags every solver, and it is read with `eigmin`: on T20 `FDPoisson`, which converges, is non-convex at $2$% to $6$% of the nodes with `eigmin` down to $-6.4 \times 10^{-8}$, rounding in the flat disk, `FDNewton` at $10$% to $12$% with `eigmin` down to $-0.23$, and `FDMonotone` at $4$% to $9$% with `eigmin` down to $-0.13$.

The numbers above come from `benchmarks/run_metrics_without_exact.py` at commit ade9d17, run on a100server with one BLAS thread per process: MLflow runs `diagnostic-metrics-n=<n>` in `maesolvers-<solver>-<problem>`, log `/jczhang02/maesolvers-data/logs/w4-metrics-adr-diagnostic.log`; `FDPoisson` on T7 from the same script at commit f71a56c (`--chains T7:FDPoisson`, with `max_iter` $10^5$, since the Poisson iteration takes $12745$ iterations at $n = 128$ and $44042$ at $n = 256$; every solve converged), MLflow runs `diagnostic-metrics-n=<n>` in `maesolvers-fdpoisson-T7`, log `w4-metrics-adr-fix1-t7-poisson.log` in the same directory.

## Considered options

- **Add the fields to `evaluate`**: rejected, because ADR 0007 freezes `evaluate`, and the comparison table, the command line and the research code read its dict as it is.
- **The residual alone**, as the cheaper of the two: rejected, because `FDNewton`'s roots on T2 pass it.
- **The residual on the shared grid for every method**, from central differences of `result.u`: rejected, because the interpolant of a grid method is a spline, a Clough-Tocher or a piecewise linear function, whose second derivatives are the interpolation's, not the method's; the points would also differ from those of convexity.
- **A residual relative to $F$**: rejected, because $f$ vanishes on T20's disk and on all of T40, T4's disk and T5's.
- **A check that takes a solver and runs the grids itself**: rejected for now, because `maesolvers.metrics` measures results and never solves, and the grid parameter is not uniform across methods (cells per side, mesh size, point spacing, none for a neural method).
- **Differences at the coarse grid's nodes** instead of the shared grid: rejected, because the nodes of $n$ are not all nodes of $2 n$ for every method (Shortley-Weller nodes, meshes, point clouds); the shared grid is common to all, as for `evaluate`'s `max_grid`.
- **A Richardson estimate of the error**, $d_2 / (\rho^p - 1)$: not reported, because it presumes the asymptotic regime that the order is there to check: for `FDMonotone` on T1 at $n = 256$ it gives $4.6 \times 10^{-6}$ for an error of $4.4 \times 10^{-4}$.
- **A threshold that sets the order to NaN for differences at the level of rounding**: not adopted, because the rounding level of a solve depends on its conditioning, not on the machine epsilon alone; the docstring says that such an order means nothing.

## Consequences

- `evaluate`, `Problem` and `Result` do not change; `maesolvers.metrics` exports `equation_residual` and `grid_refinement`, whose field names do not clash with `evaluate`'s, so the dicts merge, nor with the scheme's own `Result.info["residual_max"]`.
- A neural result has a callable Hessian, so it has a residual on the shared grid; it has no grid, so `grid_refinement` does not apply, and the spread over seeds (`summarize`) stays its measure; a refinement in the network's size or the collocation points is not decided here.
- A field in `Result` for the grid size, which would let `grid_refinement` check the refinement, would need ADR 0007 to allow it.
- The comparison table keeps reporting `evaluate` only.
