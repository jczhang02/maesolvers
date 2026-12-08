# Semi-Lagrangian scheme: published versus ours

`FDSemiLagrangian` (`Howard` on `SemiLagrangian`) against Feng and Jensen, SIAM J. Numer. Anal. 55 (2017), Section 8, read from the journal PDF (`sources.md`, section 7).
**Levels (ADR 0002): figure only on T39 in $L^\infty$ and $H^1$**, against Figure 6, a table of the best relative errors in $L^2$, $L^\infty$ and $H^1$ over the stencil factor $m$ at each level under a figure caption, and the rates of p. 711; **mismatch on T39 in $L^2$**, where ours is $3.8$ to $6.0$ times the paper's at the same best $m$ and nearly the same rate (Finding 4); **mismatch on T40** in all three norms, which our structured grid solves to the rounding level (Finding 1).
The paper's nonsmooth behaviour is compared on T40 turned off the grid, a test-local problem without a T id (Finding 2).

Receipt: `feng_jensen2017.csv`, written by `run_feng_jensen2017.py --levels 8` on a100server at commit a2f8f0f, clean checkout (tmux `maesolvers-w4-semilagrangian-sweep`), $6$ worker processes with one thread each, the 1-minute load average $30.7$ at the start and $19.1$ at the end (read with `uptime` by the session that launched it, and recorded in the last line of `w4-semilagrangian-sweep.log` in the data directory's `logs`): T39, T40 and T40 turned on $n = 10 \cdot 2^l$, $l = 0, \ldots, 7$, with $m = 2, 4, \ldots, 64$, $144$ solves, each with its $L^2$ and $H^1$ errors (`rel_l2_err`, `rel_h1_err`).
It replaces the receipt of 4010174 (tmux `maesolvers-feng-jensen-fe`), whose $141$ rows lacked three solves at $n = 1280$ with small $m$, T40 at $m = 2$ and T40 turned at $m = 2$ and $4$: with a budget of $10 N$ steps for each Krylov method, Howard's linear solves never reached their LU fallback, and a run at dde1578 took $2.5$ hours for T40 at $m = 2$ (MLflow run 99394efcf4db4f45b2a37c24e874cb94) and $3.6$ hours for T40 turned at $m = 4$ (run 49e68b077354419b8f261c7f03b66ca0), and was still solving T40 turned at $m = 2$ after $13$ hours.
With the budget of $2000$ steps of #72 (The Krylov budget, below), they took $1183$ s for T40 at $m = 2$ ($2$ steps), and $15{,}576$ s and $15{,}367$ s, $4.3$ hours each, for T40 turned at $m = 2$ and $4$ ($37$ and $17$ steps; MLflow runs 3c13d2ae1c8e40bb9704f6c7e456bbdb and a70aa20219fc4576afe28071126e413e).
T40 turned at $m = 4$ ends where the run at dde1578 did, $3.954 \times 10^{-2}$ in $17$ steps, and took longer than its $3.6$ hours, at a load not recorded then: the cap does not speed up this solve (The Krylov budget).
Of the $141$ rows the two receipts share, $132$ agree in every column but `time_s`; $9$ at $n = 640$ and $1280$ differ, with the same Howard steps (`w4-semilagrangian-receipt-diff.log` in the data directory's `logs`, a column-by-column diff of the two CSVs): the budget changes only the solves whose Krylov methods needed more than $2000$ steps.
It also raises the cap of a system of fewer than $200$ unknowns, where $10 N$ is below $2000$; none of those rows moved, all $9$ being at $n = 640$ and $1280$.
Their error columns move at the rounding level, the relative max error by at most $1.7 \times 10^{-13}$ and every error column by at most $8.3 \times 10^{-13}$ (`rel_h1_err` of T40 at $n = 640$, $m = 2$).
`residual_max` moves in $7$ of them, on T40 by a factor $2$ to $8$ ($7.6 \times 10^{-6}$ to $9.5 \times 10^{-7}$ at $n = 1280$, $m = 4$), on T39 and T40 turned by a relative $3.3 \times 10^{-9}$ at most.
The fit's `nonconvex_fraction` moves in $7$ of them by $3.4 \times 10^{-4}$ to $6.5 \times 10^{-2}$ (T40 at $n = 1280$: $0.563$ to $0.498$ at $m = 8$, $0.597$ to $0.560$ at $m = 16$, $0.547$ to $0.524$ at $m = 4$), because the fit is sensitive to rounding: where the second differences are $0$ up to rounding, rounding decides the sign of the fitted eigenvalues (Finding 3).
None of the three new solves is the best $m$ at its level, and the tables below are those of 4010174; T40, which has none, has at $n = 1280$ its best $m$ in the max and $L^2$ errors at $32$ instead of $16$, whose max error moved from $1.72 \times 10^{-14}$ to $3.67 \times 10^{-14}$; in $H^1$ it stays at $16$ ($1.11 \times 10^{-13}$).
4010174 had in turn replaced the receipt of cf16a7c (tmux `maesolvers-feng-jensen3`), which had no $L^2$ and $H^1$ columns, with every column the two share but `time_s` the same string in all $141$ rows; MLflow marks the runs of cf16a7c for the three left-out rows `KILLED`, as it does the six runs of the first runner at 119b73f in `-T39` and the unfinished $m = 2$ run of dde1578 in `-T40_turned`.
Every solve in the receipt converged (Howard's step below $10^{-6}$).
Every solve is an MLflow run named `n=<n> m=<m>` in `maesolvers-feng_jensen2017-T39`, `-T40` and `-T40_turned`, status `FINISHED`; the tag `mlflow.source.git.commit` tells the runs of the four commits apart, and those of 4010174 and a2f8f0f log `rel_l2_err` and `rel_h1_err` besides `evaluate`'s metrics.
The receipt's `nonconvex_fraction` column measures the least-squares Hessian fit, not the solution (Finding 3).
Diagnostics behind Finding 3 and the timing of `Newton` (Howard's algorithm): `feng_jensen2017_checks.csv`, written by `run_feng_jensen2017.py --checks` on a100server at commit a2f8f0f, clean checkout (tmux `maesolvers-w4-semilagrangian-checks`, $4$ threads), each row also an MLflow run named `check=<kind> n=<n> m=<m>` in `maesolvers-feng_jensen2017-<problem>` (T20's in `-T20`).
`python benchmarks/run_feng_jensen2017.py --summary benchmarks/feng_jensen2017.csv` prints the tables below from the CSV.

## The comparison

The paper refines a quasi-uniform unstructured triangulation of the domain, from $91$ nodes to $1{,}214{,}465$ in $7$ uniform refinements, and for each level prints the smallest relative error over $m$ in $\lbrace 2, 4, 8, 16, 32, 64 \rbrace$ with the minimising $m$.
We refine the grid $n = 10, 20, \ldots, 1280$ cells per side of $[-1, 1]^2$, $h = 2/n$, which holds $1.14$ to $1.43$ times as many nodes as the paper's level of the same index ($130$ to $1.38$ million), over the same $m$, and pair the levels by their index.
The $L^\infty$ errors are at the nodes, relative to $\max \lvert u \rvert$ over the domain: $4$ for T39 (at the corner $(1, 1){}$), $1$ for T40.
The $L^2$ and $H^1$ errors are those of the piecewise linear solution over the triangulated domain, relative to the norms of $u$ there (Conventions, Error measure); each norm has its own best $m$, as in the paper.

## T39, the quartic problem: figure only in $L^\infty$ and $H^1$, mismatch in $L^2$

$L^\infty$, the paper's middle column:

| $n$ | nodes | ours | $m$ | steps | paper's DoFs | paper | paper's $m$ |
|---|---|---|---|---|---|---|---|
| $10$ | $130$ | $5.72 \times 10^{-2}$ | $2$ | $4$ | $91$ | $9.26 \times 10^{-2}$ | $2$ |
| $20$ | $459$ | $2.70 \times 10^{-2}$ | $2$ | $4$ | $329$ | $3.85 \times 10^{-2}$ | $2$ |
| $40$ | $1{,}618$ | $1.57 \times 10^{-2}$ | $4$ | $5$ | $1{,}249$ | $2.15 \times 10^{-2}$ | $2$ |
| $80$ | $5{,}952$ | $7.61 \times 10^{-3}$ | $4$ | $5$ | $4{,}865$ | $9.59 \times 10^{-3}$ | $4$ |
| $160$ | $22{,}666$ | $4.09 \times 10^{-3}$ | $8$ | $5$ | $19{,}201$ | $5.63 \times 10^{-3}$ | $4$ |
| $320$ | $88{,}329$ | $2.12 \times 10^{-3}$ | $8$ | $5$ | $76{,}289$ | $2.44 \times 10^{-3}$ | $8$ |
| $640$ | $348{,}562$ | $1.15 \times 10^{-3}$ | $16$ | $5$ | $304{,}129$ | $1.51 \times 10^{-3}$ | $8$ |
| $1280$ | $1{,}384{,}524$ | $6.71 \times 10^{-4}$ | $16$ | $5$ | $1{,}214{,}465$ | $6.59 \times 10^{-4}$ | $16$ |

Rates: ours $h^{0.92}$ end to end, the paper's measure ($h^{0.92}$ by least squares too), against $h^{1.02}$; in the best $k$, ours $k^{1.60}$ against $k^{1.78}$.

Verdict: figure only, and close.
At every level ours lies between $0.62$ and $1.02$ times the paper's error, the best $m$ follows the paper's to within a factor $2$ (equal at $5$ of $8$ levels), and the end-to-end rate is $0.10$ below the paper's.
By the numbers this would meet the order-of-magnitude level of ADR 0002 (ratio in $[1/2, 2]$, orders within $0.2$), but that level compares at the paper's printed grids, and our grids are not the paper's: they are paired with its levels by index, with $14$% to $43$% more nodes (Conventions).
Each column of the paper's Figure 7 is ours too: at a fixed $m$ the error stops falling once $h / k$ is no longer small (at $m = 2$ it levels off at $1.66 \times 10^{-2}$, the paper's at about $1.3 \times 10^{-2}$), and a larger $m$ wins at a finer grid.

$L^2$ and $H^1$, the paper's first and last columns, each with its own best $m$:

| $n$ | $L^2$ ours | $m$ | paper | paper's $m$ | $H^1$ ours | $m$ | paper | paper's $m$ |
|---|---|---|---|---|---|---|---|---|
| $10$ | $2.62 \times 10^{-1}$ | $2$ | $6.92 \times 10^{-2}$ | $2$ | $2.54 \times 10^{-1}$ | $2$ | $1.86 \times 10^{-1}$ | $2$ |
| $20$ | $1.25 \times 10^{-1}$ | $2$ | $2.99 \times 10^{-2}$ | $2$ | $1.29 \times 10^{-1}$ | $2$ | $9.08 \times 10^{-2}$ | $2$ |
| $40$ | $6.51 \times 10^{-2}$ | $4$ | $1.69 \times 10^{-2}$ | $4$ | $6.69 \times 10^{-2}$ | $4$ | $4.93 \times 10^{-2}$ | $4$ |
| $80$ | $3.33 \times 10^{-2}$ | $4$ | $7.12 \times 10^{-3}$ | $4$ | $3.44 \times 10^{-2}$ | $4$ | $2.28 \times 10^{-2}$ | $4$ |
| $160$ | $1.65 \times 10^{-2}$ | $8$ | $4.18 \times 10^{-3}$ | $8$ | $1.68 \times 10^{-2}$ | $8$ | $1.28 \times 10^{-2}$ | $8$ |
| $320$ | $9.13 \times 10^{-3}$ | $8$ | $1.78 \times 10^{-3}$ | $8$ | $8.88 \times 10^{-3}$ | $8$ | $5.82 \times 10^{-3}$ | $8$ |
| $640$ | $4.71 \times 10^{-3}$ | $16$ | $1.06 \times 10^{-3}$ | $16$ | $4.43 \times 10^{-3}$ | $16$ | $3.36 \times 10^{-3}$ | $8$ |
| $1280$ | $2.91 \times 10^{-3}$ | $16$ | $4.82 \times 10^{-4}$ | $16$ | $2.54 \times 10^{-3}$ | $16$ | $1.59 \times 10^{-3}$ | $16$ |

Rates: in $L^2$ ours $h^{0.93}$ end to end ($h^{0.94}$ by least squares) against $h^{1.02}$, and $k^{1.62}$ against $k^{1.79}$; in $H^1$ ours $h^{0.95}$ ($h^{0.96}$) against $h^{0.98}$, and $k^{1.66}$ against $k^{1.72}$.

Verdict in $H^1$: figure only, and close, as in $L^\infty$.
At every level ours is $1.31$ to $1.60$ times the paper's error, the best $m$ is the paper's at $7$ of $8$ levels ($16$ against $8$ at $n = 640$), and the rates differ by $0.03$ in $h$ and $0.06$ in $k$.

Verdict in $L^2$: mismatch.
Ours is $3.8$ to $6.0$ times the paper's error at every level, outside the factor $2$ of ADR 0002's order-of-magnitude level, while its best $m$ is the paper's at all $8$ levels and its rate is within $0.09$ of the paper's; Finding 4.

## T40, the nonsmooth problem: mismatch

Every solve, at every $n$ and $m$, ends within $2 \times 10^{-12}$ of the exact solution at the nodes (largest relative error $1.6 \times 10^{-12}$, at $n = 1280$, $m = 2$, a solve the receipt lacked before #72; at most $6.9 \times 10^{-13}$ at the other $m$), against $1.03 \times 10^{-1}$ to $4.51 \times 10^{-3}$ in the paper.
The $L^2$ and $H^1$ errors over the whole triangulated domain are at the rounding level too: at most $1.2 \times 10^{-12}$ and $1.9 \times 10^{-11}$ over all solves (both at $n = 1280$, $m = 2$), the best at each level $2.2 \times 10^{-14}$ and $1.1 \times 10^{-13}$ or less, against $4.50 \times 10^{-2}$ to $3.12 \times 10^{-4}$ and $2.02 \times 10^{-1}$ to $4.25 \times 10^{-2}$ in the paper.
That is a mismatch in the direction of a better result, and Finding 1 explains it: it is a property of the structured grid, not of the scheme.

## Finding 1: on a grid whose columns follow the kink, the interpolant of T40 solves the scheme

T40's kink is the line $x_1 = 0$.
Away from the boundary our triangulation is the lattice's, whose vertical lines through nodes are unions of triangle edges, and $x_1 = 0$ is either such a line (even $n$) or runs through the middle of a column of cells (odd $n$).
In both cases the piecewise linear interpolant $I u$ of $u = \lvert x_1 \rvert$ is there a convex function of $x_1$ alone, so along the stencil direction $(0, 1)$ its second difference is $0$, and along every other direction it is at least $0$.
The frame of $(0, 1)$ and $(1, 0)$ then gives $-\min (d_1, d_2) = 0$, every other frame gives at most $0$, and $I u$ solves the scheme, whose solution is unique.
The cells cut by the circle, whose triangles join lattice nodes to boundary points, are not covered by this argument; the receipt shows that they do not change the outcome: the error at the nodes is at the rounding level at every $n$ and $m$, and so are the $L^2$ and $H^1$ errors, so the piecewise linear solution is $u$ itself on the triangulated domain, which needs every triangle on one side of $x_1 = 0$.
`tests/test_semilagrangian.py` checks this at $n = 15$ and $16$.
The paper's mesh is unstructured, and the authors note that the kink "is not aligned with the computational mesh"; there $I u$ is not convex along $(0, 1)$ near the kink, and the scheme's error is $O(10^{-2})$.

## Finding 2: turned off the grid, the nonsmooth problem behaves like the paper's

T40 turned is T40 with the kink along the line through $0$ normal to $\nu = (\cos 0.3, \sin 0.3)$: $u = \lvert x \cdot \nu \rvert$, $f = 0$, the Dirichlet data from $u$, $\max \lvert u \rvert = \cos 0.3 + \sin 0.3$ at the corner $(1, 1)$.
No grid line and no stencil direction is parallel to the kink ($0.3 + \pi/2$ is not a multiple of $\pi/64$).

| $n$ | nodes | ours | $m$ | steps | paper (T40) | paper's $m$ |
|---|---|---|---|---|---|---|
| $10$ | $130$ | $5.25 \times 10^{-2}$ | $8$ | $4$ | $1.03 \times 10^{-1}$ | $4$ |
| $20$ | $459$ | $1.03 \times 10^{-2}$ | $16$ | $4$ | $5.69 \times 10^{-2}$ | $4$ |
| $40$ | $1{,}618$ | $9.92 \times 10^{-3}$ | $32$ | $4$ | $3.08 \times 10^{-2}$ | $8$ |
| $80$ | $5{,}952$ | $6.93 \times 10^{-3}$ | $64$ | $5$ | $2.03 \times 10^{-2}$ | $16$ |
| $160$ | $22{,}666$ | $6.11 \times 10^{-3}$ | $64$ | $6$ | $1.38 \times 10^{-2}$ | $32$ |
| $320$ | $88{,}329$ | $6.06 \times 10^{-3}$ | $64$ | $8$ | $9.12 \times 10^{-3}$ | $32$ |
| $640$ | $348{,}562$ | $5.85 \times 10^{-3}$ | $64$ | $8$ | $6.04 \times 10^{-3}$ | $64$ |
| $1280$ | $1{,}384{,}524$ | $5.76 \times 10^{-3}$ | $64$ | $8$ | $4.51 \times 10^{-3}$ | $64$ |

Rates: ours $h^{0.46}$ end to end and $h^{0.34}$ by least squares, against the paper's $h^{0.64}$ on T40: the end-to-end slope rests on the coarsest level, and from $n = 80$ on our best error falls by only $17$%.

At a fixed $m$ the error hardly falls with $h$ (at $m = 2$, $9.7 \times 10^{-2}$ from $n = 40$ on; at $m = 64$, from $6.9 \times 10^{-3}$ to $5.8 \times 10^{-3}$ between $n = 80$ and $1280$): the error near a kink is set by the stencil size, of order $h^2 / k^2$ times a second derivative that the kink makes of order $1 / h$.
So, as in the paper, a finer grid helps only with a wider stencil, and the best $m$ grows with the refinement, from $8$ to $64$; the set of $m$ stops at $64$, which is best from $n = 80$ on, so our best error stalls near $6 \times 10^{-3}$ where the paper's still falls.
At the finest two levels, where the paper's best $m$ is $64$ too, ours is within a factor $1.3$ of its T40 error ($5.85 \times 10^{-3}$ against $6.04 \times 10^{-3}$, $5.76 \times 10^{-3}$ against $4.51 \times 10^{-3}$); at the first six levels ours is $1.5$ to $5.5$ times smaller; there the wide stencils, clipped at the boundary, already do well on our grids, where the paper's errors at $m = 64$ are about $0.24$ on its first three levels (its Figure 7).

$L^2$ and $H^1$, each with its own best $m$, against the paper's T40:

| $n$ | $L^2$ ours | $m$ | paper (T40) | paper's $m$ | $H^1$ ours | $m$ | paper (T40) | paper's $m$ |
|---|---|---|---|---|---|---|---|---|
| $10$ | $3.58 \times 10^{-2}$ | $8$ | $4.50 \times 10^{-2}$ | $4$ | $2.52 \times 10^{-1}$ | $8$ | $2.02 \times 10^{-1}$ | $2$ |
| $20$ | $1.13 \times 10^{-2}$ | $16$ | $1.62 \times 10^{-2}$ | $4$ | $1.87 \times 10^{-1}$ | $16$ | $1.51 \times 10^{-1}$ | $4$ |
| $40$ | $4.25 \times 10^{-3}$ | $32$ | $7.11 \times 10^{-3}$ | $8$ | $1.31 \times 10^{-1}$ | $32$ | $1.21 \times 10^{-1}$ | $8$ |
| $80$ | $1.71 \times 10^{-3}$ | $64$ | $3.35 \times 10^{-3}$ | $16$ | $9.39 \times 10^{-2}$ | $64$ | $9.80 \times 10^{-2}$ | $16$ |
| $160$ | $8.70 \times 10^{-4}$ | $64$ | $1.70 \times 10^{-3}$ | $32$ | $6.99 \times 10^{-2}$ | $64$ | $7.91 \times 10^{-2}$ | $32$ |
| $320$ | $6.89 \times 10^{-4}$ | $64$ | $9.63 \times 10^{-4}$ | $32$ | $5.88 \times 10^{-2}$ | $64$ | $6.33 \times 10^{-2}$ | $32$ |
| $640$ | $6.15 \times 10^{-4}$ | $64$ | $5.10 \times 10^{-4}$ | $64$ | $5.45 \times 10^{-2}$ | $64$ | $5.12 \times 10^{-2}$ | $64$ |
| $1280$ | $5.81 \times 10^{-4}$ | $64$ | $3.12 \times 10^{-4}$ | $64$ | $5.26 \times 10^{-2}$ | $64$ | $4.25 \times 10^{-2}$ | $64$ |

Rates: in $L^2$ ours $h^{0.85}$ end to end and by least squares, against the paper's $h^{1.02}$; in $H^1$ ours $h^{0.32}$ ($h^{0.34}$ by least squares), against $h^{0.33}$.
The $H^1$ error, the paper's plainest sign of the kink, is within a factor $1.25$ of the paper's T40 error at every level ($0.88$ to $1.25$ times it) and falls at the paper's rate: the gradient of $u_h$ is wrong by $O(1)$ in a strip of triangles along the kink, as on the paper's mesh.
The $L^2$ error is $0.51$ to $0.80$ times the paper's at the first six levels and stalls with the best $m$ at $64$, as the $L^\infty$ error does, so at the finest two levels it is $1.2$ and $1.9$ times the paper's.

This is a comparison with a different problem, not a reproduction; it shows that the nonsmooth behaviour of Figures 6 and 7 comes from a kink across the mesh, which T40 on our grid lacks.

## Finding 3: the receipt's non-convex fraction measures the Hessian fit, not the solution

`node_hessian`, from which `evaluate` takes `nonconvex_fraction` and `eigmin`, is the least-squares fit of a symmetric matrix to the second differences along all $64$ stencil directions (`fit_hessian`).
At a root of the scheme every second difference is nonnegative (the scheme's root conditions), but a fit to nonnegative data can be indefinite: one unit difference and the others $0$ fit the eigenvalues $-1/D$ and $3/D$ for $D$ directions (`tests/test_semilagrangian.py`).
The fit is worst where the differences are nearly all $0$, in a flat region or next to a kink, so the receipt's `nonconvex_fraction` is $0.46$ to $0.76$ on T40 for solutions exact to $2 \times 10^{-12}$ ($0.31$ to $0.78$ on T40 turned, $0$ to $0.014$ on T39).
`run_feng_jensen2017.py --checks` measures it at the root (`feng_jensen2017_checks.csv`, rows `fit`, commit a2f8f0f, $4$ threads; the same values as at 87566d9, before #72):

| problem | $n$ | $m$ | max error (absolute) | nonconvex_fraction | eigmin | nodes with all $d \ge -10^{-8}$ | of those, fitted eigenvalue $\lt -10^{-6}$ | smallest $d$ |
|---|---|---|---|---|---|---|---|---|
| T20 | $361$ | $4$ | $1.06 \times 10^{-3}$ | $8.9$% | $-2.52 \times 10^{-2}$ | $95.2$% | $4.0$% (down to $-2.49 \times 10^{-2}$) | $-8.1 \times 10^{-4}$ |
| T39 | $320$ | $8$ | $8.47 \times 10^{-3}$ | $0$ | $1.1 \times 10^{-4}$ | $99.999$% | $0$ | $-5.4 \times 10^{-7}$ |
| T40 | $80$ | $16$ | $1.0 \times 10^{-15}$ | $65$% | $-2.34$ | $100$% | $25$% (down to $-2.34$) | $-1.2 \times 10^{-10}$ |
| T40 | $320$ | $16$ | $5.8 \times 10^{-15}$ | $64$% | $-9.25$ | $100$% | $7.8$% (down to $-9.25$) | $-1.9 \times 10^{-9}$ |
| T40 turned | $320$ | $16$ | $2.16 \times 10^{-2}$ | $58$% | $-4.67$ | $100$% | $16$% (down to $-4.67$) | $-9.3 \times 10^{-10}$ |

The second differences are nonnegative up to rounding on T39 and T40, and on T20 down to $-8.1 \times 10^{-4}$, a trace of Howard's stopping tolerance ($10^{-6}$ in $u$, divided by $k^2 / 2$); the fit's negative eigenvalues are $30$ times larger there and of order $1$ on T40.
The checks also run `evaluate` on the Hessian of the maximising frame, $d_1 s_1 s_1^T + d_2 s_2 s_2^T$, whose eigenvalues are that frame's $d_1$ and $d_2$ (the `frame_` columns, #73).
Its `eigmin` is the frame's smallest second difference: $-8.1 \times 10^{-4}$ on T20, $-5.4 \times 10^{-7}$ on T39, and within $1.9 \times 10^{-9}$ of $0$ on T40 and T40 turned.
Its `nonconvex_fraction` counts those rounding-level negatives too, since `evaluate` has no tolerance: $87$% and $89$% of the nodes on T40, more than the fit's, and $70$% on T40 turned; on T20 it is $6.1$%, of which $2.1$% have $\min(d_1, d_2) \lt -10^{-6}$, and on T39 one node.
Reporting it as `node_hessian` would change the `nonconvex_fraction` and `eigmin` columns of this receipt and of `comparison.csv`, and its `nonconvex_fraction` would count rounding.
JC ruled on #73 to keep the fit as `node_hessian`; this measurement is recorded as a known limit in `docs/methods/feng_jensen2017.md`.
The T20 row's $8.9$% differs from the comparison receipt's $8.8$%, solved with one thread: the rounding of the Krylov solves depends on the thread count, and these two metrics are sensitive to it (the max error agrees to six digits).

## Finding 4: on T39 our $L^2$ error is $4$ to $6$ times the paper's, at the same best $m$

On T39 our $L^\infty$ error is $0.62$ to $1.02$ times the paper's and our $H^1$ error $1.31$ to $1.60$ times, but our $L^2$ error is $3.8$ to $6.0$ times the paper's, although its best $m$ is the paper's at every level and its rate ($h^{0.93}$) is within $0.09$ of the paper's.
The shapes of the errors differ.
With $\lVert u \rVert_{L^2} = 1.146$ and $\max \lvert u \rvert = 4$ over the domain, our absolute $L^2$ error is $1.16$ to $1.33$ times our absolute max error at the nodes at the best $m$ of each level, near the bound $\sqrt{\lvert \Omega \rvert} = 1.83$ of a function that is as large everywhere as at its maximum: ours is a broad bias.
The paper's, read the same way, is $0.20$ to $0.23$ times its max error at every level, an error concentrated near where it is largest.
The paper's relative $H^1$ error, in turn, is $2.7$ to $3.3$ times its relative $L^2$ error, ours $0.87$ to $1.03$ times.
A reading that would narrow the gap, which the paper does not state: the paper's $L^2$ values come within a factor $1.5$ of $\lVert u - u_h \rVert_{L^2} / \lVert u \rVert_{H^1}$, with $\lVert u \rVert_{H^1} = 4.659$, $4.06$ times $\lVert u \rVert_{L^2}$ for $\lvert x \rvert^4$ on the domain; our $L^2$ error divided so is $0.93$ to $1.49$ times the paper's ($0.93$, $1.03$, $0.95$, $1.15$, $0.97$, $1.26$, $1.09$, $1.49$ from the coarsest level), a ratio that grows with the refinement, so a different normalisation alone does not explain it.
We keep the measure the paper states, $\lVert u - u_h \rVert / \lVert u \rVert$ in each norm (the axis label of its Figure 7), and record the mismatch; the paper gives no code or further detail to settle it.

## Howard's algorithm

Fig. 8 of the paper gives $4$ to $16$ steps to a step below $10^{-6}$ over all levels and $m$, $5$ to $8$ (quartic) and $5$ to $9$ (nonsmooth) at the best $m$.
Ours, over all levels and $m$ of the receipt: $4$ to $7$ on T39 ($4$ or $5$ at the best $m$), $2$ to $9$ on T40, and $4$ to $37$ on T40 turned, the most at $m = 2$ and $4$, where the narrow stencil sees the kink; at the best $m$, $4$ to $8$.

`Newton(scheme=SemiLagrangian(n))` reaches the same root through the same linear solves (#72): on T39 it took $0.46$ s against $0.39$ s for `FDSemiLagrangian` at $n = 64$, $m = 4$, and $1.48$ s against $1.39$ s at $n = 128$, $m = 8$, with max errors $1.3 \times 10^{-10}$ apart (`feng_jensen2017_checks.csv`, rows `newton` and `howard`, $4$ threads), where it took $0.85$ s and $64.1$ s at 87566d9, factorising every step by LU.

## The Krylov budget

`SemiLagrangian.solve_linear`, which Howard's steps call, and `solve_laplace`, which solves the start, run BiCGSTAB with diagonal scaling, then restarted GMRES from its last iterate, then the sparse LU factorisation: BiCGSTAB for at most `KRYLOV_BUDGET` $= 2000$ steps, GMRES for at most $41$ restarts of $50$ steps, $2050$ in all (`budget // 50 + 1` restarts, `classical/_linear.py`; #72).
JC accepted this budget on 2026-12-08 (#72).
Before, the budget was $10 N$ steps, $1.37 \times 10^7$ at $n = 1280$, so the factorisation was never reached and three solves at $n = 1280$ took hours (Receipt).
The budget was chosen by timing those three solves at the budgets $500$, $2000$ and $8000$, and T39 at $m = 8$, a wider stencil, at $500$ and $2000$, with `run_feng_jensen2017_budget.py`, which records the steps and the time of every linear solve, on a100server with one thread per solve; the logs are `w4-semilagrangian-budget*.log` in the data directory's `logs`, and each finished solve is an MLflow run named `diagnostic-budget=<B> n=<n> m=<m>` in `maesolvers-feng_jensen2017-<problem>`:

| solve at $n = 1280$ | budget $500$ | budget $2000$ | budget $8000$ | budget $10 N$, before |
|---|---|---|---|---|
| T40, $m = 2$ | $1548$ s | $1608$ s | $2696$ s | $2.5$ hours |
| T40 turned, $m = 2$ | $7638$ s, $37$ steps | $15{,}576$ s, $37$ steps | lost | more than $13$ hours |
| T40 turned, $m = 4$ | the start's factorisation ran out of memory after $2514$ s | $15{,}367$ s, $17$ steps | lost | $3.6$ hours |
| T39, $m = 8$ | the first step's factorisation failed after $5200$ s | $1402$ s | not run | $863$ s |

The T40 row is MLflow runs 87b4af8aed204ce092632135734fc2f0, 336b4f9d50dc45cd923451327586100c and 32a0bd6a3c6c473cbec83790fabc428a (1-minute load average $17.9$ at their start, $44$ to $49$ at their end).
At $500$, the T40 turned cells are runs ab07437f1aea4c5eb234982e3367ed4b ($m = 2$, load $30.2$ and $25.6$) and 329346409b38427d96bb43d70ea31ce1 ($m = 4$, $61.5$ GB, load $31.6$ and $26.5$), and the T39 cell is run de9581992ee74131a0da89fa70f99ed5 ($55.0$ GB, SuperLU's exit code negative, load $30.2$ and $24.0$); T39 at $2000$ is run 1b5db29f97ac49f3bf545c4692839cc4 (load $46.2$ and $34.1$).
The T40 turned cells at $2000$ are the receipt's rows (MLflow runs 3c13d2ae1c8e40bb9704f6c7e456bbdb and a70aa20219fc4576afe28071126e413e, solved beside $5$ others), and the times at $10 N$ are the runs at dde1578 (Receipt) and the receipt of 4010174.
The first batch, $8$ solves at a time, stopped when the start's factorisation of T40 turned at $m = 4$, budget $500$, ran out of memory, and took with it the other T40 turned solves, whose per-solve records survive in its log; the runner now logs a failed factorisation instead (a2f8f0f, 1d7141b), and the T40 turned solves at $500$ and T39 at $m = 8$ were timed in later sessions, two at a time (`w4-semilagrangian-budget-wide.log`, `-500.log`, `-500b.log`).
The runs carry the commits b12db32 to 1d7141b, between which only docstrings, a test and the runner's handling of a failed factorisation changed.
What the records show, per linear solve:

- The start's system, the axis frame's, needs $1416$ to $1595$ BiCGSTAB steps at $m = 2$ and $4$ ($96$ to $111$ s), and $705$ at $m = 8$.
  Within $500$ steps it goes to the factorisation, which takes $685$ s at $m = 2$ and at $m = 4$ ran out of memory.
- A Howard step at $m = 2$ and $4$ on T40 and T40 turned, at $2000$: BiCGSTAB did not reach a relative residual of $10^{-10}$ in any of the $12$ step solves recorded (it ran to the budget or broke down), nor did GMRES within its $2050$ steps; one was accepted at the looser $10^{-8}$, and the other $11$ went to the factorisation.
  A step took $494$ to $1097$ s, the factorisation $65$ to $560$ s of it.
  At $8000$, BiCGSTAB was accepted in $5$ of $8$ step solves ($5009$ to $8000$ steps, $363$ to $544$ s); in the other $3$ it broke down, and the step took $476$ to $1762$ s, with up to $8050$ GMRES steps and once the factorisation.
  At $500$, all $51$ step solves recorded went to the factorisation: $190$ to $581$ s a step in the first batch, under the same load as the steps at $2000$ and $8000$, and $154$ to $194$ s a step in the complete T40 turned solve at $m = 2$, the factorisation $57$ to $102$ s of it.
- A Howard step at $m = 8$ on T39 needs $922$ to $1219$ BiCGSTAB steps; at $2000$ the result is the receipt's to the last digit, and at $500$ the factorisation of the first step failed.

So no budget tried is the fastest for every solve.
At $500$ every step at $m = 2$ goes to a factorisation that costs a minute or two, the cheapest way through T40 turned at $m = 2$, but the factorisation fails on the start at $m = 4$ and on a step at $m = 8$, solves that finished before #72.
$2000$ is the smallest budget tried that solves all four: it exceeds the start's $1595$ steps and the $1219$ of a step at $m = 8$; it is also the budget of `TwoScale`.
Its price is time at $m = 2$ and $4$ on T40 and T40 turned, where most steps run both Krylov methods to the budget and then factorise anyway: T40 turned at $m = 2$ took $15{,}576$ s against $7638$ s at $500$, at a similar load average, though at $500$ it ran beside one other solve and at $2000$ beside five, so the load is a weak control; and at $m = 4$ longer than the $3.6$ hours of the old budget.
$8000$ is slower still, because the steps that BiCGSTAB does not finish spend up to $8050$ GMRES steps before the factorisation.

## Conventions that differ

- **Grid.** The paper's nodes are those of a quasi-uniform unstructured triangulation refined uniformly; ours are the grid nodes in the open domain and the boundary points of `shortley_weller_operators`, triangulated by Delaunay (`docs/methods/feng_jensen2017.md`). Our grids hold $1.14$ to $1.43$ times the paper's number of nodes at the same level index.
- **Mesh size.** The paper's $h$ is the "(average) mesh size" and $k = m h$; ours is the grid spacing $2/n$. The paper does not print its $h$, so $k$ cannot be compared directly.
- **Stencil size near the boundary.** The paper shrinks the stencil where $m h$ exceeds the distance to the boundary of the triangulated domain, and its Figure 5(b) shows a size that depends on the direction; ours is $\min (m h, \mathrm{distance})$ at each node, the same for every direction.
- **Split.** The paper discretises the rotations of the frames by $i \pi / 64$ and says nothing about the split $a$ of $\operatorname{diag}(a, 1 - a)$; we take the supremum over $a$ in closed form, which any fine discretisation of $a$ approaches.
- **Error measure.** Our $L^\infty$ error is the max error at the nodes relative to $\max \lvert u \rvert$ over the domain; the paper's is that of the finite element function, whose maximum over the domain is at most the nodal one plus the interpolation error, $O(h^2)$ for T39.
  Our $L^2$ and $H^1$ errors are those of the piecewise linear function $u_h$ on the Delaunay triangulation the scheme interpolates on, over the polygon $\Omega_h$ it covers, relative to the norms of $u$ over $\Omega_h$ (`fe_errors` in the runner): every integral by a collapsed Gauss rule of $25$ points per triangle, exact to degree $8$, so exact for T39, with the triangles split along the kink of T40 and T40 turned, so that the rule integrates functions that are smooth on each piece.
  The paper says neither how it integrates nor which $H^1$ norm it takes; we take the full norm $(\lVert v \rVert^2 + \lVert \nabla v \rVert^2)^{1/2}$, which FEniCS's `errornorm(..., "H1")` computes, and in which the gradient term dominates.
  The paper's $\Omega_h$ is its triangulated domain, inscribed in the same domain as ours.
- **Linear solver.** The paper used FEniCS without naming its linear solver; ours is BiCGSTAB with diagonal scaling for at most $2000$ steps, then GMRES for at most $2050$, then LU (`SemiLagrangian.solve_linear`, The Krylov budget). The discrete solution is the one an LU factorisation gives, up to the Krylov methods' relative residual of $10^{-8}$.

## Not compared

- Figure 4 (the solutions on the coarsest mesh).

## Rerun

```sh
just push
just remote-bg w4-semilagrangian-sweep env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python benchmarks/run_feng_jensen2017.py --processes 6 --levels 8 \
    --out /jczhang02/maesolvers-data/data/feng_jensen2017-w4.csv
# when the log ends:
scp a100server:/jczhang02/maesolvers-data/data/feng_jensen2017-w4.csv benchmarks/feng_jensen2017.csv
uv run python benchmarks/run_feng_jensen2017.py --summary benchmarks/feng_jensen2017.csv
# the checks of Finding 3 and of Newton against Howard, about 2 minutes:
just remote env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python benchmarks/run_feng_jensen2017.py --checks \
    --out /jczhang02/maesolvers-data/data/feng_jensen2017_checks-w4.csv
scp a100server:/jczhang02/maesolvers-data/data/feng_jensen2017_checks-w4.csv benchmarks/feng_jensen2017_checks.csv
# the timings of The Krylov budget, up to hours a solve and 62 GB where a factorisation fails:
just remote-bg w4-semilagrangian-budget env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python benchmarks/run_feng_jensen2017_budget.py --budgets 500 2000 8000 --processes 8
just remote-bg w4-semilagrangian-budget-wide env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python benchmarks/run_feng_jensen2017_budget.py --budgets 500 2000 --processes 2 --task T39 1280 8
```

The $144$ solves end; those at $n = 1280$ take $6$ minutes to $4.3$ hours; a worker at $n = 1280$ peaks at $16.6$ GB where the factorisation runs at $m = 2$ (T40, `peak_rss_gb` of the budget timings at $2000$ and $8000$ in `w4-semilagrangian-budget.log`; $23.7$ GB at $500$, where the start is factorised too); the receipt's solves of T40 turned at $m = 2$ and $4$, which factorise too, logged no memory, so this is not a bound for them.
The $144$ rows took $4.8$ hours with $6$ workers at a2f8f0f, most of it the two T40 turned solves at $n = 1280$, $m = 2$ and $4$, which took $4.3$ hours each from their start $25$ minutes in.
A rerun with the same `--out` solves only the rows it lacks, so a rerun that adds columns needs a fresh `--out`.
The checks run their solves one after the other, in about $2$ minutes (the 1-minute load average $26.1$ at the start and $28.4$ at the end at a2f8f0f, recorded in the last line of `w4-semilagrangian-checks.log` in the data directory's `logs`); each is an MLflow run named `check=<kind> n=<n> m=<m>` in `maesolvers-feng_jensen2017-<problem>`, T20's in `maesolvers-feng_jensen2017-T20`.
