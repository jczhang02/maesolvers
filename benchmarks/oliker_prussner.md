# Oliker-Prussner discretisation: published versus ours

The scheme `OlikerPrussner` on the paper's hexagonal nodes (`layout="rings"`), run through its public parts, against Oliker and Prussner, Numer. Math. 54 (1988), Appendix B, Tables 1 and 2, read from the page images of the scanned PDF (`sources.md`, section 15).
The examples are $z = x^2 + y^2$ (T34) and $z = \tan(x^2 + y^2)$ (T34b) on the regular hexagon inscribed in the unit circle, on the $13$ nodes of Fig. 1 (Examples 1 and 2, `n=4`) and the $25$ of Fig. 2 (Examples 3 and 4, `n=8`).
**Levels (ADR 0002): order of magnitude on Table 1; on Table 2, exact for $m$ on Examples 3 and 4 and order of magnitude for $m$ on Examples 1 and 2, and a mismatch for $p$, $K$ and the errors at $p$ under the default neighbours (Findings 4 and 5).**
Table 1, the first algorithm: ours are $0.84$ to $1.21$ times the $40$ printed values, under either neighbour rule, and the error falls by the paper's factor per run to three digits (Finding 3).
Table 2, the second algorithm: the runs to convergence $m$ agree to the printed digits on Examples 3 and 4 ($82$ and $68$), pinned in `tests/test_reproduction.py`, and are $29$ and $30$ against $31$ on Examples 1 and 2.
With the neighbours of Section 2.4 (`adjacency="edges"`, the default), our first run on the paper's surface $S$ is earlier than its $p$ on all four examples, the change of that run on Examples 1 and 2 is $2.63$ and $2.55$ times the paper's, outside the factor $2$, and on Examples 3 and 4 Newton fails from there; the paper does not print when it attempts Newton again, nor when Newton stops.
The rows of the `triangulation` diagnostic with an attempt after every run come within the factor $2$ ($p$ within $2$, $K$ within $1$, the errors $0.79$ to $1.51$ times the paper's), but that is a choice of rules the paper leaves open, so it does not set the level.
These runs take the masses of the exact nodal values, which the paper does not print; with the default masses $f(x_i) \lvert V_i \rvert$ the error on T34b stops at $0.43$ and $0.20$ (Finding 2).

## Receipts

- `oliker_prussner_table1.csv` and `oliker_prussner_table2.csv`, written by `run_oliker_prussner.py` on a100server at commit 805f8af, clean checkout (`just remote-bg op-tables python benchmarks/run_oliker_prussner.py`, log `op-tables.log`), and written again, byte for byte the same, at commit 1b153ca, after the fix of zero-area hull faces (log `op-tables-final.log`), and at 18c20f3, after the merge of the right-hand sides $F(x, u, \nabla u)$ (log `op-tables-18c20f3.log`); a few seconds of one CPU thread.
  Table 1 rows: the values $z_m$ of the $m$-th run of the first algorithm (`local_solves`, before they are lowered onto their envelope, as the paper's `main` stores them), at $m = 1$ to $10$ and every fifth up to $300$, with $\lvert z_m - z_{m-1} \rvert_\infty$ (`update`) and $\lvert z_m - \bar z \rvert_\infty$ (`error`) over the interior nodes, whether every value lies on the envelope of the values (`on_surface`, the paper's $S$) and whether every node is a strict corner of it (`strict`), for both neighbour rules (`adjacency`), with the masses of the exact nodal values (`masses` `exact`), and on T34b with the default masses $f(x_i) \lvert V_i \rvert$ (`f`), next to the published values.
  Table 2 rows: $m$, the first run with $\lvert z_m - z_{m-1} \rvert_\infty < 5 \times 10^{-6}$; $p$, the first run whose values all lie on $S$, and the plain Newton steps $z - J^{-1} r$ with Lemma 4.1's matrix (`jacobian_floor=0`) from there, until a step changes no value by $5 \times 10^{-6}$ or more (`K`, `newton_steps`, `newton_converged`), or a matrix is singular; `p_strict`, the first run whose nodes are all strict corners; and the paper's retry loop with one run between attempts, `p_newton`, the first run from which Newton converges, with its steps `K_newton` and the errors there.
  Every configuration is one MLflow run in `maesolvers-oliker_prussner-T34` or `maesolvers-oliker_prussner-T34b`, named `table1 <example> adjacency=<rule> masses=<masses>` or `table2 <example> adjacency=<rule>`, with the run's numbers as metrics at every step $m$.
- Two earlier runs of the runner, without the retry loop (logs `op-tables-first.log`, where each run was lowered onto its envelope, and `op-tables-second.log`), give the same update and error at $m = 5$ on Example 1 with `edges`, to all $16$ digits, and the same $m$ there.
- `comparison.csv`, the rows of `OlikerPrussnerNewton` (the section on the shared test set).

## Conventions

- Nodes: `OlikerPrussner(n=4, layout="rings")` and `n=8` on T34 and T34b, `ring_nodes` of the hexagon with corners $(\cos(k \pi / 3), \sin(k \pi / 3))$: the origin and the corners of $2$ or $4$ homothetic hexagons at distances $\tfrac12, 1$ or $\tfrac14, \tfrac12, \tfrac34, 1$, as Figs. 1 and 2 show; the boundary nodes are the $6$ corners of the outer hexagon (Finding 1).
- Masses: the measure of the exact nodal values, `subgradient_measure(nodes, u(nodes), boundary)`, passed as `masses` (Finding 2).
- Start: the convex envelope of the boundary data ("the initial approximation was constructed using only the data on the boundary"); on both grids the six corners carry $1$ on T34 and $\tan 1$ on T34b, so the start is flat and every interior node lies inside one flat hexagon.
- A run: every interior node lowered at once with its neighbours held, until the measure of the lower hull of the node and its neighbours is its mass (the paper's `newz()`, Theorem 3.4); the new values are stored without lowering them onto their envelope (step S3 of `main`).
  The neighbours of a node inside a flat polygon are its corners (Section 2.4, `adjacency="edges"`) or its neighbours in a Delaunay triangulation of the polygon (`"triangulation"`); they differ only where the envelope has flat polygons, here in the first runs (Finding 3).
- Errors: max over the interior nodes, $\bar z$ the exact solution at the nodes.

## Table 1, the first algorithm: order of magnitude

$\lvert z_m - z_{m-1} \rvert_\infty$ (update) and $\lvert z_m - \bar z \rvert_\infty$ (error), published and ours, with the ratios ours over published, for both neighbour rules.

Example 1 (T34, $13$ nodes):

| $m$ | update, published | `edges` | ratio | `triangulation` | ratio | error, published | `edges` | ratio | `triangulation` | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| $5$ | $5.3 \times 10^{-2}$ | $4.47 \times 10^{-2}$ | $0.84$ | $6.28 \times 10^{-2}$ | $1.18$ | $1.1 \times 10^{-1}$ | $9.66 \times 10^{-2}$ | $0.88$ | $1.28 \times 10^{-1}$ | $1.17$ |
| $10$ | $7.4 \times 10^{-3}$ | $6.65 \times 10^{-3}$ | $0.90$ | $8.71 \times 10^{-3}$ | $1.18$ | $1.6 \times 10^{-2}$ | $1.43 \times 10^{-2}$ | $0.90$ | $1.87 \times 10^{-2}$ | $1.17$ |
| $15$ | $1.1 \times 10^{-3}$ | $9.89 \times 10^{-4}$ | $0.90$ | $1.29 \times 10^{-3}$ | $1.17$ | $2.4 \times 10^{-3}$ | $2.13 \times 10^{-3}$ | $0.89$ | $2.77 \times 10^{-3}$ | $1.15$ |
| $20$ | $1.6 \times 10^{-4}$ | $1.47 \times 10^{-4}$ | $0.92$ | $1.91 \times 10^{-4}$ | $1.19$ | $3.5 \times 10^{-4}$ | $3.17 \times 10^{-4}$ | $0.90$ | $4.11 \times 10^{-4}$ | $1.18$ |
| $25$ | $2.4 \times 10^{-5}$ | $2.18 \times 10^{-5}$ | $0.91$ | $2.84 \times 10^{-5}$ | $1.18$ | $5.2 \times 10^{-5}$ | $4.71 \times 10^{-5}$ | $0.91$ | $6.11 \times 10^{-5}$ | $1.18$ |

Example 2 (T34b, $13$ nodes):

| $m$ | update, published | `edges` | ratio | `triangulation` | ratio | error, published | `edges` | ratio | `triangulation` | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| $5$ | $8.3 \times 10^{-2}$ | $7.25 \times 10^{-2}$ | $0.87$ | $9.73 \times 10^{-2}$ | $1.17$ | $1.7 \times 10^{-1}$ | $1.52 \times 10^{-1}$ | $0.89$ | $2.00 \times 10^{-1}$ | $1.17$ |
| $10$ | $1.1 \times 10^{-2}$ | $1.03 \times 10^{-2}$ | $0.93$ | $1.33 \times 10^{-2}$ | $1.21$ | $2.3 \times 10^{-2}$ | $2.15 \times 10^{-2}$ | $0.93$ | $2.77 \times 10^{-2}$ | $1.21$ |
| $15$ | $1.6 \times 10^{-3}$ | $1.46 \times 10^{-3}$ | $0.91$ | $1.88 \times 10^{-3}$ | $1.17$ | $3.3 \times 10^{-3}$ | $3.05 \times 10^{-3}$ | $0.92$ | $3.93 \times 10^{-3}$ | $1.19$ |
| $20$ | $2.2 \times 10^{-4}$ | $2.07 \times 10^{-4}$ | $0.94$ | $2.66 \times 10^{-4}$ | $1.21$ | $4.7 \times 10^{-4}$ | $4.33 \times 10^{-4}$ | $0.92$ | $5.57 \times 10^{-4}$ | $1.19$ |
| $25$ | $3.2 \times 10^{-5}$ | $2.93 \times 10^{-5}$ | $0.92$ | $3.78 \times 10^{-5}$ | $1.18$ | $6.8 \times 10^{-5}$ | $6.14 \times 10^{-5}$ | $0.90$ | $7.91 \times 10^{-5}$ | $1.16$ |

Example 3 (T34, $25$ nodes):

| $m$ | update, published | `edges` | ratio | `triangulation` | ratio | error, published | `edges` | ratio | `triangulation` | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| $10$ | $2.7 \times 10^{-2}$ | $2.82 \times 10^{-2}$ | $1.04$ | $2.91 \times 10^{-2}$ | $1.08$ | $1.8 \times 10^{-1}$ | $1.95 \times 10^{-1}$ | $1.08$ | $1.94 \times 10^{-1}$ | $1.08$ |
| $20$ | $6.6 \times 10^{-3}$ | $7.15 \times 10^{-3}$ | $1.08$ | $7.06 \times 10^{-3}$ | $1.07$ | $5.2 \times 10^{-2}$ | $5.57 \times 10^{-2}$ | $1.07$ | $5.46 \times 10^{-2}$ | $1.05$ |
| $30$ | $2.0 \times 10^{-3}$ | $2.12 \times 10^{-3}$ | $1.06$ | $2.08 \times 10^{-3}$ | $1.04$ | $1.6 \times 10^{-2}$ | $1.69 \times 10^{-2}$ | $1.06$ | $1.65 \times 10^{-2}$ | $1.03$ |
| $40$ | $6.0 \times 10^{-4}$ | $6.51 \times 10^{-4}$ | $1.08$ | $6.34 \times 10^{-4}$ | $1.06$ | $4.8 \times 10^{-3}$ | $5.22 \times 10^{-3}$ | $1.09$ | $5.09 \times 10^{-3}$ | $1.06$ |
| $50$ | $1.9 \times 10^{-4}$ | $2.01 \times 10^{-4}$ | $1.06$ | $1.96 \times 10^{-4}$ | $1.03$ | $1.5 \times 10^{-3}$ | $1.62 \times 10^{-3}$ | $1.08$ | $1.57 \times 10^{-3}$ | $1.05$ |

Example 4 (T34b, $25$ nodes):

| $m$ | update, published | `edges` | ratio | `triangulation` | ratio | error, published | `edges` | ratio | `triangulation` | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| $10$ | $2.9 \times 10^{-2}$ | $3.27 \times 10^{-2}$ | $1.13$ | $3.04 \times 10^{-2}$ | $1.05$ | $1.6 \times 10^{-1}$ | $1.73 \times 10^{-1}$ | $1.08$ | $1.67 \times 10^{-1}$ | $1.04$ |
| $20$ | $5.4 \times 10^{-3}$ | $5.82 \times 10^{-3}$ | $1.08$ | $5.59 \times 10^{-3}$ | $1.03$ | $3.2 \times 10^{-2}$ | $3.54 \times 10^{-2}$ | $1.11$ | $3.38 \times 10^{-2}$ | $1.06$ |
| $30$ | $1.2 \times 10^{-3}$ | $1.27 \times 10^{-3}$ | $1.06$ | $1.21 \times 10^{-3}$ | $1.01$ | $7.2 \times 10^{-3}$ | $7.87 \times 10^{-3}$ | $1.09$ | $7.49 \times 10^{-3}$ | $1.04$ |
| $40$ | $2.6 \times 10^{-4}$ | $2.85 \times 10^{-4}$ | $1.09$ | $2.71 \times 10^{-4}$ | $1.04$ | $1.6 \times 10^{-3}$ | $1.78 \times 10^{-3}$ | $1.11$ | $1.69 \times 10^{-3}$ | $1.06$ |
| $50$ | $5.9 \times 10^{-5}$ | $6.44 \times 10^{-5}$ | $1.09$ | $6.12 \times 10^{-5}$ | $1.04$ | $3.7 \times 10^{-4}$ | $4.02 \times 10^{-4}$ | $1.09$ | $3.82 \times 10^{-4}$ | $1.03$ |

The order of convergence of an iteration is its factor per run; the paper's errors fall by $1.466$, $1.479$, $1.127$ and $1.164$ per run between the first and last printed $m$ of Examples 1 to 4, ours by $1.464$, $1.478$, $1.127$ and $1.164$ (`edges`) and $1.466$, $1.480$, $1.128$ and $1.164$ (`triangulation`).

## Table 2, the second algorithm

| Example | | $m$ | $p$ | $K$ | $\lvert z_p - z_{p-1} \rvert_\infty$ | $\lvert z_p - \bar z \rvert_\infty$ |
|---|---|---|---|---|---|---|
| 1 | published | $31$ | $2$ | $5$ | $1.9 \times 10^{-1}$ | $3.8 \times 10^{-1}$ |
| 1 | `edges` | $29$ | $1$ | $6$ | $5.00 \times 10^{-1}$ ($2.63$) | $5.00 \times 10^{-1}$ ($1.32$) |
| 1 | `triangulation` | $30$ | $2$ | $6$ | $2.88 \times 10^{-1}$ ($1.51$) | $4.62 \times 10^{-1}$ ($1.22$) |
| 2 | published | $31$ | $3$ | $5$ | $2.2 \times 10^{-1}$ | $3.7 \times 10^{-1}$ |
| 2 | `edges` | $30$ | $2$ | $5$ | $5.61 \times 10^{-1}$ ($2.55$) | $4.85 \times 10^{-1}$ ($1.31$) |
| 2 | `triangulation` | $31$ | $3$ | $6$ | $2.83 \times 10^{-1}$ ($1.29$) | $4.73 \times 10^{-1}$ ($1.28$) |
| 3 | published | $82$ | $5$ | $7$ | $6.4 \times 10^{-2}$ | $3.8 \times 10^{-1}$ |
| 3 | `edges` | $82$ | $2$, retried to $6$ | $6$ | $5.23 \times 10^{-2}$ ($0.82$) | $3.41 \times 10^{-1}$ ($0.90$) |
| 3 | `triangulation` | $82$ | $6$, retried to $7$ | $6$ | $5.09 \times 10^{-2}$ ($0.80$) | $3.02 \times 10^{-1}$ ($0.79$) |
| 4 | published | $68$ | $8$ | $5$ | $4.5 \times 10^{-2}$ | $2.3 \times 10^{-1}$ |
| 4 | `edges` | $68$ | $3$, retried to $7$ | $6$ | $5.62 \times 10^{-2}$ ($1.25$) | $2.93 \times 10^{-1}$ ($1.27$) |
| 4 | `triangulation` | $67$ | $7$, retried to $8$ | $6$ | $5.06 \times 10^{-2}$ ($1.12$) | $2.42 \times 10^{-1}$ ($1.05$) |

Our $p$ is the first run whose values lie on $S$; on Examples 3 and 4 Newton fails from there (a singular matrix at its second step), and "retried to" gives `p_newton`, the first run from which it converges when it is attempted after every run; $K$ and the errors are those of that run, with the ratios ours over published in parentheses.
Every Newton solve that converged ends within $9 \times 10^{-12}$ of the exact nodal values (`error_final`, `error_final_newton`).

## Finding 1: Fig. 2 has $25$ nodes, not $37$

The survey lists Examples 3 and 4 on $37$ nodes; Fig. 2 numbers $25$, the origin and the corners of four homothetic hexagons at distances $\tfrac14$, $\tfrac12$, $\tfrac34$ and $1$, which is what the text says (p. 290).
$37$ is the count of a triangular lattice in a hexagon of side $3$, which the paper does not use.
`ring_nodes(polygon, 8)` builds the $25$ nodes, and with them the runs to convergence are the paper's $82$ and $68$ to the printed digits.

## Finding 2: the masses are those of the exact nodal values

The paper does not print the masses $\mu_i$ of Examples 1 to 4.
Its errors $\lvert z_m - \bar z \rvert_\infty$ fall with the updates down to $5.2 \times 10^{-5}$ and $3.7 \times 10^{-4}$, at the same factor per run, so the discrete solution it converges to is the exact nodal values $\bar z$ to that accuracy.
Of all masses, only the measure of $\bar z$'s own envelope, $\mu_i = g_i(\bar z)$, has $\bar z$ as its discrete solution, and with it our runs match Table 1 (Finding 3).
On T34 these masses are also the default $f(x_i) \lvert V_i \rvert$: for $\lvert x \rvert^2$ the measure at a node is $4 \lvert V_i \rvert$ on any nodes, and the two agree to $10^{-16}$.
On T34b they are not: with $f(x_i) \lvert V_i \rvert$ the runs converge (update $0$ from run $100$ on, `masses` `f`) to values whose error is $0.427$ on $13$ nodes and $0.199$ on $25$, where the paper's error keeps falling.
For the example of Fig. 3, which prints no table, the paper says its masses are the Hessian determinant at the node times the area of a polygon around it, the rule of `OlikerPrussner`'s default.

## Finding 3: the neighbours of a flat node bracket the paper's runs

The start is flat: the six corners of each grid carry the same value, so every interior node lies inside one flat hexagon, and Section 2.4 makes the six corners its neighbours (`edges`), while a triangulation of the hexagon gives each node its own (`triangulation`).
The two differ only while the envelope has flat polygons, in the first runs; after them both iterate the same map, the paper's too, which is why the factors per run agree to three digits.
The prefactor depends on those first runs: on $13$ nodes the paper's values lie between ours, $0.84$ to $0.94$ times them with `edges` and $1.15$ to $1.21$ times with `triangulation`; on $25$ nodes both are within $1.01$ to $1.13$ times.
The paper's `build_triangulation()` and `find_adj()` are not printed, so how it chose the neighbours in a flat polygon, or broke ties between equal values, stays open; the default, `edges`, is Section 2.4's rule.

## Finding 4: $p$ depends on when a value counts as on $S$, and Newton fails where a node has no measure

The paper attempts Newton when "all elements in $B$ lie on $S$", the convex surface of the current values.
Our first such run is earlier than the paper's on all four examples with `edges` ($1$, $2$, $2$, $3$ against $2$, $3$, $5$, $8$), and equal on Examples 1 and 2 with `triangulation` ($2$ and $3$).
From $p$ Newton converges on Examples 1 and 2; on Examples 3 and 4 its second step meets a singular matrix, which Lemma 4.3 rules out only where every node is a strict corner with a positive measure, and plain Newton steps need not keep the values there.
The paper then repeats the first algorithm "a predetermined number of times" and attempts Newton again; it does not print the number, and attempting after every run gives $p = 6$ and $7$ (`edges`), $7$ and $8$ (`triangulation`), against the printed $5$ and $8$.
The first run whose nodes are all strict corners (`p_strict`) is the first one on $S$ in every row, so the strictness check of `SweepNewton` would hand over at the same run; it is not sufficient for Newton either.

## Finding 5: $K$ depends on Newton's stopping rule

The paper stops Newton "when the error between successive solutions is sufficiently small" and does not print the threshold.
We stop when a step changes no value by $5 \times 10^{-6}$ or more, the threshold of $m$; the step counts are then $5$ or $6$ against the printed $5$, $5$, $7$ and $5$.
With `edges` the last step on Examples 1 and 2 changes the values by $2.12 \times 10^{-6}$ and $6.79 \times 10^{-7}$ (`newton_steps`), so a threshold ten times smaller would add one step to each.

## Finding 6: on T20 the runs leave nodes next to the flat disk without measure

T20 has $f = 0$ on the disk $\lvert x - x_0 \rvert \le 0.2$, where the masses vanish and every node counts as strict.
Just outside it the masses are small and positive, and a run, which lowers every node with its neighbours held at their old values, can leave such a node in a flat face again, with measure $0$: on the lattices of $n = 32$ and $64$ cells, $8$ and $16$ to $32$ nodes at distances $0.200$ to $0.206$ from $x_0$, with $f$ from $4.9 \times 10^{-4}$ to $2.7 \times 10^{-2}$, had measure $0$ after every run (log `op-check6.log`, a diagnostic outside the library).
So the runs with `until_strict` would not stop there, and a fallback of `SweepNewton` on T20 would take all its `sweeps` runs.
Newton from the Poisson start, with the floor of the Jacobian, needs no fallback there: it converged on T20 in $9$, $22$ and $35$ steps at $n = 32$, $64$ and $128$ (log `op-check2b.log`), and in $70$ at $n = 361$ (the section on the shared test set).

## Finding 7: Qhull leaves faces of zero area in nearly flat polygons

`scipy.spatial.ConvexHull` always triangulates (Qhull's option `Qt`), and where it merges nearly coplanar facets into one polygon whose corners include collinear nodes, the triangulation can hold a face of zero area.
On T2 at $n = 361$ the envelope of the Poisson start, where Newton's first step finds no decrease and the fallback begins, has one: three nodes on the line $x_1 + x_2 = 1.800554$ (log `op-degen2.log`); the gradient from its corners divided by zero, and the first comparison run failed there (`comparison.md`, Receipt; log `op-t2dbg-first.log`).
Values flat up to noise of $10^{-13}$ on lattices of $n = 4$ to $16$ cells give such a face in $91$ of $3000$ cases (log `op-degen6.log`, at commit 1b153ca).
`lower_hull` now gives such a face the gradient of its plane, which Qhull keeps from the merged polygon, and the order of corners that its neighbours' shared edges give; `tests/test_oliker_prussner.py` checks both on one of those cases, and the Table 1 and 2 receipts did not change.

## The preset on the shared test set

`OlikerPrussnerNewton` with its defaults, on the lattice of $n = 361$ cells per side, in `comparison.csv` (commit 1b153ca; `comparison.md`, Finding 14):

| Problem | max error | Newton steps | converged | seconds |
|---|---|---|---|---|
| T1 | $6.94 \times 10^{-7}$ | $12$ | yes | $342$ |
| T2 | $6.33 \times 10^{-3}$ | $100$ after $142$ runs | no | $3503$ |
| T20 | $1.18 \times 10^{-6}$ | $70$ | yes | $1032$ |
| T8 | $2.22 \times 10^{-16}$ | $1$ | yes | $44$ |

On T1 and T20 Newton converges from the Poisson start without a fallback (`info["newton_rounds"]` $(12)$ and $(70)$; MLflow runs `rounds n=361` in `maesolvers-oliker_prussner-T1` and `-T20`, at 1b153ca, logs `op-info-t1.log` and `op-info-t20.log`).
On T2 `info["newton_rounds"]` is $(0, 100)$ and `info["fallback_sweeps"]` $(142)$, with the max error of the comparison row to every digit (MLflow run `rounds n=361` in `maesolvers-oliker_prussner-T2`, at 18c20f3, $3058$ s, log `op-info-t2.log`).
On T2 the Poisson start lies above the envelope near the corner $(1, 1)$, where $f$ grows like $(2 - \lvert x \rvert^2)^{-2}$, and the line search finds no decrease at the first step; the fallback's runs make every node strict after $142$ runs, and in the second round of Newton steps the max residual is $359$ after the first damped step and $210$ after the $100$th, where the round stops (log `op-t2dbg.log`, the same solve with its steps printed, at 70a57d2, whose iterations are those of 1b153ca: the same rounds, $(0, 100)$ and $(142)$).
At $n = 256$ the same path converged: $93$ runs ($897$ s) made every node strict, and Newton then took $5$ steps (log `op-check5b.log`, a diagnostic before `SweepNewton` existed).
Why Newton crawls at $n = 361$ is open; the preset is not tuned for it, and T2 is a known limit of the default (`docs/methods/oliker_prussner.md`).
