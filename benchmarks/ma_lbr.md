# MA-LBR scheme: published versus ours

`FDMALBR` (`Newton` on `MALBR`, started from the root of `FDMonotone`) against Benamou, Collino and Mirebeau, Math. Comp. 85 (2016), Section 4, read from the journal PDF (`sources.md`, section 10).
The paper prints no table: its Figures 7 and 8 plot the error and the Newton steps against $n$, and section 10 transcribes the MA-LBR curve by pixel, to about $5$%.
**Levels (ADR 0002): figure only** on the quadratic T23, the smoothed cone T24 and the singular T2 in both norms, judged on $n$ cells per side, the grid of ADR 0001, where they hold at every $n$; on T24 and T2 ours lies within $3$% of the curve from $n = 15$ on (T2 at every $n$) on $n + 1$ cells, once the paper's $n$ is read as the number of interior nodes per side (Finding 1); **mismatch on the flat test as printed**, where ours is $2.0$ to $3.3$ times the curve, and figure only for the same test with the $\tfrac12$ of Froese-Oberman's T20, which the paper cites for it (Finding 3).
The flat test has no T id; it runs as a problem of the runner.

## Receipts

- `ma_lbr.csv`, written by `run_ma_lbr.py` on a100server at commit 9ec7827, clean checkout (`just remote-bg ma-lbr2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_ma_lbr.py --processes 12`), $12$ worker processes with one thread each, on a server shared with other jobs (load average above $100$ on $128$ cores, so the times are long and noisy).
  $102$ solves: `FDMALBR` on T23, T24, the flat test as printed (`BCM16-flat`), the flat test with the $\tfrac12$ (`BCM16-flat-half`) and T2, at the paper's $n \in \lbrace 6, 8, 10, 15, 20, 30, 50, 70, 100, 150, 200 \rbrace$, on $n$ cells per side (`convention` `1/n`) and, but for T23, on $n + 1$ cells (`1/(n+1)`); and `Newton(scheme=MALBR(n), max_iter=200)` from `Newton`'s Poisson start on T24 at $n = 100$, $150$, $200$ (`start` `poisson`).
  Each row holds the max error at the nodes, the $L^2$ error $h (\sum_x \lvert u_h(x) - U(x) \rvert^2)^{1/2}$ over the nodes, the steps of the start and of Newton on `MALBR`, whether each converged, the final max residual, the widest superbase in a minimum, the time of one evaluation of the operator at the solution, and the values read off the figures at that $n$.
  Every solve is an MLflow run named `n=<n> h=<convention> start=<start>` in `maesolvers-ma_lbr-<problem>`.
- `ma_lbr_checks.csv`, written by `run_ma_lbr.py --checks` on a100server at commit 1126445, clean checkout (`just remote-bg ma-lbr-checks2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_ma_lbr.py --checks`), $12$ worker processes with one thread each: $24$ solves, `Newton(scheme=MALBR(n), max_iter=200)` from `Newton`'s Poisson start (`start` `poisson`) and `FDMALBR` from the monotone root (`start` `monotone`), on T23, T24, the flat test as printed and T2 at $n = 30$, $60$, $100$ (Finding 2).
  Each row holds the evaluations of the operator along Newton (residuals, Jacobians, line search trials and the final solution); for the evaluation that generates the most child superbases, and for one at the solution, the seconds, the depth the refinement descends and the children it generates; the share of the nodes where the operator is not positive at the start, at worst along Newton and at the solution, its smallest value at the start, and the number of evaluations with such a node.
  Every solve is an MLflow run named `check n=<n> start=<start>` in `maesolvers-ma_lbr-<problem>`, which also logs the row's numbers as metrics `check_<column>`.
  Only the seconds depend on the load.
  A first checks run at commit 1db932f, from the Poisson start only (MLflow runs `check n=<n>`), gave the same values as the $12$ `poisson` rows in every column it had but the seconds and the two `max_eval` columns, which it took from the slowest evaluation.
- A first run at commit cefc3be, with `FDMALBR` from the Poisson start on $n$ cells only, was stopped when T23 at $n = 200$ had run for an hour; its $43$ finished solves are MLflow runs `n=<n>` in the same experiments, the unfinished one is marked `KILLED`.
  Its max errors (metric `max`) equal those of `ma_lbr.csv` on $n$ cells to four digits on T2, T24 and the flat test as printed, but for T24 at $n = 200$, where it stopped unconverged (Finding 2); on T23 both are at the rounding level, up to $1.3 \times 10^{-14}$ at cefc3be; it wrote no CSV.

The tables below are columns of the CSV, with the ratios ours over the curve.

## Conventions

- Grid: the paper's "$n \times n$" grid on $]0, 1[^2$ is unstated; ADR 0001 reads such an $n$ as cells, and its addendum records this paper as an exception found by fit (Finding 1).
  T24, T2 and both forms of the flat test run on $n$ cells, $h = 1/n$, and on $n + 1$ cells, $h = 1/(n + 1)$, which has $n \times n$ interior nodes, the set $X$ of the paper's unknowns; T23 and the Poisson-start rows of T24 run on $n$ cells only.
  The levels are judged on $n$ cells, the grid of ADR 0001 and of `MALBR(n)`, where they hold at every $n$ (Finding 1).
- Norms: the max error is taken at the grid nodes (`evaluate`'s `max`); the paper's $L^2$ norm is undefined, and the CSV's is $h$ times the Euclidean norm of the node errors; with $n \times n$ interior nodes the root mean square over them is $(n + 1)/n$ times that.
- Scheme: the paper's (Section 4): the 8-point stencil, the 48-point stencil on the layer of $4$ nodes along the boundary, the refinement of Algorithm 2 at every evaluation, the boundary differences of eq. (1.3).
- Solver: ours is semi-smooth Newton with a halving line search from the root of the 17-point monotone scheme (`docs/methods/ma_lbr.md`); the paper's is damped Newton with $\delta = 0.7$ and a positivity condition, from the convex extension of the boundary data.
  The steps below are ours on `MALBR`; the start's steps are in the CSV.
- Flat test: as printed, $U = ((\lvert x - x_0 \rvert - 0.2)^+)^2 + \tfrac{\varepsilon}{2} \lvert x - x_0 \rvert^2$, and with the $\tfrac12$ of T20, $U = \tfrac12 ((\lvert x - x_0 \rvert - 0.2)^+)^2 + \tfrac{\varepsilon}{2} \lvert x - x_0 \rvert^2$, $\varepsilon = 10^{-6}$.

## T23, the quadratic: figure only

| $n$ | $6$ | $8$ | $10$ | $15$ | $20$ | $30$ | $50$ | $70$ | $100$ | $150$ | $200$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| max error | $8.9 \times 10^{-16}$ | $4.7 \times 10^{-16}$ | $8.9 \times 10^{-16}$ | $6.7 \times 10^{-16}$ | $1.3 \times 10^{-15}$ | $8.9 \times 10^{-16}$ | $8.9 \times 10^{-16}$ | $1.3 \times 10^{-15}$ | $1.3 \times 10^{-15}$ | $1.6 \times 10^{-15}$ | $1.3 \times 10^{-15}$ |

The paper's curve lies between $2 \times 10^{-16}$ and $1 \times 10^{-15}$; ours between $4.7 \times 10^{-16}$ and $1.6 \times 10^{-15}$, the rounding level of $\lvert U \rvert \le 4$.
At every $n$ a superbase with an entry $3$ attains the minimum (`superbase_width`), outside the 8-point stencil, so the refinement of Algorithm 2 is what makes the scheme exact here, as the paper says.
The final max residual grows roughly like $h^{-2}$, from $5.9 \times 10^{-14}$ at $n = 6$ to $7.9 \times 10^{-11}$ at $n = 150$: rounding in second differences of a function of size $4$, divided by $h^2$; at $n = 150$ it is within a factor $1.3$ of `Newton`'s tolerance $10^{-10}$, and at $n = 200$, $1.26 \times 10^{-10}$, it is above it, so Newton stops unconverged after $9$ steps with the error at the rounding level; the start, `FDMonotone`, stops unconverged there too, after $53$ steps.

## T24, the smoothed cone: figure only

| $n$ | paper | ours, $h = 1/n$ | ratio | ours, $h = 1/(n + 1)$ | ratio | steps | paper's steps |
|---|---|---|---|---|---|---|---|
| $6$ | $5.6 \times 10^{-2}$ | $9.72 \times 10^{-2}$ | $1.74$ | $2.59 \times 10^{-2}$ | $0.46$ | $5$ | $7$ |
| $8$ | $2.1 \times 10^{-2}$ | $3.50 \times 10^{-2}$ | $1.67$ | $1.18 \times 10^{-2}$ | $0.56$ | $6$ | $7$ |
| $10$ | $8.68 \times 10^{-3}$ | $1.35 \times 10^{-2}$ | $1.56$ | $6.48 \times 10^{-3}$ | $0.75$ | $5$ | $7$ |
| $15$ | $2.31 \times 10^{-3}$ | $2.94 \times 10^{-3}$ | $1.27$ | $2.33 \times 10^{-3}$ | $1.01$ | $5$ | -- |
| $20$ | $1.50 \times 10^{-3}$ | $1.65 \times 10^{-3}$ | $1.10$ | $1.53 \times 10^{-3}$ | $1.02$ | $6$ | $8$ |
| $30$ | $7.39 \times 10^{-4}$ | $7.86 \times 10^{-4}$ | $1.06$ | $7.34 \times 10^{-4}$ | $0.99$ | $5$ | $8$ |
| $50$ | $2.80 \times 10^{-4}$ | $2.91 \times 10^{-4}$ | $1.04$ | $2.79 \times 10^{-4}$ | $1.00$ | $6$ | $9$ |
| $70$ | $1.45 \times 10^{-4}$ | $1.49 \times 10^{-4}$ | $1.03$ | $1.45 \times 10^{-4}$ | $1.00$ | $8$ | $10$ |
| $100$ | $7.17 \times 10^{-5}$ | $7.34 \times 10^{-5}$ | $1.02$ | $7.19 \times 10^{-5}$ | $1.00$ | $11$ | $11$ |
| $150$ | $3.23 \times 10^{-5}$ | $3.27 \times 10^{-5}$ | $1.01$ | $3.22 \times 10^{-5}$ | $1.00$ | $17$ | $12$ |
| $200$ | $1.87 \times 10^{-5}$ | $1.84 \times 10^{-5}$ | $0.98$ | $1.82 \times 10^{-5}$ | $0.97$ | $15$ | $13$ |

The steps are those on $n$ cells; the start takes $6$ to $31$ more.
Slopes between $n = 20$ and $200$: ours $1.95$ ($1.92$ on $n + 1$ cells), the curve's $1.90$.

Verdict: figure only, and close: from $n = 15$ on, ours on $n + 1$ cells is within $3$% of the curve, on $n$ cells within $10$% from $n = 20$.
At $n \le 10$ the curve lies between the two grids (Finding 1).

## T2, the singular solution: figure only, in both norms

| $n$ | $L^\infty$ paper | ours, $1/n$ | ratio | ours, $1/(n + 1)$ | ratio | $L^2$ paper | ours, $1/n$ | ratio | ours, $1/(n + 1)$, RMS | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| $6$ | $2.58 \times 10^{-3}$ | $3.28 \times 10^{-3}$ | $1.27$ | $2.57 \times 10^{-3}$ | $0.99$ | $1.33 \times 10^{-3}$ | $1.51 \times 10^{-3}$ | $1.14$ | $1.36 \times 10^{-3}$ | $1.02$ |
| $8$ | $1.72 \times 10^{-3}$ | $2.07 \times 10^{-3}$ | $1.20$ | $1.72 \times 10^{-3}$ | $1.00$ | $8.2 \times 10^{-4}$ | $9.17 \times 10^{-4}$ | $1.12$ | $8.34 \times 10^{-4}$ | $1.02$ |
| $10$ | $1.25 \times 10^{-3}$ | $1.45 \times 10^{-3}$ | $1.16$ | $1.25 \times 10^{-3}$ | $1.00$ | $5.57 \times 10^{-4}$ | $6.11 \times 10^{-4}$ | $1.10$ | $5.63 \times 10^{-4}$ | $1.01$ |
| $15$ | $6.9 \times 10^{-4}$ | $7.63 \times 10^{-4}$ | $1.11$ | $6.90 \times 10^{-4}$ | $1.00$ | $2.68 \times 10^{-4}$ | $2.84 \times 10^{-4}$ | $1.06$ | $2.67 \times 10^{-4}$ | $1.00$ |
| $20$ | $4.53 \times 10^{-4}$ | $4.87 \times 10^{-4}$ | $1.08$ | $4.52 \times 10^{-4}$ | $1.00$ | $1.56 \times 10^{-4}$ | $1.62 \times 10^{-4}$ | $1.04$ | $1.55 \times 10^{-4}$ | $0.99$ |
| $30$ | $2.47 \times 10^{-4}$ | $2.60 \times 10^{-4}$ | $1.05$ | $2.48 \times 10^{-4}$ | $1.00$ | $7.13 \times 10^{-5}$ | $7.33 \times 10^{-5}$ | $1.03$ | $7.10 \times 10^{-5}$ | $1.00$ |
| $50$ | $1.15 \times 10^{-4}$ | $1.19 \times 10^{-4}$ | $1.04$ | $1.16 \times 10^{-4}$ | $1.01$ | $2.59 \times 10^{-5}$ | $2.66 \times 10^{-5}$ | $1.03$ | $2.61 \times 10^{-5}$ | $1.01$ |
| $70$ | $7.03 \times 10^{-5}$ | $7.17 \times 10^{-5}$ | $1.02$ | $7.02 \times 10^{-5}$ | $1.00$ | $1.32 \times 10^{-5}$ | $1.36 \times 10^{-5}$ | $1.03$ | $1.34 \times 10^{-5}$ | $1.02$ |
| $100$ | $3.30 \times 10^{-5}$ | $3.41 \times 10^{-5}$ | $1.03$ | $3.32 \times 10^{-5}$ | $1.01$ | $6.46 \times 10^{-6}$ | $6.68 \times 10^{-6}$ | $1.03$ | $6.61 \times 10^{-6}$ | $1.02$ |
| $150$ | $1.57 \times 10^{-5}$ | $1.58 \times 10^{-5}$ | $1.01$ | $1.57 \times 10^{-5}$ | $1.00$ | $2.86 \times 10^{-6}$ | $2.97 \times 10^{-6}$ | $1.04$ | $2.95 \times 10^{-6}$ | $1.03$ |
| $200$ | $1.03 \times 10^{-5}$ | $1.02 \times 10^{-5}$ | $0.99$ | $1.01 \times 10^{-5}$ | $0.98$ | -- | $1.67 \times 10^{-6}$ | -- | $1.66 \times 10^{-6}$ | -- |

The $L^2$ column on $n$ cells is the CSV's $h$-weighted norm; the one on $n + 1$ cells is the root mean square over the $n \times n$ interior nodes, $(n + 1)/n$ times the CSV's (Conventions).
At $n = 200$ the paper's $L^2$ curve has left its plot, whose floor is about $1.6 \times 10^{-6}$, and ours is $1.66 \times 10^{-6}$.
Newton takes $3$ or $4$ steps from the monotone root at every $n$ on either grid, the paper "never more than $5$"; the start takes $4$ to $22$.
Slopes between $n = 20$ and $200$ in $L^\infty$: ours $1.68$ ($1.65$), the curve's $1.64$; in $L^2$ between $20$ and $100$: ours $1.98$, the curve's $1.98$.

Verdict: figure only, and close: on $n + 1$ cells, within $2$% of the $L^\infty$ curve and $3$% of the $L^2$ curve at every $n$; on $n$ cells, $27$% above the $L^\infty$ curve and $14$% above the $L^2$ curve at $n = 6$, and within $8$% and $4.2$% of them from $n = 20$ on (`ma_lbr.csv`).

## The flat test: mismatch as printed, figure only with the $\tfrac12$

| $n$ | paper | printed, $1/n$ | ratio | with $\tfrac12$, $1/n$ | ratio | with $\tfrac12$, $1/(n + 1)$ | ratio | steps, $\tfrac12$, $1/n$ | paper's steps |
|---|---|---|---|---|---|---|---|---|---|
| $6$ | $3.05 \times 10^{-3}$ | $7.97 \times 10^{-3}$ | $2.61$ | $3.98 \times 10^{-3}$ | $1.31$ | $2.24 \times 10^{-3}$ | $0.73$ | $3$ | $13$ |
| $8$ | $2.19 \times 10^{-3}$ | $4.85 \times 10^{-3}$ | $2.22$ | $2.43 \times 10^{-3}$ | $1.11$ | $2.32 \times 10^{-3}$ | $1.06$ | $3$ | -- |
| $10$ | $1.50 \times 10^{-3}$ | $3.89 \times 10^{-3}$ | $2.59$ | $1.95 \times 10^{-3}$ | $1.30$ | $1.36 \times 10^{-3}$ | $0.91$ | $3$ | $12$ |
| $15$ | $8.91 \times 10^{-4}$ | $2.90 \times 10^{-3}$ | $3.25$ | $1.45 \times 10^{-3}$ | $1.62$ | $1.25 \times 10^{-3}$ | $1.40$ | $9$ | $12$ |
| $20$ | $5.37 \times 10^{-4}$ | $1.21 \times 10^{-3}$ | $2.25$ | $6.04 \times 10^{-4}$ | $1.13$ | $4.49 \times 10^{-4}$ (\*) | $0.84$ | $9$ | $12$ |
| $30$ | $3.27 \times 10^{-4}$ | $7.24 \times 10^{-4}$ | $2.22$ | $3.62 \times 10^{-4}$ | $1.11$ | $2.42 \times 10^{-4}$ | $0.74$ | $10$ | $14.5$ |
| $50$ | $1.31 \times 10^{-4}$ | $3.34 \times 10^{-4}$ | $2.55$ | $1.67 \times 10^{-4}$ (\*) | $1.27$ | $1.40 \times 10^{-4}$ | $1.07$ | $36$ | $15.6$ |
| $70$ | $7.75 \times 10^{-5}$ | $1.64 \times 10^{-4}$ | $2.11$ | $8.18 \times 10^{-5}$ | $1.06$ | $7.46 \times 10^{-5}$ | $0.96$ | $15$ | $21$ |
| $100$ | $4.24 \times 10^{-5}$ | $9.21 \times 10^{-5}$ | $2.17$ | $4.61 \times 10^{-5}$ | $1.09$ | $2.02 \times 10^{-4}$ (\*) | $4.76$ | $56$ | $24$ |
| $150$ | $2.10 \times 10^{-5}$ | $4.46 \times 10^{-5}$ | $2.12$ | $2.23 \times 10^{-5}$ | $1.06$ | $1.98 \times 10^{-5}$ (\*) | $0.94$ | $41$ | $32$ |
| $200$ | $1.26 \times 10^{-5}$ | $2.57 \times 10^{-5}$ | $2.04$ | $1.29 \times 10^{-5}$ (\*) | $1.02$ | $1.20 \times 10^{-5}$ | $0.96$ | $43$ | $35$ |

(\*) Newton stopped unconverged (Finding 4).
At every grid where both converged, on either grid, the printed form's error is twice the $\tfrac12$ form's to four digits (`ma_lbr.csv`; Finding 3).
Slopes between $n = 20$ and $200$ on $n$ cells: ours $1.67$ for both forms, the curve's $1.63$.

Verdict: a mismatch for $U$ as printed: ours is $2.0$ to $3.3$ times the curve at every $n$ on $n$ cells, outside the factor $2$ of ADR 0002's order-of-magnitude band, and $1.5$ to $2.8$ times on $n + 1$ cells where Newton converged.
With the $\tfrac12$ of T20 it is figure only: from $n = 20$ on, $1.02$ to $1.27$ times the curve on $n$ cells ($1.06$ to $1.13$ where Newton converged) and $0.74$ to $1.07$ on $n + 1$ cells where Newton converged; below $n = 20$ the ratios scatter between $0.73$ and $1.62$, and the paper's curve is not smooth there either.

## Finding 1: the paper's $n$ counts the interior nodes per side

ADR 0001 reads the papers' $N$ as cells per side, which the 2011 papers whose tables decided it do not state; this paper's "$n \times n$" grid fits $n + 1$ cells, $n \times n$ interior nodes, the size of the set $X$ that carries its unknowns.
On T2 that grid is within $2$% of the $L^\infty$ curve at every $n$ from $6$ to $200$ (ratios $0.98$ to $1.01$), where $n$ cells are $27$% above it at $n = 6$ and still $5$% above at $n = 30$; and the root mean square over the interior nodes is within $3$% of the $L^2$ curve at every $n$, where the $h$-weighted norm on $n$ cells is $14$% above it at $n = 6$.
On T24, $n + 1$ cells are within $3$% from $n = 15$ on, $n$ cells only from $n = 20$ within $10$%.
At $n \le 10$ the cone's curve lies between the two grids, ours being $0.46$ to $0.75$ times it on $n + 1$ cells and $1.56$ to $1.74$ times it on $n$ cells: there $\delta = 0.1$ is about one cell, so the error is that of an unresolved peak, and $x_0$ is a node on an even number of cells only.
`sources.md`, section 10, now says so, and ADR 0001 records this paper as an exception in its addendum of December 2026, which keeps $n$ cells per side for `MALBR(n)`.
The levels above are judged on $n$ cells, $h = 1/n$, where they hold at every $n$.
On $n + 1$ cells T23 does not run, and the flat test as printed, outside the factor $2$ at every $n$ on $n$ cells, is outside it at only $1$ of the $5$ grids from $n = 20$ on where Newton converged: $1.48$, $2.14$, $1.93$, $1.85$ and $1.91$ times the curve at $n = 30$, $50$, $70$, $150$ and $200$ (`ma_lbr.csv`, `BCM16-flat`, `1/(n+1)`).
Over every $n$ it is outside at $3$ of the $9$ grids where Newton converged: $n = 8$ ($2.12$), $15$ ($2.81$) and $50$ ($2.14$).

## Finding 2: from `Newton`'s Poisson start the refinement runs deep and Newton stalls

`Newton`'s default start solves $\Delta u_0 = 2 \sqrt{f}$, a lower bound for the Laplacian of the convex solution, but not a convex grid function: on T24 at $n = 20$ the minimising superbase has a negative second difference at about four fifths of the nodes (`tests/test_malbr.py`), and at $n = 30$ to $100$ the operator is not positive there at $99$% of the nodes on T23, $81$% to $83$% on T24, $13$% on the flat test and $1.8$% on T2 (`ma_lbr_checks.csv`, `start` `poisson`, column `start_nonpositive`).
There the refinement test $\Delta_e u < \Delta_f u + \Delta_g u$ keeps passing, since a sum of negative differences is small, and the refinement descends far into the Stern-Brocot tree; the scheme continued below zero is still monotone, but its value has kinks where a difference changes sign or the minimising superbase changes.
`ma_lbr_checks.csv` measures it along `Newton` from that start: on T23 at $n = 100$ the evaluation of the operator that generates the most child superbases descends $49$ levels and generates $4.6 \times 10^6$ of them, in $7.5$ s, against $3$ levels, $3.3 \times 10^4$ children and $0.22$ s at the solution; on T24 at $n = 100$, $21$ levels and $5.6 \times 10^5$ children against $3$ levels and $1.1 \times 10^4$, and another evaluation descends $28$ levels (`deepest`).
The step counts grow with it: on T24, $36$ and $55$ steps at $n = 100$ and $150$ from the Poisson start (`start` `poisson`), against $11$ and $17$ from the monotone root (after $25$ and $28$ steps of `FDMonotone`); at $n = 200$ the line search stalls after $53$ steps at a max residual of $0.94$, with a max error of $6.79 \times 10^{-4}$, $36$ times the curve, as in the run at cefc3be.
The paper avoids both: it starts from a convex function and keeps the operator positive at every node along its damped steps, where Theorem 1.21 makes the refined operator equal to the extensive one.
`FDMALBR` starts instead from the root of `FDMonotone`, a monotone discretisation of the same convex solution, and keeps `Newton`'s halving line search, which does not keep the operator positive.
Nor does the start: at the monotone root the operator is not positive at $15$%, $7.1$% and $4.1$% of the nodes on T23 at $n = 30$, $60$, $100$ (smallest value $-15.6$), at $0.95$%, $1.8$% and $2.45$% on T24, at $0.39$% on the flat test at $n = 100$, and nowhere on T2 (`start` `monotone`, column `start_nonpositive`).
At such a node a superbase that the refinement visits has a nonpositive second difference, the discrete counterpart of a direction along which the root is not convex (Proposition 1.22).
Along Newton the operator is not positive somewhere in $8$ of the $22$ evaluations on T23 at each $n$, in $2$, $9$ and $32$ of $16$, $28$ and $46$ on T24, and in nearly every evaluation of the flat test ($43$ of $59$, $55$ of $59$, $169$ of $171$, at up to $12$% of the nodes); the final iterate is positive at every node in every row, so these roots are roots of the extensive operator too (Theorem 1.21).
What the monotone start buys is a shorter Newton iteration and, except on the flat test, a shallow refinement: $7$ steps on `MALBR` against $15$, $21$ and $28$ from the Poisson start on T23, $5$, $8$ and $11$ against $16$, $19$ and $36$ on T24, $3$ or $4$ against $8$, $10$ and $12$ on T2, and $14$, $12$ and $36$ against $22$, $19$ and $38$ on the flat test, after $8$ to $31$ steps of `FDMonotone`; the refinement descends at most $3$, $4$ and $1$ levels on T23, T24 and T2 (`deepest`), against up to $49$, $28$ and $8$, and $19$ against $20$ on the flat test at $n = 100$.
With it T24 converges at every $n$ of `ma_lbr.csv`, and T23 at $n = 200$ ends in $848$ s, where from the Poisson start it ran for more than an hour (cefc3be).
The Jacobian is not the cause: wherever the minimising superbase and the signs of its differences do not change within a step, it matches the difference quotient at the Poisson start (`tests/test_malbr.py`).

## Finding 3: the printed flat test is twice T20

The paper prints $U = (\lVert x - x_0 \rVert_+ - r_0)^2 + \tfrac{\varepsilon}{2} \lVert x - x_0 \rVert^2$ and cites Froese-Oberman for it, whose $C^1$ example (T20) is $\tfrac12 ((\lvert x - x_0 \rvert - 0.2)^+)^2$.
The operator $h$ is homogeneous of degree $2$, so for the scheme the solution with data $2 g$ and right-hand side $4 f$ is twice the solution with $g$ and $f$, and its error twice the error; the perturbation $\tfrac{\varepsilon}{2} \lVert x - x_0 \rVert^2$ is too small to matter.
Our ratios to the curve, $2.0$ to $3.3$ for the printed $U$ and $1.0$ to $1.6$ with the $\tfrac12$, are what this predicts if the paper ran T20 plus the perturbation and printed it without the $\tfrac12$.
The survey files the test as a variant of T20 with the perturbation $2 \varepsilon \lVert x - x_0 \rVert^2$, which is not what the paper prints either.
Inside the disk $f = \varepsilon^2 = 10^{-12}$ in both forms, below `Newton`'s tolerance $10^{-10} \max(1, \max f)$, so the solve cannot tell the perturbation from $f = 0$ there.

## Finding 4: on the flat test Newton sometimes stalls

Our semi-smooth Newton with a halving line search on the max residual stops when no step length decreases it.
On the flat test it stopped unconverged on $7$ of the $44$ solves.
On $101$ cells, in both forms, it stopped with max residuals $5.3 \times 10^{-2}$ (printed) and $2.0 \times 10^{-2}$ (with the $\tfrac12$), and the error is about $5$ times the trend of the neighbouring grids.
On $151$ cells (with the $\tfrac12$) it stopped at $3.3 \times 10^{-3}$, and on $21$ cells (both forms; with the $\tfrac12$ the monotone start did not converge either), $50$ and $200$ cells (with the $\tfrac12$) between $6 \times 10^{-9}$ and $3 \times 10^{-7}$, just above the tolerance; there the error is on the trend.
On T2, T23 and T24 every solve converged from the monotone root, but for T23 at $n = 200$, where the rounding floor of the residual lies above the tolerance (the T23 section).
Two features of the flat test may cause the stalls, and we did not separate them: $f = 10^{-12}$ on the disk, where the derivatives of $h$ nearly vanish, and the tangential eigenvalue of $D^2 U$, which vanishes at the circle $\lvert x - x_0 \rvert = 0.2$, so that the minimising superbases grow long there (`superbase_width` $7$ to $14$ from $n = 150$ on, against at most $3$ on T23, T24 and T2).
The paper's step counts on this test grow too, from $12$ to $35$.

## Finding 5: Newton steps and cost

Our steps on `MALBR` are $5$ to $17$ on T24 against the paper's $7$ to $13$, $3$ or $4$ on T2 against at most $5$, and $3$ to $56$ on the flat test against $12$ to $35$; they are not the paper's iteration (Conventions), and the start's steps come on top.
One evaluation of the operator at the T24 solution takes $0.13$ s on $100$ cells and $0.18$ s on $101$ cells, the paper's $100 \times 100$ unknowns (one thread of a Xeon Platinum 8358 under load), against the paper's "about $0.2$ second" on an unstated machine; we did not run the extensive operator, which the paper times at $55$ s.
