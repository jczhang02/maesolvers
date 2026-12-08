# Spline element method: published versus ours

`SubharmonicIteration` and `VanishingMomentNewton` on `SplineSpace` against Awanou, BIT Numer. Math. 55 (2015), Tables 1 to 7, read from the journal PDF (`sources.md`, section 14).
**Level (ADR 0002): mismatch** overall, with order-of-magnitude agreement where the paper's unstated choices are read as the tables suggest:

- Table 1 (BFO, $C^0$ quintics, T1) is at the order-of-magnitude level on the positive diagonal ($L^2$ ratios $0.78$ to $0.85$, $H^1$ $0.82$ to $0.96$, orders within $0.10$), and a mismatch on the printed negative one ($0.35$ to $0.43$; Finding 1).
- Table 2 (natural iteration, the preset's configuration) on the positive diagonal: $H^1$ ratios $1.00$ to $1.17$ with orders within $0.14$, $L^2$ ratios $1.01$ to $1.37$, but its first $L^2$ order is $4.57$ against the printed $4.96$, $0.40$ apart, so it misses the order-of-magnitude level by that order alone; the printed negative diagonal is a mismatch ($0.15$ to $0.32$).
- Table 3 (vanishing moment, $C^1$ quintics, T2): $\varepsilon = 10^{-2}$ has every ratio in $[1/2, 2]$ (up to $1.72$ at $h = 1/2$), its $L^2$ ratios within $3$% of $1$ from $h = 1/4$ on for the positive diagonal and from $h = 1/16$ on for the negative one; $\varepsilon = 10^{-3}$ is a mismatch: Newton does not converge at $h = 1/8$ and $1/16$, where the paper's does (Finding 4).
- Table 4 is a mismatch: Newton ($\varepsilon = 0$) does not converge at $h = 1/16$ and $1/32$, one grid earlier than the paper's blows up, and the BFO iteration converges to $L^2$ errors $0.11$ to $0.27$ times the printed ones up to $h = 1/32$ (Finding 5).
- Tables 5 to 7 (3D, T35) agree within $[1/2, 2]$ in every norm and row only with the boundary data `"interpolant"` ($0.59$ to $1.10$), and Table 7 within $10$% at every $\varepsilon$; with the $C^1$ fit of the default, Tables 5 and 6 are a mismatch ($0.08$ to $0.77$) and Table 7 agrees to $3$% only for $\varepsilon \ge 10^{-4}$ (Finding 3).

The preset `SplineElement` is Table 2's configuration; its comparison runs are in `comparison.csv`.

## Receipts

- `awanou_splines.csv`: $92$ of the $96$ solves of `run_awanou_splines.py`, run on a100server at commit 235a830, clean checkout (`just remote-bg awanou-splines2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_awanou_splines.py --processes 16`), $16$ worker processes with one thread each, on a server shared with other jobs (load average about $100$ to $127$ on $128$ cores, so the times are long and noisy).
  The solves are Tables 1 to 4 on both diagonals with the boundary data `"fit"` and Tables 5 to 7 with `"fit"` and `"interpolant"`; every iteration stops when no coefficient changes by more than $10^{-10}$, Newton after at most $30$ steps.
  We stopped the run after an hour, when the $92$ rows were in `awanou_splines.partial.csv`, which the runner appends to as solves end, and sorted them with the runner's own key; the remaining four are Newton's method on the finest grids, Table 3 with $\varepsilon = 10^{-3}$ at $h = 1/32$ and Table 4 with $\varepsilon = 0$ at $h = 1/64$, on both diagonals, where the paper's iterations blow up ($L^2$ errors $1.9830 \times 10^{4}$ and $1.8452 \times 10^{4}$) and ours had not converged on the next coarser grids either, where its unconverged runs took up to $43$ minutes (`time_s`).
  The runner's `--skip-blowups` (#135) runs exactly these $92$ solves and writes them, sorted, to `awanou_splines.csv`, so the receipt regenerates with one command, `just remote-bg awanou-splines env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_awanou_splines.py --skip-blowups --processes 16`; `tests/test_splines.py` checks its solves against the CSV's rows, which were not rerun.
  Each row holds the iterations, why the iteration stopped, the $L^2$, $H^1$ and (for $C^1$) $H^2$ errors integrated cell by cell, the largest residual of the $C^1$ conditions relative to the largest coefficient, the number of linear solves that did not converge, the seconds, and the paper's numbers.
  Every solve is an MLflow run named `table <table> n=<n> d=<d> r=<r> <diagonal> <boundary> p=<eps or a>` in `maesolvers-awanou_splines-<problem>` (T1, T2, T35), with the errors as metrics.
- A first run at commit 4988b3a, the same numerics with at most $100$ Newton steps, was stopped after $88$ solves, when the unconverged Newton runs on the finest grids had run for minutes each; its finished solves are MLflow runs of the same names.
  They equal the rows of `awanou_splines.csv` in iterations and errors but for the $4$ Newton runs that did not converge (Table 3 with $\varepsilon = 10^{-3}$ at $h = 1/8$, Table 4 Newton at $h = 1/16$), which stopped at another iterate.
- The comparison rows of `SplineElement` in `comparison.csv`, from `run_comparison.py` for this preset alone at commit 4988b3a (their `commit` column; log `spline-comparison.log`).
- `awanou_splines_variants.csv`: the $48$ solves of `run_awanou_splines.py --variants`, run on a100server at commit f817dae, clean checkout (`just remote-bg awanou-splines-variants env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_awanou_splines.py --variants --processes 16`, log `awanou-splines-variants.log`), each an MLflow run named `variants: table <table> n=<n> d=<d> r=<r> <diagonal> <boundary> p=<eps or a> load=<load>` in `maesolvers-awanou_splines-T1` or `-T2`.
  They are Tables 1 and 2 with $f$ replaced by its spline interpolant (`load` `interpolant`) and with $f$ itself (`quadrature`), the latter equal to the rows of `awanou_splines.csv` in iterations and errors (Finding 1), and Tables 3 and 4 on T2 with the boundary data `"interpolant"` at $h = 1/2$ to $1/16$ on the positive diagonal (Finding 3).
  The log also holds a first launch at commit e7183da, which stopped on a `TypeError` before any solve.
- `spline-penalty.log` in `/jczhang02/maesolvers-data/logs/` on a100server: the augmented Lagrangian corrections at three penalties, at commit 4988b3a (implementation notes).
- Mutants of the code, each on a fresh `git archive` of 4988b3a under `/tmp`, deleted afterwards (`spline-mutants.log`): all $8$ fail `tests/test_splines.py`.

The tables below are columns of the CSV, with the ratios ours over the paper's.
A mark `*` is an iteration stopped at its cap of $30$ Newton steps without converging; its errors are those of the last iterate and get no ratio (Finding 4).
"not run" marks the four solves above.

## Conventions

- Grid: $h = 1/n$, $n$ cells per side (ADR 0001); in 3D Kuhn's six tetrahedra per cube, the paper's Domain 1 on $T_1$ at $n = 1$ and $T_2$ at $n = 2$ (`sources.md`, section 14).
- Norms: the full $L^2$, $H^1$ and $H^2$ norms of $u - u_h$, integrated on each cell by a collapsed Gauss-Jacobi rule exact to degree $2d + 6$, with the exact derivatives of T1, T2 and T35.
- Space: Tables 1 and 2 on $C^0$ splines ($d = 5$), as the paper prints them, and Tables 3 to 7 on $C^1$ splines, our reading: their captions print no smoothness (Table 4's gives only $d = 3$), though for the 3D Tables 5 to 7 Section 4.5 (p. 642) and Test 4 (p. 643) speak of $C^1$ elements (Test 4 only indirectly: Tables 5 to 7 are Test 3, and Test 4 has Figure 3 and no table), and Section 4.4 says the subharmonicity preserving iterations "can be used with $C^0$ approximations", so Table 4's BFO half may be $C^0$ (`sources.md`, section 14).
  BFO on $C^0$ cubics drifts further from Table 4 as $h$ falls: its $L^2$ ratios fall from $0.27$ at $h = 1/4$ to $0.02$ at $h = 1/32$ on the positive diagonal ($0.24$ at $h = 1/2$) and from $0.05$ to $0.00$ on the negative one, where on $C^1$ cubics they stay between $0.11$ and $0.27$ (MLflow runs `diagnostic-bfo-c0 n=<n> <diagonal>` in `maesolvers-awanou_splines-T2` at commit d8bff2f, log `w4-splines-dg-bfo-c0.log`, equal in every printed digit to the review's `rev127-bfo-c0.log` at 2dcb014), so we read $C^1$.
- Iterations: the paper's, from its starts (`docs/methods/awanou_splines.md`); its stopping rule is unstated, ours stops on the largest change of a coefficient, $10^{-10}$.
- Boundary data: `"fit"` in 2D, both in 3D (Finding 3).

## Table 1, BFO iteration, T1, $C^0$ quintics: order of magnitude on the positive diagonal

| $h$ | It, paper | It, ours | $L^2$, paper | $L^2$, positive | ratio | $L^2$, negative | ratio | $H^1$, paper | $H^1$, positive | ratio | $H^1$, negative | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $35$ | $44$, $47$ | $1.3558 \times 10^{-5}$ | $1.1517 \times 10^{-5}$ | $0.85$ | $5.3879 \times 10^{-6}$ | $0.40$ | $1.1212 \times 10^{-4}$ | $1.0718 \times 10^{-4}$ | $0.96$ | $3.9173 \times 10^{-5}$ | $0.35$ |
| $1/4$ | $36$ | $46$, $45$ | $9.2704 \times 10^{-7}$ | $7.4995 \times 10^{-7}$ | $0.81$ | $3.8462 \times 10^{-7}$ | $0.41$ | $5.5654 \times 10^{-6}$ | $4.9885 \times 10^{-6}$ | $0.90$ | $2.1150 \times 10^{-6}$ | $0.38$ |
| $1/8$ | $35$ | $46$, $45$ | $5.8359 \times 10^{-8}$ | $4.6457 \times 10^{-8}$ | $0.80$ | $2.5050 \times 10^{-8}$ | $0.43$ | $3.0329 \times 10^{-7}$ | $2.5646 \times 10^{-7}$ | $0.85$ | $1.2533 \times 10^{-7}$ | $0.41$ |
| $1/16$ | $35$ | $46$, $45$ | $3.6861 \times 10^{-9}$ | $2.8928 \times 10^{-9}$ | $0.78$ | $1.5813 \times 10^{-9}$ | $0.43$ | $1.8180 \times 10^{-8}$ | $1.4847 \times 10^{-8}$ | $0.82$ | $7.7197 \times 10^{-9}$ | $0.42$ |

The iterations are ours on the positive and on the negative diagonal.
Our convergence orders on the positive diagonal are $3.94$, $4.01$, $4.01$ in $L^2$ and $4.43$, $4.28$, $4.11$ in $H^1$, against the printed $3.87$, $3.99$, $3.98$ and $4.33$, $4.20$, $4.06$: within $0.10$.

## Table 2, natural iteration, T1, $C^0$ quintics: the preset's configuration

| $h$ | It, paper | It, ours | $L^2$, paper | $L^2$, positive | ratio | $L^2$, negative | ratio | $H^1$, paper | $H^1$, positive | ratio | $H^1$, negative | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $14$ | $18$, $20$ | $3.4383 \times 10^{-6}$ | $3.4815 \times 10^{-6}$ | $1.01$ | $1.0021 \times 10^{-6}$ | $0.29$ | $8.8363 \times 10^{-5}$ | $8.8278 \times 10^{-5}$ | $1.00$ | $2.7989 \times 10^{-5}$ | $0.32$ |
| $1/4$ | $17$ | $20$, $19$ | $1.1022 \times 10^{-7}$ | $1.4699 \times 10^{-7}$ | $1.33$ | $2.0758 \times 10^{-8}$ | $0.19$ | $3.1305 \times 10^{-6}$ | $3.1615 \times 10^{-6}$ | $1.01$ | $9.4573 \times 10^{-7}$ | $0.30$ |
| $1/8$ | $18$ | $20$, $19$ | $7.5096 \times 10^{-9}$ | $1.0321 \times 10^{-8}$ | $1.37$ | $1.1553 \times 10^{-9}$ | $0.15$ | $1.0762 \times 10^{-7}$ | $1.1404 \times 10^{-7}$ | $1.06$ | $3.0863 \times 10^{-8}$ | $0.29$ |
| $1/16$ | $18$ | $20$, $20$ | $4.9561 \times 10^{-10}$ | $6.7616 \times 10^{-10}$ | $1.36$ | $7.7284 \times 10^{-11}$ | $0.16$ | $4.1682 \times 10^{-9}$ | $4.8814 \times 10^{-9}$ | $1.17$ | $1.0620 \times 10^{-9}$ | $0.25$ |

On the positive diagonal our orders are $4.57$, $3.83$, $3.93$ in $L^2$ and $4.80$, $4.79$, $4.55$ in $H^1$, against the printed $4.96$, $3.88$, $3.92$ and $4.82$, $4.86$, $4.69$: the first $L^2$ order differs by $0.40$, the others by at most $0.14$.
Every ratio is in $[1/2, 2]$, so Table 2 misses the order-of-magnitude level only by its first $L^2$ order.

## Table 3, vanishing moment methodology, T2, $C^1$ quintics

$\varepsilon = 10^{-3}$:

| $h$ | It, ours | $L^2$, paper | $L^2$, positive | ratio | $L^2$, negative | ratio | $H^1$, paper | $H^1$, positive | ratio | $H^1$, negative | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $5$, $5$ | $7.6680 \times 10^{-3}$ | $6.7626 \times 10^{-3}$ | $0.88$ | $2.8240 \times 10^{-3}$ | $0.37$ | $7.4491 \times 10^{-2}$ | $1.3968 \times 10^{-1}$ | $1.88$ | $8.5251 \times 10^{-2}$ | $1.14$ |
| $1/4$ | $6$, $7$ | $1.4536 \times 10^{-3}$ | $2.7311 \times 10^{-3}$ | $1.88$ | $1.6511 \times 10^{-3}$ | $1.14$ | $3.9244 \times 10^{-2}$ | $9.9180 \times 10^{-2}$ | $2.53$ | $6.1903 \times 10^{-2}$ | $1.58$ |
| $1/8$ | $30$*, $30$* | $9.8727 \times 10^{-3}$ | $5.6281 \times 10^{-1}$ |  | $4.8232 \times 10^{-3}$ |  | $2.5112 \times 10^{-1}$ | $1.5201 \times 10^{1}$ |  | $1.5622 \times 10^{-1}$ |  |
| $1/16$ | $30$*, $30$* | $5.6819 \times 10^{-3}$ | $1.9208 \times 10^{-3}$ |  | $2.3573 \times 10^{2}$ |  | $2.4927 \times 10^{-1}$ | $1.1255 \times 10^{-1}$ |  | $2.9670 \times 10^{4}$ |  |
| $1/32$ | not run, not run | $1.9830 \times 10^{4}$ |  |  |  |  | $1.1812 \times 10^{6}$ |  |  |  |  |

$\varepsilon = 10^{-2}$:

| $h$ | It, ours | $L^2$, paper | $L^2$, positive | ratio | $L^2$, negative | ratio | $H^1$, paper | $H^1$, positive | ratio | $H^1$, negative | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $5$, $5$ | $7.8254 \times 10^{-3}$ | $1.2202 \times 10^{-2}$ | $1.56$ | $1.1626 \times 10^{-2}$ | $1.49$ | $9.3184 \times 10^{-2}$ | $1.6037 \times 10^{-1}$ | $1.72$ | $1.1497 \times 10^{-1}$ | $1.23$ |
| $1/4$ | $6$, $5$ | $1.0646 \times 10^{-2}$ | $1.0892 \times 10^{-2}$ | $1.02$ | $1.1542 \times 10^{-2}$ | $1.08$ | $9.5201 \times 10^{-2}$ | $1.2444 \times 10^{-1}$ | $1.31$ | $1.0001 \times 10^{-1}$ | $1.05$ |
| $1/8$ | $5$, $5$ | $1.1306 \times 10^{-2}$ | $1.1303 \times 10^{-2}$ | $1.00$ | $1.1655 \times 10^{-2}$ | $1.03$ | $9.6154 \times 10^{-2}$ | $1.0545 \times 10^{-1}$ | $1.10$ | $9.1789 \times 10^{-2}$ | $0.95$ |
| $1/16$ | $5$, $5$ | $1.1500 \times 10^{-2}$ | $1.1581 \times 10^{-2}$ | $1.01$ | $1.1697 \times 10^{-2}$ | $1.02$ | $9.1336 \times 10^{-2}$ | $9.4758 \times 10^{-2}$ | $1.04$ | $8.7398 \times 10^{-2}$ | $0.96$ |
| $1/32$ | $5$, $5$ | $1.1625 \times 10^{-2}$ | $1.1678 \times 10^{-2}$ | $1.00$ | $1.1708 \times 10^{-2}$ | $1.01$ | $8.7785 \times 10^{-2}$ | $8.9014 \times 10^{-2}$ | $1.01$ | $8.5122 \times 10^{-2}$ | $0.97$ |
| $1/64$ | $5$, $5$ | $1.1681 \times 10^{-2}$ | $1.1704 \times 10^{-2}$ | $1.00$ | $1.1710 \times 10^{-2}$ | $1.00$ | $8.5632 \times 10^{-2}$ | $8.6020 \times 10^{-2}$ | $1.00$ | $8.3986 \times 10^{-2}$ | $0.98$ |

The table prints no iterations; ours are on the positive and on the negative diagonal.
With $\varepsilon = 10^{-2}$ every ratio is in $[1/2, 2]$, and the $L^2$ ratios are within $3$% of $1$ from $h = 1/4$ on for the positive diagonal and from $h = 1/16$ on for the negative one; the error does not converge in $h$ in either, and the orders, near $0$, differ by up to $0.61$ at the first step and $0.25$ at the second.
With $\varepsilon = 10^{-3}$ ours does not converge at $h = 1/8$ and $1/16$ (Finding 4).

## Table 4, Newton's method and the BFO iteration, T2, $C^1$ cubics: mismatch

Newton's method ($\varepsilon = 0$):

| $h$ | It, paper | It, ours | $L^2$, paper | $L^2$, positive | ratio | $L^2$, negative | ratio | $H^1$, paper | $H^1$, positive | ratio | $H^1$, negative | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $6$ | $5$, $4$ | $2.1954 \times 10^{-2}$ | $2.0427 \times 10^{-2}$ | $0.93$ | $7.8208 \times 10^{-3}$ | $0.36$ | $1.6409 \times 10^{-1}$ | $2.2180 \times 10^{-1}$ | $1.35$ | $1.4832 \times 10^{-1}$ | $0.90$ |
| $1/4$ | $5$ | $5$, $5$ | $3.6097 \times 10^{-3}$ | $7.7057 \times 10^{-3}$ | $2.13$ | $2.7697 \times 10^{-3}$ | $0.77$ | $6.1405 \times 10^{-2}$ | $1.5756 \times 10^{-1}$ | $2.57$ | $1.0513 \times 10^{-1}$ | $1.71$ |
| $1/8$ | $6$ | $6$, $6$ | $1.0685 \times 10^{-3}$ | $3.0573 \times 10^{-3}$ | $2.86$ | $9.7645 \times 10^{-4}$ | $0.91$ | $4.0978 \times 10^{-2}$ | $1.1538 \times 10^{-1}$ | $2.82$ | $7.4715 \times 10^{-2}$ | $1.82$ |
| $1/16$ | $3$ | $30$*, $30$* | $5.0838 \times 10^{-3}$ | $8.3908 \times 10^{-3}$ |  | $6.8414 \times 10^{-1}$ |  | $2.8048 \times 10^{-1}$ | $3.9580 \times 10^{-1}$ |  | $8.3256$ |  |
| $1/32$ | $2$ | $30$*, $30$* | $2.5797 \times 10^{3}$ | $2.5082 \times 10^{2}$ |  | $7.3061 \times 10^{2}$ |  | $2.2688 \times 10^{5}$ | $4.3322 \times 10^{4}$ |  | $1.0604 \times 10^{5}$ |  |
| $1/64$ | $1$ | not run, not run | $1.8452 \times 10^{4}$ |  |  |  |  | $3.5922 \times 10^{6}$ |  |  |  |  |

The BFO iteration (24):

| $h$ | It, paper | It, ours | $L^2$, paper | $L^2$, positive | ratio | $L^2$, negative | ratio | $H^1$, paper | $H^1$, positive | ratio | $H^1$, negative | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $50$ | $49$, $85$ | $2.3921 \times 10^{-1}$ | $4.3395 \times 10^{-2}$ | $0.18$ | $4.3972 \times 10^{-2}$ | $0.18$ | $1.1900$ | $2.9667 \times 10^{-1}$ | $0.25$ | $2.7862 \times 10^{-1}$ | $0.23$ |
| $1/4$ | $159$ | $52$, $68$ | $1.2585 \times 10^{-1}$ | $2.5041 \times 10^{-2}$ | $0.20$ | $3.4395 \times 10^{-2}$ | $0.27$ | $7.1292 \times 10^{-1}$ | $2.2275 \times 10^{-1}$ | $0.31$ | $2.5460 \times 10^{-1}$ | $0.36$ |
| $1/8$ | $151$ | $62$, $80$ | $1.0341 \times 10^{-1}$ | $1.5730 \times 10^{-2}$ | $0.15$ | $2.3154 \times 10^{-2}$ | $0.22$ | $6.4299 \times 10^{-1}$ | $1.8831 \times 10^{-1}$ | $0.29$ | $2.1611 \times 10^{-1}$ | $0.34$ |
| $1/16$ | $160$ | $81$, $91$ | $9.6031 \times 10^{-2}$ | $1.1647 \times 10^{-2}$ | $0.12$ | $1.5255 \times 10^{-2}$ | $0.16$ | $6.2088 \times 10^{-1}$ | $1.5841 \times 10^{-1}$ | $0.26$ | $1.7468 \times 10^{-1}$ | $0.28$ |
| $1/32$ | $199$ | $112$, $94$ | $9.4551 \times 10^{-2}$ | $1.5988 \times 10^{-2}$ | $0.17$ | $1.0349 \times 10^{-2}$ | $0.11$ | $6.2453 \times 10^{-1}$ | $1.4483 \times 10^{-1}$ | $0.23$ | $1.3785 \times 10^{-1}$ | $0.22$ |
| $1/64$ | $8$ | $169$, $97$ | $1.6977 \times 10^{-2}$ | $2.3413 \times 10^{-2}$ | $1.38$ | $6.9070 \times 10^{-3}$ | $0.41$ | $2.2925 \times 10^{-1}$ | $1.5875 \times 10^{-1}$ | $0.69$ | $1.0679 \times 10^{-1}$ | $0.47$ |

## Table 5, Newton's method, T35, Domain 1 on $T_1$ ($h = 1$)

| $d$ | It, paper | It, fit, interpolant | $L^2$, paper | $L^2$, fit | ratio | $L^2$, interpolant | ratio | $H^1$, paper | ratio, fit | ratio, interpolant | $H^2$, paper | ratio, fit | ratio, interpolant | $C^1$ residual, interpolant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $3$ | $1$ | $1$, $1$ | $1.2338 \times 10^{-2}$ | $6.0151 \times 10^{-3}$ | $0.49$ | $9.1500 \times 10^{-3}$ | $0.74$ | $7.6984 \times 10^{-2}$ | $0.47$ | $0.71$ | $4.4411 \times 10^{-1}$ | $0.61$ | $0.82$ | $3.1 \times 10^{-3}$ |
| $4$ | $3$ | $1$, $1$ | $1.6289 \times 10^{-3}$ | $8.1723 \times 10^{-4}$ | $0.50$ | $1.2741 \times 10^{-3}$ | $0.78$ | $1.4719 \times 10^{-2}$ | $0.44$ | $0.66$ | $1.3983 \times 10^{-1}$ | $0.48$ | $0.59$ | $1.1 \times 10^{-3}$ |
| $5$ | $4$ | $1$, $1$ | $1.5333 \times 10^{-3}$ | $1.2059 \times 10^{-4}$ | $0.08$ | $1.4122 \times 10^{-3}$ | $0.92$ | $8.7312 \times 10^{-3}$ | $0.14$ | $0.90$ | $6.0412 \times 10^{-2}$ | $0.31$ | $0.76$ | $3.9 \times 10^{-4}$ |
| $6$ | $5$ | $4$, $4$ | $1.2324 \times 10^{-4}$ | $1.5415 \times 10^{-5}$ | $0.13$ | $1.1959 \times 10^{-4}$ | $0.97$ | $9.7171 \times 10^{-4}$ | $0.21$ | $0.92$ | $1.0584 \times 10^{-2}$ | $0.40$ | $0.66$ | $8.6 \times 10^{-5}$ |

## Table 6, Newton's method, T35, Domain 1 on $T_2$ ($h = 1/2$)

| $d$ | It, paper | It, fit, interpolant | $L^2$, paper | $L^2$, fit | ratio | $L^2$, interpolant | ratio | $H^1$, paper | ratio, fit | ratio, interpolant | $H^2$, paper | ratio, fit | ratio, interpolant | $C^1$ residual, interpolant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $3$ | $1$ | $1$, $1$ | $3.1739 \times 10^{-3}$ | $1.1632 \times 10^{-3}$ | $0.37$ | $2.6949 \times 10^{-3}$ | $0.85$ | $2.3005 \times 10^{-2}$ | $0.58$ | $0.89$ | $2.4496 \times 10^{-1}$ | $0.77$ | $0.91$ | $1.1 \times 10^{-3}$ |
| $4$ | $7$ | $4$, $5$ | $3.2786 \times 10^{-4}$ | $8.2388 \times 10^{-5}$ | $0.25$ | $2.9806 \times 10^{-4}$ | $0.91$ | $3.5626 \times 10^{-3}$ | $0.38$ | $0.91$ | $5.2079 \times 10^{-2}$ | $0.56$ | $0.86$ | $1.2 \times 10^{-4}$ |
| $5$ | $5$ | $4$, $4$ | $2.4027 \times 10^{-5}$ | $5.3782 \times 10^{-6}$ | $0.22$ | $2.2012 \times 10^{-5}$ | $0.92$ | $3.9210 \times 10^{-4}$ | $0.29$ | $0.97$ | $8.8868 \times 10^{-3}$ | $0.37$ | $0.97$ | $1.4 \times 10^{-5}$ |
| $6$ | $6$ | $5$, $5$ | $1.3821 \times 10^{-6}$ | $3.1745 \times 10^{-7}$ | $0.23$ | $9.6988 \times 10^{-7}$ | $0.70$ | $2.2369 \times 10^{-5}$ | $0.36$ | $0.89$ | $6.0918 \times 10^{-4}$ | $0.50$ | $0.83$ | $1.6 \times 10^{-6}$ |

With the interpolant every ratio of Tables 5 and 6 is in $[0.59, 0.97]$; with the fit in $[0.08, 0.77]$.
From $h = 1$ to $h = 1/2$ the paper's $L^2$ errors fall by factors whose base-2 logarithms are $1.96$, $2.31$, $6.00$ and $6.48$ for $d = 3$ to $6$; ours with the interpolant by $1.76$, $2.10$, $6.00$ and $6.95$.

## Table 7, the vanishing moment methodology as $\varepsilon \to 0$, T35, $h = 1/2$, $d = 5$

| $\varepsilon$ | It, fit, interpolant | $L^2$, paper | $L^2$, fit | ratio | $L^2$, interpolant | ratio | $H^1$, paper | ratio, fit | ratio, interpolant | $H^2$, paper | ratio, fit | ratio, interpolant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $10^{-1}$ | $4$, $4$ | $6.6870 \times 10^{-2}$ | $6.6867 \times 10^{-2}$ | $1.00$ | $6.6874 \times 10^{-2}$ | $1.00$ | $3.9292 \times 10^{-1}$ | $1.00$ | $1.00$ | $2.8852$ | $1.00$ | $1.00$ |
| $10^{-2}$ | $5$, $5$ | $1.8832 \times 10^{-2}$ | $1.8842 \times 10^{-2}$ | $1.00$ | $1.8838 \times 10^{-2}$ | $1.00$ | $1.3137 \times 10^{-1}$ | $1.00$ | $1.00$ | $1.5882$ | $1.00$ | $1.00$ |
| $10^{-3}$ | $4$, $5$ | $2.4237 \times 10^{-3}$ | $2.4314 \times 10^{-3}$ | $1.00$ | $2.4297 \times 10^{-3}$ | $1.00$ | $2.5273 \times 10^{-2}$ | $1.00$ | $1.00$ | $5.3206 \times 10^{-1}$ | $1.00$ | $1.00$ |
| $10^{-4}$ | $4$, $4$ | $2.5661 \times 10^{-4}$ | $2.6211 \times 10^{-4}$ | $1.02$ | $2.6212 \times 10^{-4}$ | $1.02$ | $3.2633 \times 10^{-3}$ | $1.00$ | $1.01$ | $7.9936 \times 10^{-2}$ | $0.99$ | $1.01$ |
| $10^{-5}$ | $4$, $4$ | $3.1058 \times 10^{-5}$ | $2.7400 \times 10^{-5}$ | $0.88$ | $3.4157 \times 10^{-5}$ | $1.10$ | $5.0367 \times 10^{-4}$ | $0.71$ | $1.01$ | $1.2543 \times 10^{-2}$ | $0.71$ | $1.02$ |
| $10^{-6}$ | $4$, $4$ | $2.3519 \times 10^{-5}$ | $6.1765 \times 10^{-6}$ | $0.26$ | $2.2132 \times 10^{-5}$ | $0.94$ | $3.9165 \times 10^{-4}$ | $0.30$ | $0.98$ | $8.9744 \times 10^{-3}$ | $0.38$ | $0.98$ |
| $10^{-7}$ | $4$, $4$ | $2.3964 \times 10^{-5}$ | $5.4052 \times 10^{-6}$ | $0.23$ | $2.2010 \times 10^{-5}$ | $0.92$ | $3.9193 \times 10^{-4}$ | $0.29$ | $0.98$ | $8.8921 \times 10^{-3}$ | $0.37$ | $0.97$ |
| $10^{-10}$ | $4$, $4$ | $2.4027 \times 10^{-5}$ | $5.3782 \times 10^{-6}$ | $0.22$ | $2.2012 \times 10^{-5}$ | $0.92$ | $3.9210 \times 10^{-4}$ | $0.29$ | $0.97$ | $8.8868 \times 10^{-3}$ | $0.37$ | $0.97$ |
| $0$ | $4$, $4$ | $2.4027 \times 10^{-5}$ | $5.3782 \times 10^{-6}$ | $0.22$ | $2.2012 \times 10^{-5}$ | $0.92$ | $3.9210 \times 10^{-4}$ | $0.29$ | $0.97$ | $8.8868 \times 10^{-3}$ | $0.37$ | $0.97$ |


## Finding 1: the tables fit the positive diagonal, not the printed negative one

Section 4.4 splits each square "by the diagonal with negative slope".
On that mesh our errors in Tables 1 and 2 are $0.15$ to $0.43$ times the printed ones, at every $h$ and in both norms.
On the other diagonal, from the lowest to the highest corner (`box_mesh`'s), the first row of Table 2 agrees to $1.3$% in $L^2$ ($3.4815 \times 10^{-6}$ against $3.4383 \times 10^{-6}$) and to $0.1$% in $H^1$ ($8.8278 \times 10^{-5}$ against $8.8363 \times 10^{-5}$), and every row of Tables 1 and 2 lies within $0.78$ to $1.37$.
T1 is symmetric under $x_1 \leftrightarrow x_2$, which maps each mesh to itself, so the two meshes differ in how their diagonals meet the growth of $u$ towards $(1, 1)$: along it on the positive one, across it on the negative one.
We read the printed slope as a slip, or as an axis convention with $x_2$ pointing down, and make the positive diagonal the default; `diagonal="negative"` keeps the printed mesh.
Replacing $f$ by its spline interpolant, as Section 4.1 prints the load ($L^T d = d^T M F$), does not bring the tables closer overall (`awanou_splines_variants.csv`, `load` `interpolant`).
On the positive diagonal the $L^2$ ratios of Table 2 go from $1.01$, $1.33$, $1.37$, $1.36$ to $1.61$, $0.83$, $1.25$, $1.33$, the first row moving furthest from $1$, and those of Table 1 from $0.78$ to $0.85$ down to $0.53$ to $0.78$.
On the negative diagonal they stay between $0.12$ and $0.44$, so the load does not account for the diagonal.

## Finding 2: the printed start, the iteration counts and the stopping rule

The subharmonic iterations start from $\Delta u = n^n f^{1/n}$ in both the journal and the preprint; $n f^{1/n}$ would solve $f = 1$ with a quadratic exactly, and is the start the vanishing moment method uses.
`start_weight=None` keeps the printed $n^n$; the start changes the number of iterations, not the fixed point.
The paper states no stopping rule.
Ours stops when no coefficient changes by more than $10^{-10}$; it takes $18$ to $20$ natural iterations where the paper prints $14$ to $18$, and $44$ to $47$ BFO iterations where it prints $35$ and $36$.

## Finding 3: the 3D tables fit the boundary interpolant met in the least-squares sense

The paper's $g_h$ is "the natural interpolant in $V_h$ of a smooth extension of $g$", and its boundary conditions and smoothness conditions are constraints $R c = G$ of one augmented Lagrangian solve.
`boundary="fit"`, our default, takes the $C^1$ spline nearest to $g$ at the domain points of all cells: it lies in $V_h$ and the conditions hold to rounding.
With it, Tables 5 and 6 are $0.08$ to $0.77$ times the printed errors, and Table 7 agrees to $3$% for $\varepsilon \ge 10^{-4}$ but falls to $0.22$ to $0.37$ times the printed errors as $\varepsilon \to 0$.
`boundary="interpolant"` takes the Lagrange interpolant of $g$ at the boundary domain points, which is only $C^0$ along the boundary, and imposes it with the $C^1$ conditions: the system is inconsistent, and the paper's iteration with $M = I$ converges to the solution with $G$ projected on the range of $R$.
With it every row of Tables 5 to 7 lies within $0.59$ to $1.10$ of the printed one in all three norms, Table 7 within $0.92$ to $1.10$, the $\varepsilon \to 0$ limit included, and the $C^1$ conditions keep a residual of $1.6 \times 10^{-6}$ to $3.1 \times 10^{-3}$ of the largest coefficient.
So the paper's 3D code most likely imposed the interpolated boundary values, and its "smoothness enforced exactly" holds only up to that residual; the projection depends on the scaling of the rows of $R$ and on $M$, which the paper does not give, so the agreement is to about $10$%, not to the digits.
In 2D, on T2, the same boundary data keep Newton's method from converging (`awanou_splines_variants.csv`, positive diagonal): in $30$ steps it converges at no $h$ from $1/2$ to $1/16$, with $\varepsilon = 10^{-3}$, $10^{-2}$ or $0$, where the fit converges at every $h$ with $\varepsilon = 10^{-2}$ and up to $h = 1/8$ with $\varepsilon = 0$.
The BFO iteration converges, but its $L^2$ error grows with $n$, from $0.28$ at $h = 1/2$ to $0.56$ at $h = 1/16$, where the fit's falls from $4.3 \times 10^{-2}$ to $1.2 \times 10^{-2}$ and the paper's from $0.24$ to $0.096$.
The interpolant of $g = -\sqrt{2 - \lvert x \rvert^2}$, whose gradient is unbounded at $(1, 1)$, is far from $C^1$ there.
$L^2$ errors with `"interpolant"`, `*` marking the iterate after $30$ Newton steps without convergence:

| $h$ | Table 3, $\varepsilon = 10^{-3}$ | Table 3, $\varepsilon = 10^{-2}$ | Table 4, Newton | Table 4, BFO (It) | Table 4, BFO, fit |
|---|---|---|---|---|---|
| $1/2$ | $1.2800 \times 10^{-1}$* | $1.8874 \times 10^{-1}$* | $3.3419 \times 10^{-1}$* | $2.8336 \times 10^{-1}$ ($70$) | $4.3395 \times 10^{-2}$ |
| $1/4$ | $3.2402 \times 10^{-1}$* | $6.7473 \times 10^{-1}$* | $1.7291 \times 10^{-1}$* | $3.9242 \times 10^{-1}$ ($88$) | $2.5041 \times 10^{-2}$ |
| $1/8$ | $2.1665 \times 10^{3}$* | $4.5874 \times 10^{2}$* | $2.1686 \times 10^{-1}$* | $4.9638 \times 10^{-1}$ ($222$) | $1.5730 \times 10^{-2}$ |
| $1/16$ | $7.8841 \times 10^{2}$* | $1.7309 \times 10^{-2}$* | $4.3014 \times 10^{4}$* | $5.5519 \times 10^{-1}$ ($658$) | $1.1647 \times 10^{-2}$ |

So the 2D tables run with the fit, which converges where the paper's runs do; the paper's 2D and 3D codes may well differ.

## Finding 4: the vanishing moment method on T2

With $\varepsilon = 10^{-2}$ the error stalls at the size of the regularisation, about $1.17 \times 10^{-2}$, as the paper's does, and our $L^2$ error agrees with it to $3$% from $h = 1/4$ on for the positive diagonal and from $h = 1/16$ on for the negative one.
With $\varepsilon = 10^{-3}$ ours converges at $h = 1/2$ and $1/4$ and does not converge in $30$ Newton steps at $h = 1/8$ and $1/16$, where the paper's converges to $9.87 \times 10^{-3}$ and $5.68 \times 10^{-3}$; it blows up only at $h = 1/32$, which we did not run.
The first run, with $100$ steps, stopped at other iterates of the same runs ($L^2$ errors $4.9 \times 10^{3}$ and $6.5 \times 10^{2}$ at $h = 1/8$ against $0.56$ and $4.8 \times 10^{-3}$ after $30$ steps), so the errors of an unconverged run are those of wherever the cap falls, and the tables give them no ratio.
Newton is undamped, as the paper's is, from the start $-\varepsilon \Delta^2 u + \Delta u = 2 f^{1/2}$ with $\Delta u = \varepsilon^2$ on the boundary, which is not convex near the boundary; where it lands depends on details the paper does not give (the quadrature, the stopping rule, $\mu$).

## Finding 5: Table 4, Newton's method and the BFO iteration on $C^1$ cubics

Newton's method ($\varepsilon = 0$) on T2 converges at $h = 1/2$ to $1/8$, with $L^2$ errors $0.93$ to $2.86$ times the printed ones on the positive diagonal and $0.36$ to $0.91$ on the negative one, and does not converge in $30$ steps at $h = 1/16$ and $1/32$, one grid before the paper's fails: its error at $1/16$ is already five times its error at $1/8$, and it blows up at $1/32$ and $1/64$ (we did not run $1/64$).
The BFO iteration converges in $49$ to $169$ iterations to $L^2$ errors $0.11$ to $0.27$ times the printed ones up to $h = 1/32$, on both diagonals; the paper's errors stall near $0.1$ in $L^2$ and $0.6$ in $H^1$ after $150$ to $200$ iterations, and its last row, $8$ iterations to a five times smaller error at $h = 1/64$, looks like a run stopped by another rule.
Our counts grow with $n$ on the positive diagonal ($49$ to $169$) where the paper's stay near $160$ from $h = 1/4$ on; a cap or a stopping rule on the residual would explain the stall, but the paper states neither, so the BFO half of Table 4 is a mismatch.

## Finding 6: one Newton step on Kuhn's Domain 1

On $T_1$, Kuhn's six tetrahedra, Newton's method stops after one step for $d = 3$, $4$ and $5$, and on $T_2$ for $d = 3$, with either boundary data: the first step changes no coefficient by more than the tolerance, so the start, the Poisson solution in the space, already solves the discrete equations.
It must when the $C^1$ conditions and the boundary data leave no coefficient free, as they do for $C^1$ cubics on these meshes (which is why `test_newton_on_t35` runs $d = 4$).
The paper also reports one iteration for $d = 3$ on both meshes, but $3$ and $4$ for $d = 4$ and $5$ on $T_1$; the difference may lie in its Domain 1, which it does not draw, or in its stopping rule.

## Implementation notes

- The paper's $\mu$ "in the order of $10^{-5}$" is in its own scaling; ours is relative to the largest diagonal entry of the matrix, and $10^{-9}$ is the default: on the vanishing moment matrix at $n = 32$, $d = 5$, relative $10^{-5}$ needs $60$ correction steps to bring the constraint residual to $10^{-10}$, $10^{-9}$ three steps to $10^{-16}$ (log `spline-penalty.log`, at commit 4988b3a).
  The limit does not depend on $\mu$.
- Every linear solve factorises with minimum degree on $A + A^T$ and no pivoting, which keeps the fill of these symmetric systems far below that of partial pivoting; a solve that does not converge refactorises with pivoting, and `info["unconverged_solves"]` counts the solves that still did not.
