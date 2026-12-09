# C0 interior penalty method: published versus ours

Papers: Brenner, Gudi, Neilan, Sung, Math. Comp. 80 (2011), Tables 1 to 3 in 2D, and Brenner, Neilan, ESAIM: M2AN 46 (2012), Tables 1 to 5 in 3D; `sources.md`, sections 17 and 18, transcribes them with their conventions, checked against the page images.
Both solve the $C^0$ interior penalty equations with Lagrange elements of degree $k$ in COMSOL, by Newton's method through the vanishing moment continuation from $u = \lvert x \rvert^2$, with $\sigma = 100$ in 2D and $150$ in 3D; they print $h$ but not the mesh, except for the cell counts of the 3D Table 2.

Ours: `FEC0IP(n=n, degree=k)`, the preset `MomentNewton(scheme=C0IP(n=n, degree=k))` with the papers' penalty and schedule (its defaults), on the structured mesh of `domain_mesh`: $n = 1/h$ cells per side of the unit square or cube (ADR 0001), each split into $2$ triangles or $6$ tetrahedra, and on the unit disk rings $2/n$ apart, $n = 2/h$, a polygon inscribed in the circle, or in the rows with `mesh` `curved` the same cells curved along the circle, `FEC0IP(n=n, degree=k, curved=True)` (Finding 5); the method is in [`docs/methods/c0ip.md`](../docs/methods/c0ip.md).
It deviates from the papers in one setting, the first iterate: the Poisson start $\Delta u = d f^{1/d}$, $u = g$ on the boundary, for the papers' $\lvert x \rvert^2$ (Finding 1); every row below uses it unless it says otherwise.
A stage stops when the relative Newton step is at most $10^{-10}$ or after $20$ steps; float64; SciPy's SuperLU in COLAMD order (Finding 6).
Errors: $\lVert u - u_h \rVert_{L^2}$, $\lvert u - u_h \rvert_{H^1}$ and the broken $H^2$ seminorm by quadrature on the cells, of order $2k + 8$ in 2D and $9$, scikit-fem's highest, on tetrahedra; the $H^2$ column is the 2D paper's (each multi-index once) in 2D and the 3D paper's Frobenius norm in 3D (`sources.md`), and `h2_low` in the CSV repeats the 2D one at the scheme's own order $2k + 2$.
A row that did not converge keeps the errors of its last iterate.

Raw data: `c0ip.csv`, written by `run_c0ip.py` on a100server (`just remote-bg <name> env OMP_NUM_THREADS=2 python benchmarks/run_c0ip.py --table <table> ... --out <data dir>`, the machine shared with other runs), at commit b0bf668 of this branch, clean checkout (the rows of T9 with `start` `exact` at 26a5947, which changes no file under `src/` since b0bf668), one session `maesolvers-c0ip-<name>` and one log `c0ip-<name>.log` in the logs dir, `/jczhang02/maesolvers-data/logs/`, per table or part of one, so that the larger meshes run in parallel.
Every row is one MLflow run in `maesolvers-c0ip-<problem>` (T26, T26b, T3, T9, T28, T1, T23), named `<table>-k=<k>-n=<n>`, with `-sigma=` and `-start=` for the diagnostic rows, tagged with its commit and a clean checkout.
`run_c0ip.py` opens a row's MLflow run when its solve ends, and tags the server checkout's commit at that time: the runs of T9 at $h = 1/12$ and of T28 at $h = 1/16$ and $1/20$, which ended after later pushes, are tagged 025db41 and 26a5947, though they ran the code of b0bf668; no commit from b0bf668 to 26a5947 changes `src/`.
The branch then merged main (e2a3c6c), which changes `src/` around `C0IP` (the right-hand side $F(x, u, \nabla u)$ of #100, read through `f_of_x`) but not its computation; the rows were not rerun after it, and the test suite and the mutants of the PR pass at e2a3c6c.
`start` in the CSV is `poisson` (ours), `quadratic` (the papers'), `exact` (Newton at $\varepsilon = 0$ alone from the interpolant of the exact solution, a diagnostic) or `interpolant` (no solve: the interpolant of the exact solution on the same mesh, measured in the same norms).

The rows with `mesh` `curved` (T26b) and those of the table `diagnostic-t8` (T8 on both meshes, Finding 5) were added for #157 at commit 23f9422 of its branch, clean checkout, with one BLAS thread (`OMP_NUM_THREADS=1`), one session `maesolvers-w5-c0ip-curved-<name>` and one log `w5-c0ip-curved-<name>.log` in the logs dir per start of T26b (per start and degree for `poisson` and `exact`) and per mesh of T8, `<name>` `t26b-<start>-k<k>`, `t26b-interpolant` or `t8-<mesh>`, their CSVs in `c0ip-curved/` of the data dir, merged by `run_c0ip.py --merge`.
Their columns `load_start` and `load_end` hold the server's 1-minute load at the start and the end of each row, $20.3$ to $28.6$; the earlier rows have no load and `mesh` `straight`.
Their MLflow runs are in `maesolvers-c0ip-T26b` and `maesolvers-c0ip-T8`, named as the others with `-curved` for the curved cells, the T8 ones `diagnostic-t8-k=<k>-n=<n>`.
The straight rows were not rerun: an A/B digest of the straight-edged path at main (c1b9b87) and at 23f9422, of the residual, Jacobian and moment matrices on the square, the straight disk and the cube at every degree, of `FEC0IP` solves through `evaluate` on T1, T2, T3, T8, T9, T20 and T26b, and of the rows of this table on T26b at $h = 1/8$ from each start, is the same bit for bit (`w5-c0ip-curved-ab-main.log` and `w5-c0ip-curved-ab-head.log` in the logs dir, with the script `w5-c0ip-curved-ab.py`), and those rows equal the CSV's to every digit it keeps.

The levels follow ADR 0002: order of magnitude needs the ratio ours / published in $[1/2, 2]$ at every printed $h$ and the convergence orders within $0.2$; an order is the least-squares slope of $\log \text{error}$ against $\log h$ over the printed $h$ we ran.

## Summary

| Paper, table | Problem | Level |
|---|---|---|
| 2D, Table 3 | T3, $u = (2 \sqrt 2 / 3) \lvert x \rvert^{3/2}$ | order of magnitude in $L^2$, narrowly, and $H^2$; mismatch in $H^1$, by the ratio $2.14$ at $h = 1/128$ |
| 2D, Table 1 | T26, $u = 20 \exp(x_1^6 / 6 + x_2)$ | mismatch: Newton's method does not converge (Finding 2) |
| 2D, Table 2 | T26b, the same on the disk | mismatch: Newton's method does not converge, on straight or on curved cells (Findings 2 and 5) |
| 3D, Tables 1 and 2 | T9, $u = \exp(\lvert x \rvert^2 / 2)$ | mismatch: Newton's method does not converge from $h = 1/8$ (Finding 1) |
| 3D, Table 5 | T28, $u = \lvert x \rvert^{3/2} / 3$ | order of magnitude in $D^2$; mismatch in $L^2$ and $H^1$, by ratios up to $3.88$ and $2.70$ that the mesh explains (Finding 3) |
| 3D, Tables 3 and 4 | T27 and the wide-stencil scheme | not compared |

Where Newton's method converges, on T3, T28 and on T26 from the interpolant of the exact solution, our discrete solution is the papers' up to the mesh: at the same $h$ our structured meshes have fewer cells than the papers' unstructured ones, and the interpolant of the exact solution already has errors of the size of ours (Finding 3).
The exception is the $L^2$ order on T26 at $k = 2$ and $\sigma = 1000$: over the rows that converge, $h = 1/16$ to $1/64$, it is $2.11$ against the published $2.93$ and the interpolant's $2.99$ (Finding 2).
Where Newton's method does not converge, the scheme still has a discrete solution next to the exact one on T26: started from the interpolant of the exact solution, Newton's method at $\varepsilon = 0$ converges there for $k = 3$ and $4$, and for $k = 2$ with $\sigma = 1000$, though not for $k = 2$ at the papers' $\sigma = 100$ (Finding 2); on T9 the stage at $\varepsilon = 10^{-3}$ diverges from $h = 1/8$, and from the interpolant of the exact solution Newton's method at $\varepsilon = 0$ does not converge even at $h = 1/4$, where the continuation does.
The papers' first iterate, the interpolant of $\lvert x \rvert^2$, converges at most on the coarsest mesh of a table; the preset's Poisson start converges on T1, T3 and T28 at every $h$ run (Finding 1).

## 2D Table 3: T3, $u = (2 \sqrt 2 / 3) \lvert x \rvert^{3/2}$, $k = 2$

Level: order of magnitude in the $L^2$ and $H^2$ columns; mismatch in the $H^1$ column, by its ratio at $h = 1/128$ alone.
The $L^2$ level holds only narrowly: the ratio at $h = 1/8$ is $1.977$, just inside $[1/2, 2]$, and while the least-squares orders differ by $0.17$, inside the $0.2$ of the level, the pairwise orders of the two coarsest pairs, ours $2.5251$ and $2.4046$, differ by $0.31$ and $0.31$ from the paper's printed rates, $2.22$ and $2.09$ (`sources.md` section 17).
From the orders of its printed errors, $2.2253$ and $2.0966$, they differ by $0.30$ and $0.31$.

| $h$ | $n$ | steps | $L^2$, ours | published | ratio | $H^1$, ours | published | ratio | $H^2$, ours | published | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/8$ | $8$ | 4, 5, 4, 3 | $5.85 \times 10^{-5}$ | $2.96 \times 10^{-5}$ | $1.98$ | $3.92 \times 10^{-3}$ | $2.61 \times 10^{-3}$ | $1.50$ | $0.318$ | $0.252$ | $1.26$ |
| $1/16$ | $16$ | 4, 5, 4, 3 | $1.02 \times 10^{-5}$ | $6.33 \times 10^{-6}$ | $1.61$ | $1.42 \times 10^{-3}$ | $9.46 \times 10^{-4}$ | $1.50$ | $0.227$ | $0.179$ | $1.27$ |
| $1/32$ | $32$ | 4, 5, 4, 3 | $1.92 \times 10^{-6}$ | $1.48 \times 10^{-6}$ | $1.30$ | $5.24 \times 10^{-4}$ | $3.44 \times 10^{-4}$ | $1.52$ | $0.162$ | $0.127$ | $1.28$ |
| $1/64$ | $64$ | 13, 5, 4, 4 | $4.40 \times 10^{-7}$ | $3.73 \times 10^{-7}$ | $1.18$ | $2.07 \times 10^{-4}$ | $1.26 \times 10^{-4}$ | $1.64$ | $0.116$ | $0.0903$ | $1.29$ |
| $1/128$ | $128$ | 20, 5, 4, 4 | $1.24 \times 10^{-7}$ | $9.74 \times 10^{-8}$ | $1.27$ | $9.97 \times 10^{-5}$ | $4.66 \times 10^{-5}$ | $2.14$ | $0.0858$ | $0.0641$ | $1.34$ |

$L^2$: ratio $1.18$ to $1.98$, orders $2.23$ ours and $2.06$ published.
$H^1$: ratio $1.50$ to $2.14$, orders $1.34$ and $1.45$.
$H^2$: ratio $1.26$ to $1.34$, orders $0.47$ and $0.49$.
Up to $h = 1/32$ our $H^1$ and $H^2$ errors are those of the interpolant of the exact solution on our mesh within $3$%, and our $L^2$ error is $0.73$ to $0.78$ times the interpolant's, so there the gap to the paper is the mesh's (Finding 3).
At $h = 1/64$ and $1/128$ our $L^2$ and $H^1$ errors grow to $1.01$ and $1.13$, then $1.60$ and $1.54$ times the interpolant's, while the $H^2$ error stays within $6$% of it; that growth takes the $H^1$ ratio to the paper past $2$.
Newton's method from the interpolant (rows `exact`, $h = 1/64$ and $1/128$) reaches the same discrete solution to every digit the CSV keeps, so the gap is the scheme's on our mesh, not the path to it.
At $h = 1/64$ and $1/128$ the first stage runs $13$ and $20$ steps and stops at the cap at $h = 1/128$; the later stages converge, and so does the run, since only the last stage, at $\varepsilon = 0$, decides it (Finding 7).
`h2_low`, the $H^2$ error at the scheme's own quadrature order, is $4.8$ to $5.4$% below `h2` here, where $f$ and $D^2 u$ are singular at the corner $(0, 0)$.

## 2D Table 1: T26, $u = 20 \exp(x_1^6 / 6 + x_2)$ on $(0, 1)^2$

Level: mismatch.
Newton's method converges from the Poisson start at no degree and no $h$ run, nor from the papers' start (Finding 1); every stage runs to the cap, and the last iterate is far from the solution (Finding 2).
The finer meshes of the table were not run, since no coarser one converged.

| $k$ | $h$ | $n$ | steps | $L^2$, ours | published |
|---|---|---|---|---|---|
| $2$ | $1/8$ | $8$ | 20, 20, 20, 20 (not converged) | $4.42$ | $3.06 \times 10^{-3}$ |
| $2$ | $1/16$ | $16$ | 20, 20, 20, 20 (not converged) | $29.7$ | $1.62 \times 10^{-3}$ |
| $2$ | $1/32$ | $32$ | 20, 20, 20, 20 (not converged) | $3.16$ | $1.96 \times 10^{-4}$ |
| $2$ | $1/64$ | $64$ | 20, 20, 20, 20 (not converged) | $6.97$ | $2.79 \times 10^{-5}$ |
| $3$ | $1/8$ | $8$ | 20, 20, 20, 20 (not converged) | $3.7$ | $1.47 \times 10^{-4}$ |
| $3$ | $1/16$ | $16$ | 20, 20, 20, 20 (not converged) | $142$ | $5.62 \times 10^{-5}$ |
| $3$ | $1/32$ | $32$ | 20, 20, 20, 20 (not converged) | $3.34$ | $3.89 \times 10^{-6}$ |
| $4$ | $1/8$ | $8$ | 20, 20, 20, 20 (not converged) | $2.14$ | $5.21 \times 10^{-6}$ |
| $4$ | $1/16$ | $16$ | 20, 20, 20, 20 (not converged) | $2.9$ | $1.68 \times 10^{-6}$ |

Errors in the $H^1$ and $H^2$ seminorms are in `c0ip.csv`; they are as far off.

## 2D Table 2: T26b, the same $u$ on the unit disk

Level: mismatch, as for T26 (Finding 2), on the inscribed polygon and on the curved cells alike (Finding 5); $n = 2/h$, since the disk's bounding box has side $2$.
On its curved cells the paper uses "polynomial functions of degree $\le k$ in the curvilinear coordinates for $T$, which in this case, are isoparametric/subparametric finite elements" (Section 4.2, p. 1993), and does not state the degree of its maps; the rows `curved` take the curved cells of `domain_mesh`, whose maps are quadratic at both degrees.

| $k$ | $h$ | $n$ | mesh | steps | $L^2$, ours | published |
|---|---|---|---|---|---|---|
| $2$ | $1/8$ | $16$ | straight | 20, 20, 20, 20 (not converged) | $11.9$ | $3.30 \times 10^{-3}$ |
| $2$ | $1/8$ | $16$ | curved | 20, 20, 20, 20 (not converged) | $36.7$ | $3.30 \times 10^{-3}$ |
| $2$ | $1/16$ | $32$ | straight | 20, 20, 20, 20 (not converged) | $2.22 \times 10^{3}$ | $1.03 \times 10^{-3}$ |
| $2$ | $1/16$ | $32$ | curved | 20, 20, 20, 20 (not converged) | $56.6$ | $1.03 \times 10^{-3}$ |
| $2$ | $1/32$ | $64$ | straight | 20, 20, 20, 20 (not converged) | $62.8$ | $1.66 \times 10^{-4}$ |
| $2$ | $1/32$ | $64$ | curved | 20, 20, 20, 20 (not converged) | $6.57$ | $1.66 \times 10^{-4}$ |
| $3$ | $1/8$ | $16$ | straight | 20, 20, 20, 20 (not converged) | $15.5$ | $9.40 \times 10^{-4}$ |
| $3$ | $1/8$ | $16$ | curved | 20, 20, 20, 20 (not converged) | $15.6$ | $9.40 \times 10^{-4}$ |
| $3$ | $1/16$ | $32$ | straight | 20, 20, 20, 20 (not converged) | $12.6$ | $7.85 \times 10^{-5}$ |
| $3$ | $1/16$ | $32$ | curved | 20, 20, 20, 20 (not converged) | $20.1$ | $7.85 \times 10^{-5}$ |

## 3D Table 1 and Table 2: T9, $u = \exp(\lvert x \rvert^2 / 2)$ on $(0, 1)^3$

Level: mismatch.
Newton's method converges at $h = 1/4$ only; at $h = 1/8$ and $1/12$ the first stage converges and the second, $\varepsilon = 10^{-3}$, does not, nor does any after it, and the last iterate is far from the solution (Finding 1).
The finer meshes of the table, $h = 1/16$ and $1/20$, were not run, since no finer one than $1/4$ converged; at $h = 1/20$ the first Newton step took $371.7$ s on one thread at a load of $44.5$ to $47.5$, with the moment matrix already assembled, which takes $37.5$ s once per run (MLflow run `7aea6aed`, Finding 6), so the $85$ steps of a run that does not converge would take about $9$ hours, $85 \times 371.7 + 37.5$ s, if each step took as long as the first.
At the $348.5$ s of the same step in Finding 6, whose direct solve of $324.0$ s ran at a load of $13.8$ to $13.1$, it would be about $8$ hours.
The comparison table runs `FEC0IP` on T9 at $n = 16$ (`comparison.csv`, at 025db41): $85$ steps in $8425$ s, `converged` False, with a max error of $12.8$ at the nodes and a non-convex Hessian at $98$% of them.
$D^2$ is the Frobenius norm of the broken Hessian error, the 3D paper's.

| $h$ | $n$ | steps | $L^2$, ours | published | ratio | $H^1$, ours | published | ratio | $D^2$, ours | published | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/4$ | $4$ | 5, 7, 7, 4, 3 | $2.41 \times 10^{-3}$ | $3.60 \times 10^{-4}$ | $6.69$ | $0.063$ | $0.0132$ | $4.77$ | $1.18$ | $0.456$ | $2.58$ |
| $1/8$ | $8$ | 5, 20, 20, 20, 20 (not converged) | $0.358$ | $4.05 \times 10^{-5}$ | $8832.73$ | $10.2$ | $3.23 \times 10^{-3}$ | $3164.73$ | $302$ | $0.224$ | $1346.02$ |
| $1/12$ | $12$ | 5, 20, 20, 20, 20 (not converged) | $0.46$ | $1.06 \times 10^{-5}$ | $43410.39$ | $15.2$ | $1.29 \times 10^{-3}$ | $11764.29$ | $687$ | $0.143$ | $4800.80$ |

At $h = 1/4$, where it converges, the errors are $1.42$, $1.30$ and $1.11$ times those of the interpolant of the exact solution on the same mesh, which are already $4.7$, $3.7$ and $2.3$ times the published ones (Finding 3).
Started from that interpolant, Newton's method at $\varepsilon = 0$ alone (rows `exact`, as in Finding 2) does not converge at $h = 1/4$, $1/8$ or $1/12$: its $20$ steps end with $L^2$ errors of $0.23$, $0.59$ and $1.23$, as at $k = 2$ on T26 and T26b at $\sigma = 100$, while at $h = 1/4$ the continuation from the Poisson start converges.

Table 2 of the 3D paper prints, for the same runs, the mesh, the unknowns, an $L^\infty$ error and the CPU time; ours, with the setup and the solve in seconds of wall time on the shared server:

| $h$ | cells, ours | published | unknowns, ours | published | $L^\infty$, ours | published | ratio | time (s), ours |
|---|---|---|---|---|---|---|---|---|
| $1/4$ | $384$ | $943$ | $729$ | $1{,}581$ | $0.054$ | $9.12 \times 10^{-3}$ | $5.92$ | $5$ |
| $1/8$ | $3{,}072$ | $8{,}434$ | $4{,}913$ | $12{,}611$ | $2.08$ | $2.29 \times 10^{-3}$ | $906.16$ | $185$ |
| $1/12$ | $10{,}368$ | $29{,}761$ | $15{,}625$ | $42{,}798$ | $3.35$ | $4.49 \times 10^{-4}$ | $7465.29$ | $1715$ |

Our meshes have $0.35$ to $0.41$ times the paper's cells at the same $h$.
$L^\infty$ is the largest $\lvert u - u_h \rvert$ at the quadrature points and the nodes; at $h = 1/4$ ours is $5.9$ times the published one and $3.4$ times the interpolant's, so the mesh explains a part of this gap only.
The times are not compared (Not compared); at $h = 1/8$ and $1/12$ ours count $85$ Newton steps that do not converge.

## 3D Table 5: T28, $u = \lvert x \rvert^{3/2} / 3$ on $(0, 1)^3$

Level: order of magnitude in the $D^2$ column; mismatch in the $L^2$ and $H^1$ columns, explained by the mesh.

| $h$ | $n$ | steps | $L^2$, ours | published | ratio | $H^1$, ours | published | ratio | $D^2$, ours | published | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/2$ | $2$ | 4, 4, 4, 3, 3 | $6.71 \times 10^{-4}$ | $1.73 \times 10^{-4}$ | $3.88$ | $9.57 \times 10^{-3}$ | $3.55 \times 10^{-3}$ | $2.70$ | $0.156$ | $0.0882$ | $1.77$ |
| $1/4$ | $4$ | 4, 5, 4, 4, 3 | $1.10 \times 10^{-4}$ | $4.68 \times 10^{-5}$ | $2.35$ | $3.02 \times 10^{-3}$ | $1.59 \times 10^{-3}$ | $1.90$ | $0.0952$ | $0.0601$ | $1.58$ |
| $1/8$ | $8$ | 4, 5, 4, 4, 3 | $1.57 \times 10^{-5}$ | $5.66 \times 10^{-6}$ | $2.78$ | $8.78 \times 10^{-4}$ | $3.80 \times 10^{-4}$ | $2.31$ | $0.0545$ | $0.0304$ | $1.79$ |
| $1/12$ | $12$ | 4, 5, 4, 4, 3 | $5.07 \times 10^{-6}$ | $2.32 \times 10^{-6}$ | $2.18$ | $4.18 \times 10^{-4}$ | $1.84 \times 10^{-4}$ | $2.27$ | $0.0388$ | $0.0221$ | $1.75$ |
| $1/16$ | $16$ | 4, 5, 5, 4, 3 | $2.32 \times 10^{-6}$ | $1.15 \times 10^{-6}$ | $2.02$ | $2.46 \times 10^{-4}$ | $1.04 \times 10^{-4}$ | $2.36$ | $0.0303$ | $0.0167$ | $1.81$ |
| $1/20$ | $20$ | 4, 5, 5, 4, 3 | $1.29 \times 10^{-6}$ | $7.12 \times 10^{-7}$ | $1.81$ | $1.62 \times 10^{-4}$ | $6.63 \times 10^{-5}$ | $2.45$ | $0.025$ | $0.0132$ | $1.89$ |

$L^2$: ratio $1.81$ to $3.88$, orders $2.73$ ours and $2.46$ published.
$H^1$: ratio $1.90$ to $2.70$, orders $1.78$ and $1.77$.
$D^2$: ratio $1.58$ to $1.89$, orders $0.80$ and $0.84$.
Newton's method converges at every $h$ of the table, in $18$ to $21$ steps over the five stages.
At every $h$ our errors are those of the interpolant of the exact solution on our mesh: $0.86$ to $1.06$ times its $L^2$ error, $0.985$ to $0.994$ times its $H^1$ error and $0.988$ to $0.999$ times its $D^2$ error (Finding 3), so the ratios to the paper measure our mesh against the paper's, not the scheme.
At $h = 1/20$ the run took $8807$ s to solve, on $68{,}921$ unknowns.

## Not compared

- 3D Table 4, T27 on the ellipsoid $x^2 + 4 y^2 + 4 z^2 < 1$: `domain_mesh` meshes no ellipsoid, and the paper uses isoparametric elements there (#158); T27 is in the catalogue, and `C0IP` refuses it.
- The rows with $k = 3$ of the 3D Tables 1 and 2: scikit-fem 12 has no tetrahedral Lagrange element above degree $2$ (#158).
- 3D Table 3: the wide-stencil scheme of Froese-Oberman, which the paper quotes; `monotone19.md` reproduces it from its own paper.
- The CPU times of 3D Table 2: another machine and another code; ours are in the CSV (`setup_s`, `solve_s`).

## Finding 1: from the papers' start Newton's method does not converge on our meshes

Both papers start every test from the interpolant of $\lvert x \rvert^2$ (Section 4.1 of the 2D paper, 5.1 of the 3D one) and take full Newton steps through the schedule.
On our meshes the first stage from there converges at most on the coarsest mesh run: there on T1 and on the papers' own T3 and T28, on T9 and T26 nowhere; from the Poisson start the runs converge on T1, T3 and T28 at every $h$ run, and on T9 at $h = 1/4$.
Steps per stage, rows `start-t1`, the papers' tables and `quadratic` of `c0ip.csv` ($20$ is the cap, and a stage that reaches it hands its iterate on):

| Problem | $k$ | $h$ | $n$ | Poisson start (ours) | $\lvert x \rvert^2$ (the papers') |
|---|---|---|---|---|---|
| T1 | $2$ | $1/8$ | $8$ | 4, 5, 4, 3 | 8, 5, 4, 3 |
| T1 | $2$ | $1/16$ | $16$ | 4, 5, 4, 3 | 20, 20, 20, 20 (not converged) |
| T1 | $2$ | $1/32$ | $32$ | 4, 5, 4, 3 | 20, 20, 20, 20 (not converged) |
| T3 | $2$ | $1/8$ | $8$ | 4, 5, 4, 3 | 7, 5, 4, 3 |
| T3 | $2$ | $1/16$ | $16$ | 4, 5, 4, 3 | 20, 20, 20, 20 (not converged) |
| T3 | $2$ | $1/32$ | $32$ | 4, 5, 4, 3 | 20, 20, 20, 20 (not converged) |
| T26 | $2$ | $1/8$ | $8$ | 20, 20, 20, 20 (not converged) | 20, 20, 20, 20 (not converged) |
| T26 | $2$ | $1/16$ | $16$ | 20, 20, 20, 20 (not converged) | 20, 20, 20, 20 (not converged) |
| T26 | $3$ | $1/8$ | $8$ | 20, 20, 20, 20 (not converged) | 20, 20, 20, 20 (not converged) |
| T26 | $3$ | $1/16$ | $16$ | 20, 20, 20, 20 (not converged) | 20, 20, 20, 20 (not converged) |
| T26 | $4$ | $1/8$ | $8$ | 20, 20, 20, 20 (not converged) | 20, 20, 20, 20 (not converged) |
| T26 | $4$ | $1/16$ | $16$ | 20, 20, 20, 20 (not converged) | 20, 20, 20, 20 (not converged) |
| T9 | $2$ | $1/4$ | $4$ | 5, 7, 7, 4, 3 | 20, 20, 20, 20, 20 (not converged) |
| T9 | $2$ | $1/8$ | $8$ | 5, 20, 20, 20, 20 (not converged) | 20, 20, 20, 20, 20 (not converged) |
| T28 | $2$ | $1/2$ | $2$ | 4, 4, 4, 3, 3 | 6, 4, 4, 3, 3 |
| T28 | $2$ | $1/4$ | $4$ | 4, 5, 4, 4, 3 | 20, 20, 20, 20, 20 (not converged) |
| T28 | $2$ | $1/8$ | $8$ | 4, 5, 4, 4, 3 | 20, 20, 20, 20, 20 (not converged) |

Where both converge they reach the same discrete solution: at T1 $h = 1/8$, T3 $h = 1/8$ and T28 $h = 1/2$ the errors agree to every digit the CSV keeps.
The papers solved with COMSOL's Newton solver and state neither its damping nor its tolerance; ours takes full steps, as eq. (4.4) is written.
The Poisson start does not rescue every problem: on T26 and T26b neither start converges (Finding 2), and on T9 from $h = 1/8$ the second stage, $\varepsilon = 10^{-3}$, does not converge from either.
On T23, the anisotropic quadratic with condition number $100$ (not a paper problem; P2 reproduces it, so its interpolant solves the scheme), neither start converges at $n = 8$, $16$ or $32$ (rows `start-t23`).
So the Poisson start is the preset's default, and `start="quadratic"` keeps the papers'.

## Finding 2: on T26 and T26b Newton's method does not converge at $\sigma = 100$

From either start, at every degree and mesh run, Newton's method does not converge on Example 1 (T26) or Example 2 (T26b): every stage runs to the cap and the last iterate has errors of order $1$ to $10^3$, so 2D Tables 1 and 2 are a mismatch.
The finer meshes of the tables were not run.
To separate the start from the scheme, the rows with `start` `exact` start from the interpolant of the exact solution and run Newton's method at $\varepsilon = 0$ alone, $20$ steps at most:

| Problem | $k$ | $\sigma$ | $h$ | $n$ | steps | $L^2$ | published | $H^1$ | published | $H^2$ | published |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T26 | $2$ | $100$ | $1/8$ | $8$ | 20 (not converged) | $37.7$ | $3.06 \times 10^{-3}$ | $560$ | $0.0769$ | $1.00 \times 10^{4}$ | $7.88$ |
| T26 | $2$ | $100$ | $1/16$ | $16$ | 20 (not converged) | $5.74$ | $1.62 \times 10^{-3}$ | $56.5$ | $0.0474$ | $1.71 \times 10^{3}$ | $6.33$ |
| T26 | $2$ | $100$ | $1/32$ | $32$ | 20 (not converged) | $2.98$ | $1.96 \times 10^{-4}$ | $45.7$ | $0.0113$ | $2.74 \times 10^{3}$ | $3.18$ |
| T26 | $2$ | $100$ | $1/64$ | $64$ | 20 (not converged) | $3.65$ | $2.79 \times 10^{-5}$ | $110$ | $2.77 \times 10^{-3}$ | $1.23 \times 10^{4}$ | $1.59$ |
| T26 | $3$ | $100$ | $1/8$ | $8$ | 20 (not converged) | $3.71$ | $1.47 \times 10^{-4}$ | $41.8$ | $1.87 \times 10^{-3}$ | $1.70 \times 10^{3}$ | $0.427$ |
| T26 | $3$ | $100$ | $1/16$ | $16$ | 20 (not converged) | $2.11 \times 10^{-4}$ | $5.62 \times 10^{-5}$ | $0.0275$ | $9.45 \times 10^{-4}$ | $2.84$ | $0.272$ |
| T26 | $3$ | $100$ | $1/32$ | $32$ | 4 | $2.31 \times 10^{-6}$ | $3.89 \times 10^{-6}$ | $6.57 \times 10^{-4}$ | $9.51 \times 10^{-5}$ | $0.174$ | $0.0682$ |
| T26 | $3$ | $100$ | $1/64$ | $64$ | 3 | $1.56 \times 10^{-7}$ | $2.55 \times 10^{-7}$ | $8.97 \times 10^{-5}$ | $1.00 \times 10^{-5}$ | $0.0457$ | $0.0171$ |
| T26 | $3$ | $100$ | $1/128$ | $128$ | 3 | $6.83 \times 10^{-9}$ | $1.64 \times 10^{-8}$ | $7.80 \times 10^{-6}$ | $1.13 \times 10^{-6}$ | $9.85 \times 10^{-3}$ | $4.27 \times 10^{-3}$ |
| T26 | $4$ | $100$ | $1/8$ | $8$ | 4 | $2.20 \times 10^{-5}$ | $5.21 \times 10^{-6}$ | $2.14 \times 10^{-3}$ | $7.99 \times 10^{-5}$ | $0.209$ | $0.0123$ |
| T26 | $4$ | $100$ | $1/16$ | $16$ | 20 (not converged) | $8.38 \times 10^{-7}$ | $1.68 \times 10^{-6}$ | $1.71 \times 10^{-4}$ | $3.09 \times 10^{-5}$ | $0.033$ | $6.22 \times 10^{-3}$ |
| T26 | $4$ | $100$ | $1/32$ | $32$ | 3 | $2.31 \times 10^{-8}$ | $6.06 \times 10^{-8}$ | $9.39 \times 10^{-6}$ | $1.79 \times 10^{-6}$ | $3.77 \times 10^{-3}$ | $7.80 \times 10^{-4}$ |
| T26 | $4$ | $100$ | $1/64$ | $64$ | 2 | $6.90 \times 10^{-10}$ | $2.04 \times 10^{-9}$ | $4.29 \times 10^{-7}$ | $1.06 \times 10^{-7}$ | $4.11 \times 10^{-4}$ | $9.72 \times 10^{-5}$ |
| T26 | $4$ | $100$ | $1/128$ | $128$ | 1 | $2.29 \times 10^{-9}$ | $6.47 \times 10^{-11}$ | $2.63 \times 10^{-8}$ | $6.52 \times 10^{-9}$ | $4.79 \times 10^{-5}$ | $1.22 \times 10^{-5}$ |
| T26 | $2$ | $1000$ | $1/8$ | $8$ | 20 (not converged) | $7.10 \times 10^{-3}$ | $3.06 \times 10^{-3}$ | $0.379$ | $0.0769$ | $18.6$ | $7.88$ |
| T26 | $2$ | $1000$ | $1/16$ | $16$ | 5 | $9.92 \times 10^{-4}$ | $1.62 \times 10^{-3}$ | $0.084$ | $0.0474$ | $9.23$ | $6.33$ |
| T26 | $2$ | $1000$ | $1/32$ | $32$ | 6 | $2.20 \times 10^{-4}$ | $1.96 \times 10^{-4}$ | $0.0212$ | $0.0113$ | $4.67$ | $3.18$ |
| T26 | $2$ | $1000$ | $1/64$ | $64$ | 12 | $5.31 \times 10^{-5}$ | $2.79 \times 10^{-5}$ | $5.31 \times 10^{-3}$ | $2.77 \times 10^{-3}$ | $2.34$ | $1.59$ |
| T26b | $2$ | $100$ | $1/8$ | $16$ | 20 (not converged) | $63.7$ | $3.30 \times 10^{-3}$ | $383$ | $0.135$ | $5.11 \times 10^{3}$ | $9.73$ |
| T26b | $2$ | $100$ | $1/16$ | $32$ | 20 (not converged) | $24.9$ | $1.03 \times 10^{-3}$ | $230$ | $0.035$ | $6.17 \times 10^{3}$ | $4.9$ |
| T26b | $2$ | $100$ | $1/32$ | $64$ | 20 (not converged) | $4.71$ | $1.66 \times 10^{-4}$ | $68.8$ | $0.0101$ | $3.79 \times 10^{3}$ | $2.41$ |
| T26b | $3$ | $100$ | $1/8$ | $16$ | 5 | $3.02 \times 10^{-4}$ | $9.40 \times 10^{-4}$ | $0.0211$ | $4.91 \times 10^{-3}$ | $1.28$ | $0.873$ |
| T26b | $3$ | $100$ | $1/16$ | $32$ | 20 (not converged) | $1.93 \times 10^{-4}$ | $7.85 \times 10^{-5}$ | $0.0197$ | $5.82 \times 10^{-4}$ | $2$ | $0.224$ |
| T26b | $3$ | $100$ | $1/32$ | $64$ | 4 | $1.23 \times 10^{-6}$ | $4.63 \times 10^{-6}$ | $3.51 \times 10^{-4}$ | $5.66 \times 10^{-5}$ | $0.0895$ | $0.0489$ |
| T26b | $3$ | $100$ | $1/64$ | $128$ | 3 | $4.27 \times 10^{-8}$ | $2.99 \times 10^{-7}$ | $2.50 \times 10^{-5}$ | $6.51 \times 10^{-6}$ | $0.0173$ | $0.0116$ |

So the scheme has a discrete solution next to the exact one, and Newton's method finds it from the interpolant on T26 at $k = 3$ from $h = 1/32$ on and at $k = 4$ at every $h$ but $1/16$, where its $20$ steps end near it unconverged, and on T26b at $k = 3$ at every $h$ but $1/16$ (on the curved cells at every $h$, Finding 5); at $k = 2$ it does not at $\sigma = 100$ on either domain, nor on T26b's curved cells, and on T26 does with $\sigma = 1000$ from $h = 1/16$ on.
At $k = 4$, $h = 1/128$ the run stops after one step, the step being below the tolerance ($10^{-10}$ relative to $\max \lvert u \rvert \approx 64$) though the iterate's $L^2$ error is $35$ times the published one.
From the Poisson start $\sigma = 1000$ does not help (rows `sigma=1000`: the first stage converges at $h = 1/8$ and $1/16$, the later ones do not, and at $h = 1/32$ none does), so the start matters as well as the penalty.
Where it converges, the discrete solution's errors are of the papers' size: at $k = 2$ and $\sigma = 1000$, from $h = 1/16$ to $1/64$, the three rows that converge, its errors are $0.61$ to $1.90$ times the published $L^2$, $1.77$ to $1.92$ times the $H^1$ and $1.46$ to $1.47$ times the $H^2$ errors, but its least-squares $L^2$ order over those $h$ is $2.11$, against the published $2.93$ and the interpolant's $2.99$ (with the row at $h = 1/8$, which stops unconverged at the cap of $20$ steps, ours and the published orders both come out at $2.34$, an agreement that rests on an unconverged iterate); at $k = 3$ and $4$, from $h = 1/32$ to $1/64$ ($1/128$ at $k = 3$), the $L^2$ errors are $0.34$ to $0.61$ times the published ones and the $H^1$ and $H^2$ errors $2.3$ to $9.0$ times, where the interpolant's are already $2.1$ to $5.1$ times (Finding 3).
Why Newton's method fails at $k = 2$ and $\sigma = 100$ even from the interpolant is open: T26's Hessian has eigenvalues up to about $400$, at $(1, 1)$, four times $\sigma$, which suggests a penalty too weak for the linearised operator to be coercive, but $k = 3$ and $4$ converge at the same $\sigma$, where an inverse inequality would ask for more.
On the disk a degenerate $f$ is not needed for the failure: on exp2disk, T26b's $u$ with $x_1^2 / 2$ for $x_1^6 / 6$, whose $f$ is at least $400 e^{-2}$ on the closed disk, $k = 2$ does not converge from the interpolant either, on straight or curved cells, while $k = 3$ does (Finding 5); its Hessian's eigenvalues reach $111$ there, above $\sigma$, as T26b's reach $159$ (`diagnostic-hessian-eigenvalues`, Finding 5).

## Finding 3: our meshes are coarser than the papers' at the same $h$

The papers' meshes are COMSOL's, unstructured; the 3D paper prints their sizes (Table 2): $943$ tetrahedra at $h = 1/4$ and $139{,}588$ at $h = 1/20$, where our $n$ cells per side split into $6 n^3$ tetrahedra give $384$ and $48{,}000$.
The rows with `start` `interpolant` measure the interpolant of the exact solution on our mesh in the papers' norms:

| Problem | $k$ | $h$ | $n$ | $L^2$ | published | $H^1$ | published | $H^2$ | published |
|---|---|---|---|---|---|---|---|---|---|
| T26 | $2$ | $1/8$ | $8$ | $6.04 \times 10^{-3}$ | $3.06 \times 10^{-3}$ | $0.321$ | $0.0769$ | $18.2$ | $7.88$ |
| T26 | $2$ | $1/16$ | $16$ | $7.77 \times 10^{-4}$ | $1.62 \times 10^{-3}$ | $0.0823$ | $0.0474$ | $9.29$ | $6.33$ |
| T26 | $2$ | $1/32$ | $32$ | $9.78 \times 10^{-5}$ | $1.96 \times 10^{-4}$ | $0.0207$ | $0.0113$ | $4.67$ | $3.18$ |
| T26 | $2$ | $1/64$ | $64$ | $1.22 \times 10^{-5}$ | $2.79 \times 10^{-5}$ | $5.19 \times 10^{-3}$ | $2.77 \times 10^{-3}$ | $2.34$ | $1.59$ |
| T26 | $2$ | $1/128$ | $128$ | $1.53 \times 10^{-6}$ | $7.07 \times 10^{-6}$ | $1.30 \times 10^{-3}$ | $6.88 \times 10^{-4}$ | $1.17$ | $0.797$ |
| T26 | $2$ | $1/256$ | $256$ | $1.91 \times 10^{-7}$ | $2.03 \times 10^{-6}$ | $3.25 \times 10^{-4}$ | $1.72 \times 10^{-4}$ | $0.585$ | $0.399$ |
| T26 | $3$ | $1/8$ | $8$ | $2.75 \times 10^{-4}$ | $1.47 \times 10^{-4}$ | $0.0224$ | $1.87 \times 10^{-3}$ | $2.18$ | $0.427$ |
| T26 | $3$ | $1/16$ | $16$ | $1.79 \times 10^{-5}$ | $5.62 \times 10^{-5}$ | $2.91 \times 10^{-3}$ | $9.45 \times 10^{-4}$ | $0.566$ | $0.272$ |
| T26 | $3$ | $1/32$ | $32$ | $1.13 \times 10^{-6}$ | $3.89 \times 10^{-6}$ | $3.68 \times 10^{-4}$ | $9.51 \times 10^{-5}$ | $0.143$ | $0.0682$ |
| T26 | $3$ | $1/64$ | $64$ | $7.09 \times 10^{-8}$ | $2.55 \times 10^{-7}$ | $4.61 \times 10^{-5}$ | $1.00 \times 10^{-5}$ | $0.0358$ | $0.0171$ |
| T26 | $3$ | $1/128$ | $128$ | $4.43 \times 10^{-9}$ | $1.64 \times 10^{-8}$ | $5.77 \times 10^{-6}$ | $1.13 \times 10^{-6}$ | $8.97 \times 10^{-3}$ | $4.27 \times 10^{-3}$ |
| T26 | $3$ | $1/256$ | $256$ | $2.77 \times 10^{-10}$ | $1.08 \times 10^{-9}$ | $7.21 \times 10^{-7}$ | $1.35 \times 10^{-7}$ | $2.24 \times 10^{-3}$ | $1.07 \times 10^{-3}$ |
| T26 | $4$ | $1/8$ | $8$ | $1.27 \times 10^{-5}$ | $5.21 \times 10^{-6}$ | $1.42 \times 10^{-3}$ | $7.99 \times 10^{-5}$ | $0.208$ | $0.0123$ |
| T26 | $4$ | $1/16$ | $16$ | $4.21 \times 10^{-7}$ | $1.68 \times 10^{-6}$ | $9.39 \times 10^{-5}$ | $3.09 \times 10^{-5}$ | $0.0275$ | $6.22 \times 10^{-3}$ |
| T26 | $4$ | $1/32$ | $32$ | $1.34 \times 10^{-8}$ | $6.06 \times 10^{-8}$ | $5.96 \times 10^{-6}$ | $1.79 \times 10^{-6}$ | $3.49 \times 10^{-3}$ | $7.80 \times 10^{-4}$ |
| T26 | $4$ | $1/64$ | $64$ | $4.19 \times 10^{-10}$ | $2.04 \times 10^{-9}$ | $3.74 \times 10^{-7}$ | $1.06 \times 10^{-7}$ | $4.38 \times 10^{-4}$ | $9.72 \times 10^{-5}$ |
| T26 | $4$ | $1/128$ | $128$ | $1.31 \times 10^{-11}$ | $6.47 \times 10^{-11}$ | $2.34 \times 10^{-8}$ | $6.52 \times 10^{-9}$ | $5.48 \times 10^{-5}$ | $1.22 \times 10^{-5}$ |
| T26b | $2$ | $1/8$ | $16$ | $3.20 \times 10^{-3}$ | $3.30 \times 10^{-3}$ | $0.175$ | $0.135$ | $10.4$ | $9.73$ |
| T26b | $2$ | $1/16$ | $32$ | $4.13 \times 10^{-4}$ | $1.03 \times 10^{-3}$ | $0.0452$ | $0.035$ | $5.35$ | $4.9$ |
| T26b | $2$ | $1/32$ | $64$ | $5.20 \times 10^{-5}$ | $1.66 \times 10^{-4}$ | $0.0114$ | $0.0101$ | $2.7$ | $2.41$ |
| T26b | $2$ | $1/64$ | $128$ | $6.52 \times 10^{-6}$ | $3.06 \times 10^{-5}$ | $2.85 \times 10^{-3}$ | $1.89 \times 10^{-3}$ | $1.35$ | $1.12$ |
| T26b | $2$ | $1/128$ | $256$ | $8.15 \times 10^{-7}$ | $1.11 \times 10^{-5}$ | $7.13 \times 10^{-4}$ | $4.66 \times 10^{-4}$ | $0.675$ | $0.554$ |
| T26b | $3$ | $1/8$ | $16$ | $1.32 \times 10^{-4}$ | $9.40 \times 10^{-4}$ | $0.011$ | $4.91 \times 10^{-3}$ | $1.08$ | $0.873$ |
| T26b | $3$ | $1/16$ | $32$ | $8.62 \times 10^{-6}$ | $7.85 \times 10^{-5}$ | $1.43 \times 10^{-3}$ | $5.82 \times 10^{-4}$ | $0.282$ | $0.224$ |
| T26b | $3$ | $1/32$ | $64$ | $5.45 \times 10^{-7}$ | $4.63 \times 10^{-6}$ | $1.81 \times 10^{-4}$ | $5.66 \times 10^{-5}$ | $0.0714$ | $0.0489$ |
| T26b | $3$ | $1/64$ | $128$ | $3.42 \times 10^{-8}$ | $2.99 \times 10^{-7}$ | $2.27 \times 10^{-5}$ | $6.51 \times 10^{-6}$ | $0.0179$ | $0.0116$ |
| T26b | $3$ | $1/128$ | $256$ | $2.14 \times 10^{-9}$ | $1.89 \times 10^{-8}$ | $2.84 \times 10^{-6}$ | $7.91 \times 10^{-7}$ | $4.48 \times 10^{-3}$ | $2.84 \times 10^{-3}$ |
| T3 | $2$ | $1/8$ | $8$ | $7.75 \times 10^{-5}$ | $2.96 \times 10^{-5}$ | $4.03 \times 10^{-3}$ | $2.61 \times 10^{-3}$ | $0.321$ | $0.252$ |
| T3 | $2$ | $1/16$ | $16$ | $1.39 \times 10^{-5}$ | $6.33 \times 10^{-6}$ | $1.44 \times 10^{-3}$ | $9.46 \times 10^{-4}$ | $0.228$ | $0.179$ |
| T3 | $2$ | $1/32$ | $32$ | $2.46 \times 10^{-6}$ | $1.48 \times 10^{-6}$ | $5.14 \times 10^{-4}$ | $3.44 \times 10^{-4}$ | $0.162$ | $0.127$ |
| T3 | $2$ | $1/64$ | $64$ | $4.37 \times 10^{-7}$ | $3.73 \times 10^{-7}$ | $1.82 \times 10^{-4}$ | $1.26 \times 10^{-4}$ | $0.115$ | $0.0903$ |
| T3 | $2$ | $1/128$ | $128$ | $7.73 \times 10^{-8}$ | $9.74 \times 10^{-8}$ | $6.46 \times 10^{-5}$ | $4.66 \times 10^{-5}$ | $0.0812$ | $0.0641$ |
| T9 | $2$ | $1/4$ | $4$ | $1.70 \times 10^{-3}$ | $3.60 \times 10^{-4}$ | $0.0483$ | $0.0132$ | $1.06$ | $0.456$ |
| T9 | $2$ | $1/8$ | $8$ | $2.16 \times 10^{-4}$ | $4.05 \times 10^{-5}$ | $0.0123$ | $3.23 \times 10^{-3}$ | $0.535$ | $0.224$ |
| T9 | $2$ | $1/12$ | $12$ | $6.41 \times 10^{-5}$ | $1.06 \times 10^{-5}$ | $5.47 \times 10^{-3}$ | $1.29 \times 10^{-3}$ | $0.357$ | $0.143$ |
| T9 | $2$ | $1/16$ | $16$ | $2.71 \times 10^{-5}$ | $4.88 \times 10^{-6}$ | $3.08 \times 10^{-3}$ | $7.26 \times 10^{-4}$ | $0.268$ | $0.107$ |
| T9 | $2$ | $1/20$ | $20$ | $1.39 \times 10^{-5}$ | $2.67 \times 10^{-6}$ | $1.97 \times 10^{-3}$ | $4.50 \times 10^{-4}$ | $0.215$ | $0.0844$ |
| T28 | $2$ | $1/2$ | $2$ | $7.81 \times 10^{-4}$ | $1.73 \times 10^{-4}$ | $9.72 \times 10^{-3}$ | $3.55 \times 10^{-3}$ | $0.158$ | $0.0882$ |
| T28 | $2$ | $1/4$ | $4$ | $1.17 \times 10^{-4}$ | $4.68 \times 10^{-5}$ | $3.03 \times 10^{-3}$ | $1.59 \times 10^{-3}$ | $0.0952$ | $0.0601$ |
| T28 | $2$ | $1/8$ | $8$ | $1.67 \times 10^{-5}$ | $5.66 \times 10^{-6}$ | $8.85 \times 10^{-4}$ | $3.80 \times 10^{-4}$ | $0.0545$ | $0.0304$ |
| T28 | $2$ | $1/12$ | $12$ | $5.28 \times 10^{-6}$ | $2.32 \times 10^{-6}$ | $4.23 \times 10^{-4}$ | $1.84 \times 10^{-4}$ | $0.0388$ | $0.0221$ |
| T28 | $2$ | $1/16$ | $16$ | $2.32 \times 10^{-6}$ | $1.15 \times 10^{-6}$ | $2.49 \times 10^{-4}$ | $1.04 \times 10^{-4}$ | $0.0303$ | $0.0167$ |
| T28 | $2$ | $1/20$ | $20$ | $1.22 \times 10^{-6}$ | $7.12 \times 10^{-7}$ | $1.65 \times 10^{-4}$ | $6.63 \times 10^{-5}$ | $0.025$ | $0.0132$ |

On our meshes the interpolant alone has larger $H^1$ and $H^2$ errors than the papers' discrete solutions at every $h$ and degree of every table, and in 3D larger $L^2$ errors too; on T26b's curved cells its errors are $1.01$ to $1.18$ times those above (Finding 5).
Where our Newton's method converges, our discrete solution's $H^1$ and $H^2$ errors are $0.87$ to $1.94$ times the interpolant's, and within $2$% of them on T28, on T26 at $k = 2$ and in the $H^2$ norm on T3 up to $h = 1/64$; its $L^2$ errors are $0.73$ to $2.3$ times the interpolant's, but for T26 at $k = 2$, $\sigma = 1000$ and $h = 1/64$ ($4.3$: over the converged rows, $h = 1/16$ to $1/64$, the interpolant's $L^2$ order is $2.99$ and the scheme's $2.11$, Finding 2) and at $k = 4$, $h = 1/128$ ($175$, the run of one step in Finding 2).
So where Newton's method converges, the gaps to the papers measure mostly the mesh, not the scheme: on T28, on T9 at $h = 1/4$, and on T3 up to $h = 1/32$; a mesh with the papers' cell counts is not something `domain_mesh` makes.

## Finding 4: the survey's T26 has $x_2^2$ for the paper's $x_2$

The research survey writes Example 1 as $u = 20 \exp(x_1^6 / 6 + x_2^2)$; the 2D paper prints $u = 20 \exp(x_1^6 / 6 + x_2)$ (p. 1992, checked on the rendered page).
It prints no $f$ for Example 1: the $f = 2000 x_1^4 \exp(x_1^6 / 3 + 2 x_2)$ of the catalogue and of `sources.md` is $\det D^2 u$ derived from the printed $u$, so it cannot confirm the exponent by itself, and the exponent rests on the printed $u$ alone.
The catalogue follows the paper; the survey's entry needs the correction, which is JC's to make in the research repository.

## Finding 5: the polygon adds no geometric error to T26b, and the curved cells change it little

On the disk the 2D paper writes: "Our finite element space is constructed such that on curved elements, we use polynomial functions of degree $\le k$ in the curvilinear coordinates for $T$, which in this case, are isoparametric/subparametric finite elements" (Section 4.2, p. 1993, read in the text layer of the Zotero PDF).
It calls its curved elements isoparametric/subparametric and does not state the degree of their maps.
Its definition of the space in Section 2 (p. 1984) does not either: "If $T \in \mathcal{T}_h$ has one curved edge, then $v|_T$ is a polynomial of degree $\le k$ in the curvilinear coordinates of $T$ that correspond to the rectilinear coordinates on the reference triangle (Example 2, p. 1216 of [4])", where [4] is C. Bernardi, Optimal finite element interpolation on curved domains, SIAM J. Numer. Anal. 26(5), 1989, which is not in the Zotero storage and which we have not read.
Our straight cells cover the inscribed polygon and read $g$ on its edges; with `curved=True` (#157) each boundary cell's outer edge is the parabola through three points of the circle, and the elements of degree $k$ are mapped by the cells' quadratic maps at every $k$ (`docs/methods/c0ip.md`, Curved cells on a disk): isoparametric at $k = 2$, subparametric at $k = 3$.
This finding said before that the polygon adds an $O(h^2)$ geometric error to T26b, below the $L^2$ errors of $k = 2$ at the printed $h$ but not those of $k = 3$.
That holds only where $g$ is not the solution continued inside, and T26b's $f$ and $g$ are those of its exact $u = 20 \exp(x_1^6 / 6 + x_2)$, defined past the circle: on the polygon $u$ solves the problem the straight cells discretise, so there is no geometric error to remove, and the straight cells' discrete solutions, which read $g$ on the polygon, show no floor at $h^2$: from the interpolant of the exact solution at $k = 3$ their $L^2$ errors are $3.02 \times 10^{-4}$, $1.23 \times 10^{-6}$ and $4.27 \times 10^{-8}$ at $h = 1/8$, $1/32$ and $1/64$ (rows `exact`, Finding 2), of order $4.8$ over the last halving.

Rerun on the curved cells (rows `curved`), T26b changes little:

- From the Poisson start Newton's method converges in no row, $k = 2$ at $h = 1/8$ to $1/32$ and $k = 3$ at $1/8$ and $1/16$, as on the straight cells, so 2D Table 2 stays a mismatch.
- The interpolant's errors are $1.01$ to $1.18$ times those on the straight cells in $L^2$, $H^1$ and $H^2$, the ratio falling with $h$ to $1.01$ to $1.02$ at $h = 1/128$.
- From the interpolant of the exact solution at $\varepsilon = 0$ (rows `exact`), $k = 2$ converges at no $h$, as on the straight cells; $k = 3$ converges at every $h$, in $7$, $6$, $18$ and $5$ steps at $h = 1/8$ to $1/64$, where on the straight cells it does not at $h = 1/16$.
  At the three $h$ where both converge, the curved cells' errors are $1.69$ to $2.43$ times the straight cells' in $L^2$, $1.65$ to $2.43$ in $H^1$ and $1.42$ to $2.01$ in $H^2$, and against the paper $0.29$ to $0.64$ times its $L^2$ errors, $7.1$ to $15$ times its $H^1$ and $2.1$ to $3.7$ times its $H^2$ errors, at the four $h$.

On T26b at $k = 3$ the curved cells' discrete solution is further from the interpolant than the straight cells' ($2.4$ to $5.2$ times its $L^2$ error, against $1.25$ to $2.29$ on the straight cells), and what in the curved path makes it so is open.
It is not the quadrature: with the orders of the cell and facet rules raised by $6$, the errors at $h = 1/8$ and $1/16$ change by less than $10^{-6}$ of themselves (`diagnostic-quadrature-k=3-n=16-curved-boost=6` and `-n=32-`, in `maesolvers-c0ip-T26b`).
Nor is it the curved cells in general: on $u = \exp(\lvert x \rvert^2 / 2)$ on the unit disk, whose data are also its solution continued, Newton's method from the interpolant converges in $3$ steps on both meshes at $k = 2$ and $3$ and $n = 16$ to $64$, and the curved cells' errors are $1.02$ to $1.25$ times the straight cells' in $L^2$, $H^1$ and $H^2$, the ratio falling with $h$, both within $0.92$ to $1.56$ times their interpolants' in $L^2$ (`diagnostic-expdisk-k=<k>-n=<n>`, with `-curved`, in `maesolvers-c0ip-expdisk`; script and log `w5-c0ip-curved-diagnostic.py` and `.log` in the logs dir, run at 23f9422).

Nor is it T26b's degenerate $f$, which vanishes on $x_1 = 0$, where the expdisk control's does not (#193).
The control exp2disk, $u = 20 \exp(x_1^2 / 2 + x_2)$ on the unit disk, is T26b's $u$ with only the profile in $x_1$ changed: with $\varphi = x_1^2 / 2 + x_2$, $D^2 u = u (D^2 \varphi + \nabla \varphi \nabla \varphi^T)$ and $\det (D^2 \varphi + \nabla \varphi \nabla \varphi^T) = 1$, so $f = u^2 = 400 \exp(x_1^2 + 2 x_2) \ge 400 e^{-2} \approx 54$ on the closed disk.
It is not radial, it is convex, and it is entire, so its data are its solution continued past the circle, as T26b's; it lives in the diagnostic script alone, with no catalogue entry and no T id.
`FEC0IP` from the interpolant of the exact solution at $\varepsilon = 0$ (as the rows `exact`), at $\sigma = 100$, on both meshes, with the interpolant's $L^2$ error and the ratio of the discrete solution's to it beside:

| $k$ | $h$ | $n$ | mesh | steps | $L^2$ | $H^1$ | $H^2$ | interpolant's $L^2$ | ratio |
|---|---|---|---|---|---|---|---|---|---|
| $2$ | $1/8$ | $16$ | straight | 20 (not converged) | $37.2$ | $170$ | $1.84 \times 10^{3}$ | $1.83 \times 10^{-3}$ | |
| $2$ | $1/8$ | $16$ | curved | 20 (not converged) | $48.4$ | $427$ | $6.34 \times 10^{3}$ | $2.13 \times 10^{-3}$ | |
| $2$ | $1/16$ | $32$ | straight | 20 (not converged) | $36.3$ | $335$ | $9.86 \times 10^{3}$ | $2.30 \times 10^{-4}$ | |
| $2$ | $1/16$ | $32$ | curved | 20 (not converged) | $348$ | $1.43 \times 10^{3}$ | $3.90 \times 10^{4}$ | $2.50 \times 10^{-4}$ | |
| $2$ | $1/32$ | $64$ | straight | 20 (not converged) | $16.6$ | $116$ | $7.35 \times 10^{3}$ | $2.88 \times 10^{-5}$ | |
| $2$ | $1/32$ | $64$ | curved | 20 (not converged) | $1.00$ | $21.5$ | $1.71 \times 10^{3}$ | $3.01 \times 10^{-5}$ | |
| $3$ | $1/8$ | $16$ | straight | 5 | $4.79 \times 10^{-5}$ | $3.24 \times 10^{-3}$ | $0.223$ | $3.16 \times 10^{-5}$ | $1.52$ |
| $3$ | $1/8$ | $16$ | curved | 7 | $1.01 \times 10^{-4}$ | $7.08 \times 10^{-3}$ | $0.385$ | $3.96 \times 10^{-5}$ | $2.54$ |
| $3$ | $1/16$ | $32$ | straight | 3 | $2.59 \times 10^{-6}$ | $3.65 \times 10^{-4}$ | $0.0547$ | $1.99 \times 10^{-6}$ | $1.30$ |
| $3$ | $1/16$ | $32$ | curved | 7 | $1.38 \times 10^{-5}$ | $2.05 \times 10^{-3}$ | $0.220$ | $2.27 \times 10^{-6}$ | $6.09$ |
| $3$ | $1/32$ | $64$ | straight | 3 | $1.58 \times 10^{-7}$ | $4.69 \times 10^{-5}$ | $0.0143$ | $1.25 \times 10^{-7}$ | $1.27$ |
| $3$ | $1/32$ | $64$ | curved | 3 | $2.63 \times 10^{-7}$ | $7.90 \times 10^{-5}$ | $0.0199$ | $1.34 \times 10^{-7}$ | $1.96$ |

- At $k = 3$ the straight cells' discrete solution is $1.27$ to $1.52$ times the interpolant's $L^2$ error and the curved cells' $1.96$ to $6.09$ times, outside the straight cells' range at every $n$, as on T26b, whose curved cells give $3.29$, $3.54$ and $5.17$ at the same $n$ against $2.29$ and $2.25$ on the straight cells at $n = 16$ and $64$ (`c0ip.csv`).
- The curved cells' errors are $1.67$ to $5.33$ times the straight cells' in $L^2$, $1.68$ to $5.61$ in $H^1$ and $1.39$ to $4.01$ in $H^2$, largest at $n = 32$, where Newton's method takes $7$ steps against $3$; the interpolants' are $1.08$ to $1.29$ times.
  The curved cells' $L^2$ errors fall at orders $2.86$ and $5.72$ over the two halvings, the straight cells' at $4.21$ and $4.04$, the interpolants' at $3.99$ to $4.12$ on both.
- At $k = 2$ Newton's method does not converge from the interpolant on either mesh at any $n$, as on T26b (Finding 2): its $20$ steps end with $L^2$ errors of $1.00$ to $348$.
  These are errors of an unconverged iterate, whose digits rounding decides, so the $k = 2$ rows are not to be compared with each other: with $f$ written as $u^2$, which differs from $400 \exp(x_1^2 + 2 x_2)$ by at most $6.4 \times 10^{-16}$ of $f$ at $10^5$ points of the closed disk, the $L^2$ error at $n = 16$ on the straight cells moves from $37.2$ to $25.8$ (MLflow runs `diagnostic-exp2disk-k=2-n=16-f=400exp` and `-f=u2` in `maesolvers-c0ip-exp2disk`, at 47cd14f with one BLAS thread; script and log `w5-pr197-k2-rounding.py` and `.log` in the logs dir).

So the gap at $k = 3$ is the curved path's on exp2disk's data, which are not radial, as it is on T26b's; it is not T26b's degenerate $f$.
The two controls differ in size as well as in symmetry: exp2disk's Hessian has eigenvalues up to $111$ on the closed disk, near T26b's $159$, against expdisk's $3.30$ (the closed forms on a polar grid of the disk, MLflow runs `diagnostic-hessian-eigenvalues` in `maesolvers-c0ip-exp2disk`, `-expdisk` and `-T26b`, at 0f8ee44; script and log `w5-issue-193-hessian-eigenvalues.py` and `.log` in the logs dir), so whether the curved path errs on data that are not radial or on data of that size is open.
The rows are the MLflow runs `diagnostic-exp2disk-k=<k>-n=<n>`, with `-curved`, in `maesolvers-c0ip-exp2disk`, at 1fbc687 with one BLAS thread; script and log `w5-issue-193-exp2disk-diagnostic.py` and `.log` in the logs dir, the ratios and orders from that log by `w5-issue-193-exp2disk-analyse.py` and `.log`.

Where $g$ is not the solution continued the polygon does err, and the curved cells remove it.
T8's $g = 0$ on the circle is not its solution $(\lvert x \rvert^2 - 1) / 2$ continued, which is negative on the polygon's edges; the table `diagnostic-t8` (not a paper's) runs `FEC0IP` on it on both meshes, and every row converges:

| $k$ | $h$ | $n$ | $L^2$, straight | curved | $H^1$, straight | curved | $H^2$, straight | curved |
|---|---|---|---|---|---|---|---|---|
| $2$ | $1/4$ | $8$ | $7.51 \times 10^{-3}$ | $1.00 \times 10^{-4}$ | $0.0464$ | $3.64 \times 10^{-3}$ | $0.742$ | $0.116$ |
| $2$ | $1/8$ | $16$ | $1.77 \times 10^{-3}$ | $9.35 \times 10^{-6}$ | $0.0166$ | $6.54 \times 10^{-4}$ | $0.528$ | $0.0425$ |
| $2$ | $1/16$ | $32$ | $4.27 \times 10^{-4}$ | $8.47 \times 10^{-7}$ | $5.88 \times 10^{-3}$ | $1.17 \times 10^{-4}$ | $0.375$ | $0.0153$ |
| $2$ | $1/32$ | $64$ | $1.05 \times 10^{-4}$ | $7.57 \times 10^{-8}$ | $2.08 \times 10^{-3}$ | $2.07 \times 10^{-5}$ | $0.265$ | $5.46 \times 10^{-3}$ |
| $3$ | $1/4$ | $8$ | $6.24 \times 10^{-3}$ | $8.77 \times 10^{-6}$ | $0.0441$ | $9.02 \times 10^{-5}$ | $0.903$ | $4.63 \times 10^{-3}$ |
| $3$ | $1/8$ | $16$ | $1.48 \times 10^{-3}$ | $5.46 \times 10^{-7}$ | $0.0158$ | $8.06 \times 10^{-6}$ | $0.636$ | $8.37 \times 10^{-4}$ |
| $3$ | $1/16$ | $32$ | $3.58 \times 10^{-4}$ | $3.40 \times 10^{-8}$ | $5.60 \times 10^{-3}$ | $7.16 \times 10^{-7}$ | $0.449$ | $1.50 \times 10^{-4}$ |
| $3$ | $1/32$ | $64$ | $8.79 \times 10^{-5}$ | $2.12 \times 10^{-9}$ | $1.98 \times 10^{-3}$ | $6.35 \times 10^{-8}$ | $0.317$ | $2.66 \times 10^{-5}$ |

On the straight cells the least-squares orders are $2.05$ in $L^2$, $1.49$ in $H^1$ and $0.49$ and $0.50$ in $H^2$ at both degrees, so $k = 3$ does no better than $k = 2$; on the curved cells they are $3.46$, $2.49$ and $1.47$ at $k = 2$ and $4.00$, $3.49$ and $2.48$ at $k = 3$.
So the polygon's geometric error is of order $h^2$ in $L^2$ where $g$ is not the solution continued, and caps every degree there; the curved cells remove it; T26b, the paper's disk problem, is not such a problem, and its mismatch is Newton's method's (Finding 2), not the boundary's.

## Finding 6: the order of the sparse factorisation decides the cost

A first set of runs, at commits 6ca6501 to 45a2069, factored each Newton system with SuperLU in the minimum degree order of $A^T + A$, which suits the symmetric pattern of the $C^0$ interior penalty matrices but not SuperLU's partial pivoting.
On the Jacobian of T2 at $n = 64$ (`c0ip-lu-orderings.log` in the logs dir, with its script) that order took $48.0$ s and $4.24 \times 10^7$ nonzeros in the factors, against $2.6$ s and $7.0 \times 10^6$ for SciPy's default, COLAMD, which `MomentNewton` uses since b0bf668.
At $n = 361$ the comparison rows, run with COLAMD at b0bf668, took $235$ s (T8, $394{,}219$ unknowns on the disk) to $307$ s (T1, $522{,}729$ unknowns on the square) per Newton step, a row's time over its steps (`comparison.csv`, and Finding 17 of `comparison.md`).
An earlier timing of one step on T2 at $n = 361$, $406$ s (`c0ip-time-t2-n361.log`), recorded neither its commit nor the ordering of its factorisation, and its script `c0ip-time-t2.py` was changed after it ran, so it is not used.
The two sets agree: the $104$ rows both finished are $43$ that measure the interpolant and solve nothing and $61$ solves, which all converged or failed alike, and the $22$ that converged agree in the three norms to a relative $4.0 \times 10^{-9}$ (`w4-c0ip-moment-mmd-recount.log` in the logs dir, with its script).
The old CSVs and logs are kept on a100server (`c0ip-mmd-ordering/` in the data and logs dirs), and their MLflow runs are in the same experiments, told apart by their commit tags.

### The solve of #159: GMRES on factors without pivoting

#159 asked for an iterative solve of the Newton systems, SciPy only, for example a Krylov method with an incomplete LU preconditioner, the direct solve staying the default bit for bit.
`C0IP(newton_solver="gmres-lu")` is what the measurements below chose: SuperLU's factors in the minimum degree order of $A^T + A$ with the diagonal as the pivot wherever it is nonzero (`diag_pivot_thresh=0`), the order that partial pivoting spoiled above, as the preconditioner of GMRES, which makes up for what the factors lose without pivoting ([`docs/methods/c0ip.md`](../docs/methods/c0ip.md), The linear solve of a Newton step).
SciPy's incomplete LU, which drops entries below a tolerance, did not pay at the settings measured below.
At drop tolerance $10^{-6}$ and fill factor $30$ it left GMRES far from the tolerance after $300$ steps, on T2 after a factorisation that took longer than the complete one; on T9 at $n = 20$ drop tolerance $10^{-7}$ with fill factor $100$ brought GMRES to the tolerance, but in as long as the direct solve took; the scratch runs at other settings, listed below, are not receipts.
Every run below is `run_c0ip_newton_solve.py` on a100server, with one BLAS thread, at commit 28d0add of the branch, clean checkout, but the step of T9 at other incomplete LU settings, at 2173b29 (the later commits change tests, documents, docstrings and one comment, and 2173b29 lets the script take other incomplete LU settings), one MLflow run per solve in `maesolvers-c0ip-<problem>`, and one log `w5-c0ip-krylov-<name>.log` in the logs dir per command; the load is the server's 1-minute load average at the start and the end of the solve.
An A/B digest of the default path at main (370a5ed) and at 28d0add, of `FEC0IP` solves through `Result.info` and the node values and Hessians, and of their Newton steps one at a time, on T1, T3, T26, T8 on straight and curved cells, T9, T28, T2, P3 on T1, the papers' start and a singular Jacobian, is the same bit for bit (`w5-c0ip-krylov-ab-main.log` and `w5-c0ip-krylov-ab-head.log`, with the script `w5-c0ip-krylov-ab.py`).

One Newton step, the first of `FEC0IP(n=n)`, from the Poisson start at the first $\varepsilon$ of the schedule, the step timed above (`step`, logs `w5-c0ip-krylov-step-<problem>-<n>.log`), its system assembled once and solved by each solve in turn, each run alone on the server; `gmres-ilu` is the incomplete LU of the issue, not offered by `C0IP`: SciPy's `spilu` in the same order without pivoting, drop tolerance $10^{-6}$ and fill factor $30$, under GMRES restarted every $100$ steps, at most $300$:

| Problem | $n$ | unknowns | solve | factorisation | whole solve | GMRES steps | relative residual | difference from direct | load |
|---|---|---|---|---|---|---|---|---|---|
| T2 | $361$ | $522{,}729$ | direct | | $288.9$ s | | $2.5 \times 10^{-13}$ | | $13.6$ to $13.9$ |
| T2 | $361$ | | gmres-lu | $53.9$ s | $56.0$ s | $2$ | $1.3 \times 10^{-13}$ | $5.4 \times 10^{-9}$ | $13.9$ to $13.1$ |
| T2 | $361$ | | gmres-ilu | $89.3$ s | $181.3$ s | $300$ | $3.8 \times 10^{-3}$ | $0.10$ | $13.1$ to $13.5$ |
| T9 | $20$ | $68{,}921$ | direct | | $324.0$ s | | $9.8 \times 10^{-13}$ | | $13.8$ to $13.1$ |
| T9 | $20$ | | gmres-lu | $367.8$ s | $370.0$ s | $1$ | $9.4 \times 10^{-13}$ | $1.2 \times 10^{-10}$ | $13.1$ to $12.5$ |
| T9 | $20$ | | gmres-ilu | $91.7$ s | $126.4$ s | $300$ | $0.66$ | $0.33$ | $12.5$ to $13.6$ |

The difference is the largest of the solutions' difference relative to the direct solution's largest entry; the set-up took $83.8$ s on T2 and $124.2$ s on T9, and the assembly of the step's system $12.3$ s and $24.5$ s.
The direct solve of T2, $288.9$ s, lies within the $235$ s to $307$ s per step of the comparison rows above.
In 2D `gmres-lu` takes a fifth of its time, $56.0$ s against $288.9$ s, nearly all of it the factorisation, and GMRES needs $2$ steps.
The incomplete LU took longer to compute than the complete factors, kept $2.19 \times 10^8$ nonzeros, and left GMRES at a relative residual of $3.8 \times 10^{-3}$ after its $300$ steps, a step $10$% off.
On T9 the incomplete factors kept $1.16 \times 10^8$ nonzeros, $95$% of the cap the fill factor sets, $30$ times the Jacobian's $4.07 \times 10^6$, so the cap cut them short, and GMRES did not get below a relative residual of $0.66$, a step $33$% off; on T2 they kept $56$% of the cap, so there the drop tolerance, not the cap, decided what they lost.
The same step of T9 at $n = 20$ was run again at 2173b29 with a smaller drop tolerance and larger fill factors, the two settings fixed before the run from the scratch runs below: $10^{-7}$ with $60$, which brought GMRES to the tolerance at $n = 12$ and $16$, and with $100$, whose cap lies above the fill of the complete factors in this order (scratch run `w5-c0ip-krylov-x5-t9-20-lummd.log`); one process, log `w5-c0ip-krylov-step-T9-20-ilu.log`, set-up $125.8$ s and assembly $24.8$ s:

| solve | drop tolerance | fill factor | factorisation | whole solve | GMRES steps | relative residual | difference from direct | nonzeros of the factors | load | MLflow run |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | | | | $327.1$ s | | $9.8 \times 10^{-13}$ | | | $12.1$ to $13.5$ | `08f22eed` |
| gmres-ilu | $10^{-7}$ | $60$ | $262.7$ s | $325.1$ s | $300$ | $1.5 \times 10^{-3}$ | $0.14$ | $2.29 \times 10^8$ | $13.5$ to $12.6$ | `8cd792b6` |
| gmres-ilu | $10^{-7}$ | $100$ | $320.8$ s | $323.6$ s | $4$ | $2.2 \times 10^{-12}$ | $1.2 \times 10^{-10}$ | $2.62 \times 10^8$ | $12.6$ to $11.7$ | `bfb98cf1` |

At fill factor $60$ the factors filled $94$% of the cap, and GMRES stopped at a relative residual of $1.5 \times 10^{-3}$, a step $14$% off.
At $100$ they kept $64$% of the cap, so the drop tolerance decided, and GMRES reached the tolerance in $4$ steps; but the factorisation alone took $320.8$ s, and the whole solve $323.6$ s against $327.1$ s for the direct solve of the same process, $1$% less, as much as the direct solve itself moved between the two runs ($324.0$ s and $327.1$ s).
So on T9 at $n = 20$ the incomplete LU at the setting that converges takes as long as the direct solve, and less than `gmres-lu`'s $370.0$ s in the run above; whether it pays on finer 3D meshes is not measured.

Other settings were tried in scratch runs on the same first step, which recorded neither a commit nor an MLflow run and are not receipts (all in the logs dir):

- `w5-c0ip-krylov-x2-t2-128-ilu.log`, `w5-c0ip-krylov-x2-t9-8-ilu.log` and `w5-c0ip-krylov-x2-t9-12-ilu.log` (script `w5-c0ip-krylov-explore2.py`, one GMRES cycle of at most $300$ steps), on T2 at $n = 128$ and T9 at $n = 8$ and $12$, five settings each: the minimum degree order without pivoting at drop tolerance $10^{-4}$ and fill factor $20$, $10^{-5}$ and $20$, and $10^{-6}$ and $30$, and COLAMD with partial pivoting at $10^{-4}$ and $10$, and $10^{-6}$ and $30$.
- With the script `w5-c0ip-krylov-explore3.py` and GMRES as in the table, all in the minimum degree order without pivoting: `w5-c0ip-krylov-x3-t2-256.log` and `w5-c0ip-krylov-x3-t2-361.log`, on T2 at $n = 256$ and $361$, at $10^{-5}$ and $20$ besides $10^{-6}$ and $30$; `w5-c0ip-krylov-x3-t9-12.log` at $10^{-6}$ and $30$, $10^{-6}$ and $40$, and $10^{-7}$ and $60$; `w5-c0ip-krylov-x3-t9-16.log` at $10^{-6}$ and $40$, and $10^{-7}$ and $60$; `w5-c0ip-krylov-x4-t2-128.log` and `w5-c0ip-krylov-x5-t2-361-ilu0.log` at drop tolerance $0$.

In 2D every incomplete LU took longer to compute than the complete factors without pivoting in the same order, the preconditioner of `gmres-lu` (`w5-c0ip-krylov-x4-t2-128.log`, `w5-c0ip-krylov-x4-t2-256.log` and `w5-c0ip-krylov-x5-t2-361-lummd.log`), and drop tolerance $0$ kept as many nonzeros as those factors; at $n = 128$ the incomplete factorisation in COLAMD order with pivoting at $10^{-4}$ and $10$ failed, its factor exactly singular, where the complete one of the same matrix did not.
In the minimum degree order, drop tolerance $10^{-6}$ with fill factor $30$ brought GMRES to the tolerance at $n = 128$ and $256$ sooner than the direct solve, though later than `gmres-lu`; $10^{-5}$ with $20$ did so at $n = 128$, in $68$ steps, and fell short at $n = 256$; $10^{-4}$ with $20$, tried at $n = 128$ only, fell short (`w5-c0ip-krylov-x2-t2-128-ilu.log` and `w5-c0ip-krylov-x3-t2-256.log`, against `w5-c0ip-krylov-x4-t2-128.log` and `w5-c0ip-krylov-x4-t2-256.log`).
At $n = 128$ COLAMD with pivoting at $10^{-6}$ and $30$ converged after a factorisation longer than the direct one; at $n = 361$ neither setting with a nonzero drop tolerance brought GMRES to the tolerance.
In 3D, at $n = 8$ every setting but COLAMD's looser one brought GMRES to the tolerance in a few steps, each factorisation taking as long as the direct one or longer; at $n = 12$ and $16$ the looser settings fell short or took many steps, and the tighter ones ($10^{-6}$ and $40$, and COLAMD's $10^{-6}$ and $30$, at $n = 12$, and $10^{-7}$ and $60$ at both sizes) converged in a few, each after a factorisation that took longer than the direct solve's COLAMD factors (`w5-c0ip-krylov-x2-t9-12-ilu.log`, `w5-c0ip-krylov-x3-t9-12.log` and `w5-c0ip-krylov-x4-t9-12.log` at $n = 12$, `w5-c0ip-krylov-x3-t9-16.log` at $n = 16$).

In 3D `gmres-lu` gains nothing: on T9 at $n = 20$ its factorisation took $367.8$ s against $324.0$ s for the whole direct solve, and GMRES needed $1$ step.
Scratch runs on the Jacobians of T9 at $n = 12$ and $16$ found the two orders filling alike there, and at $n = 16$ COLAMD without pivoting as slow as with it, so the 3D cost looks like the fill of any complete factorisation that SciPy offers (in the logs dir, `w5-c0ip-krylov-x4-t9-12.log` for both orders at $n = 12$, and at $n = 16$ `w5-c0ip-krylov-x3-t9-16.log` for COLAMD with pivoting, `w5-c0ip-krylov-x4-t9-16.log` for the minimum degree order without it and `w5-c0ip-krylov-x5-t9-16-colamd0.log` for COLAMD without it; runs of the script `w5-c0ip-krylov-explore3.py` that recorded neither a commit nor an MLflow run, so they are not receipts).
Other scratch runs took the previous Newton step's complete factors as the preconditioner, along the direct solve's own path, on T1 and T2 at $n = 64$ and T9 at $n = 8$ (`w5-c0ip-krylov-x2-t1-64-lag.log`, `w5-c0ip-krylov-x2-t2-64-lag.log` and `w5-c0ip-krylov-x2-t9-8-lag.log`, script `w5-c0ip-krylov-explore2.py`, not receipts): GMRES took a few steps once Newton's steps were small, ending near the tolerance, more at the first step of a new $\varepsilon$, and mostly its cap of $100$ steps, ending far from the tolerance, in the stages where Newton's method does not converge (T2, and T9 from $\varepsilon = 10^{-3}$).
Reusing factors is the one route in these runs that avoids a factorisation at every step, nearly the whole cost of a step in 3D, but in 3D it was tried only at $n = 8$, and `C0IP` does not offer it.
The $684$ s that this file once gave for a step of T9 at $n = 20$, and with it about $16$ hours for a run of $85$ steps, is the first of five steps timed by `c0ip-time-t9-n20.py` (`c0ip-time-t9-n20.log` in the logs dir), $683.6$ s, each a whole `newton_step`, assembly and solve; the other four took $380.4$ s to $482.0$ s.
That run recorded neither its commit, its BLAS threads nor the load, and by the file times in the logs dir its script was last written while the run was in progress, so the script kept there may not be the one that ran.
Here the assembly and the direct solve of the first step took $24.5$ s and $324.0$ s, $348.5$ s together (MLflow run `9ab4fd13`), less than any of those five, after a set-up of $124.2$ s that included the assembly of the moment matrix, the matrix of $A_h$ that `Discretization.moment` (`src/maesolvers/fem/penalty.py`) assembles once and caches.
In `c0ip-time-t9-n20.py` the first `newton_step` is the first call of `grid.moment()`, at 1fbc687 as at b0bf668 and its parent, which cache the matrix the same way.
The commit b0bf668 is the last change to `src/maesolvers/fem/c0ip.py` before the run of `c0ip-time-t9-n20.py`, reachable through the commits of #141, and was committed at 19:20 (2026-12-05, UTC+8), about ten minutes before the run's first step began at about 19:30, the last write of `c0ip-time-t9-n20.log`, 20:09:47, less the $2373.3$ s of its five steps.
One timing measures that assembly alone: script `w5-issue-195-moment-t9.py` and log `w5-issue-195-moment-t9-n20.log` in the logs dir, MLflow run `7aea6aed` (`diagnostic-moment-step-n=20` in `maesolvers-c0ip-T9`), at 1fbc687, clean checkout, one BLAS thread.
It ran `setup` and `initial_guess` as `c0ip-time-t9-n20.py` does, $9.4$ s and $81.8$ s, then `grid.moment()` alone, $37.5$ s at a load of $44.9$ to $44.5$, then the first `newton_step` with the matrix cached, $371.7$ s at a load of $44.5$ to $47.5$: the direct solve $344.3$ s and the rest of the step $27.4$ s.
It is the same step as the first of `c0ip-time-t9-n20.log`, its measure $0.00919$ and its largest $\lvert u \rvert$ $4.44$, and its set-up and assembly together, $128.6$ s from the unrounded times, lie near the $124.2$ s above.
So the moment assembly accounts for $37.5$ s of the $335.1$ s between that first step, $683.6$ s, and the $348.5$ s above, and the other $297.6$ s are not explained here.
The assembly and the cached step of this timing together, $409.2$ s, fall $274.4$ s short of $683.6$ s, and in `c0ip-time-t9-n20.log` the first step took $201.6$ s to $303.2$ s longer than each of the other four, also more than the assembly.

Whole solves of `MomentNewton(scheme=C0IP(n=n, newton_solver=...))` from the Poisson start through the papers' schedule (`run`, logs `w5-c0ip-krylov-run2-<problem>-<n>.log`), the two solves of each problem one after the other in one process, six such processes at once, at loads $13.2$ to $16.9$:

| Problem | $n$ | unknowns | solve | steps per stage | stop | time | GMRES steps, most in a Newton step | max error |
|---|---|---|---|---|---|---|---|---|
| T1 | $64$ | $16{,}641$ | direct | $20, 5, 4, 3$ | converged | $28.1$ s | | $3.18 \times 10^{-6}$ |
| T1 | $64$ | | gmres-lu | $10, 5, 4, 3$ | converged | $12.8$ s | $5$ | $3.18 \times 10^{-6}$ |
| T1 | $128$ | $66{,}049$ | direct | $20, 5, 4, 3$ | converged | $220.5$ s | | $7.93 \times 10^{-7}$ |
| T1 | $128$ | | gmres-lu | $20, 5, 4, 3$ | converged | $105.9$ s | $9$ | $7.93 \times 10^{-7}$ |
| T3 | $64$ | $16{,}641$ | direct | $13, 5, 4, 4$ | converged | $22.5$ s | | $1.45 \times 10^{-4}$ |
| T3 | $64$ | | gmres-lu | $20, 5, 4, 4$ | converged | $17.9$ s | $5$ | $1.45 \times 10^{-4}$ |
| T3 | $128$ | $66{,}049$ | direct | $20, 5, 4, 4$ | converged | $220.5$ s | | $7.87 \times 10^{-5}$ |
| T3 | $128$ | | gmres-lu | $20, 5, 4, 4$ | converged | $109.4$ s | $14$ | $7.87 \times 10^{-5}$ |
| T2 | $64$ | $16{,}641$ | direct | $20, 20, 20, 20$ | max_iter | $67.0$ s | | $4.72$ |
| T2 | $64$ | | gmres-lu | $20, 20, 20, 20$ | max_iter | $38.4$ s | $4$ | $8.04$ |
| T9 | $8$ | $4{,}913$ | direct | $5, 20, 20, 20, 20$ | max_iter | $142.3$ s | | $2.08$ |
| T9 | $8$ | | gmres-lu | $5, 20, 20, 20, 20$ | max_iter | $129.5$ s | $3$ | $4.74$ |

No system fell back on the direct solve, and GMRES took $3.4$ steps per Newton step on average on T1 at $n = 128$ and $4.1$ on T3 ($109$ and $134$ steps over $32$ and $33$ Newton steps).
Where Newton's method converges the two solves reach the same discrete solution: the max errors agree to a relative $10^{-8}$ (T1 at $n = 128$, $7.926478267 \times 10^{-7}$ against $7.926478192 \times 10^{-7}$) or closer, and the stages after the first take the same steps.
The first stage, at $\varepsilon = 10^{-2}$, takes different counts on T1 and T3 at $n = 64$, $20$ against $10$ and $13$ against $20$: its steps stall at the rounding level of the solve near the tolerance $10^{-10}$ (Finding 7), and which side of it they fall on depends on the solve; at $n = 8$, where they do not stall, a test checks that every stage takes the same steps with either solve.
Where Newton's method does not converge (T2, T9 at $h = 1/8$, both known limits), the two runs leave the same stages at the cap and end at different iterates, as two diverging runs whose steps differ by rounding may.
The whole solves take half the time in 2D, $105.9$ s against $220.5$ s on T1 at $n = 128$, and about as long in 3D, $129.5$ s against $142.3$ s on T9 at $n = 8$.
A first round of these runs, at 8998f71, gave GMRES one cycle of $20$ steps; there one system on T2 at $n = 64$ fell back on the direct solve, GMRES having stopped after $2$ steps at a relative residual of $2.17 \times 10^{-8}$, since SciPy's GMRES ends a cycle when the preconditioned residual meets the tolerance and only then checks the true one, which a second cycle would have pursued; so `gmres-lu` takes three cycles of $10$ (`GMRES_RESTART` and `GMRES_STEPS`).
Its runs are in the same experiments, told apart by their commit tags, and the logs `w5-c0ip-krylov-run-<problem>-<n>.log`.

## Finding 7: on fine meshes the regularised stages stop at the cap

The tolerance $10^{-10}$ on the relative step applies to every stage, and the stages with $\varepsilon > 0$ solve a fourth-order problem, conditioned like $h^{-4}$, so on fine meshes their steps presumably stop shrinking above it, at the rounding level.
On T3 the first stage takes $4$ steps at $h = 1/32$, $13$ at $h = 1/64$ and stops at the cap of $20$ at $h = 1/128$, while the later stages converge in $4$ or $5$; the run converges, since only the last stage, at $\varepsilon = 0$, decides it, and the exact-start rows reach the same discrete solution.
Only the cost suffers: on the finest meshes the regularised stages can take $20$ steps each where a few would do.
A looser tolerance for those stages would change `MomentNewton` and is left to JC.
