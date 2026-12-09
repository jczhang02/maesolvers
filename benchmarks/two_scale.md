# Two-scale method: published versus ours

`FETwoScale` (`Newton` on `TwoScale`, P1 elements) against Nochetto, Ntogkas and Zhang, Math. Comp. 88 (2019), Section 6.2, Tables 1 and 2, and against the $T_{\varepsilon,m}$ columns of Nochetto and Ntogkas, SIAM J. Sci. Comput. 41 (2019), Tables 1 and 4, which hold the same operator and add $h = 2^{-9}$ on T1 and T20, read from the journal PDFs (`sources.md`, sections 11 and 12).
`Newton` on `TwoScaleAccurate`, the accurate operator $T_{\varepsilon,a}$, and `FETwoScaleFiltered`, the filtered scheme $T_{\varepsilon,f}$, against the other columns of the SISC paper's Tables 1 to 4, in the last section.
Levels (ADR 0002), each over every $h$ its table prints:

| problem | Math. Comp. | SISC, $T_{\varepsilon,m}$ | SISC, $T_{\varepsilon,a}$ | SISC, $T_{\varepsilon,f}$ |
|---|---|---|---|---|
| T1 | Table 1 (top), $h = 2^{-5}$ to $2^{-8}$: **order of magnitude**, ratios $0.98$ to $1.30$ | Table 1 (top), $h = 2^{-6}$ to $2^{-9}$: **mismatch**; the paper's error saturates at $2^{-9}$, ours does not (Finding 6) | Table 1 (top), $h = 2^{-6}$ to $2^{-9}$, and Table 2: **mismatch**; ratios $0.74$ to $1.05$ on the converged rows, but ours keeps an order near $4/3$ where the paper's falls to $1.04$ and $0.79$ | Table 2: **mismatch**; $2.6$ to $6.0$ times the paper's from every start, with a larger active set near the boundary (Findings 7 to 9) |
| T20 | Table 1 (bottom): **order of magnitude**, ratios $0.98$ to $1.01$; exact at the coarse scale read off Figure 2, $\delta = 6.45 h_7 (h / h_7)^{4/5}$, but not across the figure's spread, and a mismatch at the $\delta / h \approx 7$ the text states (Finding 2) | Table 1 (bottom), $h = 2^{-6}$ to $2^{-9}$: **order of magnitude**, ratios $0.98$ to $1.06$ | Table 1 (bottom): **order of magnitude**, ratios $0.91$ to $1.00$; Table 3, which adds $h = 2^{-5}$: **mismatch** on the first order alone (Finding 10) | Table 3: **mismatch** on the first order alone; ratios $0.92$ to $1.26$, and from $h = 2^{-6}$ on the orders within $0.11$ (Finding 10) |
| T2 | Table 2: **order of magnitude**, ratios $1.35$ to $1.70$ | Table 4, the same values: **order of magnitude** | Table 4: **order of magnitude** in $L^\infty$, ratios $1.92$ to $1.98$, $1.2$% below the bound $2$ at $h = 2^{-8}$ (at the vertices $1.66$ to $1.74$) | Table 4: **mismatch**; $2.44$ and $2.52$ times the paper's at $h = 2^{-5}$ and $2^{-6}$, no better than our $T_{\varepsilon,m}$ (Finding 11) |

The Math. Comp. paper states the scales as $\delta = h^\alpha$ and $\theta = h^\beta$, which reads as the constant $1$, but its own number of points $P$ and its Figure 2 contradict that; the constants of the main rows were fixed before the runs from $P$ and Figure 2, and the literal statement runs as a variant (Finding 5).
The constants of $T_{\varepsilon,a}$ the SISC paper does not print were fixed before its runs too; the levels of its columns hold at those constants, and Finding 10 shows how much one row rides on them.

## Receipts

- `two_scale.csv`, written by `run_two_scale.py --variants` on a100server at commit f1ac2d9, clean checkout (`just remote-bg two-scale-r2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_two_scale.py --variants --processes 16 --out /jczhang02/maesolvers-data/data/feat-two-scale-two_scale.csv`, log `two-scale-r2.log` in the logs directory of the data directory), $16$ worker processes with one thread each, on a server shared with other jobs, so the times are noisy; neither the log nor the MLflow runs record the load.
  $75$ solves: T1, T20 and T2 at the paper's $h = 2^{-5}$ to $2^{-8}$ ($n = 32$ to $256$ cells per side) with the constants of the tables (`setting` `paper`), T1 and T20 also at the SISC paper's $h = 2^{-9}$ ($n = 512$, `table` `SISC 1 (top)` and `SISC 1 (bottom)`), and the variants of Findings 2, 3 and 5.
  Each row holds $\delta$, $\delta / h$, $\theta$, the frames $D$, the points $4 D$ and the paper's count $4 (D - 1)$ next to the printed $P$ (empty at $h = 2^{-9}$, where the SISC paper prints none for $T_{\varepsilon,m}$), the max error at the mesh vertices (`max_err_nodes`, `evaluate`'s `max`), the printed error and the ratio, the max error over the shared $201 \times 201$ grid through the P1 function (`max_err_grid`), the Newton steps next to the printed ones, whether Newton converged, the final max residual, the smallest $\rho \delta / h$ and the time.
  Every solve is an MLflow run named `n=<n> setting=<setting>` in `maesolvers-two_scale-<problem>`, tagged with commit f1ac2d9.
- The $36$ rows of the previous receipt, at commit 8b6fcc1 (log `two-scale.log`), are rows of this one, and agree with it in every column but the time (`two-scale-r2-diff.py` and its log `two-scale-r2-diff.log`: $0$ differing fields).
  A development run at commit 62f02e7 without MLflow (log `two-scale-dev1.log`) gave the same errors in the $24$ rows it shares with both.
- Three diagnostics at commit 2edb599, outside both CSVs, with $10$ solves: `run_two_scale.py --locate` (Finding 6), `run_two_scale_filtered.py --diagnostic linf` (T2 in the last section) and `--diagnostic damping` (Finding 9), each with one thread per process, logs `w4-two-scale-locate.log`, `w4-two-scale-linf.log` and `w4-two-scale-damping.log` in the logs directory.
  Their MLflow runs, named `diagnostic-...`, are finished and tagged 2edb599 with `git.dirty` false; the runs and the three logs hold the numbers quoted below, the active counts of the damping runs in `w4-two-scale-damping.log` only (`w4-two-scale-mlq.py` and its log in the logs directory read the runs back).

The tables below are columns of the CSV, with the ratios ours over the published value and the observed orders $\log_2(e_h / e_{h/2})$.

## Conventions

- Grid: $\Omega = (0, 1)^2$ with $n = 1/h$ cells per side, which both papers state through their $N = (n + 1)^2$ vertices (ADR 0001); the mesh cuts each square along its diagonal from lower left to upper right, as in the Math. Comp. paper's Figure 2 (`box_mesh`).
- Norm: the max error at the mesh vertices; the Math. Comp. paper's "$L^\infty$-error" does not say where it is taken, the SISC paper's Section 4.2 says "at the nodes", and on T2 only the vertices fit (Finding 3).
- Discretisation: the Math. Comp. paper's (2.1) and (2.4), the SISC paper's $T_{\varepsilon,m}$ (1.4), with one $\rho$ per vertex, $\rho \delta = \min(\delta, \operatorname{dist}(x_i, \partial \Omega))$, exact on the square; the frames $k \theta$, $k = 0, \dots, D - 1$, with $D = \lceil (\pi / 2) / \theta \rceil$, and their perpendiculars, the construction Figure 2 shows (`sources.md`, section 11).
- Constants (`sources.md`, sections 11 and 12): T1 and T2 take $\delta = h^{1/2}$ and $\theta = (\pi / 2) (\sqrt 2 h)^{1/2}$, `FETwoScale`'s defaults; T20 takes $\delta = 6.45 h_7 (h / h_7)^{4/5}$, $h_7 = 2^{-7}$, the radius of Figure 2 at the stated rate, and $\theta = (\sqrt 2 h)^{2/5}$.
  Every row at $h = 2^{-5}$ to $2^{-8}$ reproduces the printed $P$, which `run_two_scale.py` asserts; at $h = 2^{-9}$ the same rules give $D = 20$ frames on T1 and $17$ on T20.
- Solver: semi-smooth Newton with the paper's slant derivatives ($H^+ = 1$ on a positive difference, $H^- = -1$ on a nonpositive one), the step halved until the max residual decreases, stopped when the max residual is at most $10^{-10} \max(1, \max f)$, from the P1 Galerkin solution of $\Delta u_0 = 2 \sqrt f$ at every $h$.
  The paper damps on the $L^2$ residual, stops when it has fallen by $10^{-8}$, and starts from $\Delta u_0 = \sqrt{2 f}$ on the coarsest mesh and from the previous mesh's solution on the finer ones of Table 1.
  The discrete solution is unique (the paper's Lemma 3.1), so these choices change the Newton steps, not the errors (Finding 4).

## T1: Math. Comp. Table 1 (top), order of magnitude; SISC Table 1 (top), mismatch

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | $2^{-9}$ |
|---|---|---|---|---|---|
| $P$ (paper, ours) | $16$, $16$ | $24$, $24$ | $36$, $36$ | $52$, $52$ | none, $76$ |
| paper | $5.4 \times 10^{-3}$ | $2.8 \times 10^{-3}$ | $1.5 \times 10^{-3}$ | $7.8 \times 10^{-4}$ | $6.4 \times 10^{-4}$ (SISC) |
| ours | $6.995 \times 10^{-3}$ | $3.166 \times 10^{-3}$ | $1.544 \times 10^{-3}$ | $7.660 \times 10^{-4}$ | $3.813 \times 10^{-4}$ |
| ratio | $1.30$ | $1.13$ | $1.03$ | $0.98$ | $0.60$ |
| Newton steps (paper, ours) | $8$, $4$ | $7$, $5$ | $7$, $6$ | $8$, $6$ | none, $8$ |

The paper's $h = 2^{-5}$ is in Math. Comp. only and its $h = 2^{-9}$ in SISC only; the SISC table repeats the Math. Comp. values in between.
Observed orders: ours $1.14$, $1.04$, $1.01$, $1.01$; the paper's $0.95$, $0.90$, $0.94$, $0.29$.
On Math. Comp. ($h = 2^{-5}$ to $2^{-8}$) they differ by $0.196$, $0.14$ and $0.07$, within the $0.2$ of ADR 0002, the first at the threshold: the paper's two printed digits alone leave its first order between $0.91$ and $0.99$, so the difference could be anywhere from $0.16$ to $0.24$.
On SISC ($h = 2^{-6}$ to $2^{-9}$) the last differs by $0.72$, so that table is a mismatch, though every ratio is in $[1/2, 2]$ (Finding 6).
Ours approaches the paper's as $h$ falls to $2^{-8}$ and matches it to the printed digits at $h = 2^{-7}$ only.

## T20: Math. Comp. Table 1 (bottom) and SISC Table 1 (bottom), order of magnitude

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | $2^{-9}$ |
|---|---|---|---|---|---|
| $P$ (paper, ours) | $20$, $20$ | $28$, $28$ | $36$, $36$ | $48$, $48$ | none, $64$ |
| $\delta / h$ | $4.89$ | $5.62$ | $6.45$ | $7.41$ | $8.51$ |
| paper | $4.0 \times 10^{-3}$ | $1.9 \times 10^{-3}$ | $9.0 \times 10^{-4}$ | $5.7 \times 10^{-4}$ | $3.83 \times 10^{-4}$ (SISC) |
| ours | $3.978 \times 10^{-3}$ | $1.860 \times 10^{-3}$ | $9.047 \times 10^{-4}$ | $5.666 \times 10^{-4}$ | $4.064 \times 10^{-4}$ |
| ratio | $0.99$ | $0.98$ | $1.01$ | $0.99$ | $1.06$ |
| Newton steps (paper, ours) | $10$, $5$ | $9$, $7$ | $9$, $9$ | $9$, $11$ | none, $12$ |

Observed orders: ours $1.10$, $1.04$, $0.68$, $0.48$; the paper's $1.07$, $1.08$, $0.66$, $0.57$; they differ by at most $0.04$ on Math. Comp. and $0.09$ on SISC.
At $h = 2^{-5}$ to $2^{-8}$ every value rounds to the printed one, but only at this constant of $\delta$; the others of the spread of Figure 2's radius match two or three of the four, and at $h = 2^{-9}$ none matches the printed three digits, so both tables are graded order of magnitude (Finding 2).
On Math. Comp. the level carries two notes: exact at this $\delta$, read off Figure 2, and a mismatch at the $\delta / h \approx 7$ the text states (Finding 2).
`tests/test_reproduction.py` pins $h = 2^{-5}$ and $2^{-6}$, where the printed digits hold across that spread.

## T2: Math. Comp. Table 2 and SISC Table 4, order of magnitude

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ |
|---|---|---|---|---|
| $P$ (paper, ours) | $16$, $16$ | $24$, $24$ | $36$, $36$ | $52$, $52$ |
| paper | $8.3 \times 10^{-3}$ | $5.0 \times 10^{-3}$ | $3.3 \times 10^{-3}$ | $2.0 \times 10^{-3}$ |
| ours | $1.118 \times 10^{-2}$ | $7.316 \times 10^{-3}$ | $4.911 \times 10^{-3}$ | $3.391 \times 10^{-3}$ |
| ratio | $1.35$ | $1.46$ | $1.49$ | $1.70$ |
| over the shared grid | $9.08 \times 10^{-2}$ | $6.39 \times 10^{-2}$ | $3.15 \times 10^{-2}$ | $4.99 \times 10^{-3}$ |
| Newton steps (paper, ours) | $8$, $7$ | $15$, $11$ | $18$, $12$ | $50$, $33$ |

SISC Table 4 prints the same $T_{\varepsilon,m}$ values, so the comparison holds for both.
Observed orders: ours $0.61$, $0.58$, $0.53$; the paper's $0.73$, $0.60$, $0.72$; they differ by $0.12$, $0.02$ and $0.19$, the last at the threshold: the paper's printed $3.3$ and $2.0$ leave its order between $0.66$ and $0.78$, so the difference could be anywhere from $0.13$ to $0.25$.
The ratio grows as $h$ falls, from $1.35$ to $1.70$, so at a finer $h$ this table would likely leave the order-of-magnitude band.

## Findings

### Finding 1: the paper's $P$ counts $4$ points fewer than the stencil has

The paper defines $P = 4 (D - 1)$ as "the number of points $x_i \pm \delta v_j$" for "$D$ directions $v_j$ in a quarter circle dictated by $\theta$", but its Figure 2 draws $4 D = 40$ stencil ends at $h = 2^{-7}$ where $P = 36$, and the text calls them "the thirty-six directions" (`sources.md`, section 11).
With $D$ frames of two directions each, a vertex uses $4 D$ points, `info["points"]`; the CSV holds both counts, and the rule for $\theta$ is chosen so that $4 (D - 1)$ is the printed $P$ at every $h$.
The figure also fixes the construction of the frames: steps of $\theta$ from the axis, the last frame short of $90^\circ$, not $D$ frames spread evenly over the quarter circle.

### Finding 2: on T20 all four printed digits hold at $6.45 h_7$ only

The Math. Comp. paper gives T20's coarse scale as $\delta = O(h^{4/5})$, and Figure 2 at $h = 2^{-7}$ as "$\delta / h \approx 7$"; the stencil ends in the figure lie at $6.42 h$ to $6.47 h$ from the centre, so the main rows take $6.45 h$ there and the stated rate elsewhere.
The variants of the CSV move only that constant; the table gives the max errors at the vertices (in $10^{-3}$ at $h = 2^{-5}$ and $2^{-6}$, in $10^{-4}$ below) and how many of the four Math. Comp. values round to the printed digits:

| setting | $\delta / h$ at $2^{-7}$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | matched | $2^{-9}$ |
|---|---|---|---|---|---|---|---|
| printed | | $4.0$ | $1.9$ | $9.0$ | $5.7$ | | $3.83$ |
| `radius=6.40` | $6.40$ | $3.938$ | $1.848$ | $8.957$ | $5.685$ | $2$ of $4$ | |
| `radius=6.42` | $6.42$ | $3.953$ | $1.854$ | $9.015$ | $5.639$ | $3$ of $4$ | $4.126$ |
| `delta=2.44h^(4/5)` | $6.439$ | $3.968$ | $1.858$ | $9.039$ | $5.626$ | $3$ of $4$ | $4.088$ |
| `radius=6.44` | $6.44$ | $3.968$ | $1.858$ | $9.040$ | $5.625$ | $3$ of $4$ | $4.086$ |
| `paper` | $6.45$ | $3.978$ | $1.860$ | $9.047$ | $5.666$ | $4$ of $4$ | $4.064$ |
| `radius=6.46` | $6.46$ | $3.988$ | $1.861$ | $9.051$ | $5.721$ | $3$ of $4$ | $4.037$ |
| `radius=6.47` | $6.47$ | $3.998$ | $1.861$ | $9.050$ | $5.770$ | $2$ of $4$ | $4.005$ |
| `radius=6.50` | $6.50$ | $4.025$ | $1.874$ | $9.025$ | $5.889$ | $3$ of $4$ | |
| `radius=7.00` | $7$ | $4.470$ | $1.772$ | $8.692$ | $5.084$ | $0$ of $4$ | |

So a change of $0.01 h_7$, $0.15$% of the radius and well inside the spread of the measurement, moves one of the four values off the printed digits: at $6.45 h_7$ the value at $h = 2^{-7}$, $9.047 \times 10^{-4}$, is $3 \times 10^{-7}$ from rounding to $9.1 \times 10^{-4}$, and at $6.46 h_7$ it does.
The error does not vary monotonically with the radius at this precision (at $h = 2^{-8}$ it goes from $5.69$ down to $5.63$ and up to $5.89 \times 10^{-4}$ between $6.40 h_7$ and $6.50 h_7$), as the stencil ends move across the triangles; and the figure fixes the radius only to the $0.05 h_7$ of its spread, five times the step that moves a printed digit.
Across the measured spread, $6.42 h_7$ to $6.47 h_7$, the result is order of magnitude and no more: ratios $0.98$ to $1.01$, observed orders within $0.04$ of the paper's.
Out of sample, at the SISC paper's $h = 2^{-9}$, the same spread gives $4.00$ to $4.13 \times 10^{-4}$ against the printed $3.83 \times 10^{-4}$, ratios $1.05$ to $1.08$, and orders from $2^{-8}$ of $0.45$ to $0.53$ against the paper's $0.57$.
T20 is therefore graded order of magnitude on both tables, and on Math. Comp. with two notes: exact at $6.45 h_7$, the radius read off Figure 2, and a mismatch at the $\delta / h \approx 7$ the text states (below).

The SISC paper writes, on T20, "the monotone operator for $\delta_m = 2.44\, h$" (`sources.md`, section 12).
Read as $2.44\, h^{4/5}$, the reading its $\tau = 0.62\, h^{2/5}$ fits, it is $6.439 h_7$, inside the measured spread, and matches three of the four values like $6.44 h_7$.
Read literally, $\delta / h = 2.44$ at every $h$ (`delta=2.44h`), the error stalls at $3.4 \times 10^{-3}$ from $h = 2^{-6}$ on, ratios $0.98$, $1.81$, $3.73$, $5.89$: a mismatch.
The text's $\delta / h \approx 7$ (`radius=7.00`) is a mismatch too: its ratios, $0.89$ to $1.12$, are in the band, but its first observed order, $1.34$, differs from the paper's $1.07$ by $0.26$ (then $1.03$ and $0.77$ against $1.08$ and $0.66$).
The paper's printed $4.0$ and $1.9$ alone leave its first order between $1.018$ and $1.131$, and ours from `two_scale.csv` is $1.335$, so the difference is $0.204$ to $0.317$: above the $0.2$ of ADR 0002 under any rounding of the printed digits.
The variants `radius=6.40`, `radius=6.50` and `radius=7.00` were added after the development run, and the others of this table after the review of #126, as sensitivity checks; they change no setting of the main rows.

### Finding 3: on T2 the error is set at the corner, at the vertices

T2's gradient blows up at the corner $(1, 1)$, where $f$ is infinite.
The variant $\delta = (\sqrt 2 h)^{1/2}$, $19$% longer than $h^{1/2}$, gives the same max error to four digits at every $h$: the largest error sits at vertices next to the corner, whose $\rho \delta$ is their distance to the boundary, whatever $\delta$ is.
Over the shared grid, through the P1 function, the error is $9.08 \times 10^{-2}$ at $h = 2^{-5}$, eleven times the printed $8.3 \times 10^{-3}$, from the corner cell, where the P1 interpolant cannot follow $u$; so the paper's "$L^\infty$-error" fits the vertices, and the CSV compares those.
Our errors are $1.35$ to $1.70$ times the printed ones and fall more slowly, at orders $0.53$ to $0.61$ against $0.60$ to $0.73$; we have no explanation from the paper, which evaluates $f$ at the vertices as we do and treats T2 with the constants of T1.
On T1 the same variant changes the errors by $-4$% to $9$% (ratios $1.02$ to $1.24$), so the constant of $h^{1/2}$ does not account for T1's ratio of $1.30$ at $h = 2^{-5}$ either.

### Finding 4: the Newton steps are not comparable

Ours takes $4$ to $8$ steps on T1, $5$ to $12$ on T20 and $7$ to $33$ on T2, against the paper's $7$ to $8$, $9$ to $10$ and $8$ to $50$.
The paper starts the finer meshes of Table 1 from the previous mesh's solution and damps and stops on the $L^2$ residual; ours starts every mesh from $\Delta u_0 = 2 \sqrt f$ (where the paper's Galerkin start, used for Table 2 and the coarsest mesh, solves $\Delta u_0 = \sqrt{2 f}$), halves the step on the max residual and stops on an absolute max residual.
Every row converged, so the errors are those of the unique discrete solution, up to a max residual of at most $1.3 \times 10^{-8}$ on T2 (at $h = 2^{-7}$, where $f$ reaches about $2 \times 10^3$ next to the corner; $1.6 \times 10^{-9}$ and $1.9 \times 10^{-9}$ at $2^{-8}$), at most $1.4 \times 10^{-9}$ on T1 (at $h = 2^{-9}$; below $5 \times 10^{-10}$ above it) and below $10^{-10}$ on T20.
Like the paper's, our count grows on T2 as $h$ falls ($7$ to $33$ against $8$ to $50$).
The SISC paper prints Newton steps for $T_{\varepsilon,a}$ and $T_{\varepsilon,f}$ only.

### Finding 5: the paper's literal scales contradict its own $P$ and Figure 2

Section 6.2 of the Math. Comp. paper says "For the first two examples we choose $\delta = h^\alpha$ and $\theta = h^\beta$" (`sources.md`, section 11), which reads as the constant $1$ for both, while its sentences on each example give rates only ("$\delta, \theta \approx h^{1/2}$", "$\delta = O(h^{4/5})$ and $\theta = O(h^{2/5})$").
Taken literally, the statement contradicts the paper's own numbers: $\theta = h^{1/2}$ gives $P = 32$, $48$, $68$, $100$ against the printed $16$, $24$, $36$, $52$ on T1 and T2, $\theta = h^{2/5}$ gives $P = 24$, $32$, $40$, $56$ against $20$, $28$, $36$, $48$ on T20 ($11$ frames at $h = 2^{-7}$ where Figure 2 draws $10$), and $\delta = h^{4/5}$ gives $\delta / h = 2.64$ at $h = 2^{-7}$ where the text and Figure 2 give about $7$.
Only $\delta = h^{1/2}$ on T1 and T2 agrees with every printed number, and the main rows keep it; they take $\theta$ from the printed $P$, and T20's $\delta$ from Figure 2 (Finding 2), so `FETwoScale`'s default $\theta = (\pi / 2) (\sqrt 2 h)^{1/2}$ is not the paper's literal $\theta = h^{1/2}$.
The CSV runs the literal statement:

| setting | problem | $P$, $h = 2^{-5}$ to $2^{-8}$ | ratios | observed orders (paper's) | level |
|---|---|---|---|---|---|
| `delta=theta=h^(1/2)` | T1 | $32$, $48$, $68$, $100$ | $1.13$, $1.02$, $0.94$, $0.85$ | $1.10$, $1.01$, $1.09$ ($0.95$, $0.90$, $0.94$) | order of magnitude |
| `delta=h^(4/5) theta=h^(2/5)` | T20 | $24$, $32$, $40$, $56$ | $0.94$, $1.75$, $3.30$, $3.21$ | $0.17$, $0.16$, $0.70$ ($1.07$, $1.08$, $0.66$) | mismatch |
| `delta=h^(4/5)` | T20 | $20$, $28$, $36$, $48$ | $1.02$, $1.43$, $3.52$, $3.29$ | $0.59$, $-0.22$, $0.76$ ($1.07$, $1.08$, $0.66$) | mismatch |

The last row keeps the $\theta$ of the main rows, so it moves $\delta$ alone.
On T1 the literal statement is at the level of the main rows (ratios $0.85$ to $1.13$ against $0.98$ to $1.30$), with twice the frames the printed $P$ counts; on T20 its stencil, $2$ to $3$ cells long, lowers the error by only $11$% between $h = 2^{-6}$ and $2^{-7}$, from $3.328 \times 10^{-3}$ to $2.969 \times 10^{-3}$, so that the ratio rises from $1.75$ to $3.30$, and ends more than $3$ times the printed one.
With the $\theta$ of the main rows (`delta=h^(4/5)`) the error itself rises there, from $2.713 \times 10^{-3}$ to $3.167 \times 10^{-3}$.

### Finding 6: at $h = 2^{-9}$ T1 does not saturate as the SISC paper's does

The SISC paper's $T_{\varepsilon,m}$ error on T1 falls from $7.8 \times 10^{-4}$ at $h = 2^{-8}$ to $6.4 \times 10^{-4}$ at $2^{-9}$, an order of $0.29$, and the paper puts that down to the boundary layer of $T_{\varepsilon,m}$, whose error is bounded by $C \lVert u \rVert_{W^2_\infty} \delta_m$, "already of order $10^{-2}$" at $h = 2^{-9}$ (`sources.md`, section 12).
Ours falls from $7.660 \times 10^{-4}$ to $3.813 \times 10^{-4}$, an order of $1.01$, the same as on the coarser meshes; the ratio is $0.60$ and the orders differ by $0.72$, so SISC Table 1 (top) is a mismatch by ADR 0002 on this row alone.
Over the shared grid ours is $3.833 \times 10^{-4}$, so the norm does not explain it.
The SISC paper prints neither $P$ nor $\delta_m$ nor $\theta_m$ for this row; we extend the rules of the Math. Comp. rows ($\delta = h^{1/2}$, $\delta / h = 22.6$, $D = 20$), and do not know the paper's.
Our largest error lies in the interior, not in the boundary layer where the SISC paper finds its own (`sources.md`, section 12): at $h = 2^{-8}$ it is at $(0.621, 0.570)$, $6.1 \delta$ from the boundary, and at $2^{-9}$ at $(0.600, 0.602)$, $9.0 \delta$ from it, while the max error closer than $\delta$ to the boundary is $2.97 \times 10^{-4}$ and $1.05 \times 10^{-4}$, $39$% and $27$% of it.
This is a diagnostic at commit 2edb599 (`run_two_scale.py --locate`, log `w4-two-scale-locate.log` in the logs directory, MLflow runs `diagnostic-locate n=256` and `diagnostic-locate n=512` in `maesolvers-two_scale-T1`), whose solves repeat the receipt's max errors to every digit.
The barrier bound is an upper bound, so an error below it does not contradict the paper's analysis, only its printed number.

## Cost

A timing on a100server at commit 8b6fcc1, one thread, on T1 from the Poisson start (the script and its output are `two-scale-timing.py` and `two-scale-timing.log` in the logs directory of the data directory), gives:

| $h$ | unknowns | `discretize` | whole solve | one Newton system, `solve_linear` | the same by `spsolve` |
|---|---|---|---|---|---|
| $2^{-6}$ | $3969$ | $2.41$ s | $2.32$ s | $0.01$ s | $2.57$ s |
| $2^{-7}$ | $16129$ | $12.01$ s | $13.70$ s | $0.10$ s | $114.90$ s |

These are single timings on a loaded server: at $h = 2^{-6}$ the whole solve came out shorter than its own `discretize`, so each carries an error of at least that size.
The Jacobian has at most $13$ nonzeros per row (the centre and the three vertices around each of the four ends of the active frame), but they reach $\delta / h$ cells away, so SuperLU fills in; BiCGSTAB with Jacobi scaling (`TwoScale.solve_linear`, through `solve_m_matrix`) solves the same system to a relative residual of $2.3 \times 10^{-10}$ a thousand times faster.
Most of the solve is then `discretize`, which locates the $4 D$ stencil ends of every vertex in the mesh (scikit-fem's element finder) and assembles the second differences once.
In the receipt a solve takes $17$ s to $30$ s at $h = 2^{-8}$ and $116$ s to $163$ s at $h = 2^{-9}$; the paper reports $90$ s at $h = 2^{-7}$ for T1 in MATLAB, $3$% of it for locating the points and $42.7$% for the linear solves.

## The accurate operator and the filtered scheme: SISC Tables 1 to 4

`Newton` on `TwoScaleAccurate`, the accurate operator $T_{\varepsilon,a}$ (1.6), and `FETwoScaleFiltered`, `Newton` on `TwoScaleFiltered`, the filtered scheme $T_{\varepsilon,f}$ (1.7), against the other columns of the SISC paper's Tables 1 to 4 (`sources.md`, section 12).

### Constants and start, fixed before the runs

The paper prints the number of points $P = 8 (D - 1)$ of $T_{\varepsilon,a}$ at $h = 2^{-6}$ to $2^{-9}$ (Table 1), the filter scale $\tau$ and $\sigma$, and neither $\delta_a$ nor $\theta_a$.
The rules below were set in the script of the first run of the two operators, `tsf-probe1` at commit 9f57281 (the script and its log are `tsf-probe1.py` and `tsf-probe1.log` in the logs directory of the data directory), and not changed after it; that run already printed $2.481 \times 10^{-4}$ for $T_{\varepsilon,a}$ on T20 at $h = 2^{-6}$, the printed $2.48 \times 10^{-4}$, so the T20 rule was seen to match one cell before it was frozen, and the variants below show how much rides on it.

- $T_{\varepsilon,m}$ inside $T_{\varepsilon,f}$: the main setting above, $\delta_m = h^{1/2}$ and $\theta_m = (\pi / 2) (\sqrt 2 h)^{1/2}$ on T1 and T2, $\delta_m = 6.45 h_7 (h / h_7)^{4/5}$ and $\theta_m = (\sqrt 2 h)^{2/5}$ on T20.
- $T_{\varepsilon,a}$ on T1 and T2: $\delta_a = h^{1/2}$, Remark 5.9's "optimal choice", and $\theta_a = 3.5 h^{2/3}$, which gives the printed $D = 8$, $12$, $19$, $29$ at $h = 2^{-6}$ to $2^{-9}$; these are `TwoScaleAccurate`'s defaults.
  The printed $P$ fix $\theta_a$ only to an interval at each $h$ and say nothing at $h = 2^{-5}$, where this rule gives $D = 5$; the variant $\theta_a = 2.667 h^{0.62}$ gives the same $P$ at $h = 2^{-6}$ to $2^{-9}$ and $D = 6$ at $h = 2^{-5}$.
- $T_{\varepsilon,a}$ on T20: the rules of $T_{\varepsilon,m}$ at the size $2 h$ of the quadratic elements' mesh, $\delta_a = 6.45 h_7 (2 h / h_7)^{4/5}$ and $\theta_a = (2 \sqrt 2 h)^{2/5}$, since the printed $D = 6$, $8$, $10$, $13$ of $T_{\varepsilon,a}$ at $h$ are those of $T_{\varepsilon,m}$ at $2 h$; $\delta_a / h = 9.78$, $11.2$, $12.9$, $14.8$ at $h = 2^{-6}$ to $2^{-9}$.
  The paper says nothing of $\delta_a$ on T20; the variants take $\delta_a = \delta_m$ and $\delta_a = h^{1/2}$.
- The filter: Table 2 on T1, $\tau = 6 e^2 h$ with the symmetric $F_\sigma$ (2.2); Table 3 on T20, $\tau = 0.62\, h^{2/5}$ with the nonsymmetric $\widetilde F_\sigma$ (2.5); Table 4 on T2, $\tau = 13 e^2 h^{2/5}$ with $F_\sigma$, since $f \ge 1/2$; $\sigma = 10^{-4}$ throughout.
- Start: the paper's (Section 4.5): on T1 and T20 the P1 Galerkin solution of $\Delta u_0 = \sqrt{2 f}$ at $h = 2^{-5}$, and on each finer mesh the previous mesh's quadratic function at the new vertices, so the five rows of a column form one chain; on T2 $\Delta u_0 = \sqrt{2 f}$ at every $h$.
  Section 4.5 says only "a Laplace problem"; its right-hand side $\sqrt{2 f}$ on T1 and T20 is that of the Math. Comp. paper, which Section 4.5 cites for the start, and the one Table 4's text states for T2.
  `FETwoScaleFiltered` and `Newton` start from $\Delta u_0 = 2 \sqrt f$ at every $h$; the variant `start=2sqrt(f)` runs that.
  The variant `start=sqrt(2f)` starts T1 and T20 from $\Delta u_0 = \sqrt{2 f}$ at every $h$, Table 4's protocol; it was added after a smoke run at commit 06d052d (`tsf-smoke.py` in the logs directory), in which the chain of $T_{\varepsilon,f}$ on T1 stalled at $h = 2^{-6}$.
- Solver: the Newton iteration of $T_{\varepsilon,m}$ above (the step halved on the max residual, stopped at a max residual of $10^{-10} \max(1, \max f)$, at most $200$ steps), with the generalised Jacobian $\operatorname{diag}(1 - F') J_m + \operatorname{diag}(F') J_a$, $F' \in \{1, 0, -1/\sigma\}$, the slopes of the filter treated like the min of the frames; the linear systems by BiCGSTAB with Jacobi scaling, then GMRES, then LU (`solve_m_matrix`).
- Norm: the max error at the vertices, the paper's for $T_{\varepsilon,f}$ (Section 4.2); for $T_{\varepsilon,a}$ the paper takes $\lVert u - u^2_\varepsilon \rVert_{L^\infty(\Omega)}$ (Section 3.1), which `max_err_half` approximates on the vertices of the mesh of $2 n$ cells per side, four points per edge of a quadratic element, and on T2, whose error peaks between those points next to the corner $(1, 1)$, a denser sampling (below).

### Receipts

- `two_scale_filtered.csv`, written by `run_two_scale_filtered.py --variants` on a100server at commit a2e8fb4, clean checkout (`just remote-bg two-scale-filtered env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_two_scale_filtered.py --variants --processes 16 --out /jczhang02/maesolvers-data/data/feat-two-scale-filtered.csv`, log `two-scale-filtered.log` in the logs directory of the data directory), $16$ worker processes with one thread each, on a server shared with other jobs.
  $112$ solves: both operators on T1 and T20 at $h = 2^{-5}$ to $2^{-9}$ and on T2 at $2^{-5}$ to $2^{-8}$, from the paper's start (`setting` `paper`) and from the two Laplace starts at every $h$ (`start=2sqrt(f)`, `start=sqrt(2f)`, the latter on T1 and T20 only, since it is the paper's on T2), and the variants of the constants of $T_{\varepsilon,a}$ above, at $h = 2^{-5}$ to $2^{-8}$ and $\theta_a$ at $2^{-5}$ only.
  Each row holds the scales and frames of both operators, the points $P$ of $T_{\varepsilon,a}$ next to the printed ones, $\tau$ and the filter, the max error at the vertices (`max_err_nodes`, `evaluate`'s `max`), the printed error and the ratio, the max error over the shared $201 \times 201$ grid through `Result.u`, which for both operators is the quadratic function $u^2$, not the P1 function (`max_err_grid`), and through the same function on the vertices of the mesh of $2 n$ cells per side (`max_err_half`), the Newton steps next to the printed ones, whether Newton converged and its final max residual, the active set next to the printed one, the vertices in the filter's band, and the time.
- Every solve is an MLflow run named `n=<n> operator=<operator> setting=<setting>` in `maesolvers-two_scale_filtered-<problem>`; the $112$ runs at commit a2e8fb4 are finished and tagged `git.dirty` false (`tsf-mlq.py` in the logs directory, which also reads the residual histories quoted below).
  A first launch at commit 3fa479d (log `two-scale-filtered-r0.log`) stopped on an MLflow error, a parameter named like one of `Newton`'s; its $37$ runs share names with these in the same experiments, are tagged 3fa479d, and are not part of the receipt.

The tables below are columns of the CSV, but for the rows of T2 that name the diagnostic, with the ratios ours over the published value and the observed orders $\log_2(e_h / e_{h/2})$.
Each operator is graded in the paper's norm: $T_{\varepsilon,a}$ in $L^\infty(\Omega)$, through `max_err_half` on T1 and T20 and through the diagnostic's denser sampling on T2, both of which sample the quadratic function and so give a lower bound of the norm, and $T_{\varepsilon,f}$ at the vertices.
A row where Newton stopped short of its tolerance is marked "stopped" and is not graded.

### T1: SISC Tables 1 (top) and 2, mismatch

$T_{\varepsilon,a}$, from the paper's start (the chain of the meshes):

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | $2^{-9}$ |
|---|---|---|---|---|---|
| $P$ (paper, ours) | none, $32$ | $56$, $56$ | $88$, $88$ | $144$, $144$ | $224$, $224$ |
| paper | $5.16 \times 10^{-4}$ (Table 2) | $1.91 \times 10^{-4}$ | $8.60 \times 10^{-5}$ | $4.17 \times 10^{-5}$ | $2.42 \times 10^{-5}$ |
| ours, $L^\infty$ (`max_err_half`) | $4.923 \times 10^{-4}$ | $2.008 \times 10^{-4}$ | $7.948 \times 10^{-5}$ | $3.094 \times 10^{-5}$ | $1.227 \times 10^{-5}$, stopped |
| ratio | $0.95$ | $1.05$ | $0.92$ | $0.74$ | $0.51$ |
| ours, at the vertices | $4.564 \times 10^{-4}$ | $1.964 \times 10^{-4}$ | $7.939 \times 10^{-5}$ | $3.088 \times 10^{-5}$ | $1.227 \times 10^{-5}$ |
| Newton steps (paper, ours) | none, $8$ | $6$, $6$ | $5$, $6$ | $5$, $6$ | $7$, $7$ |

Observed orders in $L^\infty$: ours $1.29$, $1.34$, $1.36$, $1.33$; the paper's $1.43$, $1.15$, $1.04$, $0.79$; they differ by $-0.14$, $+0.19$, $+0.32$ and $+0.55$.
So Table 1 (top) ($h = 2^{-6}$ to $2^{-9}$) and the $T_{\varepsilon,a}$ column of Table 2 are a mismatch on the order from $2^{-7}$ to $2^{-8}$, between two converged rows, though every ratio is in $[1/2, 2]$: ours keeps an order near $4/3$ where the paper's falls towards $3/4$, as for $T_{\varepsilon,m}$ at $2^{-9}$ (Finding 6).
At $h = 2^{-9}$ Newton stopped at a max residual of $7.3 \times 10^{-9}$, above its tolerance of $2.2 \times 10^{-9}$, from each of the three starts, with the same error to four digits (Finding 9).
The variant $\delta_a = (2 h)^{1/2}$ does not change the verdict: its orders differ from the paper's by $-0.19$, $+0.20$ and $+0.28$.
The variant $\theta_a = 2.667 h^{0.62}$, $6$ frames instead of $5$ at $h = 2^{-5}$, gives $4.089 \times 10^{-4}$ there.

$T_{\varepsilon,f}$, Table 2, $\tau = 6 e^2 h$, symmetric filter:

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | $2^{-9}$ |
|---|---|---|---|---|---|
| paper | $1.01 \times 10^{-3}$ | $3.16 \times 10^{-4}$ | $1.20 \times 10^{-4}$ | $5.00 \times 10^{-5}$ | $1.99 \times 10^{-5}$ |
| ours, the paper's start | $2.931 \times 10^{-3}$ | $1.335 \times 10^{-3}$, stopped | $5.011 \times 10^{-4}$ | $1.673 \times 10^{-4}$ | $8.609 \times 10^{-5}$ |
| ratio | $2.90$ | | $4.18$ | $3.35$ | $4.33$ |
| ours, $\Delta u_0 = \sqrt{2 f}$ at every $h$ | $2.931 \times 10^{-3}$ | $1.339 \times 10^{-3}$ | $4.785 \times 10^{-4}$ | $1.669 \times 10^{-4}$, stopped | $1.188 \times 10^{-4}$ |
| ours, $\Delta u_0 = 2 \sqrt f$ at every $h$ (the preset) | $2.956 \times 10^{-3}$ | $9.365 \times 10^{-4}$ | $4.065 \times 10^{-4}$, stopped | $1.305 \times 10^{-4}$ | $6.941 \times 10^{-5}$, stopped |
| active set (paper; the three starts in this order) | $17$; $34$, $34$, $38$ | $57$; $185$, $165$, $137$ | $214$; $679$, $619$, $601$ | $918$; $2370$, $2117$, $1864$ | $5035$; $8955$, $8820$, $7051$ |
| Newton steps (paper, the paper's start) | $6$, $8$ | $6$, $35$ | $6$, $6$ | $7$, $8$ | $8$, $8$ |

The chain of the paper's start stopped at $h = 2^{-6}$, so its rows from $2^{-7}$ on start from an iterate that does not solve the scheme at $2^{-6}$; they converge at their own $h$.
On every converged row of the three starts the ratio lies between $2.61$ and $5.97$, so Table 2's $T_{\varepsilon,f}$ column is a mismatch, and the active set is $1.75$ to $3.17$ times the printed one (Finding 7).
Ours is $0.42$, $0.42$, $0.32$, $0.22$ and $0.23$ times our $T_{\varepsilon,m}$ error on the chain, where the paper's is $0.19$, $0.11$, $0.080$, $0.064$ and $0.031$ times its own.
Two converged solutions at the same $h$ differ: at $2^{-6}$ the errors $1.339 \times 10^{-3}$ and $9.365 \times 10^{-4}$, with $165$ and $137$ active vertices (Finding 8).

### T20: SISC Table 1 (bottom), order of magnitude; Table 3, mismatch on its first order

$T_{\varepsilon,a}$, from the paper's start:

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | $2^{-9}$ |
|---|---|---|---|---|---|
| $P$ (paper, ours) | none, $32$ | $40$, $40$ | $56$, $56$ | $72$, $72$ | $96$, $96$ |
| $\delta_a / h$ | $8.51$ | $9.78$ | $11.2$ | $12.9$ | $14.8$ |
| paper | $5.67 \times 10^{-4}$ (Table 3) | $2.48 \times 10^{-4}$ | $1.51 \times 10^{-4}$ | $8.34 \times 10^{-5}$ | $5.31 \times 10^{-5}$ |
| ours, $L^\infty$ (`max_err_half`) | $6.777 \times 10^{-4}$ | $2.485 \times 10^{-4}$ | $1.380 \times 10^{-4}$ | $8.293 \times 10^{-5}$ | $5.257 \times 10^{-5}$ |
| ratio | $1.20$ | $1.00$ | $0.91$ | $0.99$ | $0.99$ |
| ours, at the vertices | $6.754 \times 10^{-4}$ | $2.481 \times 10^{-4}$ | $1.380 \times 10^{-4}$ | $8.293 \times 10^{-5}$ | $5.255 \times 10^{-5}$ |
| Newton steps (paper, ours) | none, $6$ | $9$, $10$ | $12$, $11$ | $14$, $16$ | $20$, $23$ |

Observed orders in $L^\infty$: ours $1.45$, $0.85$, $0.74$, $0.66$; the paper's $1.19$, $0.72$, $0.86$, $0.65$; they differ by $+0.26$, $+0.13$, $-0.12$ and $+0.01$.
Table 1 (bottom), $h = 2^{-6}$ to $2^{-9}$, is at the order-of-magnitude level, ratios $0.91$ to $1.00$ and orders within $0.13$; only $h = 2^{-6}$ rounds to the printed digits, the cell seen before the rule of $\delta_a$ was frozen.
The $T_{\varepsilon,a}$ column of Table 3, which adds $h = 2^{-5}$, is a mismatch on its first order alone (Finding 10).
The three starts give the same errors to four digits, and the Newton steps grow with each refinement, as the paper observes for $T_{\varepsilon,a}$.

$T_{\varepsilon,f}$, Table 3, $\tau = 0.62\, h^{2/5}$, nonsymmetric filter:

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | $2^{-9}$ |
|---|---|---|---|---|---|
| paper | $5.50 \times 10^{-4}$ | $2.48 \times 10^{-4}$ | $1.40 \times 10^{-4}$ | $7.58 \times 10^{-5}$ | $4.89 \times 10^{-5}$ |
| ours, the paper's start | $6.957 \times 10^{-4}$ | $2.458 \times 10^{-4}$ | $1.290 \times 10^{-4}$ | $7.293 \times 10^{-5}$ | $4.623 \times 10^{-5}$ |
| ratio | $1.26$ | $0.99$ | $0.92$ | $0.96$ | $0.95$ |
| active set (paper, ours) | $22$, $20$ | $8$, $28$ | $248$, $270$ | $1904$, $1664$ | $10825$, $10539$ |
| Newton steps (paper, ours) | $5$, $8$ | $8$, $9$ | $12$, $11$ | $14$, $15$ | $16$, $18$ |

Observed orders: ours $1.50$, $0.93$, $0.82$, $0.66$; the paper's $1.15$, $0.83$, $0.89$, $0.63$; they differ by $+0.35$, $+0.11$, $-0.06$ and $+0.03$.
So Table 3's $T_{\varepsilon,f}$ column is a mismatch on its first order alone; from $h = 2^{-6}$ on the ratios are $0.92$ to $0.99$ and the orders within $0.11$ (Finding 10).
From the Laplace starts at every $h$ the errors agree with the chain's to within $1$%, but Newton stops at $h = 2^{-9}$ from both, at max residuals of $7.5 \times 10^{-4}$ and $5.2 \times 10^{-4}$ (Finding 9), and $\Delta u_0 = \sqrt{2 f}$ reaches another solution at $2^{-6}$, $2.478 \times 10^{-4}$ with $34$ active vertices against the chain's $28$ (Finding 8).

### T2: SISC Table 4, order of magnitude for $T_{\varepsilon,a}$, mismatch for $T_{\varepsilon,f}$

Both operators start from $\Delta u_0 = \sqrt{2 f}$ at every $h$, as the paper's text states for this example.

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ |
|---|---|---|---|---|
| $T_{\varepsilon,a}$, paper | $6.4 \times 10^{-2}$ | $4.6 \times 10^{-2}$ | $3.3 \times 10^{-2}$ | $2.3 \times 10^{-2}$ |
| $T_{\varepsilon,a}$, ours in $L^\infty$, sampled at spacing $h/4$ and $h/64$ next to the corner (diagnostic), a lower bound | $1.230 \times 10^{-1}$ | $8.895 \times 10^{-2}$ | $6.383 \times 10^{-2}$ | $4.544 \times 10^{-2}$ |
| ratio | $1.92$ | $1.93$ | $1.93$ | $1.98$ |
| $T_{\varepsilon,a}$, ours in $L^\infty$ (`max_err_half`), a lower bound | $1.210 \times 10^{-1}$ | $8.744 \times 10^{-2}$ | $6.268 \times 10^{-2}$ | $4.460 \times 10^{-2}$ |
| $T_{\varepsilon,a}$, ours at the vertices | $1.061 \times 10^{-1}$ | $7.752 \times 10^{-2}$ | $5.600 \times 10^{-2}$ | $3.998 \times 10^{-2}$ |
| ratio at the vertices | $1.66$ | $1.69$ | $1.70$ | $1.74$ |
| $T_{\varepsilon,a}$, Newton steps (paper, ours) | $20$, $13$ | $13$, $19$ | $33$, $26$ | $75$, $34$ |
| $T_{\varepsilon,f}$, paper | $4.5 \times 10^{-3}$ | $2.9 \times 10^{-3}$ | $3.1 \times 10^{-3}$ | $1.9 \times 10^{-3}$ |
| $T_{\varepsilon,f}$, ours | $1.100 \times 10^{-2}$ | $7.303 \times 10^{-3}$ | $4.910 \times 10^{-3}$ | $3.391 \times 10^{-3}$, stopped |
| ratio | $2.44$ | $2.52$ | $1.58$ | |
| $T_{\varepsilon,f}$, ours from $\Delta u_0 = 2 \sqrt f$ | $1.095 \times 10^{-2}$, stopped | $7.301 \times 10^{-3}$ | $4.910 \times 10^{-3}$ | $3.391 \times 10^{-3}$ |
| $T_{\varepsilon,m}$, ours (`two_scale.csv`) | $1.118 \times 10^{-2}$ | $7.316 \times 10^{-3}$ | $4.911 \times 10^{-3}$ | $3.391 \times 10^{-3}$ |
| active set (paper, ours, from $2 \sqrt f$) | $6$, $8$, $7$ | $19$, $23$, $24$ | $89$, $76$, $76$ | $336$, $473$, $308$ |
| $T_{\varepsilon,f}$, Newton steps (paper, ours, from $2 \sqrt f$) | $13$, $10$, $36$ | $36$, $12$, $19$ | $49$, $16$, $17$ | $51$, $118$, $28$ |

$T_{\varepsilon,a}$ is at the order-of-magnitude level in $L^\infty$, the paper's norm for it: ratios $1.92$ to $1.98$, observed orders $0.47$, $0.48$, $0.49$ against the paper's $0.48$, $0.48$, $0.52$, within $0.031$.
The margin is thin: at $h = 2^{-8}$ the ratio, $1.976$, is $1.2$% below the bound $2$, and the paper's printed $2.3 \times 10^{-2}$ alone leaves it anywhere from $1.93$ to $2.02$.
The error peaks between the vertices, about $1.6 h$ from the corner $(1, 1)$ in each coordinate at every $h$, so `max_err_half` misses part of it (ratios $1.89$ to $1.94$) and the vertices more (ratios $1.66$ to $1.74$, observed orders $0.45$, $0.47$, $0.49$, within $0.04$ of the paper's; the vertices are the norm in which Finding 3 grades $T_{\varepsilon,m}$ here).
The dense sampling is a diagnostic at commit 2edb599 (`run_two_scale_filtered.py --diagnostic linf`, log `w4-two-scale-linf.log` in the logs directory, MLflow runs `diagnostic-linf n=<n> operator=accurate setting=paper` in `maesolvers-two_scale_filtered-T2`): the solves of the receipt's rows, with their vertex errors, `max_err_half` and Newton steps to every digit, and the quadratic function sampled at spacing $h/4$ over the square and $h/64$ over $[1 - 8 h, 1]^2$.
$T_{\varepsilon,f}$ is a mismatch: $2.44$ and $2.52$ times the paper's at $h = 2^{-5}$ and $2^{-6}$, on converged rows (Finding 11).
At $h = 2^{-8}$ the paper's start stopped at a max residual of $13.3$ after $118$ steps with $12$ vertices in the band; from $\Delta u_0 = 2 \sqrt f$ Newton converged, to $1.78$ times the paper's.

### Findings on $T_{\varepsilon,a}$ and $T_{\varepsilon,f}$

#### Finding 7: on T1 the filter keeps $T_{\varepsilon,m}$ in a boundary layer larger than the paper's

On every converged row of Table 2 our $T_{\varepsilon,f}$ error is $2.61$ to $5.97$ times the paper's, and the active set $1.75$ to $3.17$ times the printed one, from each of the three starts.
A diagnostic at commit a2e8fb4 (`tsf-active.py` and its log `tsf-active.log` in the logs directory) evaluates both operators at the nodal interpolant of the exact solution, with Table 2's constants, at $h = 2^{-5}$, $2^{-6}$ and $2^{-7}$.
There $T_{\varepsilon,m} - f$ reaches $5.77$, $6.53$ and $6.94$ at the vertices next to the boundary, where $\rho \delta = h$ and the P1 interpolation error at the ends of a second difference is of the order of $h^2$, while $\lvert T_{\varepsilon,a} - f \rvert$ is at most $0.32$, $0.24$ and $0.096$; with $\tau = 1.39$, $0.69$ and $0.35$ the filter's argument $(T_{\varepsilon,a} - T_{\varepsilon,m}) / \tau$ falls below $-1$ at $51$, $202$ and $726$ vertices, all within $9 h$ of the boundary, more than the printed $17$, $57$ and $214$.
The solutions from $\Delta u_0 = \sqrt{2 f}$ have $34$, $165$ and $619$ active vertices, all within $9 h$ of the boundary at the two coarser meshes and $554$ of the $619$ at the finest; their largest error lies on the active set, $4 h$, $7 h$ and $19 h$ from the boundary, and off the active set the largest error is $89$% to $94$% of it.
So the filter replaces $T_{\varepsilon,a}$ by $T_{\varepsilon,m}$ in the layer the paper describes, "especially close to the upper-right corner", and the error of that layer spreads inside; we do not know why the paper's layer is smaller.
At $h = 2^{-5}$, $\tau = 1.39$ exceeds $\min f = 1$, outside the condition $\tau < f_0$ of Lemma 6.2; the paper's text puts $f \ge e$, but on its $[0, 1]^2$ $f \ge 1$ (`sources.md`, section 12).

#### Finding 8: the filtered scheme has several solutions, and the start picks one

Remark 6.3 does not exclude several solutions of $T_{\varepsilon,f}$, and Lemma 6.4 bounds their distance by the filter scale.
Ours reaches different converged solutions from different starts: on T1 at $h = 2^{-6}$ errors $1.339 \times 10^{-3}$ and $9.365 \times 10^{-4}$ with $165$ and $137$ active vertices, at $2^{-8}$ $1.673 \times 10^{-4}$ and $1.305 \times 10^{-4}$ with $2370$ and $1864$; on T20 at $2^{-6}$ $2.458 \times 10^{-4}$ and $2.478 \times 10^{-4}$ with $28$ and $34$.
So a $T_{\varepsilon,f}$ error depends on the start, and the paper's numbers on its chain of meshes; no start reproduces T1 (Table 2 above).
$T_{\varepsilon,a}$ reaches the same errors to four digits from every start on all three examples.

#### Finding 9: Newton stops short of the tolerance on $12$ of the $112$ solves

`Newton` stops when no halved step decreases the max residual.
On $T_{\varepsilon,f}$ it did so on $9$ solves, four on T1, three on T20 and two on T2, at max residuals from $5.2 \times 10^{-4}$ to $13.3$, before its $200$ steps; at the last iterate $6$ of them had vertices in the filter's band of width $\sigma = 10^{-4}$, where the slope of the filter is $-1 / \sigma$.
On T1 at $h = 2^{-6}$ from the paper's start the max residual fell from $4.36$ to $0.75$ in one step and then crept to $0.483$ over $33$ more.
No start converges everywhere on T1: the paper's chain stops at $2^{-6}$, $\Delta u_0 = \sqrt{2 f}$ at $2^{-8}$, and $\Delta u_0 = 2 \sqrt f$, the preset's, at $2^{-7}$ and $2^{-9}$.
The papers take the step length that makes the $L^2$ norm of the residual decrease (Math. Comp. Section 6.1; the SISC paper's semismooth Newton iteration is that one in our reading, `sources.md`, section 12), ours halves the step until the max residual does (Conventions above); a diagnostic at commit 2edb599 (`run_two_scale_filtered.py --diagnostic damping`, log `w4-two-scale-damping.log` in the logs directory, MLflow runs `diagnostic-damping n=<n> operator=filtered damping=<norm>` in `maesolvers-two_scale_filtered-T1` and `-T2`) reruns two solves that stopped from $\Delta u_0 = 2 \sqrt f$, once with Newton's max-norm line search, which repeats the receipt's rows to every digit, and once with the line search on the $\ell^2$ norm of the residual vector, our stand-in for the papers' $L^2$ norm, which they do not define on the mesh, all else Newton's.
On T2 at $h = 2^{-5}$ the $\ell^2$ search converges in $9$ steps, to the solution of the paper's start ($1.100 \times 10^{-2}$, $8$ active vertices), where the max-norm search stalls at a max residual of $1.62$ after $36$ steps.
On T1 at $h = 2^{-7}$ both stall, at max residuals of $0.143$ after $30$ steps (max norm) and $0.269$ after $28$ ($\ell^2$), with errors within $0.1$% of each other.
On $T_{\varepsilon,a}$ it did so on the three solves of T1 at $h = 2^{-9}$: from the paper's start the logged max residual fell from $2.4 \times 10^{-2}$ to $2.3 \times 10^{-8}$ in five steps, then to $8.3 \times 10^{-9}$ and $7.3 \times 10^{-9}$, where it stopped, three times the tolerance $10^{-10} \max f = 2.2 \times 10^{-9}$.
An estimate, not a measurement, puts the rounding error of $T_{\varepsilon,a}$ at the vertices next to the boundary near that level: there $r = h$, the five-point weights sum to $64 / (3 h^2)$ in absolute value, and with $u \le e$ one second difference carries $1.7 \times 10^{-9}$, which the determinant multiplies by twice a second derivative of up to $2 e$.

#### Finding 10: Table 3's first order rests on $\delta_a$ at $h = 2^{-5}$, which the paper does not print

On T20 our first observed order differs from the paper's by $+0.26$ for $T_{\varepsilon,a}$ and $+0.35$ for $T_{\varepsilon,f}$, both from the row $h = 2^{-5}$, the only one where Table 1 prints no $P$; from $2^{-6}$ on the orders differ by at most $0.13$.
At $h = 2^{-5}$ the printed $5.67 \times 10^{-4}$ and $5.50 \times 10^{-4}$ lie between the rows of our rules for $\delta_a$: $6.777 \times 10^{-4}$ and $6.957 \times 10^{-4}$ from the main rule, $4.264 \times 10^{-4}$ and $4.154 \times 10^{-4}$ from $\delta_a = h^{1/2}$, $4.114 \times 10^{-4}$ and $9.718 \times 10^{-4}$ from $\delta_a = \delta_m$.
The variant $\delta_a = h^{1/2}$ comes within $0.2$ of the paper's orders through $h = 2^{-8}$ for $T_{\varepsilon,f}$ ($-0.197$, $-0.09$, $+0.03$) but not for $T_{\varepsilon,a}$ ($-0.31$ at the first); the rules were fixed before the runs, and the variant stays a variant.
Table 1 (bottom) does not hinge on the rule: on its rows that the variants run, $h = 2^{-6}$ to $2^{-8}$, $T_{\varepsilon,a}$ stays at the order-of-magnitude level in $L^\infty$ (`max_err_half`) under both, with ratios $1.04$ to $1.18$ and orders that differ from the paper's by $-0.07$ and $-0.12$ for $\delta_a = \delta_m$, and ratios $0.90$ to $0.93$ and orders that differ by $+0.03$ and $+0.01$ for $\delta_a = h^{1/2}$.

#### Finding 11: on T2 our filter does not improve on $T_{\varepsilon,m}$

Our $T_{\varepsilon,f}$ error on T2 is within $1.6$% of our $T_{\varepsilon,m}$ error at every $h$, and within $0.02$% from $2^{-7}$ on; the paper's is $0.54$, $0.58$, $0.94$ and $0.95$ times its own $T_{\varepsilon,m}$.
Our $T_{\varepsilon,m}$ is already $1.35$ to $1.70$ times the paper's here (Finding 3), and our $T_{\varepsilon,a}$ $1.66$ to $1.74$ times at the vertices; so the coarse rows of $T_{\varepsilon,f}$, where the paper's filter gains most, leave the band.
The active sets are $0.85$ to $1.33$ times the printed ones on the converged rows.

### Cost of $T_{\varepsilon,a}$ and $T_{\varepsilon,f}$

On one thread in the receipt, a solve at $h = 2^{-9}$ took $516$ s ($T_{\varepsilon,a}$) and $386$ s ($T_{\varepsilon,f}$) on T1 and $865$ s and $733$ s on T20, against $116$ s to $163$ s for $T_{\varepsilon,m}$ alone; at $2^{-8}$ $28$ s to $62$ s, and $119$ s and $510$ s on T2, where $T_{\varepsilon,f}$ took $118$ steps.
The Jacobian of $T_{\varepsilon,a}$ has entries of both signs, so it is not an M-matrix; its systems go to BiCGSTAB with Jacobi scaling, then GMRES, then LU, as those of $T_{\varepsilon,m}$ do, and the receipt does not record which of them solved each step.
