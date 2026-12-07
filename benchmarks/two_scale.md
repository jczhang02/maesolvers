# Two-scale method: published versus ours

`FETwoScale` (`Newton` on `TwoScale`, P1 elements) against Nochetto, Ntogkas and Zhang, Math. Comp. 88 (2019), Section 6.2, Tables 1 and 2, and against the $T_{\varepsilon,m}$ columns of Nochetto and Ntogkas, SIAM J. Sci. Comput. 41 (2019), Tables 1 and 4, which hold the same operator and add $h = 2^{-9}$ on T1 and T20, read from the journal PDFs (`sources.md`, sections 11 and 12).
Levels (ADR 0002), each over every $h$ its table prints:

| problem | Math. Comp. | SISC, $T_{\varepsilon,m}$ |
|---|---|---|
| T1 | Table 1 (top), $h = 2^{-5}$ to $2^{-8}$: **order of magnitude**, ratios $0.98$ to $1.30$ | Table 1 (top), $h = 2^{-6}$ to $2^{-9}$: **mismatch**; the paper's error saturates at $2^{-9}$, ours does not (Finding 6) |
| T20 | Table 1 (bottom): **order of magnitude**, ratios $0.98$ to $1.01$; exact at the coarse scale read off Figure 2, $\delta = 6.45 h_7 (h / h_7)^{4/5}$, but not across the figure's spread, and a mismatch at the $\delta / h \approx 7$ the text states (Finding 2) | Table 1 (bottom), $h = 2^{-6}$ to $2^{-9}$: **order of magnitude**, ratios $0.98$ to $1.06$ |
| T2 | Table 2: **order of magnitude**, ratios $1.35$ to $1.70$ | Table 4, the same values: **order of magnitude** |

The Math. Comp. paper states the scales as $\delta = h^\alpha$ and $\theta = h^\beta$, which reads as the constant $1$, but its own number of points $P$ and its Figure 2 contradict that; the constants of the main rows were fixed before the runs from $P$ and Figure 2, and the literal statement runs as a variant (Finding 5).
The accurate operator $T_{\varepsilon,a}$ and the filtered scheme $T_{\varepsilon,f}$ of the SISC paper, the other columns of its tables, are not implemented; issue #130 proposes them as a follow-up of issue #39.

## Receipts

- `two_scale.csv`, written by `run_two_scale.py --variants` on a100server at commit f1ac2d9, clean checkout (`just remote-bg two-scale-r2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_two_scale.py --variants --processes 16 --out /jczhang02/maesolvers-data/data/feat-two-scale-two_scale.csv`, log `two-scale-r2.log` in the logs directory of the data directory), $16$ worker processes with one thread each, on a server shared with other jobs (load average near $50$ on $128$ cores, so the times are noisy).
  $75$ solves: T1, T20 and T2 at the paper's $h = 2^{-5}$ to $2^{-8}$ ($n = 32$ to $256$ cells per side) with the constants of the tables (`setting` `paper`), T1 and T20 also at the SISC paper's $h = 2^{-9}$ ($n = 512$, `table` `SISC 1 (top)` and `SISC 1 (bottom)`), and the variants of Findings 2, 3 and 5.
  Each row holds $\delta$, $\delta / h$, $\theta$, the frames $D$, the points $4 D$ and the paper's count $4 (D - 1)$ next to the printed $P$ (empty at $h = 2^{-9}$, where the SISC paper prints none for $T_{\varepsilon,m}$), the max error at the mesh vertices (`max_err_nodes`, `evaluate`'s `max`), the printed error and the ratio, the max error over the shared $201 \times 201$ grid through the P1 function (`max_err_grid`), the Newton steps next to the printed ones, whether Newton converged, the final max residual, the smallest $\rho \delta / h$ and the time.
  Every solve is an MLflow run named `n=<n> setting=<setting>` in `maesolvers-two_scale-<problem>`, tagged with commit f1ac2d9.
- The $36$ rows of the previous receipt, at commit 8b6fcc1 (log `two-scale.log`), are rows of this one, and agree with it in every column but the time (`two-scale-r2-diff.py` and its log `two-scale-r2-diff.log`: $0$ differing fields).
  A development run at commit 62f02e7 without MLflow (log `two-scale-dev1.log`) gave the same errors in the $24$ rows it shares with both.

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
On T1 the literal statement is at the level of the main rows (ratios $0.85$ to $1.13$ against $0.98$ to $1.30$), with twice the frames the printed $P$ counts; on T20 its stencil, $2$ to $3$ cells long, raises the error between $h = 2^{-6}$ and $2^{-7}$ and ends more than $3$ times the printed one.

### Finding 6: at $h = 2^{-9}$ T1 does not saturate as the SISC paper's does

The SISC paper's $T_{\varepsilon,m}$ error on T1 falls from $7.8 \times 10^{-4}$ at $h = 2^{-8}$ to $6.4 \times 10^{-4}$ at $2^{-9}$, an order of $0.29$, and the paper puts that down to the boundary layer of $T_{\varepsilon,m}$, whose error is bounded by $C \lVert u \rVert_{W^2_\infty} \delta_m$, "already of order $10^{-2}$" at $h = 2^{-9}$ (`sources.md`, section 12).
Ours falls from $7.660 \times 10^{-4}$ to $3.813 \times 10^{-4}$, an order of $1.01$, the same as on the coarser meshes; the ratio is $0.60$ and the orders differ by $0.72$, so SISC Table 1 (top) is a mismatch by ADR 0002 on this row alone.
Over the shared grid ours is $3.833 \times 10^{-4}$, so the norm does not explain it.
The SISC paper prints neither $P$ nor $\delta_m$ nor $\theta_m$ for this row; we extend the rules of the Math. Comp. rows ($\delta = h^{1/2}$, $\delta / h = 22.6$, $D = 20$), and do not know the paper's.
We did not locate our largest error; the barrier bound is an upper bound, so an error below it does not contradict the paper's analysis, only its printed number.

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
  `FETwoScaleFiltered` and `Newton` start from $\Delta u_0 = 2 \sqrt f$ at every $h$; the variant `start=2sqrt(f)` runs that.
  The variant `start=sqrt(2f)` starts T1 and T20 from $\Delta u_0 = \sqrt{2 f}$ at every $h$, Table 4's protocol; it was added after a smoke run at commit 06d052d (`tsf-smoke.py` in the logs directory), in which the chain of $T_{\varepsilon,f}$ on T1 stalled at $h = 2^{-6}$.
- Solver: the Newton iteration of $T_{\varepsilon,m}$ above (the step halved on the max residual, stopped at a max residual of $10^{-10} \max(1, \max f)$, at most $200$ steps), with the generalised Jacobian $\operatorname{diag}(1 - F') J_m + \operatorname{diag}(F') J_a$, $F' \in \{1, 0, -1/\sigma\}$, the slopes of the filter treated like the min of the frames; the linear systems by BiCGSTAB with Jacobi scaling, then GMRES, then LU (`solve_m_matrix`).
- Norm: the max error at the vertices, the paper's for $T_{\varepsilon,f}$ (Section 4.2); for $T_{\varepsilon,a}$ the paper takes $\lVert u - u^2_\varepsilon \rVert_{L^\infty(\Omega)}$ (Section 3.1), which `max_err_half` approximates on the vertices of the mesh of $2 n$ cells per side, four points per edge of a quadratic element.
