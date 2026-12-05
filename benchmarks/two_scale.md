# Two-scale method: published versus ours

`FETwoScale` (`Newton` on `TwoScale`, P1 elements) against Nochetto, Ntogkas and Zhang, Math. Comp. 88 (2019), Section 6.2, Tables 1 and 2, read from the journal PDF (`sources.md`, section 11).
**Levels (ADR 0002): order of magnitude on Table 1 (top), T1**, ratios $0.98$ to $1.30$, and **on Table 2, T2**, ratios $1.35$ to $1.70$, both with one observed order at the $0.2$ threshold; **exact on Table 1 (bottom), T20**, where all four errors agree with the printed digits at the coarse scale read off the paper's Figure 2.
The paper prints rates for the coarse scale $\delta$ and the angle step $\theta$, not constants; the constants below were fixed before the runs, from the printed number of points $P$ and from the paper's Figure 2, and the exact match on T20 holds only within about $1$% of the constant read off that figure (Finding 2).
The filtered two-scale scheme of Nochetto and Ntogkas (SIAM J. Sci. Comput. 41 (2019) B295-B319), which the issue lists as optional, is not implemented.

## Receipts

- `two_scale.csv`, written by `run_two_scale.py --variants` on a100server at commit 8b6fcc1, clean checkout (`just remote-bg two-scale env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_two_scale.py --variants`), $12$ worker processes with one thread each, on a server shared with other jobs (load average above $100$ on $128$ cores, so the times are noisy).
  $36$ solves: T1, T20 and T2 at the paper's $h = 2^{-5}$ to $2^{-8}$ ($n = 32$ to $256$ cells per side) with the constants of the tables (`setting` `paper`), and the variants of Finding 2 and 3.
  Each row holds $\delta$, $\delta / h$, $\theta$, the frames $D$, the points $4 D$ and the paper's count $4 (D - 1)$ next to the printed $P$, the max error at the mesh vertices (`max_err_nodes`, `evaluate`'s `max`), the printed error and the ratio, the max error over the shared $201 \times 201$ grid through the P1 function (`max_err_grid`), the Newton steps next to the printed ones, whether Newton converged, the final max residual, the smallest $\rho \delta / h$ and the time.
  Every solve is an MLflow run named `n=<n> setting=<setting>` in `maesolvers-two_scale-<problem>`.
- A development run at commit 62f02e7 without MLflow (log `two-scale-dev1.log` in the data directory on a100server), before the variants `radius=6.40`, `radius=6.50` and `radius=7.00` were added, gave the same errors as `two_scale.csv` in the $24$ rows the two share.

The tables below are columns of the CSV, with the ratios ours over the published value and the observed orders $\log_2(e_h / e_{h/2})$.

## Conventions

- Grid: $\Omega = (0, 1)^2$ with $n = 1/h$ cells per side, which the paper states through its $N = (n + 1)^2$ vertices (ADR 0001); the mesh cuts each square along its diagonal from lower left to upper right, as in the paper's Figure 2 (`box_mesh`).
- Norm: the max error at the mesh vertices; the paper's "$L^\infty$-error" does not say where it is taken, and on T2 only the vertices fit (Finding 3).
- Discretisation: the paper's (2.1) and (2.4), with one $\rho$ per vertex, $\rho \delta = \min(\delta, \operatorname{dist}(x_i, \partial \Omega))$, exact on the square; the frames $k \theta$, $k = 0, \dots, D - 1$, with $D = \lceil (\pi / 2) / \theta \rceil$, and their perpendiculars, the construction Figure 2 shows (`sources.md`, section 11).
- Constants (`sources.md`, section 11): T1 and T2 take $\delta = h^{1/2}$ and $\theta = (\pi / 2) (\sqrt 2 h)^{1/2}$, `FETwoScale`'s defaults; T20 takes $\delta = 6.45 h_7 (h / h_7)^{4/5}$, $h_7 = 2^{-7}$, the radius of Figure 2 at the stated rate, and $\theta = (\sqrt 2 h)^{2/5}$.
  Every row reproduces the printed $P$, which `run_two_scale.py` asserts.
- Solver: semi-smooth Newton with the paper's slant derivatives ($H^+ = 1$ on a positive difference, $H^- = -1$ on a nonpositive one), the step halved until the max residual decreases, stopped when the max residual is at most $10^{-10} \max(1, \max f)$, from the P1 Galerkin solution of $\Delta u_0 = 2 \sqrt f$ at every $h$.
  The paper damps on the $L^2$ residual, stops when it has fallen by $10^{-8}$, and starts from $\Delta u_0 = \sqrt{2 f}$ on the coarsest mesh and from the previous mesh's solution on the finer ones of Table 1.
  The discrete solution is unique (the paper's Lemma 3.1), so these choices change the Newton steps, not the errors (Finding 4).

## Table 1 (top), T1: order of magnitude

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ |
|---|---|---|---|---|
| $P$ (paper, ours) | $16$, $16$ | $24$, $24$ | $36$, $36$ | $52$, $52$ |
| paper | $5.4 \times 10^{-3}$ | $2.8 \times 10^{-3}$ | $1.5 \times 10^{-3}$ | $7.8 \times 10^{-4}$ |
| ours | $6.995 \times 10^{-3}$ | $3.166 \times 10^{-3}$ | $1.544 \times 10^{-3}$ | $7.660 \times 10^{-4}$ |
| ratio | $1.30$ | $1.13$ | $1.03$ | $0.98$ |
| Newton steps (paper, ours) | $8$, $4$ | $7$, $5$ | $7$, $6$ | $8$, $6$ |

Observed orders: ours $1.14$, $1.04$, $1.01$; the paper's $0.95$, $0.90$, $0.94$; they differ by $0.196$, $0.14$ and $0.07$, within the $0.2$ of ADR 0002, the first at the threshold: the paper's two printed digits alone leave its first order between $0.91$ and $0.99$, so the difference could be anywhere from $0.16$ to $0.24$.
Ours approaches the paper's as $h$ falls and matches it to the printed digits at $h = 2^{-7}$ only.

## Table 1 (bottom), T20: exact

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ |
|---|---|---|---|---|
| $P$ (paper, ours) | $20$, $20$ | $28$, $28$ | $36$, $36$ | $48$, $48$ |
| $\delta / h$ | $4.89$ | $5.62$ | $6.45$ | $7.41$ |
| paper | $4.0 \times 10^{-3}$ | $1.9 \times 10^{-3}$ | $9.0 \times 10^{-4}$ | $5.7 \times 10^{-4}$ |
| ours | $3.978 \times 10^{-3}$ | $1.860 \times 10^{-3}$ | $9.047 \times 10^{-4}$ | $5.666 \times 10^{-4}$ |
| ratio | $0.99$ | $0.98$ | $1.00$ | $0.99$ |
| Newton steps (paper, ours) | $10$, $5$ | $9$, $7$ | $9$, $9$ | $9$, $11$ |

Every value rounds to the printed one; observed orders $1.10$, $1.04$, $0.68$ against $1.07$, $1.08$, $0.66$.
`tests/test_reproduction.py` pins $h = 2^{-5}$ and $2^{-6}$.

## Table 2, T2: order of magnitude

| $h$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ |
|---|---|---|---|---|
| $P$ (paper, ours) | $16$, $16$ | $24$, $24$ | $36$, $36$ | $52$, $52$ |
| paper | $8.3 \times 10^{-3}$ | $5.0 \times 10^{-3}$ | $3.3 \times 10^{-3}$ | $2.0 \times 10^{-3}$ |
| ours | $1.118 \times 10^{-2}$ | $7.316 \times 10^{-3}$ | $4.911 \times 10^{-3}$ | $3.391 \times 10^{-3}$ |
| ratio | $1.35$ | $1.46$ | $1.49$ | $1.70$ |
| over the shared grid | $9.08 \times 10^{-2}$ | $6.39 \times 10^{-2}$ | $3.15 \times 10^{-2}$ | $4.99 \times 10^{-3}$ |
| Newton steps (paper, ours) | $8$, $7$ | $15$, $11$ | $18$, $12$ | $50$, $33$ |

Observed orders: ours $0.61$, $0.58$, $0.53$; the paper's $0.73$, $0.60$, $0.72$; they differ by $0.12$, $0.02$ and $0.19$, the last at the threshold: the paper's printed $3.3$ and $2.0$ leave its order between $0.66$ and $0.78$, so the difference could be anywhere from $0.13$ to $0.25$.
The ratio grows as $h$ falls, from $1.35$ to $1.70$, so at a finer $h$ this table would likely leave the order-of-magnitude band.

## Findings

### Finding 1: the paper's $P$ counts $4$ points fewer than the stencil has

The paper defines $P = 4 (D - 1)$ as "the number of points $x_i \pm \delta v_j$" for "$D$ directions $v_j$ in a quarter circle dictated by $\theta$", but its Figure 2 draws $4 D = 40$ stencil ends at $h = 2^{-7}$ where $P = 36$, and the text calls them "the thirty-six directions" (`sources.md`, section 11).
With $D$ frames of two directions each, a vertex uses $4 D$ points, `info["points"]`; the CSV holds both counts, and the rule for $\theta$ is chosen so that $4 (D - 1)$ is the printed $P$ at every $h$.
The figure also fixes the construction of the frames: steps of $\theta$ from the axis, the last frame short of $90^\circ$, not $D$ frames spread evenly over the quarter circle.

### Finding 2: the match on T20 depends on the constant of $\delta$ to about $1$%

The paper gives T20's coarse scale only as $\delta = O(h^{4/5})$, and Figure 2 at $h = 2^{-7}$ as "$\delta / h \approx 7$"; the stencil ends in the figure lie at $6.42 h$ to $6.47 h$ from the centre, so the main rows take $6.45 h$ there and the stated rate elsewhere.
The variants of the CSV move only that constant (rows by `setting`, ratios to the printed errors):

| setting | $\delta / h$ at $2^{-7}$ | $2^{-5}$ | $2^{-6}$ | $2^{-7}$ | $2^{-8}$ | printed digits matched |
|---|---|---|---|---|---|---|
| `radius=6.40` | $6.40$ | $0.98$ | $0.97$ | $1.00$ | $1.00$ | $2$ of $4$ |
| `paper` | $6.45$ | $0.99$ | $0.98$ | $1.00$ | $0.99$ | $4$ of $4$ |
| `radius=6.50` | $6.50$ | $1.01$ | $0.99$ | $1.00$ | $1.03$ | $3$ of $4$ |
| `radius=7.00` | $7$ | $1.12$ | $0.93$ | $0.97$ | $0.89$ | $0$ of $4$ |
| `delta=h^(4/5)` | $2.64$ | $1.02$ | $1.43$ | $3.52$ | $3.29$ | $0$ of $4$ |

So the exact level holds at the radius measured from the figure, and moving it by $0.05 h$, just past the spread of the measurement, moves one or two of the four values off the printed digits while every ratio stays within $0.97$ to $1.03$.
The text's $\delta / h \approx 7$, the only constant the paper states, is a mismatch by ADR 0002: its ratios, $0.89$ to $1.12$, are in the band, but its first observed order, $1.34$, differs from the paper's $1.07$ by $0.26$ (then $1.03$ and $0.77$ against $1.08$ and $0.66$).
The error does not vary smoothly with $\delta$ at this precision (at $h = 2^{-8}$, $5.69 \times 10^{-4}$, $5.67 \times 10^{-4}$ and $5.89 \times 10^{-4}$ for the three radii), as the stencil ends move across the triangles.
The rate with the constant $1$, $\delta = h^{4/5}$, is a mismatch: with $\delta / h$ of $2$ to $3$ the error rises between $h = 2^{-6}$ and $2^{-7}$ and ends $3.3$ times the printed one.
The variants `radius=6.40`, `radius=6.50` and `radius=7.00` were added after the development run, as sensitivity checks; they change no setting of the main rows.

### Finding 3: on T2 the error is set at the corner, at the vertices

T2's gradient blows up at the corner $(1, 1)$, where $f$ is infinite.
The variant $\delta = (\sqrt 2 h)^{1/2}$, $19$% longer than $h^{1/2}$, gives the same max error to four digits at every $h$: the largest error sits at vertices next to the corner, whose $\rho \delta$ is their distance to the boundary, whatever $\delta$ is.
Over the shared grid, through the P1 function, the error is $9.08 \times 10^{-2}$ at $h = 2^{-5}$, eleven times the printed $8.3 \times 10^{-3}$, from the corner cell, where the P1 interpolant cannot follow $u$; so the paper's "$L^\infty$-error" fits the vertices, and the CSV compares those.
Our errors are $1.35$ to $1.70$ times the printed ones and fall more slowly, at orders $0.53$ to $0.61$ against $0.60$ to $0.73$; we have no explanation from the paper, which evaluates $f$ at the vertices as we do and treats T2 with the constants of T1.
On T1 the same variant changes the errors by $-4$% to $9$% (ratios $1.02$ to $1.24$), so the unprinted constant of $h^{1/2}$ does not account for T1's ratio of $1.30$ at $h = 2^{-5}$ either.

### Finding 4: the Newton steps are not comparable

Ours takes $4$ to $6$ steps on T1, $5$ to $11$ on T20 and $7$ to $33$ on T2, against the paper's $7$ to $8$, $9$ to $10$ and $8$ to $50$.
The paper starts the finer meshes of Table 1 from the previous mesh's solution and damps and stops on the $L^2$ residual; ours starts every mesh from $\Delta u_0 = 2 \sqrt f$ (where the paper's Galerkin start, used for Table 2 and the coarsest mesh, solves $\Delta u_0 = \sqrt{2 f}$), halves the step on the max residual and stops on an absolute max residual.
Every row converged, so the errors are those of the unique discrete solution, up to a max residual of at most $1.3 \times 10^{-8}$ on T2 (at $h = 2^{-7}$, where $f$ reaches about $2 \times 10^3$ next to the corner; $1.6 \times 10^{-9}$ and $1.9 \times 10^{-9}$ at $2^{-8}$) and below $5 \times 10^{-10}$ on T1 and T20.
Like the paper's, our count grows on T2 as $h$ falls ($7$ to $33$ against $8$ to $50$).

## Cost

A timing on a100server at commit 8b6fcc1, one thread, on T1 from the Poisson start (the script and its output are `two-scale-timing.py` and `two-scale-timing.log` in the logs directory of the data directory), gives:

| $h$ | unknowns | `discretize` | whole solve | one Newton system, `solve_linear` | the same by `spsolve` |
|---|---|---|---|---|---|
| $2^{-6}$ | $3969$ | $2.41$ s | $2.32$ s | $0.01$ s | $2.57$ s |
| $2^{-7}$ | $16129$ | $12.01$ s | $13.70$ s | $0.10$ s | $114.90$ s |

The Jacobian has at most $13$ nonzeros per row (the centre and the three vertices around each of the four ends of the active frame), but they reach $\delta / h$ cells away, so SuperLU fills in; BiCGSTAB with Jacobi scaling (`TwoScale.solve_linear`, through `solve_m_matrix`) solves the same system to a relative residual of $2.3 \times 10^{-10}$ a thousand times faster.
The whole solve is then nearly all `discretize`, which locates the $4 D$ stencil ends of every vertex in the mesh (scikit-fem's element finder) and assembles the second differences once.
In the receipt a solve at $h = 2^{-8}$ takes $72$ s to $107$ s; the paper reports $90$ s at $h = 2^{-7}$ for T1 in MATLAB, $3$% of it for locating the points and $42.7$% for the linear solves.
