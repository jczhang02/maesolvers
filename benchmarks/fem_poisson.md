# The finite-element infrastructure: the Poisson solve on its meshes

Issue #35 adds `maesolvers.fem`: meshes of the catalogue domains, the Lagrange elements P1 and P2 on them, a Poisson solve, and the finite-element `Result`, whose nodes are the mesh vertices and whose `u` the shared grid reads (ADR 0007).
No paper is reproduced here, so none of the five levels of ADR 0002 applies: this file records the linear model problem every finite-element method of 0.3 starts from, the Poisson equation, solved and measured through that `Result` and `evaluate`, so that the methods start from known numbers.
`tests/test_fem.py` checks the same construction at small $n$, with loose lower bounds on the orders below, and a quadratic exact solution that P2 reproduces to rounding on a square, a disk and a cube; nothing is pinned.

Raw data: `fem_poisson.csv`, written by `run_fem_poisson.py` on a100server at commit 754012e (`just remote-bg fem-poisson env OMP_NUM_THREADS=8 python benchmarks/run_fem_poisson.py --out <data dir>`; the machine shared with other runs), which also logs every row to MLflow under `maesolvers-fem-poisson-T1`, `maesolvers-fem-poisson-expdisk`, `maesolvers-fem-poisson-T8` and `maesolvers-fem-poisson-T9`.
Those rows were all solved by SciPy's sparse direct solve: they carry `solver` direct, and `nan` in the columns that run did not record (`residual`, `direct_diff`, `direct_s`, `load_start`, `load_end`).
The rows of P2 on T9 solved by conjugate gradients (`solver` cg-jacobi and cg-ilu, issue #113) come from commit 21eeab0 (`just remote-bg w4-fem-poisson-cg-receipt env OMP_NUM_THREADS=8 python benchmarks/run_fem_poisson.py --select T9:cg-jacobi --select T9:cg-ilu --merge benchmarks/fem_poisson.csv --out <data dir>`, log `logs/w4-fem-poisson-cg-receipt.log`), which kept the other rows as they were and logged its six to `maesolvers-fem-poisson-T9`, `dofs` among them (#120).

## The setting

Each row solves $\Delta u = \Delta u_{\text{exact}}$ with $u = g$ at the boundary degrees of freedom, by `poisson(basis, source, boundary)` with P1 or P2 elements on `domain_mesh(problem.domain, n)`, makes the `Result` of `solution(basis, dofs)`, and measures it with `evaluate`.

- T1: $u = \exp(\lvert x \rvert^2 / 2)$ on $(0, 1)^2$, $g = u$; the mesh has the $(n + 1)^2$ nodes of `BoxGrid` with $h = 1/n$ (ADR 0001), each cell split into two triangles along the same diagonal.
- expdisk: the same $u$ on the unit disk, $g = u$; not a catalogue problem, the smooth case of a curved boundary.
  The mesh has $m = n/2$ rings of $6 k$ vertices, $h = 1/m = 2/n$, the outer ring on the circle.
- T8: the unit disk with $g = 0$ and $u = (\lvert x \rvert^2 - 1) / 2$, so $\Delta u = 2 = 2 \sqrt{f}$: this solve is the Poisson start of T8, whose solution is the exact solution of the Monge-Ampere problem.
- T9: $u = \exp(\lvert x \rvert^2 / 2)$ on $(0, 1)^3$, $g = u$; $(n + 1)^3$ vertices, each cell split into six tetrahedra.

`max` is taken at the vertices, the primary points of a finite-element result; `max_grid` on the shared grid ($201^2$ points in 2D, $51^3$ in 3D) through `u`, which continues the polynomial of the nearest boundary cell into the slivers between the disk's inscribed polygon and its circle; on the unit disk the grid has points there only up to $n = 32$ (Finding 3).
`eigmin` is the smallest eigenvalue of the P2 vertex Hessian at the interior vertices (the cell Hessians averaged over the cells around a vertex); the exact solution's is $1$ on every problem, at the origin for T1, expdisk and T9 and everywhere for T8.
The order is $\log_2$ of the ratio to the previous $n$ of the same degree.
Times are wall-clock seconds: `solve_s` for the assembly and the linear solve that `solver` names, `evaluate_s` for the whole of `evaluate`.
`solver` is the `solver` of `poisson`: direct, SciPy's sparse direct solve (SuperLU), or SciPy's conjugate gradients from zero to a relative residual of $10^{-10}$, preconditioned by the diagonal (cg-jacobi) or by SciPy's incomplete LU with a drop tolerance of $10^{-2}$ and a fill factor of $4$ (cg-ilu); `iterations` and `residual` are the steps of conjugate gradients and the relative residual they reach.
A row solved by conjugate gradients on a mesh that also has a direct row solves the same system directly in the same run, and records the time of that solve (`direct_s`) and the largest difference of the two solutions (`direct_diff`); `load_start` and `load_end` are the machine's 1-minute load average at the start and the end of the row.

## Results

T1, $(0, 1)^2$, $201^2$ shared points:

| degree | $n$ | vertices | dofs | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `evaluate_s` |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | $8$ | $81$ | $81$ | $7.58 \times 10^{-4}$ |  | $0.0259$ |  |  | $0.012$ | $0.43$ |
| P1 | $16$ | $289$ | $289$ | $1.91 \times 10^{-4}$ | $1.99$ | $7.17 \times 10^{-3}$ | $1.85$ |  | $0.0046$ | $0.27$ |
| P1 | $32$ | $1089$ | $1089$ | $4.80 \times 10^{-5}$ | $2.00$ | $1.89 \times 10^{-3}$ | $1.93$ |  | $0.024$ | $0.44$ |
| P1 | $64$ | $4225$ | $4225$ | $1.20 \times 10^{-5}$ | $2.00$ | $4.46 \times 10^{-4}$ | $2.08$ |  | $0.11$ | $0.38$ |
| P1 | $128$ | $16641$ | $16641$ | $3.00 \times 10^{-6}$ | $2.00$ | $1.15 \times 10^{-4}$ | $1.96$ |  | $0.56$ | $0.34$ |
| P1 | $256$ | $66049$ | $66049$ | $7.51 \times 10^{-7}$ | $2.00$ | $2.97 \times 10^{-5}$ | $1.95$ |  | $1.6$ | $0.31$ |
| P2 | $8$ | $81$ | $289$ | $3.21 \times 10^{-5}$ |  | $6.78 \times 10^{-4}$ |  | $1.027$ | $0.041$ | $0.32$ |
| P2 | $16$ | $289$ | $1089$ | $2.52 \times 10^{-6}$ | $3.67$ | $9.31 \times 10^{-5}$ | $2.86$ | $1.007$ | $0.025$ | $0.38$ |
| P2 | $32$ | $1089$ | $4225$ | $1.77 \times 10^{-7}$ | $3.83$ | $1.24 \times 10^{-5}$ | $2.91$ | $1.002$ | $0.088$ | $0.41$ |
| P2 | $64$ | $4225$ | $16641$ | $1.18 \times 10^{-8}$ | $3.91$ | $1.42 \times 10^{-6}$ | $3.13$ | $1$ | $0.73$ | $0.39$ |
| P2 | $128$ | $16641$ | $66049$ | $7.58 \times 10^{-10}$ | $3.96$ | $1.87 \times 10^{-7}$ | $2.92$ | $1$ | $4$ | $0.43$ |
| P2 | $256$ | $66049$ | $263169$ | $4.81 \times 10^{-11}$ | $3.98$ | $2.34 \times 10^{-8}$ | $3.00$ | $1$ | $44$ | $0.52$ |

expdisk, the unit disk, the points of the $201^2$ grid inside it:

| degree | $n$ | vertices | dofs | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `evaluate_s` |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | $8$ | $61$ | $61$ | $2.93 \times 10^{-3}$ |  | $0.029$ |  |  | $0.01$ | $0.28$ |
| P1 | $16$ | $217$ | $217$ | $8.49 \times 10^{-4}$ | $1.79$ | $8.29 \times 10^{-3}$ | $1.81$ |  | $0.013$ | $0.31$ |
| P1 | $32$ | $817$ | $817$ | $2.27 \times 10^{-4}$ | $1.90$ | $2.24 \times 10^{-3}$ | $1.89$ |  | $0.02$ | $0.29$ |
| P1 | $64$ | $3169$ | $3169$ | $5.75 \times 10^{-5}$ | $1.98$ | $5.84 \times 10^{-4}$ | $1.94$ |  | $0.11$ | $0.29$ |
| P1 | $128$ | $12481$ | $12481$ | $1.62 \times 10^{-5}$ | $1.82$ | $1.47 \times 10^{-4}$ | $1.99$ |  | $0.35$ | $0.3$ |
| P1 | $256$ | $49537$ | $49537$ | $4.58 \times 10^{-6}$ | $1.83$ | $3.69 \times 10^{-5}$ | $2.00$ |  | $2.5$ | $0.28$ |
| P2 | $8$ | $61$ | $217$ | $3.81 \times 10^{-4}$ |  | $9.72 \times 10^{-4}$ |  | $1.034$ | $0.0057$ | $0.24$ |
| P2 | $16$ | $217$ | $817$ | $6.40 \times 10^{-5}$ | $2.57$ | $1.47 \times 10^{-4}$ | $2.73$ | $1.008$ | $0.013$ | $0.3$ |
| P2 | $32$ | $817$ | $3169$ | $9.18 \times 10^{-6}$ | $2.80$ | $2.01 \times 10^{-5}$ | $2.87$ | $1.002$ | $0.067$ | $0.33$ |
| P2 | $64$ | $3169$ | $12481$ | $1.24 \times 10^{-6}$ | $2.88$ | $2.52 \times 10^{-6}$ | $2.99$ | $1.001$ | $0.53$ | $0.25$ |
| P2 | $128$ | $12481$ | $49537$ | $1.67 \times 10^{-7}$ | $2.90$ | $3.25 \times 10^{-7}$ | $2.96$ | $1$ | $3.8$ | $0.45$ |
| P2 | $256$ | $49537$ | $197377$ | $2.20 \times 10^{-8}$ | $2.92$ | $4.28 \times 10^{-8}$ | $2.92$ | $1$ | $48$ | $0.52$ |

T8, the unit disk with $g = 0$:

| degree | $n$ | vertices | dofs | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `evaluate_s` |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | $8$ | $61$ | $61$ | $1.46 \times 10^{-3}$ |  | $0.0143$ |  |  | $0.011$ | $0.61$ |
| P1 | $16$ | $217$ | $217$ | $5.06 \times 10^{-4}$ | $1.53$ | $3.80 \times 10^{-3}$ | $1.91$ |  | $0.01$ | $0.51$ |
| P1 | $32$ | $817$ | $817$ | $1.60 \times 10^{-4}$ | $1.66$ | $9.83 \times 10^{-4}$ | $1.95$ |  | $0.027$ | $0.51$ |
| P1 | $64$ | $3169$ | $3169$ | $4.85 \times 10^{-5}$ | $1.73$ | $2.49 \times 10^{-4}$ | $1.98$ |  | $0.1$ | $0.61$ |
| P1 | $128$ | $12481$ | $12481$ | $1.42 \times 10^{-5}$ | $1.77$ | $6.25 \times 10^{-5}$ | $2.00$ |  | $0.71$ | $0.51$ |
| P1 | $256$ | $49537$ | $49537$ | $4.08 \times 10^{-6}$ | $1.80$ | $1.58 \times 10^{-5}$ | $1.99$ |  | $5$ | $0.78$ |
| P2 | $8$ | $61$ | $217$ | $6.33 \times 10^{-3}$ |  | $8.59 \times 10^{-3}$ |  | $0.7067$ | $0.12$ | $0.48$ |
| P2 | $16$ | $217$ | $817$ | $1.53 \times 10^{-3}$ | $2.05$ | $2.14 \times 10^{-3}$ | $2.00$ | $0.6875$ | $0.02$ | $0.62$ |
| P2 | $32$ | $817$ | $3169$ | $3.77 \times 10^{-4}$ | $2.02$ | $5.30 \times 10^{-4}$ | $2.02$ | $0.6766$ | $0.034$ | $0.51$ |
| P2 | $64$ | $3169$ | $12481$ | $9.35 \times 10^{-5}$ | $2.01$ | $1.32 \times 10^{-4}$ | $2.01$ | $0.671$ | $0.58$ | $0.59$ |
| P2 | $128$ | $12481$ | $49537$ | $2.33 \times 10^{-5}$ | $2.01$ | $3.29 \times 10^{-5}$ | $2.00$ | $0.6681$ | $5.9$ | $0.61$ |
| P2 | $256$ | $49537$ | $197377$ | $5.81 \times 10^{-6}$ | $2.00$ | $8.17 \times 10^{-6}$ | $2.01$ | $0.6667$ | $49$ | $1.2$ |

T9, $(0, 1)^3$, $51^3$ shared points:

| degree | $n$ | vertices | dofs | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `evaluate_s` |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | $4$ | $125$ | $125$ | $7.39 \times 10^{-3}$ |  | $0.248$ |  |  | $0.047$ | $7.3$ |
| P1 | $8$ | $729$ | $729$ | $2.24 \times 10^{-3}$ | $1.72$ | $0.0798$ | $1.63$ |  | $0.19$ | $8.3$ |
| P1 | $16$ | $4913$ | $4913$ | $5.72 \times 10^{-4}$ | $1.97$ | $0.0207$ | $1.94$ |  | $1.1$ | $7.9$ |
| P1 | $32$ | $35937$ | $35937$ | $1.45 \times 10^{-4}$ | $1.98$ | $5.60 \times 10^{-3}$ | $1.89$ |  | $39$ | $9.4$ |
| P2 | $4$ | $125$ | $729$ | $2.10 \times 10^{-3}$ |  | $0.0174$ |  | $1.178$ | $0.025$ | $7.4$ |
| P2 | $8$ | $729$ | $4913$ | $2.28 \times 10^{-4}$ | $3.20$ | $2.76 \times 10^{-3}$ | $2.66$ | $1.039$ | $0.94$ | $8$ |
| P2 | $16$ | $4913$ | $35937$ | $1.93 \times 10^{-5}$ | $3.56$ | $3.31 \times 10^{-4}$ | $3.06$ | $1.009$ | $95$ | $8.6$ |

T9, P2 by conjugate gradients (the rows above solve directly), at commit 21eeab0; the order is to the previous $n$ of the same solver, `direct_s` and `direct_diff` from the direct solve of the same system in the same run (Finding 4):

| `solver` | $n$ | unknowns | `iterations` | `residual` | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `direct_s` | `direct_diff` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cg-jacobi | $8$ | $3375$ | $73$ | $9.91 \times 10^{-11}$ | $2.28 \times 10^{-4}$ |  | $2.76 \times 10^{-3}$ |  | $1.039$ | $0.069$ | $0.17$ | $4.27 \times 10^{-10}$ |
| cg-jacobi | $16$ | $29791$ | $146$ | $8.54 \times 10^{-11}$ | $1.93 \times 10^{-5}$ | $3.56$ | $3.31 \times 10^{-4}$ | $3.06$ | $1.009$ | $0.71$ | $17.6$ | $8.62 \times 10^{-10}$ |
| cg-jacobi | $32$ | $250047$ | $284$ | $9.93 \times 10^{-11}$ | $1.41 \times 10^{-6}$ | $3.77$ | $4.38 \times 10^{-5}$ | $2.92$ | $1.002$ | $9.3$ |  |  |
| cg-ilu | $8$ | $3375$ | $16$ | $5.59 \times 10^{-11}$ | $2.28 \times 10^{-4}$ |  | $2.76 \times 10^{-3}$ |  | $1.039$ | $0.11$ | $0.15$ | $2.65 \times 10^{-10}$ |
| cg-ilu | $16$ | $29791$ | $32$ | $7.41 \times 10^{-11}$ | $1.93 \times 10^{-5}$ | $3.56$ | $3.31 \times 10^{-4}$ | $3.06$ | $1.009$ | $2.3$ | $17.9$ | $1.01 \times 10^{-9}$ |
| cg-ilu | $32$ | $250047$ | $73$ | $8.12 \times 10^{-11}$ | $1.41 \times 10^{-6}$ | $3.77$ | $4.38 \times 10^{-5}$ | $2.92$ | $1.002$ | $54$ |  |  |

The CSV also has `rms`, `rms_grid`, the number of cells and unknowns, `nonconvex_fraction` (zero in every P2 row) and the times to build the mesh and the `Solution`.
The machine was shared with other runs, so the times are indicative only: the first run, stopped in Finding 4, took $9$ to $15$ s for the P2 solves at $n = 256$ in 2D, $16$ s for P2 at $n = 16$ in 3D, and $0.11$ to $0.22$ s and $1.7$ to $2.1$ s for `evaluate` in 2D and 3D, on a quieter machine.
Its rows agree with this receipt's to the digits it printed; the commits between the two changed only how the points are searched in blocks, the tests and the documentation.
The commits after 754012e change no number here: besides types, tests and documentation, they make `lagrange_basis`, `interpolant` and `solution` refuse a mesh that is not affine, which `domain_mesh` never makes, and let `poisson` choose its linear solve (#113), whose default solves every direct row as before.
An A/B digest checks that: `logs/w4-fem-poisson-cg-ab.py` in the data directory hashes the default `poisson` solution on $17$ meshes (T1 and the unit disk, P1 and P2, up to $n = 128$; every T9 mesh of the direct rows), the Poisson start of `C0IP` on $4$ and two `FEC0IP` solves, at 03b1554 and at bdf2730, and the $23$ digests are identical (`logs/w4-fem-poisson-cg-ab-compare.log`; at f57e61d too, `logs/w4-fem-poisson-cg-ab-compare-f57e61d.log`).

## What the numbers say

1. The elements converge at their order, at the vertices and on the shared grid.
   P1 converges at order $2$: exactly on T1's uniform mesh, at $1.8$ to $2.0$ at the vertices of expdisk's unstructured mesh, as the $h^2 \lvert \log h \rvert$ of the max norm allows, and on the grid at $1.85$ to $2.08$ on T1, $1.81$ to $2.00$ on expdisk, $1.91$ to $2.00$ on T8 and $1.63$ to $1.94$ on T9, lowest between the two coarsest meshes.
   P2 converges at order $3$ on the grid on T1, expdisk and T9 ($3.00$ on T1, $2.92$ on the disk at $n = 256$; $3.06$ on T9 at $n = 16$, after $2.66$ at $n = 8$ and before $2.92$ at $n = 32$), and at expdisk's vertices; on T8 it converges at order $2.0$ on the grid and at the vertices, since T8's data hold on the circle only (Finding 2).
   At the vertices of the uniform box meshes it converges at order $4$ ($3.98$ on T1 at $n = 256$; $3.56$ on T9 at $n = 16$ and $3.77$ at $n = 32$, still rising), the superconvergence of P2 at the vertices of a uniform mesh: there `max`, the primary error at the nodes (ADR 0007), falls faster than the element's order, so a P2 method on a box is best read with `max_grid` beside it.
2. On a curved boundary, data that hold only on the curve cost order $h^2$, and with P2 a Hessian error of order $1$.
   T8's $g = 0$ holds on the circle, but the mesh's boundary is the inscribed polygon, where the solution $(\lvert x \rvert^2 - 1)/2$ dips to about $-c^2/8$ at the midpoint of an edge of length $c$.
   The polygon's Poisson problem with $g = 0$ has another solution, within order $h^2$ of T8's, and both elements converge to it: the error against T8's solution falls at order $2.0$ (P2) and $1.8$ (P1), and P2's at $n = 256$, $5.8 \times 10^{-6}$, is about $260$ times that on expdisk, whose data are the solution continued inside.
   P2 reads $g$ at the edge's two ends and its midpoint, so the function vanishes along the whole edge and its second derivative along the edge is $0$ on every boundary cell, where the solution's is $1$.
   The vertices one ring in average these cells with the inner ones, and `eigmin` tends to $2/3$, not to the solution's $1$, from $0.707$ at $n = 8$ to $0.6667$ at $n = 256$; `nonconvex_fraction` stays $0$.
   So a finite-element method of 0.3 that reads the P2 Hessian near a curved boundary, such as a Newton linearisation of $\det D^2 u_h$ on the cells, meets a consistency error of order $1$ there on T8, and on any problem whose data are not the solution continued inside; curved boundary cells (isoparametric P2, scikit-fem's `MeshTri2`) or such data would remove it.
   `maesolvers.fem` takes straight-edged cells only: `lagrange_basis`, `interpolant` and `solution` raise `TypeError` for `MeshTri2`, whose points include the edge nodes and whose cells are not affine, so a method that takes curved cells brings its own basis and its own way to a `Solution`; `poisson` states the limit.
3. Continuing the nearest boundary cell's polynomial past the polygon keeps the order.
   On expdisk the shared grid reaches into the slivers between the polygon and the circle only on the coarse meshes: $344$, $80$ and $24$ of its $31397$ points lie past the polygon at $n = 8$, $16$ and $32$, and none from $n = 64$ on.
   So `max_grid` from $n = 64$ on, and its order at $n = 256$, $2.92$ for P2 and $2.00$ for P1, measures `u` inside the mesh only.
   At $n \le 32$, where `u` continues the boundary cell's polynomial at those points, their largest error stays below the rest of the grid's and falls faster: $0.0139$, $3.44 \times 10^{-3}$ and $7.41 \times 10^{-4}$ for P1, against `max_grid` $0.029$, $8.29 \times 10^{-3}$ and $2.24 \times 10^{-3}$, and $1.94 \times 10^{-4}$, $1.06 \times 10^{-5}$ and $2.70 \times 10^{-7}$ for P2, against $9.72 \times 10^{-4}$, $1.47 \times 10^{-4}$ and $2.01 \times 10^{-5}$.
   These come from `check_fem_slivers.py`, a separate check of the same solve, which finds the points past the polygon by testing each against the mesh's boundary edges and whose `max_grid` equals this receipt's on all $12$ expdisk rows.
   It first ran at commit 31a7c10 from the data directory (log `logs/fem-infra-r6-slivers.log`), and from the repository at commit f57e61d with the same counts and errors (log `logs/w4-fem-poisson-cg-slivers.log`); both runs are in the MLflow experiment `maesolvers-fem-slivers-expdisk`.
   `tests/test_fem.py` checks that a field of the element's degree, a quadratic under P2, is exact there on the off-centre disk at $n = 8$.
4. In 3D, SciPy's sparse direct solve is the limit of the Poisson solve, and conjugate gradients lift it.
   P2 on T9 took $0.94$ s at $n = 8$ and $95$ s at $n = 16$ ($3.0 \times 10^4$ unknowns) in this receipt's direct rows, and $16$ s at $n = 16$ on the quieter machine; in the run at 21eeab0 the same direct solves took $0.15$ to $0.17$ s and $17.6$ to $17.9$ s (`direct_s`), at a load average of $38.8$ to $40.5$.
   P2 at $n = 32$ ($2.5 \times 10^5$ unknowns) had not finished when the first run (commit 72a6413) was stopped: its log, `logs/fem-poisson-72a6413-stopped.log` in the data directory, ends with the row at $n = 16$, and MLflow holds its other rows but none at $n = 32$.
   No record holds when it was stopped; MLflow brackets that time between 15:47:06, when the first run's T9 P2 row at $n = 16$ ended, and 16:06:08, when this receipt's run logged its first row (2026-12-04, server time, UTC+8).
   The direct rows leave that mesh out.
   Conjugate gradients solve it (the run at 21eeab0, with $8$ BLAS threads, at a load average of $38.8$ to $49.6$ over its six rows): to a relative residual of $10^{-10}$ in $284$ steps and $9.3$ s with the diagonal as preconditioner, assembly included, and in $73$ steps and $54$ s with the incomplete LU.
   With the diagonal the steps double with $n$ ($73$, $146$, $284$), as the square root of the system's condition number, of order $n^2$, predicts.
   At $n = 8$ and $16$ the iterative solutions differ from the direct solve of the same system by at most $4.3 \times 10^{-10}$ and $8.6 \times 10^{-10}$ (cg-jacobi) and $2.7 \times 10^{-10}$ and $1.0 \times 10^{-9}$ (cg-ilu), where the solution lies between $1$ and $e^{3/2} \approx 4.5$, so their `max`, `max_grid` and `eigmin` equal the direct rows' to the digits printed.
   The residual bounds that difference only up to the condition number, so the tolerance of $10^{-10}$ is not a bound on it; here it stays more than four orders of magnitude below the discretisation error.
   At $n = 32$ P2 keeps its orders: $2.92$ on the grid, and $3.77$ at the vertices, still rising toward the $4$ of Finding 1.
   The diagonal preconditioner is the faster of the two at every size, $0.71$ s against $2.3$ s at $n = 16$, where the direct solve took $17.6$ s; so `poisson` takes it by default above $10^5$ degrees of freedom in 3D (`solver="auto"`), and keeps the direct solve below, where every earlier receipt lies.
   SciPy's incomplete LU drops entries by size, so its factors are not each other's transposes and conjugate gradients lose their guarantee with it; they still reached the tolerance on every row.
   In 2D the direct solve takes under a minute up to about $2.6 \times 10^5$ unknowns ($44$ to $49$ s for P2 at $n = 256$ in this receipt), and `"auto"` keeps it there.
   The Newton steps of `FEC0IP` still solve their systems directly, in 3D too (#159); the Poisson start of `C0IP` takes the solve of `poisson` through its `poisson_solver`.
   Which part owns the linear solve of the classical family's Newton steps is open (#72).
