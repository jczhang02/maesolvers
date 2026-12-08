# The finite-element infrastructure: the Poisson solve on its meshes

Issue #35 adds `maesolvers.fem`: meshes of the catalogue domains, the Lagrange elements P1 and P2 on them, a Poisson solve, and the finite-element `Result`, whose nodes are the mesh vertices and whose `u` the shared grid reads (ADR 0007).
No paper is reproduced here, so none of the five levels of ADR 0002 applies: this file records the linear model problem every finite-element method of 0.3 starts from, the Poisson equation, solved and measured through that `Result` and `evaluate`, so that the methods start from known numbers.
`tests/test_fem.py` checks the same construction at small $n$, with loose lower bounds on the orders below, and a quadratic exact solution that P2 reproduces to rounding on a square, a disk and a cube; nothing is pinned.
Issue #112 adds the curved disk mesh, on which P2 is isoparametric; its rows are the two tables "on the curved mesh" below.

Raw data: `fem_poisson.csv`, written by `run_fem_poisson.py` on a100server at commit 754012e (`just remote-bg fem-poisson env OMP_NUM_THREADS=8 python benchmarks/run_fem_poisson.py --out <data dir>`; the machine shared with other runs), which also logs every row to MLflow under `maesolvers-fem-poisson-T1`, `maesolvers-fem-poisson-expdisk`, `maesolvers-fem-poisson-T8` and `maesolvers-fem-poisson-T9`.
The $12$ rows on the curved mesh, whose `mesh` column reads `curved`, were added at commit 86c5447 by `just remote-bg w4-fem-curved-receipt env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python benchmarks/run_fem_poisson.py --mesh curved --merge benchmarks/fem_poisson.csv --out <data dir>/logs/w4-fem-curved-fem_poisson-86c5447.csv` (log `logs/w4-fem-curved-receipt.log`), which kept the other $43$ rows as they were and logged the new ones to the same experiments as runs `degree=2-n=<n>-curved`, all tagged 86c5447 and clean.
The columns `load_start` and `load_end`, the 1-minute load average at the start and the end of each row, and `mesh` came with them; they read `nan`, `nan` and `straight` in the earlier rows.

## The setting

Each row solves $\Delta u = \Delta u_{\text{exact}}$ with $u = g$ at the boundary degrees of freedom, by `poisson(basis, source, boundary)` with P1 or P2 elements on `domain_mesh(problem.domain, n)`, makes the `Result` of `solution(basis, dofs)`, and measures it with `evaluate`.

- T1: $u = \exp(\lvert x \rvert^2 / 2)$ on $(0, 1)^2$, $g = u$; the mesh has the $(n + 1)^2$ nodes of `BoxGrid` with $h = 1/n$ (ADR 0001), each cell split into two triangles along the same diagonal.
- expdisk: the same $u$ on the unit disk, $g = u$; not a catalogue problem, the smooth case of a curved boundary.
  The mesh has $m = n/2$ rings of $6 k$ vertices, $h = 1/m = 2/n$, the outer ring on the circle.
- T8: the unit disk with $g = 0$ and $u = (\lvert x \rvert^2 - 1) / 2$, so $\Delta u = 2 = 2 \sqrt{f}$: this solve is the Poisson start of T8, whose solution is the exact solution of the Monge-Ampere problem.
- T9: $u = \exp(\lvert x \rvert^2 / 2)$ on $(0, 1)^3$, $g = u$; $(n + 1)^3$ vertices, each cell split into six tetrahedra.
- The curved mesh, for expdisk and T8 with P2: `domain_mesh(problem.domain, n, curved=True)`, the same vertices and cells as the straight-edged mesh in a scikit-fem `MeshTri2`, with the node of each boundary edge moved out along the radius onto the circle, so that each boundary cell is the image of the reference triangle under the quadratic map through its six nodes and its outer edge is the parabola through three points of the circle.
  P2 there is isoparametric, and `poisson` reads $g$ on the circle at every boundary degree of freedom.

`max` is taken at the vertices, the primary points of a finite-element result; `max_grid` on the shared grid ($201^2$ points in 2D, $51^3$ in 3D) through `u`, which continues the polynomial of the nearest boundary cell into the slivers between the disk's inscribed polygon and its circle; on the unit disk the grid has points there only up to $n = 32$ (Finding 3).
`eigmin` is the smallest eigenvalue of the P2 vertex Hessian at the interior vertices (the cell Hessians averaged over the cells around a vertex, weighted by their areas; on a curved cell its Hessian at the vertex, through the quadratic map); the exact solution's is $1$ on every problem, at the origin for T1, expdisk and T9 and everywhere for T8.
The order is $\log_2$ of the ratio to the previous $n$ of the same degree.
Times are wall-clock seconds: `solve_s` for the assembly and SciPy's sparse direct solve, `evaluate_s` for the whole of `evaluate`.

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

expdisk on the curved mesh, the points of the $201^2$ grid inside the unit disk, with the 1-minute load at the start and the end of each row:

| degree | $n$ | vertices | dofs | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `evaluate_s` | load |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P2 | $8$ | $61$ | $217$ | $6.23 \times 10^{-4}$ |  | $1.28 \times 10^{-3}$ |  | $1.034$ | $0.0032$ | $0.17$ | $26.2$ to $26.2$ |
| P2 | $16$ | $217$ | $817$ | $9.18 \times 10^{-5}$ | $2.76$ | $1.93 \times 10^{-4}$ | $2.73$ | $1.008$ | $0.014$ | $0.17$ | $26.2$ to $26.2$ |
| P2 | $32$ | $817$ | $3169$ | $1.25 \times 10^{-5}$ | $2.88$ | $2.65 \times 10^{-5}$ | $2.86$ | $1.002$ | $0.024$ | $0.17$ | $26.2$ to $26.2$ |
| P2 | $64$ | $3169$ | $12481$ | $1.62 \times 10^{-6}$ | $2.94$ | $3.48 \times 10^{-6}$ | $2.93$ | $1.001$ | $0.13$ | $0.16$ | $26.2$ to $26.2$ |
| P2 | $128$ | $12481$ | $49537$ | $2.07 \times 10^{-7}$ | $2.97$ | $4.46 \times 10^{-7}$ | $2.96$ | $1$ | $1.1$ | $0.18$ | $26.2$ to $26.0$ |
| P2 | $256$ | $49537$ | $197377$ | $2.62 \times 10^{-8}$ | $2.99$ | $4.09 \times 10^{-8}$ | $3.45$ | $1$ | $11$ | $0.24$ | $26.0$ to $25.9$ |

T8 on the curved mesh, as above:

| degree | $n$ | vertices | dofs | `max` | order | `max_grid` | order | `eigmin` | `solve_s` | `evaluate_s` | load |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P2 | $8$ | $61$ | $217$ | $7.35 \times 10^{-5}$ |  | $2.31 \times 10^{-4}$ |  | $0.9259$ | $0.0079$ | $0.16$ | $25.9$ to $25.9$ |
| P2 | $16$ | $217$ | $817$ | $8.39 \times 10^{-6}$ | $3.13$ | $3.05 \times 10^{-5}$ | $2.92$ | $0.9614$ | $0.031$ | $0.17$ | $25.9$ to $25.9$ |
| P2 | $32$ | $817$ | $3169$ | $9.89 \times 10^{-7}$ | $3.08$ | $3.91 \times 10^{-6}$ | $2.96$ | $0.9803$ | $0.024$ | $0.17$ | $25.9$ to $25.9$ |
| P2 | $64$ | $3169$ | $12481$ | $1.20 \times 10^{-7}$ | $3.05$ | $4.43 \times 10^{-7}$ | $3.14$ | $0.9901$ | $0.14$ | $0.16$ | $25.9$ to $25.9$ |
| P2 | $128$ | $12481$ | $49537$ | $1.47 \times 10^{-8}$ | $3.03$ | $5.46 \times 10^{-8}$ | $3.02$ | $0.995$ | $1.1$ | $0.18$ | $25.9$ to $25.9$ |
| P2 | $256$ | $49537$ | $197377$ | $1.82 \times 10^{-9}$ | $3.01$ | $6.81 \times 10^{-9}$ | $3.00$ | $0.9975$ | $11$ | $0.21$ | $25.9$ to $25.7$ |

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

The CSV also has `rms`, `rms_grid`, the number of cells and unknowns, `nonconvex_fraction` (zero in every P2 row) and the times to build the mesh and the `Solution`.
The machine was shared with other runs, so the times are indicative only (the curved rows ran with the load at $25.7$ to $26.2$ on its $128$ cores): the first run, stopped in Finding 4, took $9$ to $15$ s for the P2 solves at $n = 256$ in 2D, $16$ s for P2 at $n = 16$ in 3D, and $0.11$ to $0.22$ s and $1.7$ to $2.1$ s for `evaluate` in 2D and 3D, on a quieter machine.
Its rows agree with this receipt's to the digits it printed; the commits between the two changed only how the points are searched in blocks, the tests and the documentation.
The commits after 754012e change no number here: besides types, tests and documentation, they make `lagrange_basis`, `interpolant` and `solution` refuse a mesh that is not affine, which `domain_mesh` never made before issue #112.
Issue #112 makes them take isoparametric P2 on a `MeshTri2` and leaves the straight-edged path as it was: an A/B digest of the straight rows up to $n = 64$ in 2D and $n = 8$ on T9, P1 and P2, over the degrees of freedom, every field of the `Solution` (`u` and `hessian` on the shared grid) and the numbers of `evaluate`, is the same at 03b1554, before the issue, and at 86c5447 (`logs/w4-fem-curved-ab-main.log` and `logs/w4-fem-curved-ab-branch.log`, script `logs/w4-fem-curved-ab-digest.py`).

## What the numbers say

1. The elements converge at their order, at the vertices and on the shared grid.
   P1 converges at order $2$: exactly on T1's uniform mesh, at $1.8$ to $2.0$ at the vertices of the disk's unstructured mesh, as the $h^2 \lvert \log h \rvert$ of the max norm allows, and at $1.9$ to $2.0$ on the grid.
   P2 converges at order $3$ on the grid everywhere ($3.00$ on T1, $2.92$ on the disk at $n = 256$; $3.06$ on T9 at $n = 16$), and at the disk's vertices.
   At the vertices of the uniform box meshes it converges at order $4$ ($3.98$ on T1 at $n = 256$, $3.56$ on T9 at $n = 16$, still rising), the superconvergence of P2 at the vertices of a uniform mesh: there `max`, the primary error at the nodes (ADR 0007), falls faster than the element's order, so a P2 method on a box is best read with `max_grid` beside it.
2. On a curved boundary, data that hold only on the curve cost order $h^2$, and with P2 a Hessian error of order $1$.
   T8's $g = 0$ holds on the circle, but the mesh's boundary is the inscribed polygon, where the solution $(\lvert x \rvert^2 - 1)/2$ dips to about $-c^2/8$ at the midpoint of an edge of length $c$.
   The polygon's Poisson problem with $g = 0$ has another solution, within order $h^2$ of T8's, and both elements converge to it: the error against T8's solution falls at order $2.0$ (P2) and $1.8$ (P1), and P2's at $n = 256$, $5.8 \times 10^{-6}$, is about $260$ times that on expdisk, whose data are the solution continued inside.
   P2 reads $g$ at the edge's two ends and its midpoint, so the function vanishes along the whole edge and its second derivative along the edge is $0$ on every boundary cell, where the solution's is $1$.
   The vertices one ring in average these cells with the inner ones, and `eigmin` tends to $2/3$, not to the solution's $1$, from $0.707$ at $n = 8$ to $0.6667$ at $n = 256$; `nonconvex_fraction` stays $0$.
   So a finite-element method of 0.3 that reads the P2 Hessian near a curved boundary on the straight-edged mesh, such as a Newton linearisation of $\det D^2 u_h$ on the cells, meets a consistency error of order $1$ there on T8, and on any problem whose data are not the solution continued inside.
   The curved mesh removes both errors (issue #112): `domain_mesh(disk, n, curved=True)` puts the node of each boundary edge on the circle, and isoparametric P2 reads $g$ there.
   On T8 its error falls at order $3.01$ in `max` and $3.00$ in `max_grid` at $n = 256$, the order of P2 on expdisk ($2.92$ on the straight mesh, $2.99$ in `max` on the curved one), to $1.82 \times 10^{-9}$ in `max`, $3196$ times below the straight mesh's.
   `eigmin` tends to $1$, from $0.926$ at $n = 8$ to $0.9975$ at $n = 256$, its distance to $1$ halving with $h$, and `nonconvex_fraction` stays $0$.
   On expdisk, whose data are the solution continued inside, the curved mesh gains nothing: its `max` is $1.64$ times the straight mesh's at $n = 8$, falling to $1.19$ times at $n = 256$, and its `max_grid` $1.31$ to $1.38$ times up to $n = 128$ and $0.955$ times at $n = 256$.
   Isoparametric P2 holds the affine functions only: on a curved cell a quadratic of $x$ is a quartic of the reference coordinates.
   So the quadratic smoke test of `tests/test_fem.py`, at the rounding level on the straight mesh, is not on the curved one: on its off-centre disk, P2's `max` is $6.39 \times 10^{-4}$ at $n = 4$ and falls at orders $3.15$ to $3.05$ to $1.17 \times 10^{-7}$ at $n = 64$, and its `eigmin` rises from $1.72$ to $1.98$ towards the solution's $2$, against a `max` of at most $2.8 \times 10^{-14}$ and an `eigmin` within $1.3 \times 10^{-11}$ of $2$ on the straight mesh (`check_fem_curved.py` at commit 3d6fd4b, log `logs/w4-fem-curved-diagnostic-3d6fd4b.log`, MLflow experiment `maesolvers-fem-poisson-quadratic`, runs `diagnostic-<mesh>-n=<n>`).
   The test therefore takes an affine solution on the curved mesh, at the rounding level, and the quadratic at the element's order.
   `lagrange_basis`, `interpolant` and `solution` take P2 on a `MeshTri2` (`domain_mesh` makes none in 3D, and curved tetrahedra, `MeshTet2`, still raise `TypeError`); `solution` keeps the mesh vertices as the result's nodes, without the edge nodes.
3. Continuing the nearest boundary cell's polynomial past the polygon keeps the order.
   On expdisk the shared grid reaches into the slivers between the polygon and the circle only on the coarse meshes: $344$, $80$ and $24$ of its $31397$ points lie past the polygon at $n = 8$, $16$ and $32$, and none from $n = 64$ on.
   So `max_grid` from $n = 64$ on, and its order at $n = 256$, $2.92$ for P2 and $2.00$ for P1, measures `u` inside the mesh only.
   At $n \le 32$, where `u` continues the boundary cell's polynomial at those points, their largest error stays below the rest of the grid's and falls faster: $0.0139$, $3.44 \times 10^{-3}$ and $7.41 \times 10^{-4}$ for P1, against `max_grid` $0.029$, $8.29 \times 10^{-3}$ and $2.24 \times 10^{-3}$, and $1.94 \times 10^{-4}$, $1.06 \times 10^{-5}$ and $2.70 \times 10^{-7}$ for P2, against $9.72 \times 10^{-4}$, $1.47 \times 10^{-4}$ and $2.01 \times 10^{-5}$.
   These come from a separate check of the same solve at commit 31a7c10 (log `logs/fem-infra-r6-slivers.log` in the data directory, its script beside it, and MLflow experiment `maesolvers-fem-slivers-expdisk`), which finds the points past the polygon by testing each against the mesh's boundary edges and whose `max_grid` equals this receipt's on all $12$ expdisk rows.
   `tests/test_fem.py` checks that a field of the element's degree, a quadratic under P2, is exact there on the off-centre disk at $n = 8$.
   On the curved mesh the slivers are thinner: each boundary edge's parabola lies inside the circle by at most $R (\pi / (6 m))^4 / 32$, $9.15 \times 10^{-6}$ at $n = 8$ and $8.75 \times 10^{-12}$ at $n = 256$ on the unit disk, and none of the shared grid's points lies past it at any $n$ of the receipt (`check_fem_curved.py`, as in Finding 2, MLflow experiment `maesolvers-fem-slivers-expdisk`, runs `diagnostic-curved-n=<n>`).
   There `u` continues the boundary cell's function in its reference coordinates, which `tests/test_fem.py` checks with an affine field at points of the circle.
4. In 3D, SciPy's sparse direct solve is the limit of the Poisson solve.
   P2 on T9 took $0.94$ s at $n = 8$ and $95$ s at $n = 16$ ($3.0 \times 10^4$ unknowns) in this receipt, and $16$ s at $n = 16$ on the quieter machine.
   P2 at $n = 32$ ($2.5 \times 10^5$ unknowns) had not finished when the first run (commit 72a6413) was stopped: its log, `logs/fem-poisson-72a6413-stopped.log` in the data directory, ends with the row at $n = 16$, and MLflow holds its other rows but none at $n = 32$.
   No record holds when it was stopped; MLflow brackets that time between 15:47:06, when the first run's T9 P2 row at $n = 16$ ended, and 16:06:08, when this receipt's run logged its first row (2026-12-04, server time, UTC+8).
   This receipt leaves that row out.
   In 2D the direct solve takes seconds up to about $2.6 \times 10^5$ unknowns.
   A 3D finite-element method will need an iterative solver (#113); which part owns the linear solve is open for the classical family too (#72).
