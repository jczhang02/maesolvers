# Legendre-KAN: published versus ours

The Legendre-KAN of Hu, Jin and Li (2025), arXiv 2504.05022v1, read from the PDF, against its Tables 4.2 to 4.8, seeds $0$ to $9$.
Table 4.2 is `DirichletKAN` with its defaults, Table 4.1's settings; the other tables are `NeuralSolver` with the same network, loss and optimizer, the points and epochs of each table, and the problem of each table (below).
**Levels (ADR 0002):** statistical on Table 4.5 (T5-unit-square, T5 on $(0, 1)^2$) and on the MLP column of Table 4.2; statistical for the max error and mismatch for the average on Tables 4.6 (T4-paper, the max form of T4) and 4.7 (T9); mismatch on the Legendre-KAN column of Table 4.2 (T1), on Table 4.8 (T10), and by two orders of magnitude on Tables 4.3 (T3b) and 4.4 (T3c).
On the smooth T1 the trained network's median errors are about $6$ times Table 4.2's; where a concave or partly concave function also solves the equation at points (2D and 4D), many seeds end on one, and they carry the largest errors, while the seeds that stay nearly convex still miss the published errors (Finding 3).
Adding points where the error is largest, as Section 3.3 does, with settings of ours (the paper gives none), leaves the median errors of Tables 4.2 and 4.3 as far from the paper's or farther (Finding 6, a diagnostic).

Receipts: `kan_table4_2.csv` to `kan_table4_8.csv` and `kan_table4_2_mlp.csv`, written by `run_kan.py` on a100server at commit d4a8a71, one torch thread per seed (the `threads` column), on the CPU or an A100 GPU (the `device` column); every seed is an MLflow run named `table <k> seed=<s>` in `maesolvers-kan-<problem>`, with its training curve, the paper's two errors at every step, and the device and thread count as parameters.
Each CSV row is one seed at one printed epoch; the last epoch's row adds `evaluate` on the shared grid, how the training stopped and its final loss terms.
Bands are the median and the $5$% and $95$% quantiles over the ten seeds, computed by `maesolvers.metrics.summarize_errors` with ADR 0007's failed-seed rule; no seed failed, and every seed ran its full number of epochs (`stop = max_steps`).

## The paper's measure and the verdict rule

The paper's two errors (eqs. (4.1), (4.2)) are the max and the mean of $\lvert u_\theta - u \rvert$ over all the training points, interior and boundary: the points the network was trained on, not independent ones.
We measure them the same way, at the same points, after each printed number of epochs (an epoch is one full-batch Adam step); `evaluate` on the shared grid ($201^2$ nodes in 2D, $51^3$ in 3D, $21^4$ in 4D, of the bounding box, those inside the domain for the disk and the hexagon) is reported next to them, for the comparison with other methods.
Each table prints one run per epoch row.
The verdict of a table is taken at its last epoch, the trained network, for each of the two errors: statistical when the published number lies inside our band, mismatch otherwise.
The earlier epochs are reported as support: how many of the eight earlier numbers lie inside their bands.
Each result table gives the published number, our median with its $5$% to $95$% band, whether the published number lies inside the band, and the ratio of our median to it.

## Published tables (arXiv 2504.05022v1, Section 4)

Values as printed; each was read from the text layer and checked against the rendered pages 9 to 15.
The text layer scrambles the fractions of Example 4.2 ("$\alpha = 35$", "$\alpha = 34$" in the body, "$53$", "$43$" in the captions); the rendered captions read $\alpha = 5/3$ (Table 4.3) and $\alpha = 3/4$ (Table 4.4).
"Epoches" is the paper's word.

Table 4.1, the settings of Example 4.1 (T1):

| Attribute | MLP | Legendre-KAN |
|---|---|---|
| hidden layers | $5$ | $2$ |
| units per layer | $64$ | $8$ |
| sampling points | $100 \times 100$ | $100 \times 100$ |
| activation | SiLU | Legendre polynomial expansion (degree $6$) |
| learning rate | $0.01$ | $0.01$ |
| $\lambda$ | $10^{-5}$ | $10^{-5}$ |

The optimizer is Adam (Section 3.1), the loss $\lambda L_\mathrm{interior} + L_\mathrm{boundary}$ (eq. (3.7)).
The other examples give only their points: Table 4.3, $400000$ points in the disk and $5000$ on its boundary; Table 4.4, $20000$ points in the hexagon; Tables 4.5 and 4.6, $10000$ points in the unit square; Table 4.7, $125000$ points in the cube; Table 4.8, $390625$ in the 4D cube.

Table 4.2 (Example 4.1, T1, eq. (4.4)), Legendre-KAN and MLP:

| Epochs | Max, MLP | Average, MLP | Max, L-KAN | Average, L-KAN |
|---|---|---|---|---|
| $2000$ | $2.5614 \times 10^{-2}$ | $7.8799 \times 10^{-3}$ | $3.0988 \times 10^{-2}$ | $8.8013 \times 10^{-3}$ |
| $4000$ | $2.1003 \times 10^{-2}$ | $6.2241 \times 10^{-3}$ | $7.9581 \times 10^{-3}$ | $2.6861 \times 10^{-3}$ |
| $6000$ | $1.4624 \times 10^{-2}$ | $4.3464 \times 10^{-3}$ | $2.9458 \times 10^{-3}$ | $8.5039 \times 10^{-4}$ |
| $8000$ | $1.0678 \times 10^{-2}$ | $3.2886 \times 10^{-3}$ | $1.6961 \times 10^{-3}$ | $5.5504 \times 10^{-4}$ |
| $10000$ | $7.2107 \times 10^{-3}$ | $2.3997 \times 10^{-3}$ | $1.6394 \times 10^{-3}$ | $4.7582 \times 10^{-4}$ |

Tables 4.3 and 4.4 (Example 4.2, $u = (x^2 + y^2)^\alpha$):

| Epochs | 4.3 ($\alpha = 5/3$, unit disk), max | average | 4.4 ($\alpha = 3/4$, hexagon), max | average |
|---|---|---|---|---|
| $2000$ | $1.8029 \times 10^{-2}$ | $3.4555 \times 10^{-3}$ | $9.1863 \times 10^{-3}$ | $2.1531 \times 10^{-3}$ |
| $4000$ | $9.5146 \times 10^{-3}$ | $8.3358 \times 10^{-4}$ | $5.2631 \times 10^{-3}$ | $1.2424 \times 10^{-3}$ |
| $6000$ | $6.6757 \times 10^{-3}$ | $7.9307 \times 10^{-4}$ | $4.2815 \times 10^{-3}$ | $8.0742 \times 10^{-4}$ |
| $8000$ | $4.9622 \times 10^{-3}$ | $6.4746 \times 10^{-4}$ | $3.2548 \times 10^{-3}$ | $8.2895 \times 10^{-4}$ |
| $10000$ | $3.9409 \times 10^{-3}$ | $5.2477 \times 10^{-4}$ | $2.8084 \times 10^{-3}$ | $7.3896 \times 10^{-4}$ |

Tables 4.5 to 4.8 (Examples 4.3 and 4.4):

| Epochs | 4.5 (T5 on $(0, 1)^2$), max | average | 4.6 (max form of T4), max | average | 4.7 (T9, 3D), max | average | 4.8 (T10, 4D), max | average |
|---|---|---|---|---|---|---|---|---|
| $4000$ | $2.2981 \times 10^{-2}$ | $5.4725 \times 10^{-3}$ | $6.4817 \times 10^{-2}$ | $9.8045 \times 10^{-3}$ | $3.3850 \times 10^{-2}$ | $1.1135 \times 10^{-3}$ | $1.3353 \times 10^{-1}$ | $5.0458 \times 10^{-3}$ |
| $8000$ | $1.7256 \times 10^{-2}$ | $3.2934 \times 10^{-3}$ | $3.8014 \times 10^{-2}$ | $6.0000 \times 10^{-3}$ | $1.6960 \times 10^{-2}$ | $6.4061 \times 10^{-4}$ | $6.7133 \times 10^{-2}$ | $3.8067 \times 10^{-3}$ |
| $12000$ | $1.3755 \times 10^{-2}$ | $2.6114 \times 10^{-3}$ | $3.4852 \times 10^{-2}$ | $5.8119 \times 10^{-3}$ | $1.9277 \times 10^{-2}$ | $6.1667 \times 10^{-4}$ | $5.7263 \times 10^{-2}$ | $3.4383 \times 10^{-3}$ |
| $16000$ | $1.1019 \times 10^{-2}$ | $2.6465 \times 10^{-3}$ | $3.3606 \times 10^{-2}$ | $5.9575 \times 10^{-3}$ | $1.1706 \times 10^{-2}$ | $5.1749 \times 10^{-4}$ | $4.4092 \times 10^{-2}$ | $3.3622 \times 10^{-3}$ |
| $20000$ | $1.1103 \times 10^{-2}$ | $2.9164 \times 10^{-3}$ | $3.3187 \times 10^{-2}$ | $6.0944 \times 10^{-3}$ | $9.6383 \times 10^{-3}$ | $4.8441 \times 10^{-4}$ | $3.8233 \times 10^{-2}$ | $3.5325 \times 10^{-3}$ |

The tables' numbering and order match the problems as the survey maps them (`papers.md`); Example 4.5 (T7, $f = 1$, $g = 1$ on the unit square) has a figure only and is not compared.

## Receipts and a fix

At commit d4a8a71 the runner kept the exact solution at the training points across the seeds that one worker process trains in turn.
A grid gives every seed the same points, but a random sampler draws new ones per seed, so on the disk and the hexagon a worker's later seeds were compared, at every epoch but the last, with the exact solution at the points of its first seed.
The receipts of Tables 4.3 and 4.4 were therefore made with one worker per seed, and every number below comes from them; a first launch of Table 4.4 with four workers per GPU gave the same numbers, to every digit, for its first four seeds and for the last epoch of all ten, so the GPU runs repeat and the cache was the only cause.
Commit 557321c empties the cache for each seed.

At d4a8a71 the runner named the problems of Tables 4.5 and 4.6 T5 and T4, ids of catalogue problems that they are not (Finding 1 and Conventions that differ), and so did the `problem` column of `kan_table4_5.csv` and `kan_table4_6.csv` and the MLflow experiments `maesolvers-kan-T5` and `maesolvers-kan-T4`.
Since an id once used is never reused, the variants now have names of their own, `T5-unit-square` and `T4-paper`: in `run_kan.py`, in the `problem` column of the two CSVs, and in MLflow, where `MlflowClient().rename_experiment` renamed the experiments (ids $182$ and $183$) to `maesolvers-kan-T5-unit-square` and `maesolvers-kan-T4-paper`.
Nothing was rerun and no number changed: the name enters neither the training nor `evaluate`, and the CSVs differ from those of d4a8a71 in the `problem` column only.
The `problem` parameter of each of the twenty runs, which MLflow does not let one change, still reads T5 or T4.

## Table 4.2 (Example 4.1, T1): mismatch for the Legendre-KAN, statistical for the MLP

`DirichletKAN()`, on the CPU:

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $2000$ | $3.10 \times 10^{-2}$ | $6.20 \times 10^{-3}$ $[3.54 \times 10^{-3}, 2.02 \times 10^{-2}]$ | no, ratio $0.2$ | $8.80 \times 10^{-3}$ | $2.12 \times 10^{-3}$ $[8.89 \times 10^{-4}, 1.15 \times 10^{-2}]$ | yes, ratio $0.24$ |
| $4000$ | $7.96 \times 10^{-3}$ | $6.02 \times 10^{-3}$ $[2.22 \times 10^{-3}, 5.46 \times 10^{-2}]$ | yes, ratio $0.76$ | $2.69 \times 10^{-3}$ | $2.66 \times 10^{-3}$ $[6.04 \times 10^{-4}, 3.14 \times 10^{-2}]$ | yes, ratio $0.99$ |
| $6000$ | $2.95 \times 10^{-3}$ | $3.15 \times 10^{-2}$ $[1.28 \times 10^{-2}, 1.21 \times 10^{-1}]$ | no, ratio $11$ | $8.50 \times 10^{-4}$ | $1.60 \times 10^{-2}$ $[3.73 \times 10^{-3}, 6.17 \times 10^{-2}]$ | no, ratio $19$ |
| $8000$ | $1.70 \times 10^{-3}$ | $1.17 \times 10^{-2}$ $[6.17 \times 10^{-3}, 2.69 \times 10^{-2}]$ | no, ratio $6.9$ | $5.55 \times 10^{-4}$ | $3.74 \times 10^{-3}$ $[2.24 \times 10^{-3}, 1.17 \times 10^{-2}]$ | no, ratio $6.7$ |
| $10000$ | $1.64 \times 10^{-3}$ | $9.31 \times 10^{-3}$ $[5.97 \times 10^{-3}, 4.68 \times 10^{-2}]$ | no, ratio $5.7$ | $4.76 \times 10^{-4}$ | $2.94 \times 10^{-3}$ $[1.98 \times 10^{-3}, 2.31 \times 10^{-2}]$ | no, ratio $6.2$ |

Verdict: mismatch.
At epoch $10000$ both published errors lie below our $5$% quantiles: the median max error is $5.7$ times Table 4.2's and the median average $6.2$ times, and the best seed (seed $3$, max $5.04 \times 10^{-3}$) is $3.1$ times above it.
Three of the eight earlier numbers lie inside their bands, those of epoch $4000$ and the average of epoch $2000$.
Our errors are below the paper's at epoch $2000$ and above them from $6000$ on: in $9$ of $10$ seeds the max error grows from epoch $4000$ to $6000$, by up to $43$ times (seed $8$), and in $7$ of these $9$ it falls again by $8000$ (Finding 5).
The network is convex at nearly every node of the shared grid (median non-convex fraction $4.8 \times 10^{-4}$); the worst seed, $4$ (max $7.4 \times 10^{-2}$), is non-convex at $21$% of them.
On the shared $201 \times 201$ grid, `evaluate` gives the same max errors to the printed digits and an RMS error of $3.88 \times 10^{-3}$ $[2.56 \times 10^{-3}, 2.67 \times 10^{-2}]$.
These ten runs are the T1 cell of `DirichletKAN` in the comparison table, seed for seed: its rows in `comparison.csv` have the same grid max errors to all seven digits, which also shows that the error terms the runner adds to the loss's report do not change the training.

The MLP column (`4.2-mlp`: the paper's $5 \times 64$ SiLU MLP with the same loss, points and optimizer, on a GPU):

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $2000$ | $2.56 \times 10^{-2}$ | $1.31 \times 10^{-2}$ $[6.96 \times 10^{-3}, 5.24 \times 10^{-2}]$ | yes, ratio $0.51$ | $7.88 \times 10^{-3}$ | $4.28 \times 10^{-3}$ $[2.33 \times 10^{-3}, 1.45 \times 10^{-2}]$ | yes, ratio $0.54$ |
| $4000$ | $2.10 \times 10^{-2}$ | $1.13 \times 10^{-2}$ $[4.90 \times 10^{-3}, 3.32 \times 10^{-2}]$ | yes, ratio $0.54$ | $6.22 \times 10^{-3}$ | $3.11 \times 10^{-3}$ $[1.62 \times 10^{-3}, 1.25 \times 10^{-2}]$ | yes, ratio $0.5$ |
| $6000$ | $1.46 \times 10^{-2}$ | $1.17 \times 10^{-2}$ $[5.84 \times 10^{-3}, 4.89 \times 10^{-2}]$ | yes, ratio $0.8$ | $4.35 \times 10^{-3}$ | $3.93 \times 10^{-3}$ $[1.96 \times 10^{-3}, 1.24 \times 10^{-2}]$ | yes, ratio $0.9$ |
| $8000$ | $1.07 \times 10^{-2}$ | $1.61 \times 10^{-2}$ $[5.61 \times 10^{-3}, 6.74 \times 10^{-1}]$ | yes, ratio $1.5$ | $3.29 \times 10^{-3}$ | $5.35 \times 10^{-3}$ $[2.06 \times 10^{-3}, 1.27 \times 10^{-1}]$ | yes, ratio $1.6$ |
| $10000$ | $7.21 \times 10^{-3}$ | $3.43 \times 10^{-2}$ $[4.52 \times 10^{-3}, 1.41 \times 10^{-1}]$ | yes, ratio $4.8$ | $2.40 \times 10^{-3}$ | $9.65 \times 10^{-3}$ $[1.34 \times 10^{-3}, 6.12 \times 10^{-2}]$ | yes, ratio $4$ |

Verdict: statistical.
Table 4.2's MLP numbers lie inside our bands at all five epochs for both errors; but the bands are wide (the max error at epoch $10000$ runs from $4.5 \times 10^{-3}$ to $0.14$), and at epoch $10000$ our medians are $4.8$ and $4$ times the published errors.
The paper's ranking holds in our runs: at epoch $10000$ the Legendre-KAN's median max error is $3.7$ times below the MLP's, against $4.4$ times in Table 4.2.
Three MLP seeds end non-convex at $21$% to $39$% of the shared grid, and they have the three largest errors.

## Table 4.3 (Example 4.2, $\alpha = 5/3$, T3b): mismatch

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $2000$ | $1.80 \times 10^{-2}$ | $1.00 \times 10^{0}$ $[9.96 \times 10^{-1}, 1.47 \times 10^{0}]$ | no, ratio $56$ | $3.46 \times 10^{-3}$ | $6.17 \times 10^{-1}$ $[6.14 \times 10^{-1}, 9.31 \times 10^{-1}]$ | no, ratio $179$ |
| $4000$ | $9.51 \times 10^{-3}$ | $1.00 \times 10^{0}$ $[7.23 \times 10^{-1}, 1.65 \times 10^{0}]$ | no, ratio $105$ | $8.34 \times 10^{-4}$ | $6.19 \times 10^{-1}$ $[3.15 \times 10^{-1}, 9.57 \times 10^{-1}]$ | no, ratio $742$ |
| $6000$ | $6.68 \times 10^{-3}$ | $1.10 \times 10^{0}$ $[4.41 \times 10^{-1}, 1.69 \times 10^{0}]$ | no, ratio $164$ | $7.93 \times 10^{-4}$ | $5.58 \times 10^{-1}$ $[1.74 \times 10^{-1}, 9.67 \times 10^{-1}]$ | no, ratio $703$ |
| $8000$ | $4.96 \times 10^{-3}$ | $1.16 \times 10^{0}$ $[4.16 \times 10^{-1}, 1.63 \times 10^{0}]$ | no, ratio $233$ | $6.47 \times 10^{-4}$ | $5.03 \times 10^{-1}$ $[1.61 \times 10^{-1}, 9.39 \times 10^{-1}]$ | no, ratio $777$ |
| $10000$ | $3.94 \times 10^{-3}$ | $1.14 \times 10^{0}$ $[4.09 \times 10^{-1}, 1.66 \times 10^{0}]$ | no, ratio $289$ | $5.25 \times 10^{-4}$ | $4.95 \times 10^{-1}$ $[1.49 \times 10^{-1}, 9.47 \times 10^{-1}]$ | no, ratio $943$ |

Verdict: mismatch, by two to three orders of magnitude: at epoch $10000$ the median errors are $289$ and $943$ times the published ones, and no printed number lies inside its band.
One seed trains to the convex solution (seed $2$: max $5.58 \times 10^{-2}$, still $14$ times Table 4.3's, non-convex at $0.05$% of the grid); one ends on the concave branch (seed $5$: non-convex at $99$% of the grid, max error $1.89$), and the other eight on functions non-convex at $40$% to $65$% of the grid, with max errors from $0.84$ to $1.38$ (Finding 3).
Every seed first fits the boundary value with a near constant $u \approx 1$: from step $100$ the loss sits at $1.83 \times 10^{-3}$, $\lambda$ times the mean of $f^2$ at the points ($183$), the loss of a network with zero determinant, in every seed until at least step $1000$ and in nine until at least step $2000$, where their max error is about $1$ and their average about $0.62$, the errors of the constant $1$ ($1 - 2 / (10/3 + 2) = 0.625$ on average over the disk).
The concave seed $5$ ends with a smaller loss ($2.2 \times 10^{-5}$) than the convex seed $2$ ($7.5 \times 10^{-5}$).

## Table 4.4 (Example 4.2, $\alpha = 3/4$, T3c): mismatch

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $2000$ | $9.19 \times 10^{-3}$ | $2.47 \times 10^{-1}$ $[1.62 \times 10^{-1}, 5.45 \times 10^{-1}]$ | no, ratio $27$ | $2.15 \times 10^{-3}$ | $8.45 \times 10^{-2}$ $[5.51 \times 10^{-2}, 1.18 \times 10^{-1}]$ | no, ratio $39$ |
| $4000$ | $5.26 \times 10^{-3}$ | $1.03 \times 10^{-1}$ $[7.35 \times 10^{-2}, 7.17 \times 10^{-1}]$ | no, ratio $20$ | $1.24 \times 10^{-3}$ | $3.72 \times 10^{-2}$ $[2.87 \times 10^{-2}, 1.59 \times 10^{-1}]$ | no, ratio $30$ |
| $6000$ | $4.28 \times 10^{-3}$ | $1.14 \times 10^{-1}$ $[5.65 \times 10^{-2}, 6.86 \times 10^{-1}]$ | no, ratio $27$ | $8.07 \times 10^{-4}$ | $4.51 \times 10^{-2}$ $[2.30 \times 10^{-2}, 1.35 \times 10^{-1}]$ | no, ratio $56$ |
| $8000$ | $3.25 \times 10^{-3}$ | $5.07 \times 10^{-1}$ $[4.90 \times 10^{-2}, 7.76 \times 10^{-1}]$ | no, ratio $156$ | $8.29 \times 10^{-4}$ | $1.42 \times 10^{-1}$ $[1.94 \times 10^{-2}, 1.53 \times 10^{-1}]$ | no, ratio $172$ |
| $10000$ | $2.81 \times 10^{-3}$ | $4.23 \times 10^{-1}$ $[4.57 \times 10^{-2}, 7.83 \times 10^{-1}]$ | no, ratio $151$ | $7.39 \times 10^{-4}$ | $1.18 \times 10^{-1}$ $[1.88 \times 10^{-2}, 1.51 \times 10^{-1}]$ | no, ratio $159$ |

Verdict: mismatch: at epoch $10000$ the median errors are $151$ and $159$ times the published ones, no printed number lies inside its band, and the best seed (seed $0$, max $4.34 \times 10^{-2}$) is $15$ times above Table 4.4.
Seven seeds end non-convex at $20$% to $36$% of the grid, with max errors from $0.16$ to $0.80$; the other three, non-convex at $3$% to $7$%, have the three smallest errors, $4.3 \times 10^{-2}$ to $6.8 \times 10^{-2}$ (Finding 3).
The equation term stays large in every seed, $1.6$ to $44$ at the end against boundary misfits of $3 \times 10^{-7}$ to $4 \times 10^{-5}$: $f$ is not square integrable, and a few training points near the centre carry most of it (Finding 4).

## Table 4.5 (Example 4.3, T5-unit-square, T5 on $(0, 1)^2$): statistical

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $4000$ | $2.30 \times 10^{-2}$ | $1.30 \times 10^{-2}$ $[8.32 \times 10^{-3}, 1.92 \times 10^{-2}]$ | no, ratio $0.56$ | $5.47 \times 10^{-3}$ | $5.32 \times 10^{-3}$ $[2.16 \times 10^{-3}, 1.25 \times 10^{-2}]$ | yes, ratio $0.97$ |
| $8000$ | $1.73 \times 10^{-2}$ | $1.15 \times 10^{-2}$ $[5.74 \times 10^{-3}, 2.74 \times 10^{-2}]$ | yes, ratio $0.67$ | $3.29 \times 10^{-3}$ | $3.52 \times 10^{-3}$ $[1.36 \times 10^{-3}, 1.04 \times 10^{-2}]$ | yes, ratio $1.1$ |
| $12000$ | $1.38 \times 10^{-2}$ | $1.65 \times 10^{-2}$ $[5.64 \times 10^{-3}, 2.42 \times 10^{-2}]$ | yes, ratio $1.2$ | $2.61 \times 10^{-3}$ | $4.49 \times 10^{-3}$ $[1.47 \times 10^{-3}, 1.05 \times 10^{-2}]$ | yes, ratio $1.7$ |
| $16000$ | $1.10 \times 10^{-2}$ | $1.69 \times 10^{-2}$ $[6.56 \times 10^{-3}, 8.04 \times 10^{-2}]$ | yes, ratio $1.5$ | $2.65 \times 10^{-3}$ | $6.29 \times 10^{-3}$ $[1.62 \times 10^{-3}, 1.46 \times 10^{-2}]$ | yes, ratio $2.4$ |
| $20000$ | $1.11 \times 10^{-2}$ | $1.78 \times 10^{-2}$ $[8.52 \times 10^{-3}, 5.10 \times 10^{-2}]$ | yes, ratio $1.6$ | $2.92 \times 10^{-3}$ | $7.14 \times 10^{-3}$ $[2.06 \times 10^{-3}, 1.69 \times 10^{-2}]$ | yes, ratio $2.4$ |

Verdict: statistical: at epoch $20000$ both published errors lie inside our bands, our medians $1.6$ and $2.4$ times above them, and so do $9$ of the $10$ printed numbers, all but the max error of epoch $4000$, which lies above our band.
The shared grid gives the same max errors to the printed digits.
The non-convex fraction, $0.56$ $[0.49, 0.63]$, is large because the exact solution is flat ($u = 0$) on the quarter disk $\lvert x \rvert \le 1$, $79$% of the square, where any negative curvature of the network counts.

## Table 4.6 (Example 4.3, T4-paper, the max form of T4): statistical for the max error, mismatch for the average

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $4000$ | $6.48 \times 10^{-2}$ | $3.93 \times 10^{-2}$ $[3.11 \times 10^{-2}, 5.44 \times 10^{-2}]$ | no, ratio $0.61$ | $9.80 \times 10^{-3}$ | $2.26 \times 10^{-2}$ $[1.49 \times 10^{-2}, 3.01 \times 10^{-2}]$ | no, ratio $2.3$ |
| $8000$ | $3.80 \times 10^{-2}$ | $3.99 \times 10^{-2}$ $[3.30 \times 10^{-2}, 1.02 \times 10^{-1}]$ | yes, ratio $1$ | $6.00 \times 10^{-3}$ | $1.90 \times 10^{-2}$ $[1.60 \times 10^{-2}, 4.22 \times 10^{-2}]$ | no, ratio $3.2$ |
| $12000$ | $3.49 \times 10^{-2}$ | $7.49 \times 10^{-2}$ $[4.53 \times 10^{-2}, 1.34 \times 10^{-1}]$ | no, ratio $2.1$ | $5.81 \times 10^{-3}$ | $3.21 \times 10^{-2}$ $[2.32 \times 10^{-2}, 5.61 \times 10^{-2}]$ | no, ratio $5.5$ |
| $16000$ | $3.36 \times 10^{-2}$ | $5.09 \times 10^{-2}$ $[4.15 \times 10^{-2}, 1.50 \times 10^{-1}]$ | no, ratio $1.5$ | $5.96 \times 10^{-3}$ | $2.65 \times 10^{-2}$ $[2.29 \times 10^{-2}, 6.41 \times 10^{-2}]$ | no, ratio $4.4$ |
| $20000$ | $3.32 \times 10^{-2}$ | $6.17 \times 10^{-2}$ $[3.23 \times 10^{-2}, 1.54 \times 10^{-1}]$ | yes, ratio $1.9$ | $6.09 \times 10^{-3}$ | $3.39 \times 10^{-2}$ $[1.66 \times 10^{-2}, 6.91 \times 10^{-2}]$ | no, ratio $5.6$ |

Verdict: statistical for the max error, mismatch for the average: at epoch $20000$ the published max lies inside our band, near its lower end (our median $1.9$ times above it), and the published average below it (our median $5.6$ times above).
Of the eight earlier numbers only the max error of epoch $8000$ lies inside its band.
The problem is the paper's, measured against a function that does not solve it (Finding 1); the flat disk of that function makes the non-convex fraction large here too, $0.54$ $[0.19, 0.75]$.

## Table 4.7 (Example 4.4, T9): statistical for the max error, mismatch for the average

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $4000$ | $3.38 \times 10^{-2}$ | $1.45 \times 10^{-2}$ $[1.12 \times 10^{-2}, 1.45 \times 10^{-1}]$ | yes, ratio $0.43$ | $1.11 \times 10^{-3}$ | $2.08 \times 10^{-3}$ $[1.27 \times 10^{-3}, 5.72 \times 10^{-3}]$ | no, ratio $1.9$ |
| $8000$ | $1.70 \times 10^{-2}$ | $1.72 \times 10^{-2}$ $[6.87 \times 10^{-3}, 3.88 \times 10^{-2}]$ | yes, ratio $1$ | $6.41 \times 10^{-4}$ | $1.23 \times 10^{-3}$ $[6.44 \times 10^{-4}, 2.41 \times 10^{-2}]$ | no, ratio $1.9$ |
| $12000$ | $1.93 \times 10^{-2}$ | $1.05 \times 10^{-2}$ $[6.87 \times 10^{-3}, 7.06 \times 10^{-2}]$ | yes, ratio $0.54$ | $6.17 \times 10^{-4}$ | $3.02 \times 10^{-3}$ $[7.09 \times 10^{-4}, 9.17 \times 10^{-3}]$ | no, ratio $4.9$ |
| $16000$ | $1.17 \times 10^{-2}$ | $1.39 \times 10^{-2}$ $[6.16 \times 10^{-3}, 2.92 \times 10^{-2}]$ | yes, ratio $1.2$ | $5.17 \times 10^{-4}$ | $1.93 \times 10^{-3}$ $[6.86 \times 10^{-4}, 1.06 \times 10^{-2}]$ | no, ratio $3.7$ |
| $20000$ | $9.64 \times 10^{-3}$ | $1.43 \times 10^{-2}$ $[5.23 \times 10^{-3}, 6.05 \times 10^{-2}]$ | yes, ratio $1.5$ | $4.84 \times 10^{-4}$ | $1.16 \times 10^{-3}$ $[5.06 \times 10^{-4}, 3.30 \times 10^{-2}]$ | no, ratio $2.4$ |

Verdict: statistical for the max error, mismatch for the average: the published max lies inside our band at every printed epoch, at epoch $20000$ with our median $1.5$ times above it; the published average lies below our $5$% quantile at every epoch, by $0.5$% to $25$%, with our medians $1.9$ to $4.9$ times above it.
Every seed stays convex at nearly every node of the shared $51^3$ grid (non-convex fraction at most $5.4 \times 10^{-4}$); in 3D no concave function solves the equation with $f > 0$, though some non-convex ones do (Finding 3).
The shared grid gives the same max errors to the printed digits and an RMS error of $1.54 \times 10^{-3}$ $[7.22 \times 10^{-4}, 3.39 \times 10^{-2}]$.

## Table 4.8 (Example 4.4, T10): mismatch

| Epochs | Max, published | Max, ours | Inside | Average, published | Average, ours | Inside |
|---|---|---|---|---|---|---|
| $4000$ | $1.34 \times 10^{-1}$ | $6.81 \times 10^{-1}$ $[9.94 \times 10^{-2}, 2.92 \times 10^{0}]$ | yes, ratio $5.1$ | $5.05 \times 10^{-3}$ | $9.54 \times 10^{-2}$ $[5.52 \times 10^{-3}, 1.60 \times 10^{-1}]$ | no, ratio $19$ |
| $8000$ | $6.71 \times 10^{-2}$ | $5.15 \times 10^{-1}$ $[5.73 \times 10^{-2}, 4.07 \times 10^{0}]$ | yes, ratio $7.7$ | $3.81 \times 10^{-3}$ | $6.60 \times 10^{-2}$ $[2.89 \times 10^{-3}, 3.84 \times 10^{-1}]$ | yes, ratio $17$ |
| $12000$ | $5.73 \times 10^{-2}$ | $3.22 \times 10^{-1}$ $[9.13 \times 10^{-2}, 2.60 \times 10^{0}]$ | no, ratio $5.6$ | $3.44 \times 10^{-3}$ | $5.25 \times 10^{-2}$ $[5.10 \times 10^{-3}, 1.26 \times 10^{-1}]$ | no, ratio $15$ |
| $16000$ | $4.41 \times 10^{-2}$ | $5.39 \times 10^{-1}$ $[1.20 \times 10^{-1}, 2.56 \times 10^{0}]$ | no, ratio $12$ | $3.36 \times 10^{-3}$ | $4.55 \times 10^{-2}$ $[1.94 \times 10^{-2}, 1.13 \times 10^{-1}]$ | no, ratio $14$ |
| $20000$ | $3.82 \times 10^{-2}$ | $4.98 \times 10^{-1}$ $[1.28 \times 10^{-1}, 3.99 \times 10^{0}]$ | no, ratio $13$ | $3.53 \times 10^{-3}$ | $6.83 \times 10^{-2}$ $[1.14 \times 10^{-2}, 4.15 \times 10^{-1}]$ | no, ratio $19$ |

Verdict: mismatch: at epoch $20000$ our medians are $13$ and $19$ times the published errors, which lie below our bands; three of the eight earlier numbers lie inside theirs (the max errors of epochs $4000$ and $8000$, the average of $8000$).
The training is erratic: from one printed epoch to the next a seed's max error changes by up to $56$ times (seed $5$, from $4.66 \times 10^{-2}$ at epoch $8000$ to $2.61$ at $12000$; Finding 5).
Four seeds end non-convex at $79$% to nearly $100$% of the shared grid and a fifth, seed $8$, at $22$%; they have the five largest max errors, $0.63$ to $5.1$, and the other five, non-convex at under $4$%, end at $0.125$ to $0.364$ (Finding 3); in 4D, as in 2D, $\det(-A) = \det A$, so a concave function solves the equation too.
The loss weights the residual by Table 4.1's 2D $\lambda = 10^{-5}$, which the paper keeps for 4D, where $f$ reaches $5 e^8 \approx 1.5 \times 10^4$ at the corner $(1, 1, 1, 1)$: at the end the two terms of the loss are of one size (medians $6.9 \times 10^{-3}$ and $7.3 \times 10^{-3}$).

## Finding 1: Table 4.6's exact solution does not solve its problem

Example 4.3 takes $u = \max(\lvert x - x_0 \rvert^2 / 2, 0.08)$, $x_0 = (0.5, 0.5)$ (eq. (4.9)), and prints $f = 1$ where $\lvert x - x_0 \rvert^2 > 0.15^2$, else $0$ (eq. (4.10)).
The $f$ of this $u$ away from the circle $\lvert x - x_0 \rvert = 0.4$ is $1$ outside it and $0$ inside: the printed threshold $0.15$ disagrees with $u$, whose flat part has radius $0.4$.
And $u$ does not solve $\det D^2 u = f$ for either threshold: its gradient jumps from $0$ to length $0.4$ across the circle, so its Monge-Ampere measure has a singular part on the circle, of mass $0.16 \pi$, which $f$ does not have (the catalogue's T4 note; T4 is the $C^1$ Alexandrov solution of the same $f$, with other boundary data).
The paper measures the network against this $u$, at points, so we do too, with $f$ derived from $u$ off the circle (the threshold $0.4$) and $g$ its trace: the problem `T4_PAPER` of `run_kan.py`, a benchmark-local variant named `T4-paper` in the CSV and in MLflow, not T4 (Receipts and a fix).
Its grid errors do not line up with other methods' T4 rows.
Pointwise, the residual of this $u$ vanishes at every training point off the circle, as does that of the Alexandrov solution of the same $f$ with the same boundary data, a different function; a loss on points does not tell them apart, and Table 4.6 measures the network against the first.

## Finding 2: the printed right-hand sides of Example 4.2 and Table 4.8 are not $\det D^2 u$

Eq. (4.6) prints $f = 4 \alpha^2 (2 \alpha - 1) (x^2 + y^2)^{2 \alpha - 1}$ for $u = (x^2 + y^2)^\alpha$; $\det D^2 u$ has the exponent $2 \alpha - 2$.
With $\alpha = 5/3$ the printed $f$ is $(700/27) \lvert x \rvert^{14/3}$ against $(700/27) \lvert x \rvert^{8/3}$; with $\alpha = 3/4$ it is $(9/8) \lvert x \rvert$ against $(9/8) \lvert x \rvert^{-1}$, which blows up at the centre where the printed one vanishes.
Eq. (4.12) prints $(1 + \lvert x \rvert^2) e^{\lvert x \rvert^2}$ in 4D, where $\det D^2 e^{\lvert x \rvert^2 / 2} = (1 + \lvert x \rvert^2) e^{2 \lvert x \rvert^2}$; the 3D eq. (4.11) has the right $e^{3 \lvert x \rvert^2 / 2}$.
The paper's errors are against the printed $u$, so we train on the problem that $u$ solves, $f = \det D^2 u$: the catalogue's T3b, T3c and T10, whose notes say so.
If the paper trained on the printed $f$, these three tables measure the network against the solution of another problem.

## Finding 3: nothing in the loss keeps the network on the convex branch

In 2D and 4D, $\det(-A) = \det A$, so with the same boundary data a concave $u$ solves $\det D^2 u = f$ at points as well as the convex solution does, and so, away from where it changes, does a function convex on part of the domain and concave on the rest.
The loss, a residual at points plus a boundary misfit, does not tell them apart, and the Legendre-KAN has no convexity built in or penalised (`docs/methods/kan.md`); which branch a seed reaches depends on its start.
On the smooth T1 nearly every seed stays convex (Table 4.2).
On T3b one seed of ten reaches the convex solution, one the concave one, with a smaller final loss, and eight a mix; on T3c and T10 the seeds with the smallest errors are those with the smallest non-convex fractions (Tables 4.3, 4.4 and 4.8 above).
In 3D, $\det(-A) = -\det A$, so no concave function solves the equation with $f > 0$, though a Hessian with two negative eigenvalues still has a positive determinant; on T9 every seed ends convex at all but at most $0.05$% of the grid, and Table 4.7's max error is statistical.
Branch selection accounts for the worst seeds, not for the whole mismatch: the seeds that end nearly convex still miss the published max error, by $14$ times on T3b (seed $2$), $15$ to $24$ times on T3c (seeds $0$, $6$ and $9$, non-convex at $3$% to $7$%) and $3.3$ to $9.5$ times on T10 (seeds $0$, $4$, $6$, $7$ and $9$, under $4$%).
The paper prints one run per table and does not discuss convexity or branch selection.
The penalty MLP and the input convex network of Nystrom-Vestberg 2023 penalise non-convexity or exclude it by construction (`penalty_mlp.md`, `icnn.md`).

## Finding 4: the right-hand side of T3c is not square integrable

$f^2 = (81/64) \lvert x \rvert^{-2}$ has a logarithmically divergent integral at the centre, so the mean squared residual over random interior points is dominated by the few points nearest the centre.
In our ten point sets ($20000$ interior points each, from the seeds) the mean of $f^2$ is $12$ to $46$, the $10$ points nearest the centre carry $22$% to $80$% of it, and the nearest lies $1.4 \times 10^{-3}$ to $6.9 \times 10^{-3}$ from the centre.
At the end of the training the equation term is still $9$% to $97$% of the mean of $f^2$ at the same points, the value of a network with zero determinant: $9$% to $26$% in the three seeds with the smallest errors, $43$% to $97$% in the others.
The failing seeds are not those with the largest share near the centre (seed $5$, with the smallest, fails), so the singularity does not decide alone which seeds fail; their branch does (Finding 3).
The paper's $20000$ points are random too, so its loss weighs the centre the same way.

## Finding 5: at the learning rate of Table 4.1, Adam does not settle

Adam at learning rate $0.01$, without a schedule, leaves errors that jump between printed epochs: by up to $43$ times on T1 (seed $8$, epochs $4000$ to $6000$), $90$ times for the MLP on T1 (seed $9$, epochs $6000$ to $8000$, back down by $29$ times at $10000$) and $56$ times on T10 (seed $5$, epochs $8000$ to $12000$).
The paper's own tables show it too: Table 4.5's errors at epoch $20000$ are above those at $16000$, and Table 4.7's max error at $12000$ is above that at $8000$.
A table that prints one run at five epochs samples one point of such a curve; our bands over the seeds at each epoch are wide for the same reason, so a published number inside a band, as in the MLP column of Table 4.2 and in Table 4.5, is weak support on its own.

## Finding 6: adaptive sampling, with settings of ours, does not close the gap (a diagnostic)

Section 3.3 adds interior points during the training near the training points with the largest error against the exact solution, $\lvert u_\theta - u \rvert$ (eqs. (3.8) to (3.10)), and Figure 3.1 shows such points for Examples 4.1 and 4.2, so the published runs probably used it (Conventions that differ).
The paper gives none of its settings, so this diagnostic (issue #114) asks only whether adaptive sampling of that kind, with settings of ours, closes part of the gap between our receipts and Tables 4.2 (T1) and 4.3 (T3b).
`AdaptiveKAN`, a `NeuralSolver` in `run_kan.py` and not a part of the library, draws points before every $500$th step, $19$ draws in $10000$ steps, each of $1$% of the table's interior points, $100$ on T1 and $4000$ on T3b, with `VoronoiResampler`: $100$ uniform random seeds split the domain into Voronoi cells, and the $3$ seeds with the largest $\lvert u_\theta - u \rvert$, the paper's $I_\mathrm{higherror}$ of $k = 3$ points (eq. (3.9)), share the points in proportion to it, uniform in their cells.
It appends them to the interior points, which grow by the end from $9604$ to $11504$ on T1 and from $400000$ to $476000$ on T3b, and the loss stays the plain mean over all of them (eq. (3.4)); the resampler's quadrature weights are dropped.
Where the paper perturbs each high-error point by $U(-\delta, \delta)$, ours fills its Voronoi cell, about $0.1$ across on the unit square, the size of the clusters of Figure 3.1 for Example 4.1, which shows four of them; on the disk of T3b, of area $\pi$, the cells are about twice as wide, where Figure 3.1 shows one tight cluster at the origin for Example 4.2.
Where Section 3.3 "computes the error for all sampling points", ours computes it only at the $100$ fresh uniform seeds of each draw.
Every setting here (every $500$ steps, $1$%, $3$ of $100$ cells, the error at the seeds, the cell for the perturbation) is ours, so a negative result is only weak evidence against the paper's sampling.

Everything else is the table's: network, loss, optimizer, sampler, seeds and device (T1 on the CPU, T3b on an A100), so a seed starts from the network of the same seed in the receipt.
Until the first draw the training is the receipt's: on seed $0$ of each table the errors over the sampler's points equal the receipt's MLflow history to every bit through step $501$ (the draw before step $501$ changes that step's loss, not its parameters) and differ from step $502$ (`w4-kan-adaptive-check-t1.log` and `w4-kan-adaptive-check-t3b.log` in `/jczhang02/maesolvers-data/logs/` on a100server, from `w4-kan-adaptive-check.py` there).
We report the paper's errors over the grown set, the paper's measure if its errors are over all its points at the end, and over the sampler's points alone, those of the receipt; and for each seed the ratio of its error over the sampler's points to the receipt's for the same seed.
At a printed epoch $e$ the errors are the loss terms of step $e + 1$, at the parameters after $e$ updates (`run_kan.py`), so over the grown set they include the points drawn before that step from the same network; at the last epoch they are over all the points drawn.
Receipts: `kan_table4_2_adaptive.csv` and `kan_table4_3_adaptive.csv`, written by `run_kan.py` (tables `4.2-adaptive` and `4.3-adaptive`) at commit aa7cb37; every seed is an MLflow run named `diagnostic-adaptive-sampling table <k> seed=<s>` in `maesolvers-kan-T1` or `maesolvers-kan-T3b`; `run_kan.py --summary` prints the bands and the comparison seed by seed.

At epoch $10000$, medians with their $5$% to $95$% bands over seeds $0$ to $9$:

| Table | Error | Published | Receipt (fixed points) | Adaptive, grown set | Adaptive, sampler's points | Median ratio to the receipt |
|---|---|---|---|---|---|---|
| 4.2 (T1) | max | $1.64 \times 10^{-3}$ | $9.31 \times 10^{-3}$ $[5.97 \times 10^{-3}, 4.68 \times 10^{-2}]$ | $9.09 \times 10^{-3}$ $[3.98 \times 10^{-3}, 9.10 \times 10^{-2}]$ | $9.09 \times 10^{-3}$ $[3.98 \times 10^{-3}, 9.10 \times 10^{-2}]$ | $0.86$ |
| 4.2 (T1) | average | $4.76 \times 10^{-4}$ | $2.94 \times 10^{-3}$ $[1.98 \times 10^{-3}, 2.31 \times 10^{-2}]$ | $3.56 \times 10^{-3}$ $[1.61 \times 10^{-3}, 4.66 \times 10^{-2}]$ | $3.24 \times 10^{-3}$ $[1.45 \times 10^{-3}, 4.37 \times 10^{-2}]$ | $0.93$ |
| 4.3 (T3b) | max | $3.94 \times 10^{-3}$ | $1.14 \times 10^{0}$ $[4.09 \times 10^{-1}, 1.66 \times 10^{0}]$ | $1.36 \times 10^{0}$ $[3.49 \times 10^{-2}, 1.94 \times 10^{0}]$ | $1.36 \times 10^{0}$ $[3.49 \times 10^{-2}, 1.94 \times 10^{0}]$ | $1.06$ |
| 4.3 (T3b) | average | $5.25 \times 10^{-4}$ | $4.95 \times 10^{-1}$ $[1.49 \times 10^{-1}, 9.47 \times 10^{-1}]$ | $6.96 \times 10^{-1}$ $[1.39 \times 10^{-2}, 1.32 \times 10^{0}]$ | $6.02 \times 10^{-1}$ $[1.27 \times 10^{-2}, 1.21 \times 10^{0}]$ | $1.11$ |

On T1 the mismatch stays as it was: the median max error is $5.5$ times Table 4.2's, against $5.7$ times without the draws, the median average $6.8$ times over the sampler's points and $7.5$ times over the grown set, against $6.2$ times without, and both published errors still lie below our $5$% quantiles.
Seed by seed the draws move the max error both ways, by $0.22$ to $11$ times: six seeds end lower, four higher.
The best seeds, $3$ and $6$, end at $3.98 \times 10^{-3}$, $2.4$ times the published max error, against $3.1$ times for the best seed without the draws.
The draws change the branch a seed ends on as well: seed $1$ ends non-convex on $39$% of the shared grid ($0.1$% without) with the largest error, $0.115$, and seed $4$ nearly convex ($21$% without); Adam at Table 4.1's learning rate does not settle (Finding 5), so any change of the data moves where a run ends.
On T3b the medians move away from Table 4.3: the max error is $345$ times the published one, against $289$ times without the draws, the average $1148$ times over the sampler's points and $1326$ times over the grown set, against $943$ times without, and no printed number lies inside its band at any epoch.
Here too the draws change the branch a seed ends on (Finding 3), in both directions: three seeds, $4$, $5$ and $6$, end nearly convex (non-convex on $2.6$%, $6.5$% and $0$% of the grid, against $46$% to $99$% without) with max errors of $4.33 \times 10^{-2}$, $0.161$ and $2.80 \times 10^{-2}$, while seed $2$, the one seed that reached the convex solution without the draws, ends on the concave branch (non-convex on $99$%, max error $1.96$), and seeds $3$, $7$ and $8$ end non-convex on $85$% to nearly $100$% of the grid, against $40$% to $61$% without.
Seed by seed the max error changes by $0.027$ to $35$ times.
The best seed, $6$, ends at $2.80 \times 10^{-2}$, $7.1$ times Table 4.3's max error, against $14$ times for the best seed without the draws.
At epoch $2000$ nine seeds of ten still sit on the near constant $u \approx 1$ (max error about $1$, average about $0.62$), as in the receipt (Table 4.3 above), so the draws do not shorten that phase.
So on both tables the draws, with our settings, reshuffle the seeds, and the best seed ends lower and more seeds of T3b nearly convex; with ten seeds and no control that adds as many points at random on the same schedule, we cannot tell these from the reshuffling itself.
The medians stay where they were on T1 and move away on T3b, and the best of ten seeds still misses the published max error by $2.4$ and $7.1$ times: adaptive sampling of this kind does not explain the mismatch, though settings closer to the paper's, which we do not know, could do more.
Reading the published errors as over the grown set does not help either: the added points lie where the error is large, so the average over the grown set is above that over the sampler's points ($3.56 \times 10^{-3}$ against $3.24 \times 10^{-3}$ on T1), and the max errors agree to three digits on both tables.

The ten seeds of T1 ran at once on the CPU, $1.00$ to $1.23$ hours each, with a 1-minute load of $43$ at the start and $30$ to $62$ at the end; the ten seeds of T3b ran two at a time on one A100, $0.90$ to $0.92$ hours each, with a 1-minute load of $23$ to $114$ at the starts and ends of the seeds (the $114$ when seeds $0$ and $1$ ended).

## Conventions that differ

- Adaptive sampling (Section 3.3): the paper adds points during the training near the training points with the largest error against the exact solution, and Figure 3.1 shows such points "for the examples", so the published runs probably used it; it gives none of its settings (the threshold $\varepsilon$, the perturbation $\delta$, the increment, how often).
  Our runs train on the fixed points.
  If the published errors are over the grown point set, they are over more points near the largest errors.
  A diagnostic adds points by the paper's criterion, with settings of ours, on Tables 4.2 and 4.3 (Finding 6).
- Training points: Section 3.2 calls both point sets random, the interior points "the randomly sampled points in the domain" (below eq. (3.4)) and the boundary points "the randomly sampled points on the boundary" (below eq. (3.6)); it describes the 2D case, "with the high-dimensional case following a similar approach".
  Figure 3.1 draws a lattice on the unit square for Examples 4.1 and 4.3, with the boundary points along its sides, and random points in the disk of Example 4.2.
  On the square we follow the figure, not the text: "$100 \times 100$ sampling points" (Table 4.1) is read as the closed $100 \times 100$ grid, its $396$ side nodes the boundary points, for Tables 4.2, 4.5 and 4.6.
  The cubes have no figure: the "$125000$" and "$390625$" sampling points "within the domain" of Tables 4.7 and 4.8 are read as the closed $50^3$ and $25^4$ grids ($14408$ and $110784$ boundary nodes), a reading that rests only on the counts being $50^3$ and $25^4$.
  The disk of Table 4.3 takes $400000$ uniform random interior points and $5000$ on the circle, as printed, drawn from the seed; the hexagon of Table 4.4 takes $20000$ interior points, as printed, and $5000$ boundary points, which the paper does not give, by its edges' lengths.
  On a grid every seed trains on the same points, so the bands of Tables 4.2 and 4.5 to 4.8 leave out the spread over point sets that random points would add.
- The domain of Table 4.3 is printed $\lbrace x^2 + y^2 = 1 \rbrace$, the circle; we take the disk it bounds.
- The paper gives no initialisation; ours is the Chebyshev KAN's (`docs/methods/kan.md`), and the MLP column's network keeps torch's default for `Linear`.
- The paper gives no data type; ours is float64 (ADR 0008).
- Table 4.5's T5 is on $(0, 1)^2$, the paper's square; the catalogue's T5 is on $(0, 1.5)^2$ (Nystrom-Vestberg 2023), so the run uses a benchmark-local copy on the unit square with the same $f$ and $u$, named `T5-unit-square`, not T5 (Receipts and a fix); its grid errors do not line up with other methods' T5 rows.
- Device: Table 4.2 trained on the CPU, as the comparison table does, the others on A100 GPUs; the paper names no device.

## Not compared

- Example 4.5 (T7, no exact solution): Figure 4.8 only.
- Figures 4.1 to 4.7 (solutions, error distributions, loss curves).

## Rerun

Each table writes its CSV outside the checkout, so that the runs do not see it dirty, and on a GPU with no other process (`ssh a100server nvidia-smi`) unless it is Table 4.2, which trains on the CPU as the comparison table does.
The server's quota of $60$ CPUs is shared, and every GPU process needs one too, so the CPU runs are slow: about $5$ hours a seed for Table 4.2 next to the comparison runs and other users' jobs.
One A100 holds five 4D or 3D seeds, or ten 2D ones.

```sh
just push
just remote-bg kan-t42 python benchmarks/run_kan.py 4.2 --workers 10 --out /jczhang02/maesolvers-data/data/kan_table4_2.csv
just remote-bg kan-t42mlp env CUDA_VISIBLE_DEVICES=3 python benchmarks/run_kan.py 4.2-mlp --workers 3 --out /jczhang02/maesolvers-data/data/kan_table4_2_mlp.csv
# one seed per worker for the random points of 4.3 and 4.4 at d4a8a71 (Receipts and a fix)
just remote-bg kan-t43a env CUDA_VISIBLE_DEVICES=1 python benchmarks/run_kan.py 4.3 --seeds 0 1 2 3 4 --workers 5 --out /jczhang02/maesolvers-data/data/kan_table4_3_seeds0-4.csv
just remote-bg kan-t43b env CUDA_VISIBLE_DEVICES=0 python benchmarks/run_kan.py 4.3 --seeds 5 6 7 8 9 --workers 5 --out /jczhang02/maesolvers-data/data/kan_table4_3_seeds5-9.csv
just remote-bg kan-t44 env CUDA_VISIBLE_DEVICES=2 python benchmarks/run_kan.py 4.4 --workers 10 --out /jczhang02/maesolvers-data/data/kan_table4_4.csv
just remote-bg kan-t45 env CUDA_VISIBLE_DEVICES=3 python benchmarks/run_kan.py 4.5 --workers 4 --out /jczhang02/maesolvers-data/data/kan_table4_5.csv
just remote-bg kan-t46 env CUDA_VISIBLE_DEVICES=3 python benchmarks/run_kan.py 4.6 --workers 4 --out /jczhang02/maesolvers-data/data/kan_table4_6.csv
just remote-bg kan-t47 env CUDA_VISIBLE_DEVICES=3 python benchmarks/run_kan.py 4.7 --workers 3 --out /jczhang02/maesolvers-data/data/kan_table4_7.csv
just remote-bg kan-t48a env CUDA_VISIBLE_DEVICES=2 python benchmarks/run_kan.py 4.8 --seeds 0 1 2 3 4 --workers 5 --out /jczhang02/maesolvers-data/data/kan_table4_8_seeds0-4.csv
just remote-bg kan-t48b env CUDA_VISIBLE_DEVICES=0 python benchmarks/run_kan.py 4.8 --seeds 5 6 7 8 9 --workers 5 --out /jczhang02/maesolvers-data/data/kan_table4_8_seeds5-9.csv
# the adaptive-sampling diagnostic (Finding 6), at aa7cb37
just remote-bg w4-kan-adaptive-t1 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_kan.py 4.2-adaptive --workers 10 --out /jczhang02/maesolvers-data/data/kan_table4_2_adaptive.csv
just remote-bg w4-kan-adaptive-t3b env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_kan.py 4.3-adaptive --workers 2 --out /jczhang02/maesolvers-data/data/kan_table4_3_adaptive.csv
# copy the CSVs into benchmarks/ (the halves of 4.3 and 4.8 into one each, the header once), then
uv run python benchmarks/run_kan.py --summary
```
