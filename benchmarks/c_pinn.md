# C-PINN: published versus ours

`CPINN` with the preset's defaults, seeds $0$ to $9$, against Table 4.8 of Hu, Jin and Li (2026), arXiv 2604.25606v2, read from the PDF (Zotero attachment SL3RC4HA, byte for byte the arXiv v2).
**Level (ADR 0002): mismatch**, in the better direction: every seed reaches every target of the table, in about a tenth of the paper's epochs and with one or two Newton linearisations where the paper reports $10$ to $28$, and its errors at the paper's epoch counts are two orders of magnitude below the paper's (Findings 1 and 2).
Of the twenty published C-PINN numbers only two lie inside our bands: the $\ell^2$ errors at the targets $10^{-4}$ and $5 \times 10^{-5}$, which every run lands just below its target by construction.

Receipts: `c_pinn_t1.csv` (one row per seed: the errors after the last step, on the shared evaluation grid and on the paper's grid) and `c_pinn_t1_targets.csv` (one row per seed and target), written by `run_c_pinn.py` on a100server at commit 0257ee1, the ten seeds at a time on one NVIDIA A100-SXM4-40GB, one CPU thread each (the `device` and `threads` columns).
Their `commit` column, and that of the receipts without warm-up below, was added afterwards from the commit tag of each row's MLflow run, without a rerun (`w4-cpinn-backfill.py` and its log in the logs dir on a100server); `run_c_pinn.py` writes it since.
Every seed is an MLflow run named `seed=<s> preset` in `maesolvers-cpinn-T1`, tagged with that commit and a clean checkout, with its probed curves (`l2`, `linf`, `train_time` every $10$ steps) and its loss terms at every step.
Bands are the median and the $5$% and $95$% quantiles over the ten seeds, computed by `maesolvers.metrics.summarize_errors` with ADR 0007's failed-seed rule (a seed that never reaches a target counts as infinite); no seed failed, and every seed ran the $40000$ steps (`stop = max_steps`).
`python benchmarks/run_c_pinn.py --summary` prints the bands below from the CSVs.
`c_pinn_t2_checks.csv` holds the rows of the diagnosis of T2 (Finding 4).

## The published table

Table 4.8 (Section 4.7, Example 4.6): "Computational cost and actual errors for C-PINN and PINN to reach target $\ell^2$ accuracy milestones for problem (4.22)", T1: $u = \exp(\lvert x \rvert^2 / 2)$ on $(0, 1)^2$, $f = (1 + \lvert x \rvert^2) \exp(\lvert x \rvert^2)$, Dirichlet data from $u$.
Transcribed from the PDF's text layer and checked against the rendered page $22$.

| Target $\ell^2$ error | Method | Epochs | Newton iterations | Time (s) | $\ell^2$ error | $\ell^\infty$ error |
|---|---|---|---|---|---|---|
| $1.0 \times 10^{-3}$ | C-PINN | $10490$ | $10$ | $110.52$ | $9.90 \times 10^{-4}$ | $2.33 \times 10^{-3}$ |
| | PINN | $7720$ | - | $80.67$ | $9.64 \times 10^{-4}$ | $2.49 \times 10^{-3}$ |
| $5.0 \times 10^{-4}$ | C-PINN | $11500$ | $11$ | $121.07$ | $4.90 \times 10^{-4}$ | $1.86 \times 10^{-3}$ |
| | PINN | $22170$ | - | $232.62$ | $4.99 \times 10^{-4}$ | $1.39 \times 10^{-3}$ |
| $1.0 \times 10^{-4}$ | C-PINN | $24630$ | $24$ | $259.68$ | $9.75 \times 10^{-5}$ | $4.12 \times 10^{-4}$ |
| | PINN | - | - | - | ($4.80 \times 10^{-4}$) | ($8.64 \times 10^{-4}$) |
| $5.0 \times 10^{-5}$ | C-PINN | $28590$ | $28$ | $301.35$ | $4.92 \times 10^{-5}$ | $3.70 \times 10^{-4}$ |
| | PINN | - | - | - | ($4.80 \times 10^{-4}$) | ($8.64 \times 10^{-4}$) |

The conventions, from the paper:

- The errors are measured on "a uniform $200 \times 200$ grid in the domain" (Section 4.2, "the same experimental setup is adopted for all experiments"); the paper does not say whether the grid includes the boundary, and we take $200$ equispaced points per side, ends included.
- The $\ell^2$ error is the root mean square of $u - u_\theta$ over the grid and the $\ell^\infty$ error its largest absolute value (eq. (4.3)).
- The cost is "computed every 10 epochs" (Section 4.2, of Table 4.1, and the same for every table), so an epoch count is the first multiple of $10$ at which the $\ell^2$ error is at most the target, and the errors in the row are those at that epoch.
- A dash means the method did not reach the target "within 40,000 epochs", and the errors in parentheses are the final errors at the maximum epochs (note to Table 4.1).
- The times are seconds on an NVIDIA RTX 4090 with PyTorch 2.3.0 (Section 4.1).
- Each row is one run; the paper gives no seed and no spread.
- The Newton iterations are $\lfloor \text{epochs} / 1000 \rfloor$ in all four C-PINN rows.

Figure 4.16 shows the absolute error of the final C-PINN solution, with a colorbar up to $6.75 \times 10^{-4}$ (read from the rendered page $22$), largest near the corner $(1, 1)$.
Figure 4.17 plots the gradient norm and the $\sigma_{\max}$ proxy of eq. (4.4) over $20000$ epochs for both methods.
The PINN rows are context: `CPINN` is the C-PINN, and the PINN baseline of the paper (the plain residual $\det D^2 u - f$ on the same ansatz) is not a preset.

## Ours against Table 4.8

The same measures as the table: the l2 and l-infinity errors on the $200 \times 200$ grid every $10$ steps, a step being one full-batch Adam step, which we take to be one epoch (the paper does not define an epoch; `docs/methods/c_pinn.md`, Differences from the paper); the time is the training's wall-clock time to the step, without the probes.
The Newton iterations count the linearisation the step trained on, $0$ in the warm-up, which reproduces the paper's $\lfloor \text{epochs} / 1000 \rfloor$ under the preset's schedule.

| Target | Measure | Table 4.8, C-PINN | Ours, median $[5, 95]$% | Inside |
|---|---|---|---|---|
| $1.0 \times 10^{-3}$ | epochs | $10490$ | $1030$ $[482, 1040]$ | no |
| | Newton iterations | $10$ | $1$ $[0.45, 1]$ | no |
| | time (s) | $110.52$ | $330$ $[164, 366]$ | no |
| | $\ell^2$ error | $9.90 \times 10^{-4}$ | $4.11 \times 10^{-4}$ $[1.91 \times 10^{-4}, 7.54 \times 10^{-4}]$ | no |
| | $\ell^\infty$ error | $2.33 \times 10^{-3}$ | $1.11 \times 10^{-3}$ $[4.46 \times 10^{-4}, 1.79 \times 10^{-3}]$ | no |
| $5.0 \times 10^{-4}$ | epochs | $11500$ | $1040$ $[1010, 1040]$ | no |
| | Newton iterations | $11$ | $1$ $[1, 1]$ | no |
| | time (s) | $121.07$ | $330$ $[315, 368]$ | no |
| | $\ell^2$ error | $4.90 \times 10^{-4}$ | $3.01 \times 10^{-4}$ $[1.90 \times 10^{-4}, 4.65 \times 10^{-4}]$ | no |
| | $\ell^\infty$ error | $1.86 \times 10^{-3}$ | $5.95 \times 10^{-4}$ $[4.43 \times 10^{-4}, 1.21 \times 10^{-3}]$ | no |
| $1.0 \times 10^{-4}$ | epochs | $24630$ | $1945$ $[1490, 2010]$ | no |
| | Newton iterations | $24$ | $1.5$ $[1, 2]$ | no |
| | time (s) | $259.68$ | $604$ $[448, 680]$ | no |
| | $\ell^2$ error | $9.75 \times 10^{-5}$ | $8.48 \times 10^{-5}$ $[6.33 \times 10^{-5}, 9.98 \times 10^{-5}]$ | yes |
| | $\ell^\infty$ error | $4.12 \times 10^{-4}$ | $2.41 \times 10^{-4}$ $[1.87 \times 10^{-4}, 2.99 \times 10^{-4}]$ | no |
| $5.0 \times 10^{-5}$ | epochs | $28590$ | $2125$ $[2010, 2348]$ | no |
| | Newton iterations | $28$ | $2$ $[2, 2]$ | no |
| | time (s) | $301.35$ | $685$ $[605, 758]$ | no |
| | $\ell^2$ error | $4.92 \times 10^{-5}$ | $4.96 \times 10^{-5}$ $[4.52 \times 10^{-5}, 4.98 \times 10^{-5}]$ | yes |
| | $\ell^\infty$ error | $3.70 \times 10^{-4}$ | $1.42 \times 10^{-4}$ $[1.34 \times 10^{-4}, 1.50 \times 10^{-4}]$ | no |

The errors after the epochs the paper reports, and after the $40000$ steps of the preset:

| After | $\ell^2$ error, median $[5, 95]$% | $\ell^\infty$ error, median $[5, 95]$% | Table 4.8, $\ell^2$ and $\ell^\infty$ |
|---|---|---|---|
| $10490$ epochs | $3.65 \times 10^{-6}$ $[2.92 \times 10^{-6}, 8.78 \times 10^{-6}]$ | $9.90 \times 10^{-6}$ $[7.96 \times 10^{-6}, 2.18 \times 10^{-5}]$ | $9.90 \times 10^{-4}$, $2.33 \times 10^{-3}$ |
| $11500$ epochs | $3.36 \times 10^{-6}$ $[2.83 \times 10^{-6}, 1.23 \times 10^{-4}]$ | $9.00 \times 10^{-6}$ $[7.82 \times 10^{-6}, 2.48 \times 10^{-4}]$ | $4.90 \times 10^{-4}$, $1.86 \times 10^{-3}$ |
| $24630$ epochs | $1.56 \times 10^{-6}$ $[9.58 \times 10^{-7}, 4.02 \times 10^{-5}]$ | $4.12 \times 10^{-6}$ $[2.51 \times 10^{-6}, 8.13 \times 10^{-5}]$ | $9.75 \times 10^{-5}$, $4.12 \times 10^{-4}$ |
| $28590$ epochs | $9.88 \times 10^{-7}$ $[7.56 \times 10^{-7}, 5.16 \times 10^{-6}]$ | $2.46 \times 10^{-6}$ $[1.87 \times 10^{-6}, 1.12 \times 10^{-5}]$ | $4.92 \times 10^{-5}$, $3.70 \times 10^{-4}$ |
| $40000$ steps | $5.90 \times 10^{-7}$ $[3.53 \times 10^{-7}, 2.45 \times 10^{-5}]$ | $1.66 \times 10^{-6}$ $[1.02 \times 10^{-6}, 4.85 \times 10^{-5}]$ | |

On the shared evaluation grid of ADR 0007 (`evaluate`, $201 \times 201$ points) the trained networks have the same errors to three digits (`grid_max`, `grid_rms` in `c_pinn_t1.csv`), and no seed is non-convex there (`nonconvex_fraction` $= 0$).
The lift meets $g$ to $2.6 \times 10^{-14}$ on the boundary (`lift_boundary_misfit`), so the boundary contributes nothing measurable.

## Finding 1: the first linearisation does what the paper needs ten for

In every seed the warm-up ends, after $1000$ steps on $\Delta u = 2 \sqrt f$, with an $\ell^2$ error of $5.7 \times 10^{-3}$ to $5.8 \times 10^{-3}$: the error of the Poisson solution it approximates.
Fifty steps into the first linearisation the error is $1.6 \times 10^{-4}$ to $5.0 \times 10^{-4}$, and at epoch $3000$, in the second linearisation, $1.4 \times 10^{-5}$ to $3.3 \times 10^{-5}$ (the `l2` curves in MLflow).
So the targets $10^{-3}$ and $5 \times 10^{-4}$ fall $10$ to $40$ steps into the first linearisation, $10^{-4}$ late in the first or at the start of the second, and $5 \times 10^{-5}$ within the second; one seed (seed $2$) passes $10^{-3}$ already at epoch $50$, on its way to the Poisson solution, and returns above it.
This is Newton's method converging fast from a good start.
The paper reports $10$ linearisations to $10^{-3}$, by our reading of its Newton iterations, and gives none of what decides how good the start of the first one is: the warm-up's equation and length, how its ansatz meets the nonzero boundary data, the network's size and initialisation, its floating-point precision (Section 3, Figure 3.2; `docs/methods/c_pinn.md`, Differences from the paper).
Ours are a Poisson warm-up, an exact transfinite lift, a $5 \times 64$ network with a Xavier start, and float64.
We did not tune any of them to come closer to the table.

The warm-up is not what makes the difference.
A diagnostic run without it (`--warmup-steps 0 --max-steps 12000`, seeds $0$ to $2$, commit 4a1654f, receipts `c_pinn_t1_nowarmup.csv` and `c_pinn_t1_nowarmup_targets.csv`, MLflow runs `seed=<s> max_steps=12000 warmup_steps=0`) linearises at the initial network and reaches the four targets after $100$ $[73, 100]$, $190$ $[109, 199]$, $1060$ $[1051, 1060]$ and $2710$ $[2035, 2926]$ epochs, $1/105$, $1/61$, $1/23$ and $1/10.5$ of the paper's (the medians; `w4-cpinn-ratios.log` in the logs dir on a100server): fewer than with the warm-up for the first three targets, and more for the last.
The initial network is already close to the solution: $N$ starts small, so $u$ starts near the lift $G$, and on T1 the lift alone has an $\ell^2$ error of $2.0 \times 10^{-2}$, is convex at every collocation point (smallest Hessian eigenvalue $0.59$), and has $\det D^2 G / f$ between $0.84$ and $1.38$ there, at the collocation points of seed $0$ (`python benchmarks/run_c_pinn.py --lift-alone`, MLflow run `diagnostic-lift-alone` in `maesolvers-cpinn-T1` at commit 6b9a73e, which repeats to every digit the numbers of the first run of this measurement, `lift alone` at 4a1654f, logged by a script that was not kept).
Newton's method converges from such a start in one or two steps.
How the paper meets the boundary data, and so where its first linearisation starts, is not said; a start farther from the solution, or not convex, would need more linearisations.

The paper's seconds are not comparable with ours: an epoch took the paper $0.0105$ s on an RTX 4090 ($301.35$ s for $28590$ epochs), and ours about $0.29$ s ($11630$ s for $40000$ steps, median), in float64, with ten processes sharing one A100 and the CPU of a loaded server, the launches of the Hessian's many small kernels being the bound.
So our times to the targets are $2.3$ to $3.0$ times the paper's for the medians over the seeds, and $0.35$ to $3.3$ times for single seeds, although our epochs are about ten times fewer (`w4-cpinn-ratios.log` in the logs dir on a100server, from `c_pinn_t1_targets.csv`).
These times measure a shared GPU.
Seed $0$ alone on an A100 that no other process used (commit 6b9a73e, `--seeds 0 --max-steps 2100`, MLflow run `diagnostic-gpu-alone seed=0 max_steps=2100` in `maesolvers-cpinn-T1`, log `w4-cpinn-alone.log`; the 1-minute load of the server was $42$ at the start and $51$ at the end, and three other processes ran on two of the other GPUs, `w4-cpinn-alone/gpu-processes.log`) took $98.0$ s for $2100$ steps, $0.047$ s a step.
It reached the four targets at the same epochs and with the same errors as in the receipt, after $49.0$, $49.0$, $79.0$ and $92.6$ s against $363$, $363$, $583$ and $689$ s there: about seven times faster, and $0.44$, $0.41$, $0.30$ and $0.31$ times the paper's seconds.

## Finding 2: the error keeps falling far below the table, with spikes

At the epoch counts of the paper's four rows our errors are about two orders of magnitude below the paper's (the second table), and after $40000$ steps the median max error is $1.7 \times 10^{-6}$, where the colorbar of the paper's Figure 4.16, the absolute error of its final C-PINN solution, reaches $6.75 \times 10^{-4}$.

From about epoch $8500$ on, the training is not monotone: in every seed the $\ell^2$ error jumps by more than ten times between two probes $61$ to $71$ times in the $40000$ steps, at irregular epochs that are not the starts of linearisations (seed $0$: $9070$, $9570$, $10320$, $11180$, ...), up to $1.8 \times 10^{-4}$ to $3.0 \times 10^{-4}$, and recovers within a few hundred epochs.
The final error depends on how long ago the last spike was: seeds $2$ and $6$ end at $1.7 \times 10^{-5}$ and $3.0 \times 10^{-5}$, although their smallest errors along the way are $2.4 \times 10^{-7}$ and $5.0 \times 10^{-7}$; such spikes make the upper ends of the bands after $11500$, $24630$ and $40000$ epochs.
The paper's Figure 4.17 shows the gradient norm of C-PINN spiking at irregular epochs too.
Both look like the instability of Adam at a fixed learning rate once the loss is tiny; we did not test that.

## Finding 3: the schedule of the linearisations is a reading of the table

The paper does not say how many epochs a linearisation lasts or whether a warm-up precedes the first.
In all four C-PINN rows of Table 4.8 the Newton iterations are $\lfloor \text{epochs} / 1000 \rfloor$, which a $1000$-epoch warm-up followed by $1000$ epochs per linearisation gives when the current linearisation is counted; the HJB rows of Table 4.7 ($1010$ epochs and $2$ iterations, $13300$ and $14$, $23170$ and $24$) count the same way without a warm-up.
Our runs cannot check the reading: every target falls in the first two linearisations.
Figure 4.17 does not confirm a fixed schedule either: its spikes are irregular (Finding 2).

## Cost

One step takes the Hessian of the ansatz at the $10000$ collocation points by automatic differentiation, in float64.
On a100server, with the server shared, a step took $0.047$ s on an A100 used by no other process (Finding 1), about $0.2$ s on an A100 used by two processes (`c-pinn-smoke.csv` on a100server: $1200$ steps in $230$ s and $238$ s) and $0.18$ to $0.31$ s with ten: the receipts above took $11354$ to $12255$ s for their $40000$ steps (`time` in `c_pinn_t1.csv`), and the comparison runs below $7073$ to $7239$ s.
The step is bound by the launches of the Hessian's many small kernels, so the load on the server's CPUs weighs on its time; the receipts and the comparison runs differ in two ways, and we did not separate them: the receipts ran next to the $30$ processes of the CPU run below, the comparison runs after it was stopped, and `run_c_pinn.py` probes the error on the paper's grid every $10$ steps, where the logger of `run_comparison.py` only keeps each step's loss terms (their errors agree to every digit, next section).
On one CPU thread a step took about $2$ s, where the elementwise operations of the network's Hessian, memory-bound at $10000 \times 64$ values each, take most of it: the first comparison run of `CPINN`, on the CPU at commit 0257ee1 with $30$ runs at a time and one thread each (tmux `maesolvers-cpinn-comparison`, log `/jczhang02/maesolvers-data/logs/cpinn-comparison.log` on a100server), finished $13$ runs in $77518$ to $87456$ s, $21.5$ to $24.3$ hours, for their $40000$ steps (the metric `time` of the MLflow runs `comparison seed=<s>` in `maesolvers-cpinn-T1`, `-T2` and `-T20`, listed in `/jczhang02/maesolvers-data/logs/cpinn-cpu-runs.csv`), and was stopped after about $24$ hours with the other $17$ unfinished.
So the comparison table trains `CPINN` on a GPU (`ACCELERATORS` in `comparison.py`, JC's decision), one problem per A100 with its ten seeds at once, and its times there are GPU times, as the notes under the table say; every other preset trains on one CPU thread.

## The comparison table's runs

`comparison.csv` holds `CPINN` on T1, T2 and T20, seeds $0$ to $9$, at commit 41177cb (after the merge of `main` with #106, #109 and #119), on three NVIDIA A100-SXM4-40GB, one per problem with its ten seeds at once (`comparison.md`, Receipt; MLflow runs `comparison seed=<s> accelerator=gpu` in `maesolvers-cpinn-T1`, `-T2` and `-T20`).
Every seed ran its $40000$ steps (`stop = max_steps`); `/jczhang02/maesolvers-data/logs/cpinn-comparison-crosscheck.log` on a100server holds the comparisons below, written by `cpinn-comparison-crosscheck.py` next to it.

| Problem | Max error, median $[5, 95]$% | Seeds below the threshold | Non-convex fraction, median |
|---|---|---|---|
| T1 | $1.66 \times 10^{-6}$ $[1.02 \times 10^{-6}, 4.85 \times 10^{-5}]$ | $10/10$ | $0$ |
| T2 | $1.99 \times 10^{-1}$ $[1.11 \times 10^{-1}, 9.05 \times 10^{-1}]$ | $0/10$ | $63.9$% |
| T20 | $9.33 \times 10^{-5}$ $[6.42 \times 10^{-5}, 3.45 \times 10^{-4}]$ | $10/10$ | $8.81$% |

On T1 the max errors equal the receipt's `grid_max` (`c_pinn_t1.csv`, commit 0257ee1, the same GPU model and ten runs on it) to all seven digits in every seed: the merge of `main` did not change what `CPINN` computes, and its GPU runs repeat.

The $13$ runs that the stopped CPU run finished (commit 0257ee1, the same seeds) give the same order of magnitude on every problem but not the same numbers, as two devices that round differently do over $40000$ steps of Adam:

| Problem | Seed | CPU | GPU | GPU / CPU |
|---|---|---|---|---|
| T1 | $1$ | $1.81 \times 10^{-6}$ | $1.82 \times 10^{-6}$ | $1.00$ |
| T1 | $2$ | $2.75 \times 10^{-5}$ | $3.80 \times 10^{-5}$ | $1.38$ |
| T1 | $3$ | $9.54 \times 10^{-7}$ | $2.58 \times 10^{-6}$ | $2.71$ |
| T1 | $4$ | $2.10 \times 10^{-6}$ | $2.17 \times 10^{-6}$ | $1.04$ |
| T1 | $7$ | $7.11 \times 10^{-6}$ | $1.51 \times 10^{-6}$ | $0.21$ |
| T2 | $1$ | $2.28 \times 10^{-1}$ | $2.41 \times 10^{-1}$ | $1.06$ |
| T2 | $2$ | $1.38$ | $8.75 \times 10^{-1}$ | $0.63$ |
| T2 | $4$ | $4.83 \times 10^{-1}$ | $9.30 \times 10^{-1}$ | $1.93$ |
| T2 | $6$ | $1.20 \times 10^{-1}$ | $2.02 \times 10^{-1}$ | $1.67$ |
| T2 | $9$ | $9.82 \times 10^{-2}$ | $1.62 \times 10^{-1}$ | $1.65$ |
| T20 | $0$ | $9.16 \times 10^{-5}$ | $1.34 \times 10^{-4}$ | $1.47$ |
| T20 | $4$ | $2.59 \times 10^{-4}$ | $6.51 \times 10^{-5}$ | $0.25$ |
| T20 | $7$ | $1.72 \times 10^{-4}$ | $3.46 \times 10^{-4}$ | $2.01$ |

The ratios run from $0.21$ to $2.71$, small beside the factor of ten and more by which a spike of Finding 2 moves a seed's final error; on T2 both devices end non-convex on $42$% to $98$% of the grid.
The CPU runs' MLflow records stay as they are, and none of their numbers is in `comparison.csv`.

`CPINN` meets the success threshold of the table on T1 and T20 in every seed, and on T20, where $f = 0$ on a disk and the solution is only $C^1$, it is the one neural preset that does (`comparison.md`, Finding 16); its error there is about six times that of `FDPoisson`, and the trained networks are non-convex on $4.5$% to $10.9$% of the grid.
On T2, whose gradient blows up at the corner $(1, 1)$, it fails in every seed: the max errors are $0.11$ to $0.93$, against a threshold of $1.41 \times 10^{-2}$, and the networks are non-convex on $48$% to $96$% of the grid.
Finding 4 says why.

## Finding 4: on T2 the network starts non-convex, and the warm-up makes it non-convex almost everywhere

The diagnosis follows the four leads of issue #143.
`python benchmarks/run_c_pinn.py --diagnose --problem T2 --max-steps 5000 --workers 8` trained the preset on T2, seeds $0$ to $9$, eight at a time on one A100 (commit 6b9a73e, log `w4-cpinn-t2.log` in the logs dir on a100server), through the warm-up and the first four linearisations, with a `StageProbe` that records the lift alone, the network at step $0$, at the start of each linearisation and after step $5000$, and every $50$ steps the non-convex share, the smallest Hessian eigenvalue and the max error on the shared grid.
The same command at commit ed346d9, whose probe also records the size of the Cordes weights (lead 2), repeated those ten trainings bit for bit: the loss and the equation term at each of the $5000$ steps and the $100$ points of each curve are equal in every seed (`w4-cpinn-rerun.py` and its log), and so is every column the two probes share, in all $490$ rows (`w4-cpinn-csv-compare.py` and its log; the rerun's log is `w4-cpinn-t2-r2.log`).
The rows of the rerun are `c_pinn_t2_checks.csv`; each seed is an MLflow run `diagnostic-stages seed=<s> max_steps=5000` in `maesolvers-cpinn-T2`, one of each commit, and the CSV's `run_id` column names the rerun's; `python benchmarks/run_c_pinn.py --diagnose --problem T2 --summary` prints the medians over the seeds quoted below, with their ranges (`w4-cpinn-t2-r2-summary.log`), `w4-cpinn-curves-r2.py` reads the curves (`w4-cpinn-curves-r2.log`), and `w4-cpinn-weights.py` the weights by seed and by group (`w4-cpinn-weights.log`).
`python benchmarks/run_c_pinn.py --lift-alone --problem T2` measures the lift alone (MLflow run `diagnostic-lift-alone` in `maesolvers-cpinn-T2`, commit 6b9a73e).
The non-convex share is that of `evaluate`: the share of the $201 \times 201$ points of the shared grid where the Hessian has a negative eigenvalue.

The diagnostic runs start where the comparison runs start, but they do not follow them bit for bit.
What the checks we ran show (seed $0$ on one A100, the per-step loss against the MLflow run `comparison seed=0 accelerator=gpu` of commit 41177cb; the scripts and their logs are in the logs dir):

- The first training in a fresh process, without the probe, repeated the comparison run bit for bit, on T2 in all $120$ steps compared (`w4-cpinn-determinism.py` and its log) and on T1 in all $300$ (`w4-cpinn-determinism-t1.log`, which repeats the review's `review173-r1-determinism-t1.log`).
  On T1 the receipt and the comparison run of seed $0$, each the first training in its process, agree in all $40000$ steps, and the review's run of seed $0$ in all its $2100$ (`w4-cpinn-t1-checks.py` and its log).
- A second training in the same process departed from the first, on T2 from step $34$ and on T1 from step $10$, and a third, with the probe, repeated the second (the same logs).
- A first training with the probe, in a fresh process on a GPU with no other process, departed from the comparison run as well, on T2 from step $32$ and on T1 from step $6$ (`w4-cpinn-order.py`, `w4-cpinn-order-t2.log` and `w4-cpinn-order-t1.log`), before the probe's first curve point at step $50$.
  The probe's start, which evaluates the module as built (the lift, and the network at step $0$), runs on the CPU before the training, with CUDA not yet initialised (the review's `review173-r2-probe-device.py` and its log).
  It is enough: in a fresh process each, a training after the probe's start without the probe's callback departed from the same steps, and a training with the benchmark's `Probed` network alone, or after unrelated float64 torch work on the CPU, repeated the comparison run (the review's `review173-r2-start-cpu.py`, `review173-r2-start-cpu.sh` and `review173-r2-start-cpu.log`).

So on T1 as on T2, a first training in a fresh process without the probe repeated the comparison run; a second training in the same process departed from it, and so did a first training whose module the probe's start had evaluated on the CPU before the training.
No check we ran establishes why an earlier training in the process, or the probe's start, changes the trajectory of a training on the GPU.
The ten diagnostic runs all ran after the probe's start, seeds $8$ and $9$ also after another seed's training, with eight processes on the GPU; they depart from the comparison runs in the loss from steps $2$ to $96$ on (seed $0$ from step $32$, as the probed training above), and in the equation term from step $1$ in seeds $8$ and $9$, and the largest relative difference in the loss within the $5000$ steps is $2.4 \times 10^{-7}$ in seed $1$ and $7.7 \times 10^{-4}$ to $5.55$ in the other seeds (`w4-cpinn-trajectory.py` and its log; `w4-cpinn-trajectory-r2.py` and its log for the rerun).
The numbers below therefore describe ten trainings of the preset from the comparison runs' starts, not the comparison runs' own trajectories.

When the network leaves the convex solution (lead 1): it never comes near it.
The lift $G$ alone is non-convex on $28.0$% of the grid, with a smallest eigenvalue of $-87.1$ and a max error of $0.203$, and the network at step $0$ is the lift to three digits in all three, the max error $0.2032$ to $0.2038$ against the lift's $0.2034$ (`w4-cpinn-weights.log`): $D N$ starts small.
The lift is non-convex far from the corner too: farther than $0.3$ from it, on $26.6$% of that region's grid points, with a smallest eigenvalue of $-55.2$ (the `lift` rows of `c_pinn_t2_checks.csv`).
The warm-up then takes it much farther from the solution within its first $150$ steps: the non-convex share is $35$% after $50$ steps, $94$% after $100$ and $98$% after $150$, and the max error $0.19$, $0.63$ and $2.75$ (medians).
It does not stay there all along: the non-convex share falls to $40.8$% after $350$ steps ($37.3$% to $46.6$% over the seeds) and is back at $93.7$% after $500$ (medians; `w4-cpinn-curves-r2.log`).
The warm-up's loss is $1.37 \times 10^5$ at its start and still $8.59 \times 10^4$ at its end, against $0.49$ and $6.1 \times 10^{-3}$ on T1 (seed $0$, the MLflow run `seed=0 preset` in `maesolvers-cpinn-T1`; `w4-cpinn-t1-checks.log`), and $36$% of it at the start comes from the points farther than $0.3$ from the corner: the initial network's Laplacian is far from $2 \sqrt f$ over the whole square, not only near the corner.
So the first linearisation starts from a network non-convex on $93.6$% of the grid ($[76.5, 97.0]$%), with a max error of $1.33$.
The four linearisations bring the max error down to $0.783$, $0.534$, $0.429$ and $0.385$ at their ends, and the non-convex share to $88.2$%, $83.4$%, $82.4$% and $82.2$%; the comparison runs end after $40000$ steps at $0.199$ and $63.9$% (medians).
The failure is not confined to the corner: farther than $0.3$ from it, a region of $93$% of the square, the networks are non-convex on $93.9$% of the grid at the end of the warm-up and on $82.4$% after step $5000$, and their max error there is $1.32$ and $0.385$, against $1.33$ and $0.385$ on the whole grid (medians).

How much the lift's boundary error accounts for (lead 3): little.
$G$ misses $g$ by up to $1.02 \times 10^{-2}$ at $1025$ points per edge (`lift_boundary_misfit`) and by $6.43 \times 10^{-3}$ at the shared grid's boundary points, and every network has exactly that error there, since $D = 0$ on the boundary.
That is $46$% of the threshold of $1.41 \times 10^{-2}$ but $0.7$% to $6$% of the final max errors of the comparison runs, $0.108$ to $0.930$, which are $17$ to $145$ times it, so no seed would pass without it either.
What the lift does account for is the start: non-convex on a quarter of the grid, with a Laplacian far from $2 \sqrt f$, which the warm-up does not fit in its $1000$ steps.

The frozen cofactor (lead 2): at the start of the first linearisation it is not positive definite at $9440$ of the $10000$ collocation points ($[7720, 9760]$), and at $8320$ after step $5000$, so the linearised equation is not elliptic at most points from the first linearisation on, and nothing in it pulls the network back to convexity.
The Cordes weight $w = \operatorname{tr} A / (\operatorname{tr} A^2 + \delta)$ of the frozen cofactor $A$ takes both signs at those points, in every seed at each of the five probes from step $1000$ on, from $-9.73$ to $9.18$; the loss squares it, so what counts is $\lvert w \rvert$.
There $\lvert w \rvert$ has medians of $0.051$ to $0.172$, against $0.096$ to $0.287$ at the elliptic points (medians over the seeds at the five probes); the ratio of the two in a seed is $0.559$ to $0.595$ (medians; $0.27$ to $7.35$ over the seeds and probes), and the largest $\lvert w \rvert$ at those points is $0.96$ to $1.62$ times the largest at the elliptic points (medians; $0.355$ to $6.54$).
So in the median seed the weight gives those points about half the weight of the elliptic points, without dropping them; their median $\lvert w \rvert$ is above the elliptic points' in $4$, $2$, $2$, $1$ and $0$ of the ten seeds at the five probes.
It does move the loss toward them: they carry $22$% to $37$% of the loss of the linearisation that starts (medians), and $3.6$% to $5.4$% of $(\det D^2 u - f)^2$, which at the start of a linearisation is that loss without the factor $w^2$; the first share is the larger in every seed at every probe, and also within $0.1$ of the corner, between $0.1$ and $0.3$ from it and farther, each taken alone, in $8$ to $10$ of the seeds, so not only through the corner, near which $\lvert w \rvert$ is smaller (medians over the seeds of $0.0023$ to $0.035$ between $0.1$ and $0.3$ from it, against $0.056$ to $0.31$ farther than $0.3$; `w4-cpinn-weights.log`).
Whether that shift makes the loss of ellipticity worse is open: a training without the weight would tell, and this diagnosis did not run one.

The corner in the loss (lead 4): in the linearisations, yes; in the warm-up, no.
The $57$ to $88$ collocation points within $0.1$ of the corner, of $10000$, carry $79.9$% of the loss at the start of the first linearisation and $87.5$% to $89.2$% at the starts of the next three (medians; over the seeds $18.3$% to $99.4$% at the first, and at least $43.5$% from the second on), and the single largest point $33.5$% to $48.5$%; the points farther than $0.3$ carry $17.2$% and then $4.7$% to $6.5$%.
In the warm-up the same points carry $23.6$% of its loss at the start and $31.3$% at the end.
So the corner does not take the network away from the convex solution; the warm-up does that.
In the Newton stages, though, most of the loss sits at a few dozen points near the corner, while the network stays non-convex and its max error lies farther away.

In short: lead 1 places the departure in the warm-up's first $150$ steps, from a start that is already non-convex; lead 3's boundary error is a small part of the error, the lift's interior is the bad start; lead 2's loss of ellipticity holds at most points from the first linearisation on, where the Cordes weight takes both signs, is about half as large as at the elliptic points in the median seed and still moves the loss toward them, and whether that aggravates it is open; lead 4 holds in the linearisations and not in the warm-up.
The preset's defaults stay as they are, and a fix is outside this diagnosis.
JC ruled on #143 that `CPINN` is not fixed on T2, neither by another lift nor by a shorter or bounded warm-up, since the paper does not run C-PINN on T2, and this diagnosis stays a finding.
The two changes the diagnosis pointed to stay unmeasured: a lift whose second derivatives are closer to the solution's (the degree-$32$ interpolants of $g$ along the edges $x_1 = 1$ and $x_2 = 1$, where $g$ has an unbounded derivative at the corner, are what $G$ blends into the interior), and a shorter warm-up (one of $350$ steps would hand the first linearisation a network non-convex on $40.8$% of the grid, against $93.6$% after the preset's $1000$; medians, no training from there was run).
