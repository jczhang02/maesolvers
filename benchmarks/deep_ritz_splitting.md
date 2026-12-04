# Deep Ritz splitting: published versus ours

`DeepRitzSplitting` with the preset's defaults, seeds $0$ to $9$, against Caboussat, Leclercq and Peruso (2026), "An adaptive Deep Ritz framework for fully nonlinear PDEs", arXiv 2604.27731v2, read from the arXiv PDF (the paper is not in the Zotero library, `papers.md`).
**Level (ADR 0002): mismatch** on Table 2, T1 and T1b: the published success rates lie outside our $90$% Clopper-Pearson intervals in all eight rows, and the adaptive sampling gives no speed-up.
At $\alpha = 1$ the gap is one or two runs in ten ($9/10$ and $8/10$ against $10/10$; Fisher's exact test cannot tell them apart), and the splitting without resampling follows the paper's own no-resampling curve (Figure 4(c)) at the figure-only level; at $\alpha = 4$ no run reaches the threshold, against $6$ to $10$ of $10$.
Three findings explain most of it: as printed, the resampling barely changes the iterates (Finding 1); projecting the target from the network being trained, which the paper does not state, gives its adaptive curve at $\alpha = 1$ (Finding 2); and at $\alpha = 4$ our starts are far worse than the paper's, and the splitting does not recover from them (Finding 3).

Receipt: `deep_ritz_splitting.csv`, written by `run_deep_ritz_splitting.py` on a100server at commit 4c7c5a6, CPU, one torch thread per run, $24$ runs at a time (a GPU smoke run of one seed, at 30bb79b, was stopped before its first iterate, so the GPU's speed is not measured); every run is an MLflow run named `cells=<S> seed=<s>` in `maesolvers-deep-ritz-splitting-T1` and `maesolvers-deep-ritz-splitting-T1b`, with its training curve, the errors of every iterate (`iterate_*`, stepped by the iteration), `success` and `wall_time`.
The diagnostics below are MLflow runs of the same experiments whose names start with `diagnostic`, at the same commit; their iterates are in `deep_ritz_splitting_checks.csv`, whose columns `schedule` (`short` or `full`) and `target` (`frozen` or `live`) name the run.

## Table 2, as printed

Table 2 (p. 15): "First exponential test case: computational cost. We report the mean wall-clock time over 10 independent runs to reach a relative Hessian error below 5%; if the threshold is not reached, the time at the cap is used. The speed-up is computed relative to the standard Deep Ritz for the same value of $\alpha$."
The problem (Section 6.1) is $\det D^2 u = f$ on $(0, 1)^2$ with the Dirichlet data of $u = \exp(\alpha \lvert x \rvert^2 / 2)$: T1 for $\alpha = 1$, T1b for $\alpha = 4$.

| Method | $\alpha$ | Success rate | Wall time [min] | Speed-up |
|---|---|---|---|---|
| Deep Ritz | $1$ | $10/10$ | $6.01$ | $1.00\times$ |
| PINNs | $1$ | $10/10$ | $1.61$ | $3.72\times$ |
| Adaptive Deep Ritz, $S = 30$ | $1$ | $10/10$ | $2.22$ | $2.71\times$ |
| Adaptive Deep Ritz, $S = 60$ | $1$ | $10/10$ | $2.11$ | $2.84\times$ |
| Adaptive Deep Ritz, $S = 150$ | $1$ | $10/10$ | $2.32$ | $2.59\times$ |
| Deep Ritz | $4$ | $6/10$ | $9.21$ | $1.00\times$ |
| PINNs | $4$ | $2/10$ | $9.39$ | $0.98\times$ |
| Adaptive Deep Ritz, $S = 30$ | $4$ | $10/10$ | $3.58$ | $2.57\times$ |
| Adaptive Deep Ritz, $S = 60$ | $4$ | $10/10$ | $3.94$ | $2.33\times$ |
| Adaptive Deep Ritz, $S = 150$ | $4$ | $9/10$ | $4.12$ | $2.24\times$ |

The paper does not define the relative Hessian error, the points it is measured on, the cap or the hardware.
Its Figures 4 and 8 plot the absolute "$H^2$ error" at the end of every splitting iteration, the mean over the same $10$ runs with a $5$% to $95$% band; with $\lVert D^2 u \rVert_{L^2} = 3.156$ for $\alpha = 1$ and $226.2$ for $\alpha = 4$, $5$% is $0.158$ and $11.3$ there, and the figures cross these levels where the table's times and success rates say they should.
So we read the relative Hessian error as $\lVert D^2 u_{NN} - D^2 u \rVert_{L^2} / \lVert D^2 u \rVert_{L^2}$, measured at the end of each splitting iteration, and the cap as the end of the last iteration.
"Deep Ritz" is the same splitting without resampling (`cells=0`); "PINNs" is the method of Nystrom-Vestberg 2023 with $3000$ collocation points and $\lambda = 100$ (Section 6.1), not compared here (Not compared).

## How we measure

- **The iterates.** `Result.info["splitting"]` holds the network's parameters after the start and after each of the $16$ iterations; the script reloads each iterate and measures it, so the measure takes no time from the training.
- **The relative Hessian error.** The network's Hessian by automatic differentiation and the exact one in closed form, on the shared $201 \times 201$ evaluation grid of ADR 0007, integrated by the trapezoidal rule; that gives $\lVert D^2 u \rVert_{L^2} = 3.156$ and $226.2$, the values above.
- **Success and wall time.** A run succeeds when an iterate's relative Hessian error is below $5$%; its wall time is the time from the start of the training to the end of the first such iterate's training, or to the end of the last training (the cap).
  The mean over the ten seeds is the table's wall time, and the speed-up is the mean of `cells=0` over the mean of the setting.
- **The level.** ADR 0002's statistical level, adapted to a success rate: the published rate must lie inside our $90$% Clopper-Pearson interval of the success probability over the ten seeds.
  The wall times depend on the machine and, on a100server, on the other jobs running there, so they are recorded and compared as ratios, not judged; the epochs to the threshold, $200$ per iteration, compare without the machine.

## Table 2: ours

Seeds $0$ to $9$ per setting; the interval is the $90$% Clopper-Pearson interval of our success probability, and Fisher's $p$ the two-sided exact test between the paper's ten runs and ours.

| Setting | $\alpha$ | Ours: success | Interval | Paper | Fisher's $p$ | Ours: wall time [min] | Speed-up | Epochs to $5$% (mean) | Paper: wall time [min] |
|---|---|---|---|---|---|---|---|---|---|
| Deep Ritz (`cells=0`) | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $82.6$ | $1.00\times$ | $2040$ | $6.01$ |
| $S = 30$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $81.7$ | $1.01\times$ | $2000$ | $2.22$ |
| $S = 60$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $80.7$ | $1.02\times$ | $1900$ | $2.11$ |
| $S = 150$ | $1$ | $8/10$ | $[0.49, 0.96]$ | $10/10$ | $0.47$ | $87.2$ | $0.95\times$ | $2040$ | $2.32$ |
| Deep Ritz (`cells=0`) | $4$ | $0/10$ | $[0.00, 0.26]$ | $6/10$ | $0.01$ | $111.4$ | $1.00\times$ | $3400$ (cap) | $9.21$ |
| $S = 30$ | $4$ | $0/10$ | $[0.00, 0.26]$ | $10/10$ | $< 0.01$ | $97.1$ | $1.15\times$ | $3400$ (cap) | $3.58$ |
| $S = 60$ | $4$ | $0/10$ | $[0.00, 0.26]$ | $10/10$ | $< 0.01$ | $97.2$ | $1.15\times$ | $3400$ (cap) | $3.94$ |
| $S = 150$ | $4$ | $0/10$ | $[0.00, 0.26]$ | $9/10$ | $< 0.01$ | $43.8$ | $2.55\times$ | $3400$ (cap) | $4.12$ |

The median relative Hessian error over the ten seeds, at the end of the start (iterate $0$) and of iterations $1$, $2$, $4$, $8$ and $16$, next to the mean the paper plots in Figures 4(c) and 8(c), read from the rendered figures (divided by $3.156$ and $226.2$; the figures' $y$ axes are logarithmic, so two digits at best):

| Setting | $\alpha$ | $0$ | $1$ | $2$ | $4$ | $8$ | $16$ |
|---|---|---|---|---|---|---|---|
| ours, `cells=0` | $1$ | $24.7$% | $15.2$% | $10.2$% | $7.0$% | $4.7$% | $3.0$% |
| ours, $S = 30$ | $1$ | $24.7$% | $15.2$% | $10.3$% | $7.0$% | $4.7$% | $3.0$% |
| paper, no resampling (Figure 4(c)) | $1$ | $25$% | $14$% | $9.5$% | $6.3$% | $3.6$% | $2.4$% |
| paper, $S = 30$ (Figure 4(c)) | $1$ | $25$% | $4.4$% | $2.4$% | $1.6$% | $1.3$% | $1.3$% |
| ours, `cells=0` | $4$ | $44.8$% | $36.4$% | $33.5$% | $31.0$% | $28.7$% | $26.7$% |
| ours, $S = 30$ | $4$ | $44.8$% | $36.3$% | $33.0$% | $30.6$% | $28.5$% | $26.6$% |
| paper, no resampling (Figure 8(c)) | $4$ | $18$% | $12$% | $10$% | $8$% | $6$% | $4.5$% |
| paper, $S = 30$ (Figure 8(c)) | $4$ | $18$% | $6.6$% | $5$% | $4$% | $3$% | $2.7$% |

Verdict: **mismatch** (ADR 0002, level 5) for every row of the table, by the rule fixed before the runs: the paper's rate lies outside our interval in all eight.
At $\alpha = 1$ the success rates differ by one or two runs in ten, which Fisher's test does not tell apart from the paper's ($p \ge 0.47$); seed $0$ fails in every setting, at $6.9$% to $7.4$%, and seed $1$ at $S = 150$, at $5.2$%.
The splitting without resampling follows the paper's no-resampling curve of Figure 4(c) to within about $1.3$ times at every iterate, agreement at the figure-only level.
What does not reproduce is the adaptive sampling: our three settings of $S$ give the curves, the rates and the times of `cells=0`, speed-ups $0.95$ to $1.02$ against the paper's $2.59$ to $2.84$ (Finding 1), and at $\alpha = 4$ no setting reaches $5$% in any seed, against $6$ to $10$ of $10$ in the paper (Finding 3).
The wall times are $11$ to $38$ times the paper's: a run takes $28$ to $129$ minutes on a100server, whose load average stayed between about $45$ and $150$ (on $128$ cores) with the other jobs there, against a cap the paper does not state; they are recorded, not judged.
The load also moves the ratios: the ten runs at $\alpha = 4$, $S = 150$ were the last of the receipt to start and took $44$ minutes to the same cap that took $97$ to $111$ minutes in the other settings, a speed-up of $2.55\times$ that we put down to the load, which no run records (the server's load average was $60$ to $125$ while they ran); the epochs, $3400$ in every run at $\alpha = 4$, show no speed-up.

## Finding 1: as eq. (2.4) reads, the resampling barely changes the iterates

Seed for seed, the four settings end within $0.6$ percentage points of each other at $\alpha = 1$ (seed $0$: $7.4$%, $7.2$%, $6.9$%, $6.9$%; seed $5$: $1.7$%, $1.7$%, $1.8$%, $1.9$%), and the median curves of the table above agree to two digits.
That is what the method as printed implies.
During iteration $n$ the target $P^n$ is the projection of the frozen $u^n$ (eq. (2.4)), so every resampled loss, with its weights $\lvert C_s \rvert / n_s$, is an unbiased estimate of the same integral (4.2), whose minimiser $u^{n+1}$ does not depend on the points; with $3000$ points on a smooth problem the quadrature error is already small, so moving the points changes little.
The paper's adaptive curves, about three times below its uniform curve after the first iteration at $\alpha = 1$, need something the text does not state.

## Finding 2: projecting from the network being trained gives the paper's adaptive curve

A diagnostic, `--target live` (`LiveTarget` in the script): at each resampling, the target at the new points is the projection of the Hessian of the network being trained, not of the frozen $u^n$, so each of the $19$ resamplings of a training is also a step of the splitting.
On T1 with $S = 30$, seeds $0$ to $2$ all reach $5$%, and the error falls as in the paper's adaptive curve: after iteration $1$ it is $7.2$%, $15.8$% and $3.7$% (from $21.1$%, $39.7$% and $29.3$%; as printed, $14.3$%, $24.1$% and $15.2$%), and after iteration $16$ it is $1.1$%, $2.4$% and $0.7$%, against $1.3$% in Figure 4(c) and $7.2$%, $4.7$% and $3.4$% as printed.
In the shorter schedule of six iterations of $40$ epochs (three resamplings per training) the live target ends seed $0$ at $2.5$% against $4.1$% for the frozen one, and the frozen one at $S = 30$ again equals `cells=0` ($4.0$%).
At $\alpha = 4$ the live target helps too, but reaches $5$% in one seed of three ($4.0$%; the other two end at $14.2$% and $12.1$%), against $10/10$ in the paper: it does not make up for the start (Finding 3).
This reading departs from eq. (2.4), and the paper does not say which network its resampling projects, so the preset keeps the frozen $u^n$; the evidence says the paper's adaptive rows may rest on the other one.

## Finding 3: at $\alpha = 4$ our starts are far worse than the paper's, and the splitting does not recover

Trained by Deep Ritz in the start's $200$ epochs, our starts are at $24.7$% (median; $14.7$% to $39.7$%) on T1, as in Figure 4(c), but at $44.8$% on T1b (median; $24.4$% to $59.0$%, and seed $3$ at $265$%), where Figure 8(c) starts at about $40$, $18$%.
From there the splitting stagnates: the median falls only to $26.7$% after $16$ iterations, in every setting, and seed $3$ ends at $176$% to $247$%.
The start decides the end: without resampling the four best starts (seeds $7$, $8$, $9$ and $4$, $24.4$% to $34.5$%) give the four best final iterates ($10.2$% to $16.6$%), and no seed comes within twice the threshold.
For reference, the exact solution of the start problem (2.6), $\Delta u_0 = 2 \sqrt f$ with $u_0 = g$ (finite differences, $400 \times 400$, `--poisson-start`), has a relative Hessian error of $8.9$% on T1 and $38.3$% on T1b; a trained start is not that solution (the boundary is a penalty, the network convex, the energy a Monte Carlo sum), and four of our ten starts on T1b are below it.
Why the paper's start at $\alpha = 4$ is so much better, the paper does not say, and we have not found out.

## Finding 4: the paper's PINN baseline is the input convex network, not the penalty MLP

Section 6.1 compares with "the PINN method of [18], using $3000$ collocation points and $\lambda = 100$", [18] being Nystrom-Vestberg 2023.
$\lambda = 100$ is the boundary weight of their input convex network (Example 4.2, `DirichletICNN`); their penalty MLP has a hard boundary ansatz and no boundary weight (`penalty_mlp.md`).
So issue #47's reading, the penalty MLP, is likely wrong; neither is compared here (Not compared).

## Conventions that differ

- **Schedule.** The paper gives the L-BFGS configuration (Table 1), the falling number of L-BFGS epochs, $70$ down to $4$ (Section 5), and through its figures $200$ epochs per training and $16$ iterations after the start; the preset spends the rest of each training's $200$ epochs on Adam, one step per epoch, learning rate $10^{-3}$, which the paper does not give (`docs/methods/deep_ritz_splitting.md`).
- **Resampling.** Every $10$ epochs (arXiv v1, Section 6.1; v2 does not say), from the sampler's points at the start of each iteration; the cell volumes from $30000$ uniform points.
  L-BFGS keeps its curvature pairs across a resampling.
- **The target after a resampling.** $P^n$ projected at the new points from the frozen $u^n$, as eq. (2.4) defines it (Finding 2 tests the other reading).
- **Projection.** Our solution of the local problem (2.4), not the algorithms of the paper's references [26, 30]; a test checks it against a brute-force search.
- **Float64** throughout, as ADR 0008 requires; **one torch thread** per run, on a shared server.

## Not compared

- The PINN rows of Table 2: the paper's PINN is the method of Nystrom-Vestberg 2023 with $\lambda = 100$, which is the boundary weight of their input convex network (`DirichletICNN`, `icnn.md`), not of the penalty MLP; the paper does not say which network, loss or optimizer it ran, and `DirichletICNN` records no iterates from which a time to the threshold could be read.
- The other test cases (Sections 6.2 to 6.5: T2b, T8, Pucci's equation, the Minkowski problem, the transport problems T12, T14, T15a and T15b): figures only.
  T2b is in the catalogue and `SplittingSolver` takes a transport problem with `start=None` and `IdentityStart`, but neither is measured here; T14, T15a and T15b are not in the catalogue, and T15a has a target density, which `Transport` takes since ADR 0009 but no shipped projection handles.

## Rerun

```sh
just push
# about two hours per run on a loaded a100server; 80 runs
just remote-bg drs-receipt env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --workers 24 \
  --out /jczhang02/maesolvers-data/data/drs-receipt.csv
# copy it back to benchmarks/deep_ritz_splitting.csv, then, nothing trained:
uv run python benchmarks/run_deep_ritz_splitting.py --summary
# Finding 3's reference, the exact Poisson start by finite differences (seconds)
just remote python benchmarks/run_deep_ritz_splitting.py --poisson-start
```

The diagnostics of Findings 1 and 2:

```sh
D=/jczhang02/maesolvers-data/data
SHORT="--iterations 6 --epochs 40 --refine-epochs 20 --last-refine-epochs 4"
just remote-bg drs-diag env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 \
  --cells 0 30 --seeds 0 $SHORT --workers 2 --name diagnostic --out $D/drs-diag-frozen.csv
just remote-bg drs-diag-live env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 \
  --cells 30 --seeds 0 $SHORT --target live --workers 1 --name diagnostic --out $D/drs-diag-live.csv
just remote-bg drs-live env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 T1b \
  --cells 30 --seeds 0 1 2 --target live --workers 6 --name diagnostic --out $D/drs-live.csv
```
