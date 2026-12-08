# Deep Ritz splitting: published versus ours

`DeepRitzSplitting` with the preset's defaults, seeds $0$ to $9$, against Caboussat, Leclercq and Peruso (2026), "An adaptive Deep Ritz framework for second-order fully nonlinear partial differential equations", arXiv 2604.27731v2, read from the PDF in the Zotero library (item MTP6LCPI, attachment DBZ4WALR, `papers.md`).
**Level (ADR 0002): mismatch** on Table 2, T1 and T1b: the published success rates lie outside our $90$% Clopper-Pearson intervals in all eight rows, and the adaptive sampling gives no speed-up.
At $\alpha = 1$ the gap is one run in ten ($9/10$ in every setting against $10/10$; Fisher's exact test cannot tell them apart), and the splitting without resampling follows the paper's own no-resampling curve (Figure 4(c)) to within $1.2$ times at every marker, at the figure-only level; at $\alpha = 4$ no run reaches the threshold, against $6$ to $10$ of $10$.
Three findings explain most of it: as printed, the resampling barely changes the iterates (Finding 1); projecting the target from the network being trained, which the paper does not state, gives its adaptive curve at $\alpha = 1$ (Finding 2); and at $\alpha = 4$ our starts are far worse than the paper's, a larger boundary weight than our reading of the paper's halves their error, and the splitting does not recover from them (Finding 3).

Receipt: `deep_ritz_splitting.csv`, written by `run_deep_ritz_splitting.py` on a100server at commit 300dbc7, clean checkout, CPU, one torch thread per run, $24$ runs at a time; every run is an MLflow run named `cells=<S> seed=<s>` in `maesolvers-deep-ritz-splitting-T1` and `maesolvers-deep-ritz-splitting-T1b`, with its training curve, the errors and epochs of every iterate (`iterate_*`, stepped by the iteration), `success` and `wall_time`.
It replaces the receipt of commit 4c7c5a6, which ran $16$ iterations of $200$ epochs, a schedule the paper's figures do not show (The schedule, below); those runs stay in the same experiments under the same names, told apart by their commit tag, and their CSV is in the history at 32cb1e5.
The diagnostics below are MLflow runs of the same experiments whose names start with `diagnostic`; their iterates are in `deep_ritz_splitting_checks.csv`, whose column `schedule` names the schedule (`paper`, the preset's, at 300dbc7; `uniform`, the $16 \times 200$ epochs of the earlier receipt, and `short`, six iterations of $40$ epochs, both at 4c7c5a6; `start`, the start and one iteration of the paper's schedule, at bfb7c02), `target` (`frozen` or `live`) the target of a resampling, and `boundary_weight` the weight $C$ of the boundary penalty.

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

## Figures 4(c) and 8(c), as read

The figures (pp. 11 and 13) are raster images, $2353 \times 1651$ pixels, which `pdfimages` extracts from the PDF at their own resolution.
We located each marker in the pixels: the centroid of a disc of its colour after a morphological opening that removes the lines, the $x$ axis fitted to its seven ticks ($500$ to $3500$ epochs; residuals below $1$ epoch, $1.69$ epochs per pixel) and the logarithmic $y$ axis to its ticks ($755$ pixels per decade in Figure 4(c), $1076$ in Figure 8(c)).
The start's marker and the last sit on the frame of the plot, half clipped, and are read from their visible halves; in Figure 4(c) the markers of $S = 30$ and $S = 60$ lie under those of $S = 150$, drawn last, and in Figure 8(c) those of $S = 30$ until iteration $4$.
Figures 4(b) and 8(b) put their markers at the same epochs, and so does Figure 3(b) from its fourth marker on, where its smaller markers come clear of the bands.

The markers sit at epochs $226$; $418$ to $1378$, $192$ apart; $1513$; $1630$; and $1740$ to $3500$, $110$ apart, each to within about $2$ epochs: the start and $25$ splitting iterations, whose trainings take $192$ epochs each for the first six, $135$ and $117$ for the next two and $110$ for the last $17$, $3500$ epochs in all.
That is the preset's schedule (`docs/methods/deep_ritz_splitting.md`), so our iterate $n$ ends at the epoch of the paper's marker $n$.
Section 4.2 says the same in words: "the number of epochs used for each Deep Ritz solve is reduced as the iterations progress".

The relative Hessian error at each marker, the mean of the ten runs (the values divided by $3.156$ and $226.2$; each to within about $1$% of itself, the start's to about $5$%):

| Iterate | Epoch | Figure 4(c), no resampling | Figure 4(c), $S = 150$ | Figure 8(c), no resampling | Figure 8(c), $S = 30$ | Figure 8(c), $S = 150$ |
|---|---|---|---|---|---|---|
| $0$ | $226$ | $25$% | $25.7$% | $12.4$% | under $S = 150$ | $13.2$% |
| $1$ | $418$ | $14.8$% | $4.39$% | $10$% | under $S = 150$ | $5.96$% |
| $2$ | $610$ | $9.98$% | $2.44$% | $8.56$% | under $S = 150$ | $4.85$% |
| $3$ | $802$ | $7.58$% | $1.85$% | $7.71$% | under $S = 150$ | $4.3$% |
| $4$ | $994$ | $6.25$% | $1.55$% | $7.14$% | $3.73$% | $3.95$% |
| $5$ | $1186$ | $5.44$% | $1.41$% | $6.74$% | $3.49$% | $3.68$% |
| $6$ | $1378$ | $4.81$% | $1.33$% | $6.41$% | $3.26$% | $3.48$% |
| $7$ | $1513$ | $4.34$% | $1.3$% | $6.16$% | $3.17$% | $3.39$% |
| $8$ | $1630$ | $4.02$% | $1.3$% | $5.94$% | $3.14$% | $3.36$% |
| $9$ | $1740$ | $3.79$% | $1.29$% | $5.75$% | $3.11$% | $3.33$% |
| $10$ | $1850$ | $3.57$% | $1.29$% | $5.61$% | $3.09$% | $3.3$% |
| $11$ | $1960$ | $3.39$% | $1.29$% | $5.46$% | $3.06$% | $3.28$% |
| $12$ | $2070$ | $3.24$% | $1.29$% | $5.35$% | $3.03$% | $3.25$% |
| $13$ | $2180$ | $3.11$% | $1.29$% | $5.23$% | $3.01$% | $3.22$% |
| $14$ | $2290$ | $3.01$% | $1.29$% | $5.14$% | $2.99$% | $3.2$% |
| $15$ | $2400$ | $2.88$% | $1.29$% | $5.04$% | $2.96$% | $3.17$% |
| $16$ | $2510$ | $2.78$% | $1.28$% | $4.96$% | $2.94$% | $3.15$% |
| $17$ | $2620$ | $2.71$% | $1.28$% | $4.88$% | $2.91$% | $3.13$% |
| $18$ | $2730$ | $2.63$% | $1.28$% | $4.81$% | $2.89$% | $3.1$% |
| $19$ | $2840$ | $2.58$% | $1.28$% | $4.74$% | $2.87$% | $3.08$% |
| $20$ | $2950$ | $2.53$% | $1.28$% | $4.69$% | $2.85$% | $3.05$% |
| $21$ | $3060$ | $2.5$% | $1.28$% | $4.62$% | $2.83$% | $3.03$% |
| $22$ | $3170$ | $2.46$% | $1.28$% | $4.58$% | $2.81$% | $3.01$% |
| $23$ | $3280$ | $2.42$% | $1.28$% | $4.51$% | $2.79$% | $2.99$% |
| $24$ | $3390$ | $2.4$% | $1.28$% | $4.47$% | $2.77$% | $2.97$% |
| $25$ | $3500$ | $2.39$% | $1.28$% | $4.43$% | $2.74$% | $2.95$% |

The adaptive start is slightly above the uniform one in both figures, so the paper's starts may differ between its settings; ours are the same for every setting of one seed.

## How we measure

- **The iterates.** `Result.info["splitting"]` holds the network's parameters after the start and after each of the $25$ iterations, and the epochs of the schedule up to each; the script reloads each iterate and measures it, so the measure takes no time from the training.
- **The relative Hessian error.** The network's Hessian by automatic differentiation and the exact one in closed form, on the shared $201 \times 201$ evaluation grid of ADR 0007, integrated by the trapezoidal rule; that gives $\lVert D^2 u \rVert_{L^2} = 3.156$ and $226.2$, the values above.
- **Success and wall time.** A run succeeds when an iterate's relative Hessian error is below $5$%; its wall time is the time from the start of the training to the end of the first such iterate's training, or to the end of the last training (the cap, epoch $3500$).
  The mean over the ten seeds is the table's wall time, and the speed-up is the mean of `cells=0` over the mean of the setting.
- **The level.** ADR 0002's statistical level, adapted to a success rate: the published rate must lie inside our $90$% Clopper-Pearson interval of the success probability over the ten seeds.
  The wall times depend on the machine and, on a100server, on the other jobs running there, so they are recorded and compared as ratios, not judged; the epochs to the threshold, on the paper's own epoch axis, compare without the machine.

## Table 2: ours

Seeds $0$ to $9$ per setting; the interval is the $90$% Clopper-Pearson interval of our success probability, and Fisher's $p$ the two-sided exact test between the paper's ten runs and ours.

| Setting | $\alpha$ | Ours: success | Interval | Paper | Fisher's $p$ | Ours: wall time [min] | Speed-up | Epochs to $5$% (mean) | Paper: wall time [min] |
|---|---|---|---|---|---|---|---|---|---|
| Deep Ritz (`cells=0`) | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $21.7$ | $1.00\times$ | $1558$ | $6.01$ |
| $S = 30$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $21.3$ | $1.02\times$ | $1550$ | $2.22$ |
| $S = 60$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $19.0$ | $1.14\times$ | $1536$ | $2.11$ |
| $S = 150$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $17.9$ | $1.21\times$ | $1533$ | $2.32$ |
| Deep Ritz (`cells=0`) | $4$ | $0/10$ | $[0.00, 0.26]$ | $6/10$ | $0.01$ | $24.0$ | $1.00\times$ | $3500$ (cap) | $9.21$ |
| $S = 30$ | $4$ | $0/10$ | $[0.00, 0.26]$ | $10/10$ | $< 0.01$ | $23.6$ | $1.01\times$ | $3500$ (cap) | $3.58$ |
| $S = 60$ | $4$ | $0/10$ | $[0.00, 0.26]$ | $10/10$ | $< 0.01$ | $25.1$ | $0.95\times$ | $3500$ (cap) | $3.94$ |
| $S = 150$ | $4$ | $0/10$ | $[0.00, 0.26]$ | $9/10$ | $< 0.01$ | $21.5$ | $1.11\times$ | $3500$ (cap) | $4.12$ |

The relative Hessian error at the markers of iterates $0$, $1$, $2$, $4$, $8$, $16$ and $25$, labelled by their epoch, which is the same for our iterate and the paper's: ours the mean over the ten seeds, as the paper plots, and at $\alpha = 4$ also the median; the paper's from the transcription above (Figure 4(c): its $S = 30$ markers lie under those of $S = 150$; Figure 8(c): $S = 30$, under $S = 150$ until iterate $4$).

| Setting | $\alpha$ | $226$ ($0$) | $418$ ($1$) | $610$ ($2$) | $994$ ($4$) | $1630$ ($8$) | $2510$ ($16$) | $3500$ ($25$) |
|---|---|---|---|---|---|---|---|---|
| ours, `cells=0`, mean | $1$ | $24.6$% | $14.8$% | $10.4$% | $6.71$% | $4.38$% | $3.29$% | $2.70$% |
| paper, no resampling (Figure 4(c)) | $1$ | $25.0$% | $14.8$% | $9.98$% | $6.25$% | $4.02$% | $2.78$% | $2.39$% |
| ours, $S = 30$, mean | $1$ | $24.6$% | $14.6$% | $10.4$% | $6.72$% | $4.44$% | $3.41$% | $2.84$% |
| paper, $S = 150$ (Figure 4(c)) | $1$ | $25.7$% | $4.39$% | $2.44$% | $1.55$% | $1.30$% | $1.28$% | $1.28$% |
| ours, `cells=0`, mean | $4$ | $235$% | $205$% | $202$% | $182$% | $159$% | $139$% | $122$% |
| ours, `cells=0`, median | $4$ | $41.6$% | $34.6$% | $32.3$% | $30.4$% | $28.9$% | $27.3$% | $26.2$% |
| paper, no resampling (Figure 8(c)) | $4$ | $12.4$% | $10.0$% | $8.56$% | $7.14$% | $5.94$% | $4.96$% | $4.43$% |
| ours, $S = 30$, mean | $4$ | $235$% | $230$% | $215$% | $213$% | $211$% | $208$% | $206$% |
| ours, $S = 30$, median | $4$ | $41.6$% | $34.3$% | $31.6$% | $29.4$% | $27.4$% | $22.9$% | $21.5$% |
| paper, $S = 30$ (Figure 8(c)) | $4$ | $13.2$% | $5.96$% | $4.85$% | $3.73$% | $3.14$% | $2.94$% | $2.74$% |

Verdict: **mismatch** (ADR 0002, level 5) for every row of the table, by the rule fixed before the runs: the paper's rate lies outside our interval in all eight.
At $\alpha = 1$ the success rates differ by one run in ten, which Fisher's test does not tell apart from the paper's ($p = 1.00$); seed $0$ fails in every setting, at $6.2$% to $7.0$% after the last iteration, from a start at $24.6$%.
The splitting without resampling follows the paper's no-resampling curve of Figure 4(c) to within $1.2$ times at every marker, agreement at the figure-only level, on the same epochs.
What does not reproduce is the adaptive sampling: our three settings of $S$ give the curves, the rates and the epochs of `cells=0`, about $1550$ epochs to the threshold in each, so no speed-up (Finding 1), and at $\alpha = 4$ no setting reaches $5$% in any seed, against $6$ to $10$ of $10$ in the paper (Finding 3); the mean there is that of a few runs that start far off (seed $7$ at $1909$%, seed $6$ at $126$%).
A run takes $19$ to $32$ minutes on a100server, whose load average stayed between about $65$ and $85$ (on $128$ cores) with the other jobs there, so our wall times are $2.6$ to $9.6$ times the paper's, against a cap the paper does not state; they are recorded, not judged.
The speed-ups of $1.14$ and $1.21$ at $\alpha = 1$ come from the load, not the method: the epochs to the threshold are the same in every setting, and most runs of those two settings started after the six diagnostic runs of Finding 2, which ran next to the first $24$, had ended.
One training stopped early: iteration $2$ of seed $7$ at $\alpha = 4$, $S = 30$, whose L-BFGS step left the network unchanged (`stalled`); the next iteration went on from there.

## The schedule

Our first receipt (commit 4c7c5a6) ran $16$ iterations of $200$ epochs, read from the figures by eye as a marker every $200$ epochs; the review of PR #109 found the spacing uneven, and the pixels show $25$ iterations of falling length (Figures 4(c) and 8(c), as read, above).
On the earlier schedule our iterate $n$ was compared with the paper's value at epoch $200(n + 1)$, which is the paper's iterate $n$ only up to $n \approx 6$; now the two share their epochs.
The paper's schedule changes the success counts at $\alpha = 1$ by one run, $9$, $9$, $9$ and $8$ of $10$ before against $9$ of $10$ in every setting now, and at $\alpha = 4$ not at all ($0$ of $10$ in both); seed $0$ fails at $\alpha = 1$ in both, at $6.9$% to $7.4$% before and $6.2$% to $7.0$% now.
At about the same epochs, the end of the earlier schedule ($3400$) and iterate $24$ ($3390$), the median at $\alpha = 1$ is $3.0$% before and $2.3$% now, without resampling and with $S = 30$.
The new schedule also gives the start $26$ more Adam epochs ($156$ against $130$) before its $70$ L-BFGS epochs, which changes the starts at $\alpha = 4$ seed by seed (Finding 3).

## Finding 1: as eq. (2.4) reads, the resampling barely changes the iterates

Seed for seed, the four settings end within $1.3$ percentage points of each other at $\alpha = 1$ (seed $0$: $6.2$%, $6.4$%, $7.0$%, $7.0$%; seed $5$: $0.9$%, $1.1$%, $0.8$%, $0.8$%), and the mean curves of the four settings agree to within $0.3$ percentage points at every marker.
That is what the method as printed implies.
During iteration $n$ the target $P^n$ is the projection of the frozen $u^n$ (eq. (2.4)), so every resampled loss, with its weights $\lvert C_s \rvert / n_s$, is an unbiased estimate of the same integral (4.2), whose minimiser $u^{n+1}$ does not depend on the points; with $3000$ points on a smooth problem the quadrature error is already small, so moving the points changes little.
At $\alpha = 4$ the settings differ more, seed $8$ ending at $15.5$% without resampling and $6.3$% with $S = 30$, but no run comes near the threshold, and seed $7$ ends worse with resampling ($1786$% to $1926$% against $929$%).
The paper's adaptive curves, about three times below its uniform curve after the first iteration at $\alpha = 1$, need something the text does not state.

## Finding 2: projecting from the network being trained gives the paper's adaptive curve

A diagnostic, `--target live`, the preset's `target="live"` (when these runs were made, a subclass `LiveTarget` of the script, whose iterates the parameter reproduces bit for bit on short schedules of T1 and T1b: `/jczhang02/maesolvers-data/logs/w4-splitting-target-ab-compare.log` on a100server): at each resampling, the target at the new points is the projection of the Hessian of the network being trained, not of the frozen $u^n$, so each resampling is also a step of the splitting.
On T1 with $S = 30$ and the paper's schedule, seeds $0$ to $2$ all reach $5$%, and the error falls as in the paper's adaptive curve: after iteration $1$ it is $6.4$%, $16.0$% and $6.8$% (from starts at $24.6$%, $32.9$% and $36.6$%; frozen, $16.3$%, $21.6$% and $18.8$%), and after iteration $25$ it is $1.6$%, $4.0$% and $0.8$%, against $1.3$% in Figure 4(c) and $6.4$%, $4.6$% and $2.4$% frozen.
On the earlier uniform schedule the same three seeds also all reached it, ending at $1.1$%, $2.4$% and $0.7$% after $16$ iterations; in the short schedule of six iterations of $40$ epochs (three resamplings per training) the live target ends seed $0$ at $2.5$% against $4.1$% for the frozen one, and the frozen one at $S = 30$ again equals `cells=0` ($4.0$%).
At $\alpha = 4$ the live target helps too, but reaches $5$% in one seed of three ($4.0$%, seed $1$; seeds $0$ and $2$ end at $8.6$% and $6.1$%, against $22.0$% and $17.8$% frozen), against $10/10$ in the paper: it does not make up for the start (Finding 3).
This reading departs from eq. (2.4), and the paper does not say which network its resampling projects, so the preset keeps the frozen $u^n$ by default (`target="frozen"`); the evidence says the paper's adaptive rows may rest on the other one.

## Finding 3: at $\alpha = 4$ our starts are far worse than the paper's, the boundary weight moves them, and the splitting does not recover

Trained by Deep Ritz in the start's $226$ epochs, our starts are at $26.0$% (median; $7.7$% to $36.6$%) on T1, where Figure 4(c) starts at $25$%, but at $41.6$% on T1b (median; $25.2$% to $56.4$% for eight seeds, seed $6$ at $126$% and seed $7$ at $1909$%), where Figure 8(c) starts at $12.4$% (our first transcription, by eye, read $18$%).
From there the splitting stagnates: without resampling the median falls only to $26.2$% after $25$ iterations, and seed $7$ ends at $929$%.
The start decides the end: without resampling the two best starts (seeds $8$ and $1$, $25$%) give the two best final iterates ($15.5$% and $10.0$%), the two worst (seeds $6$ and $7$) the two worst, and no seed comes within twice the threshold.
The start at $\alpha = 4$ is also fragile: the $26$ more Adam epochs of the paper's schedule move seed $7$'s start from $24.4$% to $1909$% and seed $3$'s from $266$% to $41.8$%, while at $\alpha = 1$ no start moves by more than $8$ percentage points.

The boundary weight $C = 100$ is our reading of Section 6.1 (Finding 4), and at $\alpha = 4$ the interior terms of the loss are about $5000$ times larger than at $\alpha = 1$ ($\lVert D^2 u \rVert_{L^2}^2 \approx 5.1 \times 10^4$ against $10$), so the same $C$ holds the boundary far more loosely.
A diagnostic tests it (`--boundary-weight`, schedule `start` in `deep_ritz_splitting_checks.csv`, at commit bfb7c02): the start and the first iteration of the paper's schedule on T1b, `cells=0`, seeds $0$ to $9$, with $C = 1000$ and $C = 10000$; the first two trainings of the receipt's `cells=0` runs, same seeds, are the runs at $C = 100$.

| $C$ | start (epoch $226$): median | range | iteration $1$ (epoch $418$): median |
|---|---|---|---|
| $100$ (receipt) | $41.6$% | $25.2$% to $1909$% | $34.6$% |
| $1000$ | $20.9$% | $15.9$% to $24.8$% | $14.4$% |
| $10000$ | $16.5$% | $3.5$% to $29.6$% | $12.1$% |

A larger $C$ halves the median start and removes the starts far off, and at $C = 10000$ two seeds start below $5$%.
Only the starts measure the start alone; the first iteration also trains with the larger $C$.
For reference, the exact solution of the start problem (2.6), $\Delta u_0 = 2 \sqrt f$ with $u_0 = g$ (finite differences, $400 \times 400$, `--poisson-start`), has a relative Hessian error of $8.9$% on T1 and $38.3$% on T1b.
Our starts at $C = 1000$ are all below that, so a start better than the exact solution of (2.6), as the paper's is at $\alpha = 4$ ($12.4$%), needs no other start problem: trained on (2.6) for $226$ epochs, a convex network held to the boundary by a penalty can be closer to the solution of the Monge-Ampere equation than the exact solution of (2.6) is.
Whether the paper's $6$ to $10$ of $10$ at $\alpha = 4$ follow from a larger $C$ over the whole schedule is not measured here (issue #111); the preset keeps $C = 100$, so the level above stays a mismatch.

### The rules of the diagnostics, fixed before the runs

The start (issue #118): one setting of the preset changes at a time, on the schedule `start` (the start and the first iteration), T1 and T1b, `cells=0`, seeds $0$ to $9$: the learning rate of Adam ($10^{-4}$ and $10^{-2}$ against $10^{-3}$), the Adam epochs of the start ($0$ and $312$ against $156$, its $70$ L-BFGS epochs and the first iteration unchanged), `init_std` ($0.1$ and $0.3$ against $1$), the scale of the solution (T1b divided by $c = 10$ and $c = 100$, the second taking $\lVert D^2 u \rVert_{L^2}$ from $226.2$ to $2.262$, near T1's $3.156$, and T1 multiplied by $10$ and $100$, its mirror, $c = 0.1$ and $c = 0.01$), and the points of the measure (a $100 \times 100$ Gauss-Legendre rule and the $3000$ collocation points of the start, on the networks of the preset's own runs, which reproduce the receipt's starts).
A setting is **supported** as the cause of the gap at $\alpha = 4$ if the median start on T1b falls to at most $24.8$%, twice Figure 8(c)'s $12.4$%, while T1's stays within a factor $2$ of Figure 4(c)'s $25$%; **ruled out** if the median start on T1b stays above $31.2$% (three quarters of the preset's $41.6$%) or T1's leaves that band; **partial** otherwise.
The means are reported beside the medians, as the figures plot the mean.

The boundary weight over the whole schedule (issue #111): $C = 1000$ and $C = 10000$, T1 and T1b, `cells=0` and `cells=30`, seeds $0$ to $9$, the paper's schedule.
Each setting is judged as Table 2 is, by whether the paper's success rate lies inside our $90$% Clopper-Pearson interval; T1 gets worse if its success count falls below the receipt's $9$ of $10$ or its median final error rises by more than a factor $1.5$.

The PINN baseline (issue #117): `DirichletICNN()` at its defaults on T1 and T1b, seeds $0$ to $9$, its relative Hessian error measured every $25$ BFGS steps on the shared grid, as the splitting's; a run succeeds at the first measure below $5$%, its time is the training's to that step without the measures' own, and the cap is the end of the training, $10000$ steps or the preset's tolerance.
Its level is that of Table 2: statistical if the paper's success rate lies inside our $90$% Clopper-Pearson interval, a mismatch otherwise; its wall time is recorded, not judged.

## Finding 4: the paper's PINN baseline is the input convex network, not the penalty MLP

Section 6.1 compares with "the PINN method of [18], using $3000$ collocation points and $\lambda = 100$", [18] being Nystrom-Vestberg 2023.
$\lambda = 100$ is the boundary weight of their input convex network (Example 4.2, `DirichletICNN`); their penalty MLP has a hard boundary ansatz and no boundary weight (`penalty_mlp.md`).
So issue #47's reading, the penalty MLP, is likely wrong; neither is compared here (Not compared).

## Conventions that differ

- **Schedule.** The paper gives the L-BFGS configuration (Table 1), the falling number of L-BFGS epochs, "up to $70$" down to "as few as $4$" (Section 5), and through the markers of its figures the epochs of each training, $226$ for the start, then $192$, $135$, $117$ and $110$, $3500$ in all over $25$ iterations; where the L-BFGS epochs fall within that, $70$ to iteration $6$ and $4$ from iteration $9$, is our reading, and the preset spends the rest of each training on Adam, one step per epoch, learning rate $10^{-3}$, which the paper does not give (`docs/methods/deep_ritz_splitting.md`).
- **Resampling.** Every $10$ epochs (arXiv v1, Section 6.1; v2 does not say), from the sampler's points at the start of each iteration; the cell volumes from $30000$ uniform points.
  The start trains on the sampler's points without resampling; the paper does not say, and its adaptive starts sit above its uniform ones in Figures 4(c) and 8(c), so it may resample during the start.
  L-BFGS keeps its curvature pairs across a resampling.
- **The target after a resampling.** $P^n$ projected at the new points from the frozen $u^n$, as eq. (2.4) defines it, the preset's default `target="frozen"` (Finding 2 tests the other reading, `target="live"`).
- **Projection.** Our solution of the local problem (2.4), not the algorithms of the paper's references [26, 30]; a test checks it against a brute-force search.
- **Float64** throughout, as ADR 0008 requires; **one torch thread** per run, on a shared server.

## Not compared

- The PINN rows of Table 2: the paper's PINN is the method of Nystrom-Vestberg 2023 with $\lambda = 100$, which is the boundary weight of their input convex network (`DirichletICNN`, `icnn.md`), not of the penalty MLP; the paper does not say which network, loss or optimizer it ran, and `DirichletICNN` records no iterates from which a time to the threshold could be read.
- The other test cases (Sections 6.2 to 6.5 and 7: T2b, T8, Pucci's equation, the Minkowski problem, the transport problems T12, T14, T15a and T15b): figures only.
  T2b is in the catalogue and `SplittingSolver` takes a transport problem with `start=None` and `IdentityStart`, but neither is measured here; T14, T15a and T15b are not in the catalogue (issue #110), and T15a has a target density, which `Transport` takes since ADR 0009 but no shipped projection handles.

## Rerun

```sh
just push
# about half an hour per run on a loaded a100server; 80 runs
just remote-bg drs-paper-receipt env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --workers 24 \
  --out /jczhang02/maesolvers-data/data/drs-paper-receipt.csv
# copy it back to benchmarks/deep_ritz_splitting.csv, then, nothing trained:
just remote python benchmarks/run_deep_ritz_splitting.py --summary
# Finding 3's reference, the exact Poisson start by finite differences (seconds)
just remote python benchmarks/run_deep_ritz_splitting.py --poisson-start
```

The diagnostics of Findings 1 to 3, in `deep_ritz_splitting_checks.csv` with the schedule that names them (`paper` at 300dbc7, `start` at bfb7c02, the other two at 4c7c5a6, whose code trains them as 300dbc7 does):

```sh
D=/jczhang02/maesolvers-data/data
# paper: the preset's schedule
just remote-bg drs-paper-live env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 T1b \
  --cells 30 --seeds 0 1 2 --target live --workers 6 --name diagnostic --out $D/drs-paper-live.csv
# uniform: the earlier receipt's 16 x 200 epochs
UNIFORM="--iterations 16 --epochs 200 --refine-epochs 70 --last-refine-epochs 4"
just remote-bg drs-live env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 T1b \
  --cells 30 --seeds 0 1 2 $UNIFORM --target live --workers 6 --name diagnostic --out $D/drs-live.csv
# short: six iterations of 40 epochs
SHORT="--iterations 6 --epochs 40 --refine-epochs 20 --last-refine-epochs 4"
just remote-bg drs-diag env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 \
  --cells 0 30 --seeds 0 $SHORT --workers 2 --name diagnostic --out $D/drs-diag-frozen.csv
just remote-bg drs-diag-live env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 \
  --cells 30 --seeds 0 $SHORT --target live --workers 1 --name diagnostic --out $D/drs-diag-live.csv
# start: the start and one iteration with a larger boundary weight (Finding 3), C = 1000 and 10000
for C in 1000 10000; do
  just remote-bg drs-start-c$C env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1b \
    --cells 0 --seeds 0 1 2 3 4 5 6 7 8 9 --iterations 1 --epochs 226 192 --refine-epochs 70 70 \
    --boundary-weight $C --workers 10 --name diagnostic --out $D/drs-start-c$C.csv
done
```
