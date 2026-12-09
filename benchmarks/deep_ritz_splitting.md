# Deep Ritz splitting: published versus ours

`DeepRitzSplitting` with the preset's defaults, seeds $0$ to $9$, against Caboussat, Leclercq and Peruso (2026), "An adaptive Deep Ritz framework for second-order fully nonlinear partial differential equations", arXiv 2604.27731v2, read from the PDF in the Zotero library (item MTP6LCPI, attachment DBZ4WALR, `papers.md`).
**Level (ADR 0002): mismatch** on Table 2's eight rows of the splitting, T1 and T1b: the published success rates lie outside our $90$% Clopper-Pearson intervals in all eight, and the adaptive sampling gives no speed-up; **statistical** on its two rows of the PINN baseline, `DirichletICNN` at its defaults ($10/10$ and $0/10$ against $10/10$ and $2/10$, Finding 4).
At $\alpha = 1$ the gap is one run in ten ($9/10$ in every setting against $10/10$; Fisher's exact test cannot tell them apart), and the splitting without resampling follows the paper's own no-resampling curve (Figure 4(c)) to within $1.2$ times at every marker, at the figure-only level; at $\alpha = 4$ no run reaches the threshold, against $6$ to $10$ of $10$.
Three findings explain most of it: as printed, the resampling barely changes the iterates (Finding 1); projecting the target from the network being trained, which the paper does not state, gives its adaptive curve at $\alpha = 1$ (Finding 2); and at $\alpha = 4$ the boundary weight $C = 100$ of our reading holds the boundary too loosely, so our starts are far worse than the paper's and the splitting does not recover from them, while $C = 1000$ gives the Deep Ritz row's $6/10$ and $C = 10000$ the $10/10$ of the row $S = 30$, at a cost of one or two runs in ten at $\alpha = 1$ (Finding 3).

Receipt: `deep_ritz_splitting.csv`, written by `run_deep_ritz_splitting.py` on a100server at commit 300dbc7, clean checkout, CPU, one torch thread per run, $24$ runs at a time; every run is an MLflow run named `cells=<S> seed=<s>` in `maesolvers-deep-ritz-splitting-T1` and `maesolvers-deep-ritz-splitting-T1b`, with its training curve, the errors and epochs of every iterate (`iterate_*`, stepped by the iteration), `success` and `wall_time`.
It replaces the receipt of commit 4c7c5a6, which ran $16$ iterations of $200$ epochs, a schedule the paper's figures do not show (The schedule, below); those runs stay in the same experiments under the same names, told apart by their commit tag, and their CSV is in the history at 32cb1e5.
The PINN rows have their own receipt, `deep_ritz_splitting_pinn.csv` (Finding 4).
The diagnostics below are MLflow runs of the same experiments whose names start with `diagnostic`; their iterates are in `deep_ritz_splitting_checks.csv`, whose column `schedule` names the schedule (`paper`, the preset's, at 300dbc7 and, for the boundary weights of Finding 3, at 6653485; `uniform`, the $16 \times 200$ epochs of the earlier receipt, and `short`, six iterations of $40$ epochs, both at 4c7c5a6; `start`, the start and one iteration of the paper's schedule, at bfb7c02 and, for the settings of Finding 3, at 6653485), `candidate` the setting a diagnostic changes from the preset and its value (`preset` for none, `target=live`, `boundary_weight=1000`, `adam_lr=1e-4`, `points=gauss` and so on), `target` (`frozen` or `live`) the target of a resampling, and `boundary_weight` the weight $C$ of the boundary penalty.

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
"Deep Ritz" is the same splitting without resampling (`cells=0`); "PINNs" is the method of Nystrom-Vestberg 2023 with $3000$ collocation points and $\lambda = 100$ (Section 6.1), which we read as their input convex network, `DirichletICNN` at its defaults (Finding 4).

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
- **The PINN.** `DirichletICNN` records no iterates, so a callback of the script measures its relative Hessian error during the training, every $25$ BFGS steps, on the same grid, and once more at the end of the training; a run succeeds at the first measure below $5$%, the one at the end counting as the last, its wall time is the training's to that step less the callback's own, and its cap is the end of the training ($10000$ steps, or earlier when BFGS stalls).
- **The level.** ADR 0002's statistical level, adapted to a success rate: the published rate must lie inside our $90$% Clopper-Pearson interval of the success probability over the ten seeds.
  The wall times depend on the machine and, on a100server, on the other jobs running there, so they are recorded and compared as ratios, not judged; the epochs to the threshold, on the paper's own epoch axis, compare without the machine.

## Table 2: ours

Seeds $0$ to $9$ per setting; the interval is the $90$% Clopper-Pearson interval of our success probability, and Fisher's $p$ the two-sided exact test between the paper's ten runs and ours.

| Setting | $\alpha$ | Ours: success | Interval | Paper | Fisher's $p$ | Ours: wall time [min] | Speed-up | Epochs to $5$% (mean) | Paper: wall time [min] |
|---|---|---|---|---|---|---|---|---|---|
| Deep Ritz (`cells=0`) | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $21.7$ | $1.00\times$ | $1558$ | $6.01$ |
| PINNs (`DirichletICNN`) | $1$ | $10/10$ | $[0.74, 1.00]$ | $10/10$ | $1.00$ | $0.94$ | n/a | $580$ BFGS steps | $1.61$ |
| $S = 30$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $21.3$ | $1.02\times$ | $1550$ | $2.22$ |
| $S = 60$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $19.0$ | $1.14\times$ | $1536$ | $2.11$ |
| $S = 150$ | $1$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $17.9$ | $1.21\times$ | $1533$ | $2.32$ |
| Deep Ritz (`cells=0`) | $4$ | $0/10$ | $[0.00, 0.26]$ | $6/10$ | $0.01$ | $24.0$ | $1.00\times$ | $3500$ (cap) | $9.21$ |
| PINNs (`DirichletICNN`) | $4$ | $0/10$ | $[0.00, 0.26]$ | $2/10$ | $0.47$ | $4.55$ | n/a | stalled, $462$ to $5823$ steps | $9.39$ |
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

Verdict: **mismatch** (ADR 0002, level 5) for every row of the splitting, by the rule fixed before the runs: the paper's rate lies outside our interval in all eight; **statistical** (level 3) for both rows of the PINN, whose rates lie inside ours (Finding 4).
At $\alpha = 1$ the success rates differ by one run in ten, which Fisher's test does not tell apart from the paper's ($p = 1.00$); seed $0$ fails in every setting, at $6.2$% to $7.0$% after the last iteration, from a start at $24.6$%.
The splitting without resampling follows the paper's no-resampling curve of Figure 4(c) to within $1.2$ times at every marker, agreement at the figure-only level, on the same epochs.
What does not reproduce is the adaptive sampling: our three settings of $S$ give the curves, the rates and the epochs of `cells=0`, about $1550$ epochs to the threshold in each, so no speed-up (Finding 1), and at $\alpha = 4$ no setting reaches $5$% in any seed, against $6$ to $10$ of $10$ in the paper, of which a boundary weight of $1000$ instead of the preset's $100$ gives the Deep Ritz row's $6/10$ and $10000$ the $10/10$ of $S = 30$ (Finding 3); the mean there is that of a few runs that start far off (seed $7$ at $1909$%, seed $6$ at $126$%).
A run of the splitting takes $19$ to $32$ minutes on a100server, shared with other jobs, whose load these runs did not record, so our wall times, $2.6$ to $9.6$ times the paper's, against a cap the paper does not state, are recorded, not judged.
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

## Finding 3: at $\alpha = 4$ the boundary weight $C = 100$ holds the boundary too loosely; a larger $C$ brings the starts near the paper's and gives its success rates in two of the four rows run there, and costs runs at $\alpha = 1$

Trained by Deep Ritz in the start's $226$ epochs, our starts are at $26.0$% (median; $7.7$% to $36.6$%) on T1, where Figure 4(c) starts at $25$%, but at $41.6$% on T1b (median; $25.2$% to $56.4$% for eight seeds, seed $6$ at $126$% and seed $7$ at $1909$%), where Figure 8(c) starts at $12.4$% (our first transcription, by eye, read $18$%).
From there the splitting stagnates: without resampling the median falls only to $26.2$% after $25$ iterations, and seed $7$ ends at $929$%.
The start decides the end: without resampling the two best starts (seeds $8$ and $1$, $25$%) give the two best final iterates ($15.5$% and $10.0$%), the two worst (seeds $6$ and $7$) the two worst, and no seed comes within twice the threshold.
The start at $\alpha = 4$ is also fragile: the $26$ more Adam epochs of the paper's schedule move seed $7$'s start from $24.4$% to $1909$% and seed $3$'s from $266$% to $41.8$%, while at $\alpha = 1$ no start moves by more than $8$ percentage points.

### The rules of the diagnostics, fixed before the runs

The start (issue #118): one setting of the preset changes at a time, on the schedule `start` (the start and the first iteration), T1 and T1b, `cells=0`, seeds $0$ to $9$: the learning rate of Adam ($10^{-4}$ and $10^{-2}$ against $10^{-3}$), the Adam epochs of the start ($0$ and $312$ against $156$, its $70$ L-BFGS epochs and the first iteration unchanged), `init_std` ($0.1$ and $0.3$ against $1$), the scale of the solution (T1b divided by $c = 10$ and $c = 100$, the second taking $\lVert D^2 u \rVert_{L^2}$ from $226.2$ to $2.262$, near T1's $3.156$, and T1 multiplied by $10$ and $100$, its mirror, $c = 0.1$ and $c = 0.01$), and the points of the measure (a $100 \times 100$ Gauss-Legendre rule and the $3000$ collocation points of the start, on the networks of the preset's own runs, which reproduce the receipt's starts).
A setting is **supported** as the cause of the gap at $\alpha = 4$ if the median start on T1b falls to at most $24.8$%, twice Figure 8(c)'s $12.4$%, while T1's stays within a factor $2$ of Figure 4(c)'s $25$%; **ruled out** if the median start on T1b stays above $31.2$% (three quarters of the preset's $41.6$%) or T1's leaves that band; **partial** otherwise.
The means are reported beside the medians, as the figures plot the mean.

The boundary weight over the whole schedule (issue #111): $C = 1000$ and $C = 10000$, T1 and T1b, `cells=0` and `cells=30`, seeds $0$ to $9$, the paper's schedule.
Each setting is judged as Table 2 is, by whether the paper's success rate lies inside our $90$% Clopper-Pearson interval; T1 gets worse if its success count falls below the receipt's $9$ of $10$ or its median final error rises by more than a factor $1.5$.

The PINN baseline (issue #117): `DirichletICNN()` at its defaults on T1 and T1b, seeds $0$ to $9$, its relative Hessian error measured every $25$ BFGS steps on the shared grid, as the splitting's; a run succeeds at the first measure below $5$%, its time is the training's to that step without the measures' own, and the cap is the end of the training, $10000$ steps or the preset's tolerance.
Its level is that of Table 2: statistical if the paper's success rate lies inside our $90$% Clopper-Pearson interval, a mismatch otherwise; its wall time is recorded, not judged.

Added after the runs: when these rules were fixed, this document already held the starts of T1b at $C = 1000$ and $10000$, the rows of schedule `start` at bfb7c02 (medians $20.9$% and $16.5$%), so T1b's side of the verdict on $C$ in the table of the start below was known before the runs; T1's starts at those weights were not, the runs at bfb7c02 being of T1b alone.

### The start, one setting at a time (issue #118)

The diagnostic of the rules above, at 6653485: each setting changed alone on the schedule `start`, `cells=0`, seeds $0$ to $9$ (the rows of schedule `start` in `deep_ritz_splitting_checks.csv`, named by `candidate`), and the relative Hessian error of the start and of the first iteration.
The preset's rows are new runs, which give the receipt's first two trainings in every seed to the printed digits, and the two other measures are of the same networks, without retraining.
The start's Adam epochs change the start alone, which then ends at epoch $70$ or $382$; a scale $c$ divides T1b by $c$ and, its mirror, multiplies T1 by $c$ (`scale=0.1` and `scale=0.01` in the CSV, which divide), and its verdict reads both problems, as the rule does, T1's starts at $16.6$% and $26.3$% staying inside its band; the rows of $C$ are the first two trainings of the runs over the whole schedule below.

| Setting | T1: start, median (mean) | T1b: start, median (mean) | T1b: start, range | T1b: iteration $1$, median | Verdict |
|---|---|---|---|---|---|
| the preset: $C = 100$, Adam's rate $10^{-3}$, $156$ Adam epochs, `init_std` $1$ | $26.0$% ($24.6$%) | $41.6$% ($235$%) | $25.2$% to $1909$% | $34.6$% | |
| measured on a $100 \times 100$ Gauss-Legendre rule | $26.0$% ($24.6$%) | $41.6$% ($220$%) | $25.2$% to $1764$% | $34.6$% | ruled out |
| measured on the $3000$ collocation points | $26.0$% ($24.6$%) | $40.5$% ($53.7$%) | $25.9$% to $126$% | $33.9$% | ruled out |
| Adam's rate $10^{-4}$ | $27.6$% ($27.4$%) | $53.3$% ($160$%) | $30.7$% to $1001$% | $48.2$% | ruled out |
| Adam's rate $10^{-2}$ | $18.9$% ($19.4$%) | $43.9$% ($197$%) | $19.6$% to $846$% | $33.6$% | ruled out |
| no Adam epochs in the start | $29.0$% ($29.6$%) | $43.4$% ($688$%) | $26.2$% to $6434$% | $34.1$% | ruled out |
| $312$ Adam epochs in the start | $22.8$% ($24.8$%) | $42.9$% ($70.5$%) | $30.3$% to $155$% | $32.8$% | ruled out |
| `init_std` $0.1$ | $19.0$% ($19.4$%) | $31.7$% ($203$%) | $18.3$% to $1751$% | $25.5$% | ruled out |
| `init_std` $0.3$ | $19.3$% ($24.8$%) | $35.2$% ($205$%) | $20.3$% to $1747$% | $28.6$% | ruled out |
| $c = 10$ (T1 multiplied by $10$, T1b divided by $10$) | $16.6$% ($17.3$%) | $30.9$% ($40.6$%) | $26.2$% to $100$% | $23.0$% | partial |
| $c = 100$ (T1 multiplied by $100$, T1b divided by $100$) | $26.3$% ($32.6$%) | $40.0$% ($46.4$%) | $31.1$% to $76.3$% | $33.8$% | ruled out |
| $C = 1000$ | $23.2$% ($24.0$%) | $20.9$% ($21.0$%) | $15.9$% to $24.8$% | $14.4$% | supported |
| $C = 10000$ | $23.0$% ($24.3$%) | $16.5$% ($15.0$%) | $3.5$% to $29.6$% | $12.1$% | supported |

Only the boundary weight is supported: with $C = 1000$ and $10000$ the median start on T1b falls to $20.9$% and $16.5$%, within twice Figure 8(c)'s $12.4$%, no start is far off, and T1's stays near $23$%.
Adam's rate, the length of its phase and the initial spread move T1's median start by up to $7$ percentage points either way and T1b's by up to $12$, down to no less than $31.7$%, and each leaves a start of T1b above $100$%; the smaller spreads come nearest ($31.7$% and $35.2$%), but they lower T1's start about as much ($19.0$% and $19.3$%), so they help both problems alike and do not close the gap between them.
The points of the measure leave the medians where they were; the collocation points bring the mean down from $235$% to $53.7$% because seed $7$'s start errs mostly near the boundary, which the interior points do not reach ($92.8$% on them against $1909$% on the grid and $1764$% on the Gauss rule).
The size of the solution is not the cause either: T1b divided by $100$, about the size of T1, still starts at a median of $40.0$%, and T1 multiplied by $100$, about the size of T1b, at $26.3$%; dividing by $10$ is partial ($30.9$%).
Both divisions remove the starts far off (at most $100$% and $76.3$%), so the size of $u$ against the initial network and Adam's steps accounts for those, not for the median; one start of T1b divided by $10$, seed $5$, stalled after $278$ steps at exactly $100$%, a network without curvature.

### The boundary weight over the whole schedule (issue #111)

The diagnostic of the rules above, at 6653485: the preset's schedule with $C = 1000$ and $C = 10000$, T1 and T1b, `cells=0` and $S = 30$, seeds $0$ to $9$ (schedule `paper` in `deep_ritz_splitting_checks.csv`, told apart by `boundary_weight`); the rows of $C = 100$ are the receipt's.
Their first two trainings on T1b, `cells=0`, are the rows of schedule `start` at bfb7c02 to the printed digits, and every setting of one $C$ shares its starts.

| $C$ | $\alpha$ | Setting | Ours: success | Interval | Paper | Fisher's $p$ | Epochs to $5$% (mean) | Final error: median |
|---|---|---|---|---|---|---|---|---|
| $100$ (receipt) | $1$ | `cells=0` | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $1558$ | $2.25$% |
| $100$ (receipt) | $1$ | $S = 30$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $1550$ | $2.25$% |
| $1000$ | $1$ | `cells=0` | $8/10$ | $[0.49, 0.96]$ | $10/10$ | $0.47$ | $1510$ | $1.21$% |
| $1000$ | $1$ | $S = 30$ | $7/10$ | $[0.39, 0.91]$ | $10/10$ | $0.21$ | $1611$ | $1.43$% |
| $10000$ | $1$ | `cells=0` | $7/10$ | $[0.39, 0.91]$ | $10/10$ | $0.21$ | $1631$ | $1.59$% |
| $10000$ | $1$ | $S = 30$ | $7/10$ | $[0.39, 0.91]$ | $10/10$ | $0.21$ | $1650$ | $1.54$% |
| $100$ (receipt) | $4$ | `cells=0` | $0/10$ | $[0.00, 0.26]$ | $6/10$ | $0.01$ | $3500$ (cap) | $26.2$% |
| $100$ (receipt) | $4$ | $S = 30$ | $0/10$ | $[0.00, 0.26]$ | $10/10$ | $< 0.01$ | $3500$ (cap) | $21.5$% |
| $1000$ | $4$ | `cells=0` | $6/10$ | $[0.30, 0.85]$ | $6/10$ | $1.00$ | $2661$ | $4.39$% |
| $1000$ | $4$ | $S = 30$ | $9/10$ | $[0.61, 0.99]$ | $10/10$ | $1.00$ | $2506$ | $3.89$% |
| $10000$ | $4$ | `cells=0` | $9/10$ | $[0.61, 0.99]$ | $6/10$ | $0.30$ | $1362$ | $1.86$% |
| $10000$ | $4$ | $S = 30$ | $10/10$ | $[0.74, 1.00]$ | $10/10$ | $1.00$ | $1329$ | $1.88$% |

At $\alpha = 4$ the mean relative Hessian error at the markers of Table 2's curves (ours over the ten seeds; the paper's from the transcription above):

| Setting | $226$ ($0$) | $418$ ($1$) | $610$ ($2$) | $994$ ($4$) | $1630$ ($8$) | $2510$ ($16$) | $3500$ ($25$) |
|---|---|---|---|---|---|---|---|
| ours, $C = 1000$, `cells=0` | $21.0$% | $14.9$% | $12.0$% | $9.19$% | $6.92$% | $5.28$% | $4.39$% |
| ours, $C = 10000$, `cells=0` | $15.0$% | $10.8$% | $8.43$% | $6.17$% | $4.24$% | $2.90$% | $2.08$% |
| paper, no resampling (Figure 8(c)) | $12.4$% | $10.0$% | $8.56$% | $7.14$% | $5.94$% | $4.96$% | $4.43$% |
| ours, $C = 1000$, $S = 30$ | $21.0$% | $14.8$% | $11.9$% | $9.07$% | $6.73$% | $5.01$% | $3.97$% |
| ours, $C = 10000$, $S = 30$ | $15.0$% | $10.7$% | $8.45$% | $6.14$% | $4.20$% | $2.78$% | $1.99$% |
| paper, $S = 30$ (Figure 8(c)) | $13.2$% | $5.96$% | $4.85$% | $3.73$% | $3.14$% | $2.94$% | $2.74$% |

At $\alpha = 4$ a larger $C$ is what the start and the splitting lacked.
With $C = 1000$ and no resampling, $6$ of $10$ runs reach $5$%, the Deep Ritz row's own $6/10$ (Fisher's $p = 1.00$, the paper's rate inside our interval), and the mean curve, from a start $1.7$ times the paper's, comes within $1.2$ times of Figure 8(c)'s no-resampling curve at every marker from iterate $8$ on and ends on it ($4.39$% against $4.43$%).
With $C = 10000$, $9$ and $10$ of $10$ runs reach it, the second inside the interval of the $S = 30$ row; the start is $1.2$ times the paper's ($15.0$% against $12.4$%), and the curve falls below the paper's from iterate $2$ on.
The resampling still adds nothing (Finding 1): at either $C$ the mean curves of `cells=0` and $S = 30$ agree to within $0.5$ percentage points at every marker, far from the paper's adaptive curve, and the $6$ against $9$ of $10$ at $C = 1000$ come from three seeds that end near the threshold ($3$, $7$ and $9$: $5.15$%, $5.41$% and $5.46$% without resampling, $4.98$%, $4.40$% and $4.70$% with).
At $\alpha = 1$ a larger $C$ costs runs, by the rule: $8$ and $7$ of $10$ at $C = 1000$, $7$ and $7$ at $C = 10000$, against $9$ at $C = 100$, although the median final error falls from $2.25$% to between $1.21$% and $1.59$%; the runs that fail are among seeds $1$, $6$ and $7$ and end between $5.4$% and $9.6$%.
So no single $C$ gives Table 2's rates in every row: $C = 100$ does at $\alpha = 1$, short of the paper by one run in ten, and at $\alpha = 4$ the Deep Ritz row takes $C = 1000$ and the $S = 30$ row $C = 10000$ ($S = 60$ and $150$ were not run at these $C$).
The paper prints two values of the boundary weight.
In Section 6.1, on T1 and T1b, it compares "with the PINN method of [18], using $3000$ collocation points and $\lambda = 100$", which may set the PINN's weight alone or the splitting's as well, $\lambda$ being the symbol of the splitting's weight in eq. (4.1) (Finding 4).
In Section 6.4 (p. $16$), on Pucci's equation, solved with the same loss (4.1) and a feedforward network in place of the convex one, it says "We set $\lambda = 1000$.": the only weight the paper gives unambiguously for its own loss, and the one with which the Deep Ritz row at $\alpha = 4$ reproduces above.
This bears on both readings of Section 6.1.
If $\lambda = 100$ there is the PINN's alone, the paper states no weight for its runs on T1 and T1b, and the $1000$ of Section 6.4 is the only value it gives for the loss they train.
If it is the splitting's as well, the paper sets the weight per test case, $100$ for T1 and T1b and $1000$ for Pucci's equation, where it changes the network too, and the preset's $C = 100$ is the paper's.
So Section 6.4 does not decide the reading, but $C = 1000$ is a value the paper prints for this loss: taking it would not be choosing $C$ by Table 2, which would tune the mismatch away (ADR 0002), as taking $C = 10000$ would, and keeping $C = 100$ cannot rest on that reason alone; JC's ruling at the end of this section weighs it the other way, since $1000$ taken after the runs would tune toward the paper.
Nor does $C = 1000$ make Table 2 reproduce: of the four rows run, only the Deep Ritz row at $\alpha = 4$ has the paper's rate inside our interval ($8/10$ and $7/10$ on T1 and $9/10$ on T1b with $S = 30$, against $10/10$), as none does at $C = 100$.
On T1 our mean curve without resampling stays within $1.2$ times Figure 4(c)'s at $C = 100$ (largest ratio at the markers $1.184$, at iterate $16$) and falls to $0.698$ times it at $C = 1000$ (at the markers, smallest at iterate $8$; both ratios printed by `w5-issue-192-splitting-analysis.log`), a weak sign for $100$ at $\alpha = 1$, as the T1b rows are one for $1000$ at $\alpha = 4$; neither reading gives a weight that changes with $\alpha$.
The preset keeps $C = 100$, which these diagnostics were not to change, and the level of Table 2 stays a mismatch; JC ruled on 2026-12-08 that it keeps it, the reading of Section 6.1 fixed before these runs, since taking $C = 1000$ from Section 6.4 after seeing them would tune toward the paper (ADR 0002, issue #186).

### Why $C$, and the start problem

The boundary weight $C = 100$ is our reading of Section 6.1 (Finding 4), and at $\alpha = 4$ it holds the boundary far more loosely than at $\alpha = 1$, in a sense that does not depend on the size of $u$.
For a network whose Hessian and boundary values are off by the same fraction of the exact ones, the ratio of the loss's interior term to its boundary term is $C^{-1}$ times $\lVert D^2 u \rVert_{L^2}^2$ over the mean of $g^2$ on the boundary: $9.96 / 2.72 = 3.66$ on T1 and $5.12 \times 10^4 / 229 = 224$ on T1b, $61$ times more (`benchmarks/check_splitting_loss_ratio.py`, the MLflow runs `diagnostic-loss-ratio` in `maesolvers-deep-ritz-splitting-T1` and `-T1b`, at bca31c4, which also check the closed forms against the catalogue), so T1b needs $C \approx 6100$ to weigh its boundary as T1 does at $C = 100$.
Dividing $u$ by a constant changes neither term's share, since every loss of the preset is homogeneous of degree $2$ in $u$, $g$ and $\sqrt f$; that is what the rows of the scale test.

For reference, the exact solution of the start problem (2.6), $\Delta u_0 = 2 \sqrt f$ with $u_0 = g$ (finite differences, $400 \times 400$, `--poisson-start`), has a relative Hessian error of $8.9$% on T1 and $38.3$% on T1b.
Our starts at $C = 1000$ are all below that, so a start better than the exact solution of (2.6), as the paper's is at $\alpha = 4$ ($12.4$%), needs no other start problem: trained on (2.6) for $226$ epochs, a convex network held to the boundary by a penalty can be closer to the solution of the Monge-Ampere equation than the exact solution of (2.6) is.

## Finding 4: the paper's PINN baseline is the input convex network, and at its defaults it gives the PINN rows of Table 2

Section 6.1 compares with "the PINN method of [18], using $3000$ collocation points and $\lambda = 100$", [18] being Nystrom-Vestberg 2023.
$\lambda = 100$ is the boundary weight of their input convex network (Example 4.2, `DirichletICNN`); their penalty MLP has a hard boundary ansatz and no boundary weight (`penalty_mlp.md`).
$\lambda$ is also the symbol of the boundary weight in the paper's own loss, eq. (4.1), so the sentence may set the splitting's weight as well; that is our reading, the preset's $C = 100$, and Finding 3 is what it costs at $\alpha = 4$.
Section 6.4 (p. $16$) sets the weight of the same loss on Pucci's equation, "We set $\lambda = 1000$.", the only weight the paper gives unambiguously for its own loss; it leaves the reading of Section 6.1 open for the splitting (Finding 3, issue #186), but under either reading $\lambda = 100$ is the PINN's weight, which is all this comparison takes from the sentence.
So issue #47's reading, the penalty MLP, is likely wrong, and we compare `DirichletICNN()` at its defaults: the $5 \times 10$ softplus network, $3000$ interior and $400$ boundary points, $\lambda = 100$, and dense BFGS for at most $10000$ steps; the paper does not say which network, loss or optimizer it ran.

Receipt: `deep_ritz_splitting_pinn.csv`, written by `run_deep_ritz_splitting.py --pinn` on a100server at 6653485, clean checkout, CPU, one torch thread per run, $10$ runs at a time, seeds $0$ to $9$ on T1 and T1b; each run is an MLflow run named `pinn seed=<s>` in the experiments above, with the callback's curve (`relative_hessian_error` and `train_time`, stepped by the BFGS step), `success` and `wall_time`.
The callback leaves the training as it was: the final loss of every T1 seed is that of `icnn_t1.csv` to the printed digits.
These runs counted only the measures every $25$ steps; since issue #192 the measure at the end of the training counts as a last one, so a run that first falls below $5$% after its last multiple of $25$ reaches the threshold there.
No row of the receipt changes: every T1 run stops at step $10000$ and reaches $5$% at a probe, and the ten T1b runs, which stop $1$ to $23$ steps after their last probe, end at $17.4$% or more (each probe rebuilt from its run's MLflow curve and passed through the new `pinn_row`, which gives every field of the receipt: `w5-issue-192-pinn-final-probe.{py,log}` in `/jczhang02/maesolvers-data/logs/`).

On T1 every seed reaches $5$%, after $325$ to $875$ BFGS steps (mean $580$) and $0.57$ to $1.44$ minutes (mean $0.94$, against the paper's $1.61$), and ends after $10000$ steps at $0.012$% to $0.33$%.
On T1b none does: BFGS stalls in every run, its line search failing, after $462$ to $5823$ steps, at errors of $17.4$% and above (two seeds above $100$%); the paper has $2$ of $10$, at a mean of $9.39$ minutes, the cap included.
Both of the paper's rates lie inside our intervals ($[0.74, 1.00]$ and $[0.00, 0.26]$; Fisher's $p = 1.00$ and $0.47$), the statistical level for both rows.
Our T1b wall times end at the stall (mean $4.55$ minutes), so they say nothing of the paper's cap, which it does not state.
These runs ran at a load average of $14$ to $24$ (their `load_start` and `load_end`), and the runs of the receipt of the splitting recorded none, so the two sets of times do not compare: at $\alpha = 1$ the paper's PINN is $3.72$ times faster than its Deep Ritz; ours is $23$ times faster than the receipt's `cells=0` ($0.94$ against $21.7$ minutes), and about $8$ times faster than the runs of the splitting with $C = 1000$ without resampling, which ran at loads of $17.1$ to $26.5$ ($7.28$ minutes, the cap counted for its two failures; Finding 3; the loads from the runs' MLflow metrics, printed by `w5-issue-192-splitting-analysis.log`).
At $\alpha = 4$ the paper finds its adaptive Deep Ritz far ahead of PINNs ($10/10$ against $2/10$); ours is not at $C = 100$, both at $0/10$, and is at $C = 1000$ or $10000$, $6$ to $10$ of $10$ against none.

## Conventions that differ

- **Schedule.** The paper gives the L-BFGS configuration (Table 1), the falling number of L-BFGS epochs, "up to $70$" down to "as few as $4$" (Section 5), and through the markers of its figures the epochs of each training, $226$ for the start, then $192$, $135$, $117$ and $110$, $3500$ in all over $25$ iterations; where the L-BFGS epochs fall within that, $70$ to iteration $6$ and $4$ from iteration $9$, is our reading, and the preset spends the rest of each training on Adam, one step per epoch, learning rate $10^{-3}$, which the paper does not give (`docs/methods/deep_ritz_splitting.md`).
- **Resampling.** Every $10$ epochs (arXiv v1, Section 6.1; v2 does not say), from the sampler's points at the start of each iteration; the cell volumes from $30000$ uniform points.
  The start trains on the sampler's points without resampling; the paper does not say, and its adaptive starts sit above its uniform ones in Figures 4(c) and 8(c), so it may resample during the start.
  L-BFGS keeps its curvature pairs across a resampling.
- **The target after a resampling.** $P^n$ projected at the new points from the frozen $u^n$, as eq. (2.4) defines it, the preset's default `target="frozen"` (Finding 2 tests the other reading, `target="live"`).
- **Projection.** Our solution of the local problem (2.4), not the algorithms of the paper's references [26, 30]; a test checks it against a brute-force search.
- **Float64** throughout, as ADR 0008 requires; **one torch thread** per run, on a shared server.

## Not compared

- The other test cases (Sections 6.2 to 6.5 and 7: T2b, T8, Pucci's equation, the Minkowski problem, and the transport problems, T12 in Section 7.1 and the three Gaussian transports of Section 7.2): figures only.
  Of the three, eq. (7.1) onto the uniform density is T14 and eq. (7.2) onto the uniform density is T15b; eq. (7.2) onto the centred Gaussian of eq. (7.3) has no survey id.
  The survey files that third case as T15a, but T15a is the Gaussian onto a Gaussian of Caboussat-Peruso 2025, Section 4.5, which this paper does not have (`sources.md`, section 20; issue #110).
  T2b is in the catalogue and `SplittingSolver` takes a transport problem with `start=None` and `IdentityStart`, but neither is measured here; T14 and T15b are in the catalogue with exact solutions (#110, #160) but not measured here either, and eq. (7.3) is a target density, which `Transport` takes since ADR 0009 but no shipped projection handles.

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

The diagnostics of issues #118 and #111 (Finding 3), at 6653485, and the PINN baseline (Finding 4); `run_deep_ritz_splitting.py --summary --out <csv>` prints each file's curves, with the mean, median and range of every iterate, and `--pinn --summary` the PINN rows of Table 2.
`/jczhang02/maesolvers-data/logs/w4b-splitting-runs-merge.py` on a100server adds the rows to `deep_ritz_splitting_checks.csv` with their `candidate`, and `w5-issue-192-splitting-analysis.py` there prints the numbers of Findings 3 and 4 from the CSVs and MLflow, but three equalities named after the commands (`w5-issue-192-splitting-analysis.log`), with the three tables of Finding 3 entry by entry, each entry rounded once from the CSVs to the digits printed here:

```sh
D=/jczhang02/maesolvers-data/data
# start, one setting at a time: the preset (also measured on the Gauss rule and the
# collocation points), Adam's rate, the start's Adam epochs, init_std and the scale
S="--iterations 1 --epochs 226 192 --refine-epochs 70 70"
RUN="env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --cells 0 --workers 2 --name diagnostic"
just remote-bg drs-start-preset $RUN $S --points grid gauss collocation --out $D/start/preset.csv
just remote-bg drs-start-lr4 $RUN $S --adam-lr 1e-4 --out $D/start/adam_lr=1e-4.csv
just remote-bg drs-start-lr2 $RUN $S --adam-lr 1e-2 --out $D/start/adam_lr=1e-2.csv
just remote-bg drs-start-adam0 $RUN --iterations 1 --epochs 70 192 --refine-epochs 70 70 --out $D/start/adam_epochs=0.csv
just remote-bg drs-start-adam312 $RUN --iterations 1 --epochs 382 192 --refine-epochs 70 70 --out $D/start/adam_epochs=312.csv
just remote-bg drs-start-std1 $RUN $S --init-std 0.1 --out $D/start/init_std=0.1.csv
just remote-bg drs-start-std3 $RUN $S --init-std 0.3 --out $D/start/init_std=0.3.csv
for C in 10 100; do just remote-bg drs-start-scale$C $RUN $S --problems T1b --scale $C --out $D/start/scale=$C.csv; done
for C in 0.1 0.01; do just remote-bg drs-start-scale$C $RUN $S --problems T1 --scale $C --out $D/start/scale=$C.csv; done
# paper: the boundary weight over the whole schedule, about 13 minutes a run at a load of 25
for C in 1000 10000; do
  just remote-bg drs-paper-c$C env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --problems T1 T1b \
    --cells 0 30 --boundary-weight $C --workers 5 --name diagnostic --out $D/drs-paper-c$C.csv
done
# the PINN baseline, DirichletICNN at its defaults, into deep_ritz_splitting_pinn.csv
just remote-bg drs-pinn env CUDA_VISIBLE_DEVICES= python benchmarks/run_deep_ritz_splitting.py --pinn --workers 10 \
  --out $D/drs-pinn.csv
```

That script revises `w4b-splitting-runs-analysis.py`, in the same directory, whose log is the first $225$ lines of its own, line for line; it also prints what the earlier script did not (issue #192): seed $7$'s start on the three point sets and seed $5$'s stall at the scale $c = 10$, rows of `deep_ritz_splitting_checks.csv`, with their values in MLflow (seed $5$'s start at exactly $1.0$); the claims of Finding 3 at every iterate, each mean curve over the paper's transcribed one at all $26$ iterates with the iterate from which it stays within $1.2$ times or below the paper's, the largest gap between `cells=0` and $S = 30$, and the seeds that never reach $5$%; and the loads of the runs over the whole schedule, the MLflow metrics `load_start` and `load_end` of the $80$ runs at $C = 1000$ and $10000$, each matched to its rows by its final error, while the receipt's runs at 300dbc7 log none.
Three equalities it does not print, which the review of PR #185 checked on these CSVs (`review185-r1-recompute.{py,log}` in the same directory): the preset's starts equal the receipt's first two trainings in every column but the time ($40$ of $40$ rows), the first two trainings at $C = 1000$ and $10000$ on T1b, `cells=0`, equal the rows of schedule `start` at bfb7c02 in every column but the time ($20$ of $20$ at each $C$), and the final loss of every T1 seed of the PINN equals that of `icnn_t1.csv` ($10$ of $10$).
