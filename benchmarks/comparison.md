# Comparison table: every preset on the shared test set

The comparison table (GLOSSARY: 对比表) runs every preset of `maesolvers.SOLVERS` with its defaults on the shared test set T1, T2, T20, T8, T12, T9, T10, and measures each run with `evaluate` (ADR 0007).
It carries no published numbers; those are in the reproduction tables (`standard_fd.md`, `monotone17.md`, `monotone19.md`, `hybrid.md`, `filtered.md`, `multigrid.md`, `bfo2014.md`, `chen_wan_lin2018.md`, `feng_jensen2017.md`, `ma_lbr.md`, `two_scale.md`, `kan.md`, `penalty_mlp.md`, `icnn.md`, `deep_ritz_splitting.md`, `dean_glowinski.md`, `awanou_splines.md`, `feng_neilan.md`, `oliker_prussner.md`, `c_pinn.md`, `c0ip.md`, `froese_meshfree.md`).
README's section "Comparison" shows the tables; this file says how they were made and what they show.

## Receipt

- `comparison.csv`, one row per run: one per classical preset and problem, one per neural preset, problem and seed, and one row with status `unsupported` and the reason for each pair a preset does not support ($278$ runs and $86$ unsupported pairs).
  The columns are the fields of `evaluate`, the run's `converged`, `stop` (neural), `device`, `gpu` and `shared` (for a run on a GPU, its model and how many runs shared it), `threads`, `cpu` (the CPU's model name), `commit` and `hparams` (the preset's `hparams` as JSON); `FIELDS` in `comparison.py` lists them, the columns of `maesolvers.comparison.FIELDS` with the receipt's own before `hparams`, and `STATUSES` in `maesolvers.comparison` the statuses.
- Written on a100server by `run_comparison.py` in one run of every preset at commit a717d42 on the branch of PR #76 (issue #34), clean checkout, in $5006$ s of wall time: `just remote-bg comparison-0-2 env CUDA_VISIBLE_DEVICES= python benchmarks/run_comparison.py --out /jczhang02/maesolvers-data/data/comparison-0.2.csv`, then copied here; its log is `/jczhang02/maesolvers-data/logs/comparison-0-2.log` on a100server. The rows of two presets removed since were dropped from the CSV; no run was repeated.
  The runs took $16$ worker processes, each with one CPU thread (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and torch's threads set to $1$), neural runs first, on a machine shared with other jobs.
- It replaces a receipt that was merged from runs of single presets at six commits: f15b98f for the presets of 0.1 (PR #58), 21970e5 for `TransportICNN` (#66), 2ba8083 for `FDTransport` (#67), 3d31695 for `FDMultigrid` (#68), 55da491 for `FDMixed` (#70) and dde1578 for `FDSemiLagrangian` (#71).
  Those branches were squash-merged, so the commits are not in the history of `next`; GitHub keeps them under `refs/pull/<number>/head`, and the receipt itself is `benchmarks/comparison.csv` at b9ca39e.
  Every field of all $251$ rows but `time` and `commit` agrees with it to every digit, `hparams` and the failed seed included, so no preset changed its results between its own branch and the integration of 0.2.
  The times are $0.57$ to $1.37$ times the old ones (median $0.91$): the run differs in the load of the shared server, not in the work (`FDMultigrid` on T9, run alone before, takes $163$ s here against $155$ s).
- One row was rerun after the release audit: `FDMonotone` on T9 (issue #27 follow-up), at commit ea81238 of the branch of the PR that made the default stencil follow the dimension, clean checkout: `just remote-bg fdmonotone-t9 python benchmarks/run_comparison.py --solvers FDMonotone --problems T9 --workers 1 --out /jczhang02/maesolvers-data/data/comparison-fdmonotone-t9.csv`, $52$ s; its row replaces the `unsupported` row (`3D: stencil=19`), and the three `FDMonotone` rows on T1, T2 and T20 read `"stencil": null` in `hparams` (the default is now `None`, which resolves to the $17$ points they ran with), with every other field unchanged.
  Before that change `FDMonotone`'s default stencil was the 2D one, so the table showed a refusal on T9 instead of the 3D scheme.
- The `FDMALBR` rows were added with the preset (issue #43), at commit 9ec7827 of the branch `feat/ma-lbr`, clean checkout: `just remote-bg ma-lbr-comparison2 python benchmarks/run_comparison.py --solvers FDMALBR --workers 3 --out /jczhang02/maesolvers-data/data/feat-ma-lbr-comparison2.csv`, on a copy of this CSV, in about $61$ minutes of wall time; no other row was rerun, and every other row of the copy came back unchanged.
  A first run at commit cefc3be, when `FDMALBR` started from `Newton`'s Poisson start, finished T1 and T2 and was stopped on T20 after an hour; its runs are in the same experiments, the one on T20 marked `KILLED` (Finding 10).
- The `DirichletKAN` rows were added with the preset (issue #46), at commit d4a8a71 of the branch `feat/kan`, clean checkout: `just remote-bg kan-comparison2 python benchmarks/run_comparison.py --solvers DirichletKAN --workers 30 --out /jczhang02/maesolvers-data/data/feat-kan-comparison.csv`, on a copy of this CSV taken before the `FDMALBR` rows, in $19634$ s of wall time; no other row was rerun.
  A first launch with $8$ workers was stopped during its first $8$ runs, and those runs were deleted from MLflow.
- The `DeepRitzSplitting` rows were added with the preset (issue #47), at commit 300dbc7 of the branch `feat/deep-ritz-splitting`, clean checkout, with the schedule of the paper's figures: `just remote-bg drs-paper-comparison env CUDA_VISIBLE_DEVICES= python benchmarks/run_comparison.py --solvers DeepRitzSplitting --workers 8 --out /jczhang02/maesolvers-data/data/feat-deep-ritz-splitting-comparison.csv`, on a copy of this CSV taken before the `DirichletKAN` rows, in $7766$ s of wall time.
  Every other row of the copy came back unchanged, and only its $40$ `DeepRitzSplitting` runs differ from this CSV; no other row was rerun (Finding 11).
  They replace the rows of commit 4c7c5a6, which ran $16$ iterations of $200$ epochs; those runs stay in the same experiments, told apart by their commit tag.
  Their `hparams` read `"target": "frozen"` since the preset gained `target` (issue #117), with every other field as run and no row rerun: `/jczhang02/maesolvers-data/logs/w4-splitting-target-ab.py` on a100server trained `DeepRitzSplitting` with $30$ cells on T1, T2, T20 and T8 (seeds $0$ and $1$) and with `cells=0` on T1 (seed $0$), $2$ iterations of $32$ epochs, with $3$ resamplings in each where there are cells and none with `cells=0`, at 03b1554 (main) and at 5372c32 (the change), and every iterate is the same bit for bit (`w4-splitting-target-ab-compare.log` there).
  Those logs print the checkouts' `/tmp` paths, not their commits; the A/B of the review of #163, `review-163-ab.log` there, records 03b1554 and cf72aff (5372c32 with one more private docstring) with equal digests, on a schedule of its own ($2$ iterations of $25$ epochs) and on cases the author's A/B did not run.
- The `FETwoScale` rows were added with the preset (issue #39), at commit 8b6fcc1 of the branch `feat/two-scale`, clean checkout: `just remote-bg two-scale-comparison python benchmarks/run_comparison.py --solvers FETwoScale --workers 8 --out /jczhang02/maesolvers-data/data/feat-two-scale-comparison.csv`, on a copy of this CSV, in about $5$ minutes of wall time, on a server shared with other jobs; no other row was rerun, and every other row of the copy came back unchanged (Finding 12).
- The `FEAugmentedLagrangian` and `FELeastSquares` rows were added with the presets (issue #40), at commit e4f660b of the branch `feat/dean-glowinski`, clean checkout: `just remote-bg dean-glowinski-comparison2 python benchmarks/run_comparison.py --solvers FEAugmentedLagrangian FELeastSquares --workers 8 --out /jczhang02/maesolvers-data/data/feat-dean-glowinski-comparison.csv`, on a copy of this CSV, in $2856$ s of wall time; no other row was rerun, and every other row of the copy came back unchanged (Finding 13).
  A first run at commit 66f01a3, when `FELeastSquares` stopped on $\lVert D^2_h u - p \rVert_h \le 10^{-6}$ instead of on the speed of its flow, finished T1 and T8 for both presets and was stopped; its runs are in the same experiments, the four unfinished ones marked `KILLED`.
- The `SplineElement` rows were added with the preset (issue #38, PR #127), at commit 4988b3a of the branch `feat/spline-element`, clean checkout, T1, T2 and T20 at $n = 16$ and T9 at $n = 2$ (`GRIDS`, Settings): `just remote-bg spline-comparison python benchmarks/run_comparison.py --solvers SplineElement --workers 8 --out /jczhang02/maesolvers-data/data/feat-spline-element-comparison.csv`, on a copy of this CSV taken before the `FETwoScale` rows ($267$ rows: the nine finite-difference presets of 0.2, `FDMALBR`, `PenaltyMLP`, `DirichletICNN`, `TransportICNN`, `DirichletKAN` and `DeepRitzSplitting`), in $24$ s of wall time (log `spline-comparison.log`, which records the output path and the time but not the command, whose `--workers 8` comes from the transcript of the session that launched it).
  No other row was rerun, and every other row of the copy came back unchanged; the seven `SplineElement` rows of this CSV, the four runs and the unsupported T8, T12 and T10, equal those of that run's CSV in every column it has, and its four runs are the MLflow runs `comparison n=16` and `comparison n=2` in `maesolvers-splineelement-<problem>`, tagged with 4988b3a and a clean checkout.
- The `FEVanishingMoment` rows were added with the preset (issue #36), at commit 4a1019c of the branch `feat/vanishing-moment`, clean checkout: `just remote-bg fn-comparison python benchmarks/run_comparison.py --solvers FEVanishingMoment --workers 8 --out /jczhang02/maesolvers-data/data/feat-vanishing-moment-comparison.csv`, on a copy of this CSV taken after the `DeepRitzSplitting` rows and before the `FETwoScale` rows, in $4811$ s of wall time, the three supported problems in parallel; no other row was rerun, and every other row of the copy came back unchanged.
- The `OlikerPrussnerNewton` rows were added with the preset (issue #42), at commit 1b153ca of the branch `feat/oliker-prussner`, clean checkout: `just remote-bg op-comparison python benchmarks/run_comparison.py --solvers OlikerPrussnerNewton --workers 8 --out /jczhang02/maesolvers-data/data/feat-oliker-prussner-comparison.csv`, on a copy of this CSV, in $3515$ s of wall time on a server shared with other jobs; every other row came back unchanged (Finding 15).
  A first run at commit 2259a9f failed on T2, where Qhull's hull had a face of zero area (`oliker_prussner.md`, Finding 7), and was stopped on T20; its runs are in the same experiments, the one on T20 marked `KILLED`.
- The `CPINN` rows were added with the preset (issue #45), at commit 41177cb of the branch `feat/c-pinn`, clean checkout, on GPUs: a step of `CPINN` takes about $2$ s on one CPU thread, and JC decided that its rows train on a GPU, with a note that their times come from one (`ACCELERATORS` in `comparison.py`; `c_pinn.md`, Cost).
  Lightning trains every run of one invocation on the first visible GPU, so they ran as three invocations, one per problem, each on its own A100 with its ten seeds at once: `just remote-bg cpinn-comparison-t1 env CUDA_VISIBLE_DEVICES=0 python benchmarks/run_comparison.py --solvers CPINN --workers 10 --problems T1 T8 T9 T10 T12 --out /jczhang02/maesolvers-data/data/cpinn-T1.csv`, and the same with `t2`, GPU $1$, `--problems T2` and `t20`, GPU $2$, `--problems T20`, in $7295$ to $7379$ s of wall time each, at the same time; their logs are `/jczhang02/maesolvers-data/logs/cpinn-comparison-<t1, t2, t20>.log` on a100server, and `cpinn-comparison-gpus.log` there records the ten processes on each GPU.
  `run_comparison.py --solvers CPINN --merge` took their `CPINN` rows into a copy of this CSV taken before the `FETwoScale`, `FEAugmentedLagrangian`, `FELeastSquares`, `SplineElement`, `FEVanishingMoment` and `OlikerPrussnerNewton` rows (`/jczhang02/maesolvers-data/data/feat-c-pinn-comparison.csv`); no other row was rerun, and every row gained the columns `gpu` and `shared`, empty for a run on the CPU.
  The merge of `main` into the branch then added those rows, with `gpu` and `shared` empty, through `comparison.py`'s `merge`.
  A first run on the CPU, at commit 0257ee1 with $30$ workers of one thread each, was stopped after about $24$ hours with $13$ of its $30$ runs finished; it wrote no rows, its $13$ finished runs stay in MLflow under the same names without `accelerator=gpu`, and its $17$ unfinished runs are marked `KILLED` (`c_pinn.md`, The comparison table's runs).
- The `FEC0IP` rows were added with the preset (issue #37), on the branch `feat/c0-interior-penalty`, clean checkouts: T1, T2, T20 and T8, with the unsupported T12 and T10, at commit b0bf668, and T9 at 025db41, after `GRIDS` moved it to $n = 16$; no commit between them changes `src/`, and the rows predate every merge of main into the branch, from e2a3c6c on.
  Each part ran in its own session on its own copy of this CSV, so that a part that ends does not wait for the others: `just remote-bg c0ip-cmp-a python benchmarks/run_comparison.py --solvers FEC0IP --problems T1 T8 T12 T10 --workers 4 --out /jczhang02/maesolvers-data/data/feat-c0-interior-penalty-comparison-a.csv`, and the sessions `c0ip-cmp-t2`, `c0ip-cmp-t20` and `c0ip-cmp-t9` with `--problems T2`, `T20` and `T9`, `--workers 1` and the copies `-t2`, `-t20` and `-t9`; the longest, `c0ip-cmp-t2`, took $22581$ s of wall time.
  No other row was rerun, and every other row of the four copies came back unchanged (Finding 17).
  The third merge of `main` (9b6054e), which brought the columns `gpu` and `shared`, took the seven `FEC0IP` rows into `main`'s CSV through `comparison.py`'s `merge`, with `gpu` and `shared` empty; no other row of `main`'s CSV changed.
  Two first launches of all five problems in one session, at 6ca6501, with the old factorisation order of `c0ip.md` (Finding 6), and at b0bf668, with T9 at $n = 20$, were stopped; their runs are in the same experiments, marked `KILLED`.
- The `FDMeshfree` rows were added with the preset (issue #44), at commit 3209552 of the branch `feat/froese-meshfree`, clean checkout, all four problems at $n = 361$, so no pair needed `GRIDS`: `just remote-bg froese-comparison python benchmarks/run_comparison.py --solvers FDMeshfree --workers 8 --out /jczhang02/maesolvers-data/data/feat-froese-meshfree-comparison.csv`, on a copy of this CSV, in $3161$ s of wall time (log `froese-comparison.log`).
  `run_comparison.py --solvers FDMeshfree --merge` took its seven rows, the four runs and the unsupported T12, T9 and T10, into this CSV; every other row of the copy came back unchanged, and no other row was rerun (Finding 18).
- The `FETwoScaleFiltered` rows were added with the preset (issues #130 and #39), at commit 4444ac3 of the branch `feat/two-scale-filtered`, clean checkout, T1, T2 and T20 at $n = 360$ (`PRESET_GRIDS`, Settings): `just remote-bg tsf-comparison python benchmarks/run_comparison.py --solvers FETwoScaleFiltered --workers 8 --out /jczhang02/maesolvers-data/data/feat-two-scale-filtered-comparison.csv`, on a copy of this CSV, in $791$ s of wall time (log `tsf-comparison.log`; the first launch, at 0cee670, stopped before any run because `run_comparison.py` built the preset at $n = 361$, which it refuses, log `tsf-comparison-r0.log`).
  `run_comparison.py --solvers FETwoScaleFiltered --merge` took its seven rows, the three runs and the unsupported T8, T12, T9 and T10, into this CSV; no other row was rerun (Finding 19).
- Every run is one MLflow run in the experiment `maesolvers-<preset in lower case>-<problem>` (for example `maesolvers-fdnewton-T1`, `maesolvers-dirichleticnn-T9`), named `comparison n=361` or `comparison seed=<s>` (`comparison seed=<s> accelerator=gpu` for `CPINN`) and tagged `benchmark=comparison`; the neural runs carry their training curves.
  The runs of the earlier receipts are in the same experiments under the same names, told apart by their commit tag.
- `comparison.py` writes README's tables from the CSV (`just comparison-table`), with notes derived from the rows (the grid steps, the seeds, the machine, the commits, the reasons), and `tests/test_comparison.py` checks that README is current and that the CSV covers every preset on every problem of the shared test set, with seeds $0$ to $9$ for a neural preset, $n = 361$ for a classical one, the reason `unsupported_reason` gives for an unsupported pair, and the `hparams` the preset has now.
  A new preset, a preset whose support or defaults change, fails that test until `run_comparison.py` runs again.

## Release audit (0.5.0)

For the 0.5.0 release JC kept the rule of 0.4.0: the rows each preset's PR added stay, and only rows an audit shows stale are rerun.
The audit lists, for each preset, the files its default path imports and those that changed since its rows were last shown current, and checks at c8c081e, `main` when the audit started, on a100server, whether the preset's results changed.
The 0.4.0 audit showed the rows of every preset but `FETwoScaleFiltered` current at 060e042, whose `src/` and `run_comparison.py` are those of v0.4.0 (bcfbee2), so their base is v0.4.0; the rows of `FETwoScaleFiltered` ran after it, at 4444ac3, which is their base.
Every preset has changed files, and for none did the merged PRs show every change on its path to leave its results bit for bit unchanged: #162, #166, #169, #171, #174, #175 and #190 change files that every preset or a whole family imports, with no digest of every preset.
So the diff and the PRs alone keep no preset; every check came back equal, so no row is stale, and `comparison.csv` is unchanged.

- Files: the method of the 0.4.0 audit, the modules of the preset's parts, read from its fields, closed over their imports inside `maesolvers`, with `catalogue.py`, `metrics.py`, `tracking.py` and the new `comparison.py` (paths under `src/maesolvers/`), and the runner, `benchmarks/comparison.py` and `benchmarks/run_comparison.py`; `git diff <base> c8c081e -- <files>` names the changed ones.
  The closure now follows an attribute of an imported subpackage too, so `fem.domain_mesh` brings `fem/meshes.py` into the paths of `FETwoScale`, `FETwoScaleFiltered`, `FEAugmentedLagrangian` and `FELeastSquares`; like the 0.4.0 audit's, it leaves out the packages' `__init__.py` files and `registry.py`, and does not follow the imports of `classical/presets.py` and `neural/presets.py`.
  The scripts and logs named below are in `/jczhang02/maesolvers-data/logs/` on a100server: `rel050-closure.py` computes the closures, and `rel050-closure.json` holds them with the changed files.
- Rows rerun as checks: `rel050-check.sh <group>`, started with `just remote-bg rel050-chk-<group>` from this branch's server worktree at c8c081e, clean (the log prints its commit, `git status` and `maesolvers.__file__`), ran `run_comparison.py` with the table's settings, on the CPU (`CUDA_VISIBLE_DEVICES` empty) and one thread a worker, into fresh scratch CSVs, `/jczhang02/maesolvers-data/data/release-0-5-0-check-<group>.csv` (logs `rel050-chk-<group>.log`).
  `rel050-rows.py` then matched each rerun row with this CSV's by preset, problem and seed, unsupported pairs included, and compared as the CSV's text the $19$ columns other than `time`, `commit`, `cpu`, `threads`, `gpu` and `shared`, `hparams` among them; each group's rows are identical to this CSV's in every compared column:

| Group | Presets and pairs | Runs | Unsupported | Rows that differ | Workers | Wall time | 1-minute load at start and end | Run time over the row's, median (range) |
|---|---|---|---|---|---|---|---|---|
| `fd` | the nine finite-difference presets of a717d42 and ea81238, every pair | $30$ | $33$ | $0$ | $8$ | $671$ s | $45.0$ and $65.3$ | $1.58$ ($1.22$ to $2.86$) |
| `fe` | `FDMALBR`, `FETwoScale`, `FEAugmentedLagrangian`, `FELeastSquares`, `SplineElement`, `OlikerPrussnerNewton`, `FDMeshfree` and `FETwoScaleFiltered` on T1 and T8 | $13$ | $3$ | $0$ | $13$ | $2232$ s | $45.0$ and $44.0$ | $0.44$ ($0.18$ to $2.12$) |
| `fe2` | `SplineElement` and `FETwoScaleFiltered` on T2, T20 and T9 | $5$ | $1$ | $0$ | $5$ | $471$ s | $45.0$ and $68.1$ | $0.45$ ($0.28$ to $1.55$) |
| `nn` | `PenaltyMLP`, `DirichletICNN`, `TransportICNN` and `DeepRitzSplitting`, seeds $0$ and $1$ on every problem | $30$ | $13$ | $0$ | $16$ | $1952$ s | $45.0$ and $48.5$ | $1.18$ ($0.44$ to $1.74$) |

- The $78$ runs and $50$ unsupported pairs, $128$ rows, are those of $21$ of the $25$ presets: every row of the nine finite-difference presets, every run of `SplineElement` and `FETwoScaleFiltered`, and the cheaper rows of the others; T8 is among them wherever a preset runs on the disk, the domain whose meshes, sampling and distance #169 and #176 touched.
  The last column divides each run's time by its row's: the same work, to the last digit, at another date and load, on a server of $128$ cores shared with other jobs.
- MLflow: every rerun is one run in the experiment of its row, named as the table's runs (`comparison n=<n>`, `comparison seed=<s>`), tagged `benchmark=comparison` and `audit=release-0.5.0` (through `MLFLOW_RUN_CONTEXT`), with the commit c8c081e of a clean checkout; `rel050-mlflow.py` (log `rel050-mlflow.log`) finds $78$ runs with the tag, all finished, $48$ classical and $30$ neural, all with that commit, clean, and the branch `chore/release-0.5.0`.
- A/B of two commits, for the presets one of whose rows takes hours, `DirichletKAN`, `CPINN`, `FEC0IP` and `FEVanishingMoment`: `rel050-ab.sh` ran `w4_compare_ab_digest.py`, the script of the #80 audit, on a reduced problem from a `git archive` of v0.4.0 (bcfbee2), calling the preset directly (side A), and from one of c8c081e, through `compare` with the head's factory `Preset` and context `Environment` without MLflow (side B), each on one CPU thread, in the sessions `rel050-ab-<name>-<commit>` (logs of the same names).
  `rel050-ab-diff.sh` (output `rel050-ab-diff.log`) compared each pair's digests of the solution on the shared grid, of the node values and of the metrics of every step, and its fields of `evaluate` but `time` to $17$ digits; every pair is identical, and so are the scalars of `Result.info` beside them:

| Preset | Rows' commit | Reduced problem | Lines compared | Logs' `<name>` |
|---|---|---|---|---|
| `DirichletKAN` | d4a8a71 | T1, seed $0$, $300$ steps | $2$ | `kan` |
| `CPINN` | 41177cb | T1, seed $0$, $1050$ steps, on the CPU | $2$ | `cpinn` |
| `FEC0IP` | b0bf668 | $n = 8$ on T1, T2, T20 and T8 | $8$ | `c0ip` |
| `FEC0IP` | b0bf668 (T9's row ran at 025db41, with the same `src/`) | $n = 4$ on T9 | $2$ | `c0ip9` |
| `FEVanishingMoment` | 4a1019c | $n = 16$ on T1, T2 and T20 | $6$ | `vm` |

  The same reduced problems are those of the #80 audit, so side B's lines also equal those of its side A at the rows' commits (`w4-compare-ab-<name>-<rows' commit>.log`), line for line, which closes the chain from each row's run to the head.
  `CPINN` ran on the CPU, as in the earlier audits, so that the rounding of a GPU can neither hide nor fake a difference; its $1050$ steps pass the warm-up of $1000$ and the freezing of its first linearisation.
  The A/B runs log nothing to MLflow: they produce digests, not numbers for a table.
- What changed, a reading that the checks, not it, decide: `core/solver.py` gave `setup` and `run` defaults and checks the signatures of overridden hooks (#162), which every preset overrides; `core/result.py` (#171) and `core/problem.py` (#166) changed docstrings; `core/domains.py` gave `DiskUnionSquare` boundary sampling and distance, and `classical/schemes.py` let `Standard9` take that domain (#169); `catalogue.py` gained T14, T15a and T15b and their exact solutions (#166, #182, #190) and left the shared test set as it was; `metrics.py` gained `equation_residual` and `grid_refinement` beside an unchanged `evaluate` (#174); `tracking.py` names the branch of a detached checkout (#168).
  `classical/iterations.py` moved the linear solve of `Newton.step` and `Howard.step` into `_solve_step` and `_direction` (#178, #175) and gained `ConvexExtension` and `PositiveNewton`, whose kernel is in `classical/malbr.py` (#175); `classical/_linear.py` and `classical/semilagrangian.py` took the Krylov budget (#178); `classical/filtered.py` the width $\sigma$ of the filter, $1$ by default (#154).
  `fem/functions.py`, `fem/meshes.py` and `fem/linear.py` took curved cells, off by default (#176, #189), and `poisson` its choice of solve, direct for every 2D call and for 3D up to $10^5$ degrees of freedom by default (#172; `FEC0IP` on T9 at $n = 16$ has $35937$), `fem/c0ip.py` and `fem/penalty.py` the solve of the Poisson start, `C0IP`'s new `poisson_solver` and `poisson_rtol`, `"auto"` and $10^{-10}$ by default, recorded in `info["poisson"]` (#172), and curved cells and GMRES, both off by default (#189, #194); `fem/dean_glowinski.py` imports `monge_ampere_projection` from `core/projections.py`, where #171 moved it from `neural/projections.py`, and `fem/splines.py` raises the `ImportError` that names the `fem` extra (#171).
  `neural/losses.py` renamed a key of `CordesLoss`'s frozen linearisation (#173) and documents `RitzLoss.boundary_weight` (#190); `neural/presets.py` took `DiskUnionSquare` (#169), `target` (#163) and docstrings (#190), and `neural/splitting.py` the target of a resampling (#163).
  The runner builds each preset on the grid of `grid(name, problem)`, which reads the new `PRESET_GRIDS` (#154), runs through `compare` (#179), and stamps each run's commit and CPU in its worker, with a raising run's factory or context recorded as a failed row (#190); `benchmarks/comparison.py` renders README's block through `Comparison` (#179) and changed a docstring (#198).
- Supporting evidence, each for its own PR only: #172 hashed $23$ `poisson` and `FEC0IP` solutions at 03b1554 and on its branch (`w4-fem-poisson-cg-ab-compare.log`, identical); #176 hashed $28$ straight-mesh solves (`w4-fem-curved-ab-main.log` and `w4-fem-curved-ab-branch.log`, identical); #178 ran `check_2d_bit_for_bit.py` on `FDNewton`, `FDPoisson`, `FDMonotone`, `FDHybrid` and `FDFiltered` (`w4-semilagrangian-bit-for-bit.log`: $912$ arrays, $0$ differ) and digested `FDSemiLagrangian` on its four rows' problems at $n = 361$ (`w4-semilagrangian-ab-comparison.log`); #163 trained `DeepRitzSplitting` at main and on its branch (`w4-splitting-target-ab-compare.log`: $12$ of $12$ cases equal); #189 and #194 hashed `FEC0IP` solves and Newton steps (`w5-c0ip-curved-ab-main.log` and `w5-c0ip-curved-ab-head.log`, `w5-c0ip-krylov-ab.log`, identical); #162 listed the same $44$ `Solver` subclasses, $3$ abstract, on main and its branch (`w4-one-shot-census-main.log`, `w4-one-shot-census-head.log`); the #80 audit, above, checked every preset through `compare` at 88b745b.
- A preset checked on some of its rows keeps the others too: they run the same code on other problems or seeds.

In the table, C stands for the changed files of every preset's path: R, the runner, `benchmarks/comparison.py` and `benchmarks/run_comparison.py`, and, under `src/maesolvers/`, `catalogue.py`, `classical/schemes.py`, `comparison.py` (new since v0.4.0), `core/domains.py`, `core/problem.py`, `core/result.py`, `core/solver.py`, `metrics.py` and `tracking.py`; I for `classical/iterations.py` and `classical/malbr.py`; F for `fem/functions.py` and `fem/meshes.py`; N for `neural/losses.py` and `neural/presets.py`.

| Preset | Rows' commit | Base | Changed files of its path | Verdict | Evidence |
|---|---|---|---|---|---|
| `FDNewton` | a717d42 | v0.4.0 | C, I | keep | T1, T2, T20, T8 rerun, equal |
| `FDPoisson` | a717d42 | v0.4.0 | C, I | keep | T1, T2, T20, T8 rerun, equal |
| `FDMonotone` | a717d42; ea81238 for T9 | v0.4.0 | C, I | keep | T1, T2, T20, T9 rerun, equal |
| `FDHybrid` | a717d42 | v0.4.0 | C, I | keep | T1, T2, T20 rerun, equal |
| `FDFiltered` | a717d42 | v0.4.0 | C, I, `classical/filtered.py` | keep | T1, T2, T20 rerun, equal |
| `FDMixed` | a717d42 | v0.4.0 | C, I | keep | T1, T2, T20 rerun, equal |
| `FDMultigrid` | a717d42 | v0.4.0 | C, I | keep | T1, T2, T20, T9 rerun, equal |
| `FDTransport` | a717d42 | v0.4.0 | C, I, `classical/filtered.py` | keep | T12 rerun, equal |
| `FDSemiLagrangian` | a717d42 | v0.4.0 | C, I, `classical/_linear.py`, `classical/semilagrangian.py` | keep | T1, T2, T20, T8 rerun, equal |
| `FDMALBR` | 9ec7827 | v0.4.0 | C, I | keep | T1 rerun, equal |
| `FETwoScale` | 8b6fcc1 | v0.4.0 | C, I, F, `classical/_linear.py`, `classical/semilagrangian.py` | keep | T1, T8 rerun, equal |
| `FEAugmentedLagrangian` | e4f660b | v0.4.0 | C, F, `core/projections.py`, `fem/dean_glowinski.py` | keep | T1, T8 rerun, equal |
| `FELeastSquares` | e4f660b | v0.4.0 | as `FEAugmentedLagrangian` | keep | T1, T8 rerun, equal |
| `SplineElement` | 4988b3a | v0.4.0 | C, I, F, `fem/splines.py` | keep | T1, T2, T20, T9 rerun, equal |
| `FEVanishingMoment` | 4a1019c | v0.4.0 | C, I, F | keep | A/B of v0.4.0 and c8c081e at $n = 16$ on T1, T2, T20, identical |
| `OlikerPrussnerNewton` | 1b153ca | v0.4.0 | C, I | keep | T1, T8 rerun, equal |
| `FEC0IP` | b0bf668; 025db41 for T9, with the same `src/` | v0.4.0 | C, I, F, `fem/c0ip.py`, `fem/linear.py`, `fem/penalty.py` | keep | A/B of v0.4.0 and c8c081e at $n = 8$ on T1, T2, T20, T8 and $n = 4$ on T9, identical |
| `FDMeshfree` | 3209552 | v0.4.0 | C, I | keep | T1, T8 rerun, equal |
| `FETwoScaleFiltered` | 4444ac3 | 4444ac3 | C, I, F, `classical/_linear.py`, `classical/semilagrangian.py` | keep | T1, T2, T20 rerun, equal |
| `PenaltyMLP` | a717d42 | v0.4.0 | C, N | keep | T1, T2, T20, T8, seeds $0$ and $1$, rerun, equal |
| `DirichletICNN` | a717d42 | v0.4.0 | C, N | keep | T1, T2, T20, T8, T9, T10, seeds $0$ and $1$, rerun, equal |
| `TransportICNN` | a717d42 | v0.4.0 | C, N | keep | T12, seeds $0$ and $1$, rerun, equal |
| `DirichletKAN` | d4a8a71 | v0.4.0 | C, N | keep | A/B of v0.4.0 and c8c081e, T1, seed $0$, $300$ steps, identical |
| `DeepRitzSplitting` | 300dbc7 | v0.4.0 | C, N, `core/projections.py`, `neural/projections.py`, `neural/splitting.py` | keep | T1, T2, T20, T8, seeds $0$ and $1$, rerun, equal |
| `CPINN` | 41177cb | v0.4.0 | C, N | keep | A/B of v0.4.0 and c8c081e on the CPU, T1, seed $0$, $1050$ steps, identical |

Times: the rows still come from $15$ commits, so README's note that a time is that of its row's own run stands.

## Release audit (0.4.0)

For the 0.4.0 release (#41, #48) JC decided that the rows each preset's PR added stay, and that only rows an audit shows stale are rerun.
The audit lists, for each preset, the files its default path imports and those that changed between the commit of its rows and 060e042, `main` when the audit started, and checks at 060e042 on a100server whether the preset's results changed.
Every preset has changed files, so the diff alone keeps none; every check came back equal, so no row is stale, and `comparison.csv` is unchanged.

- Files: the modules of the preset's parts, read from its fields (a `Filtered` scheme holds a monotone part, so `FDFiltered` reaches `classical/monotone.py`), closed over their imports inside `maesolvers`, with the module that defines the preset, `catalogue.py`, `metrics.py` and `tracking.py` (paths under `src/maesolvers/`), and the runner, `benchmarks/comparison.py` and `benchmarks/run_comparison.py`; `git diff <row commit> 060e042 -- <files>` names the changed ones.
  The closure leaves out the packages' `__init__.py` files and `registry.py`, and does not follow the imports of `classical/presets.py` and `neural/presets.py`, which import every preset's parts; the checks run all of them.
- Rows run again as checks: `run_comparison.py` at 060e042, clean checkout, with the table's settings (one thread a worker, on the CPU, where every preset but `CPINN` ran its rows), wrote scratch CSVs, `/jczhang02/maesolvers-data/data/release-0-4-0-check-<part>.csv` on a100server, in the sessions `rel040-chk-<part>` (logs `rel040-chk-<part>.log`); each row was compared with this CSV on every column but `time` and `commit`, `hparams` included, by preset, problem and seed, and a check is equal when every such field agrees to all its digits.
  `rel040-chk-fd` reran all $30$ rows of the nine finite-difference presets of a717d42 and ea81238 in $414$ s with $16$ workers; the other sessions ran the rows the table below names: the one or two cheapest rows of each later classical preset but `FEC0IP` (all four of `SplineElement`), and seeds $0$ and $1$ of the neural presets but `DirichletKAN` and `CPINN` on T1, T12 for `TransportICNN` (`rel040-chk-nn`), and on T8 and T9 (`rel040-chk-nn2`).
  `rel040-chk-nn2` ran at 552b288, this branch, whose `src/` and `run_comparison.py` are those of 060e042 (`comparison.py` gained only the note on times), the neural presets of a717d42 and 300dbc7 on T8's disk and T9's cube, whose sampling, ansatz and boundary distance T1 does not reach.
  Their runs are in MLflow with the table's runs, told apart by the commit tag, 060e042 or 552b288.
- A/B of two commits, for the presets one of whose rows takes hours, `DirichletKAN` (about $5$ h a seed), `CPINN` (about $2$ h a seed, on a GPU) and `FEC0IP` ($2.2$ h to $6.3$ h a row): as #125 and #148 did, one script (`rel040_ab_digest.py` in the logs dir) solved a reduced problem from a `git archive` of the rows' commit and from one of 060e042, on one CPU thread, and printed the SHA-256 of the solution on the shared grid, of the node values and of the metrics of every step, with every field of `evaluate` but `time` to $17$ digits (logs `rel040-ab-<preset>-<commit>.log`); the two outputs of each pair are identical.
  `CPINN` ran on the CPU here, so that the rounding of a GPU can neither hide nor fake a difference; its $1050$ steps pass the warm-up of $1000$ and the freezing of its first linearisation.
  The A/B runs log nothing to MLflow: they produce digests, not numbers for a table.
- Supporting evidence, each for its own PR only: #125 hashed `FDNewton` on T1, T8, T2 and T1's solution on a disk at $n = 16$ to $512$ from 169abcb and from its branch (`rhs-bitwise-main-169abcb.txt` and `rhs-bitwise-branch-69f1944.txt`, identical); #126 ran `check_2d_bit_for_bit.py` on `FDNewton`, `FDPoisson`, `FDMonotone`, `FDHybrid` and `FDFiltered` at $n \le 25$ (`two-scale-bitforbit.log`: $912$ arrays, $0$ differ); #148 hashed $52$ `FDTransport` solves with the uniform density (`fdt99-bitwise-main-89a685c.txt` and `fdt99-bitwise-branch-c43b8ba.txt`, identical).
- What changed: most of the presets' own modules changed in docstrings and in reading `problem.f` through `f_of_x(problem)` (#125), which returns `problem.f` for a `Field`; `classical/monotone.py` gained the default stencil of #89, `classical/filtered.py` the forms of #125, `classical/second_boundary.py` the target density of #148, and the shared modules what later presets and the equation forms of ADR 0009 need.
  `catalogue.py` defines the shared test set as it did at 300dbc7 and later; at the earlier commits T2's `_sphere_solution` took no squared radius, which now defaults to `2.0` where it read `2`, the same floats (the checks on T2 agree).
  The checks, not this reading, decide the verdicts.
- A preset checked on some of its rows keeps the others too: they run the same code on other problems or seeds.

In the table, R stands for the runner, `benchmarks/comparison.py` and `benchmarks/run_comparison.py`; S for R, `catalogue.py`, `classical/_linear.py`, `classical/iterations.py`, `classical/presets.py`, `classical/schemes.py`, `core/_params.py`, `core/boundary.py`, `core/domains.py`, `core/problem.py`, `core/solver.py`, `metrics.py` and `tracking.py`; N for R, `catalogue.py`, `core/_params.py`, `core/boundary.py`, `core/domains.py`, `core/problem.py`, `core/solver.py`, `core/transport.py`, `metrics.py`, `tracking.py` and `neural/` `_bfgs.py`, `_torch.py`, `_training.py`, `functional.py`, `losses.py`, `networks.py`, `presets.py`, `samplers.py` and `solver.py`.

| Preset | Rows' commit | Changed files of its path | Verdict | Evidence |
|---|---|---|---|---|
| `FDNewton` | a717d42 | S | keep | T1, T2, T20, T8 rerun, equal |
| `FDPoisson` | a717d42 | S | keep | T1, T2, T20, T8 rerun, equal |
| `FDMonotone` | a717d42; ea81238 for T9 | S and `classical/monotone.py`; since ea81238 the same files but `metrics.py` | keep | T1, T2, T20, T9 rerun, equal |
| `FDHybrid` | a717d42 | S, `classical/hybrid.py`, `classical/monotone.py` | keep | T1, T2, T20 rerun, equal |
| `FDFiltered` | a717d42 | S, `classical/filtered.py`, `classical/monotone.py` | keep | T1, T2, T20 rerun, equal |
| `FDMixed` | a717d42 | S, `classical/mixed.py` | keep | T1, T2, T20 rerun, equal |
| `FDMultigrid` | a717d42 | S, `classical/standard_box.py` | keep | T1, T2, T20, T9 rerun, equal |
| `FDTransport` | a717d42 | S, `classical/filtered.py`, `classical/monotone.py`, `classical/second_boundary.py`, `core/transport.py` | keep | T12 rerun, equal |
| `FDSemiLagrangian` | a717d42 | S, `classical/semilagrangian.py` | keep | T1, T2, T20, T8 rerun, equal |
| `FDMALBR` | 9ec7827 | S but `core/_params.py`, `metrics.py`, `tracking.py`; `classical/malbr.py`, `classical/monotone.py` | keep | T1 rerun, equal |
| `FETwoScale` | 8b6fcc1 | R, `catalogue.py`, `classical/_linear.py`, `classical/iterations.py`, `classical/schemes.py`, `classical/semilagrangian.py`, `core/domains.py`, `core/problem.py`, `fem/two_scale.py` | keep | T1, T8 rerun, equal |
| `FEAugmentedLagrangian` | e4f660b | R, `catalogue.py`, `core/domains.py`, `core/problem.py`, `fem/dean_glowinski.py` | keep | T1, T8 rerun, equal |
| `FELeastSquares` | e4f660b | as `FEAugmentedLagrangian` | keep | T1, T8 rerun, equal |
| `SplineElement` | 4988b3a | R, `catalogue.py`, `classical/_linear.py`, `classical/iterations.py`, `classical/schemes.py`, `core/domains.py`, `core/problem.py`, `fem/splines.py` | keep | T1, T2, T20, T9 rerun, equal |
| `FEVanishingMoment` | 4a1019c | R, `catalogue.py`, `classical/_linear.py`, `classical/iterations.py`, `classical/schemes.py`, `core/domains.py`, `core/problem.py`, `fem/argyris.py`, `fem/moment.py` | keep | T1 rerun, equal |
| `OlikerPrussnerNewton` | 1b153ca | R, `catalogue.py`, `classical/_linear.py`, `classical/iterations.py`, `classical/oliker_prussner.py`, `classical/presets.py`, `classical/schemes.py`, `core/domains.py`, `core/problem.py` | keep | T1, T8 rerun, equal; on T2 the run reaches the fallback (`NodalSweep`, `oliker_prussner.md`), whose code has not changed since 1b153ca, and `SweepNewton` gained a docstring and `forms`, which decides support only, and, through `Newton.step`, the dispatch to a scheme's own `solve_linear` (#126; `classical/iterations.py` has it at 060e042, not at 1b153ca), which does not act here: `OlikerPrussner` has no `solve_linear`, so its Newton steps still call `spsolve` |
| `FEC0IP` | b0bf668; 025db41 for T9, with the same `src/` | R, `catalogue.py`, `classical/_linear.py`, `classical/iterations.py`, `classical/schemes.py`, `core/domains.py`, `core/problem.py`, `fem/c0ip.py` | keep | A/B of b0bf668 and 060e042 at $n = 8$ on T1, T2, T20, T8 and $n = 4$ on T9, identical |
| `FDMeshfree` | 3209552 | `classical/iterations.py`, `classical/meshfree.py`, `classical/presets.py` | keep | docstrings and the class variable `forms`, which decides support only; T8 rerun, equal |
| `PenaltyMLP` | a717d42 | N | keep | T1 and T8, seeds $0$ and $1$, rerun, equal |
| `DirichletICNN` | a717d42 | N | keep | T1, T8 and T9, seeds $0$ and $1$, rerun, equal |
| `TransportICNN` | a717d42 | N | keep | T12, seeds $0$ and $1$, rerun, equal |
| `DirichletKAN` | d4a8a71 | N but `core/_params.py`, `metrics.py`, `tracking.py`, `neural/_bfgs.py` | keep | A/B of d4a8a71 and 060e042, T1, seed $0$, $300$ steps, identical |
| `DeepRitzSplitting` | 300dbc7 | N but `core/_params.py`, `metrics.py`, `tracking.py`, `neural/_bfgs.py`; `neural/splitting.py` | keep | T1 and T8, seeds $0$ and $1$, rerun, equal |
| `CPINN` | 41177cb | `benchmarks/comparison.py`, `catalogue.py`, `core/domains.py`, `core/problem.py`, `core/transport.py`, `neural/functional.py`, `neural/losses.py`, `neural/solver.py` | keep | A/B of 41177cb and 060e042 on the CPU, T1, seed $0$, $1050$ steps, identical |

Times: a time is that of its row's own run, at the commit the CSV records, and the rows come from $15$ commits ($14$ at the audit, before the `FETwoScaleFiltered` rows of 4444ac3), so the times of different presets compare only roughly; README's notes say so (`_times` in `comparison.py`, which adds the note when the runs span more than one commit).
The $61$ rows rerun above took $0.13$ (`FDMALBR` on T1) to $1.57$ (`FDMultigrid` on T1, $1.2$ s against $0.77$ s) times the times of the same rows (median $1.08$), the same work, to the last digit, at another date.

## Audit of `compare` (#80)

Issue #80 moved the runner onto `maesolvers.compare`: `run_comparison.py` builds each preset on its grid through the factory `comparison.Preset`, wraps each solve in the context `Environment` (one torch thread, the MLflow run) and leaves the loop over presets, problems and seeds, the failed runs and the unsupported pairs to `compare`.
JC ruled on 2026-12-07 that the rows keep their own runs and that the new path is checked against them: the cheap presets rerun through `compare` and compared field by field with their rows, and `DirichletKAN`, `CPINN`, `FEC0IP` and `FEVanishingMoment`, one of whose rows takes hours, compared by the A/B digests of the release audit (0.4.0).
Every check came back equal, so no row was rerun into this CSV and `comparison.csv` is unchanged; README's block, now written through `Comparison.markdown`, is the old one byte for byte (`python benchmarks/comparison.py --check` exits $0$ at e82ec31, log `w4-compare-check.log`).

- Code: the run path, `src/maesolvers/comparison.py`, `benchmarks/comparison.py` and `benchmarks/run_comparison.py`, as at commit 88b745b of the branch `feat/public-compare`; the branch's later commits change `cli.py`, `_jsonargparse.py`, tests and documents only (`git diff --stat 88b745b` on the branch).
  The scripts and logs named below are in `/jczhang02/maesolvers-data/logs/` on a100server.
- Rows rerun: `w4-compare-audit.sh 7 fd fe neural`, in the session `maesolvers-w4-compare-audit` (log `w4-compare-audit.log`), ran `run_comparison.py --solvers <presets> --workers 7 --out /jczhang02/maesolvers-data/data/w4-compare-audit-<group>.csv` from a detached worktree at 88b745b, clean (the log prints its commit, `git status` and `maesolvers.__file__`), with the table's settings: every problem and seed, on the CPU (`CUDA_VISIBLE_DEVICES` empty), one thread a worker.
  Three groups ran in turn: the nine finite-difference presets of a717d42 and ea81238 (`fd`); `FDMALBR`, `FETwoScale`, `FEAugmentedLagrangian`, `FELeastSquares`, `SplineElement`, `OlikerPrussnerNewton`, `FDMeshfree` and `FETwoScaleFiltered` (`fe`); `PenaltyMLP`, `DirichletICNN`, `TransportICNN` and `DeepRitzSplitting` (`neural`).
- Comparison: after each group, `w4-compare-audit-rows.py` matched its rows with this CSV's by preset, problem and seed, unsupported pairs included, required every row on both sides, and compared as the CSV's text the $19$ columns other than `time`, `commit`, `cpu`, `threads`, `gpu` and `shared`, `hparams` among them; `w4-compare-audit-commits.py` (log `w4-compare-audit-commits.log`) checked apart that every run row carries 88b745b, one thread and no GPU, and every unsupported row none of them.
  Each group's rows are identical to this CSV's in every compared column:

| Group | Presets | Rows | Runs | Unsupported | Rows that differ | Wall time | 1-minute load at start and end | Run time over the row's, median (range) |
|---|---|---|---|---|---|---|---|---|
| `fd` | $9$ | $63$ | $30$ | $33$ | $0$ | $564$ s | $30.4$ and $41.9$ | $1.09$ ($0.97$ to $1.26$) |
| `fe` | $8$ | $56$ | $30$ | $26$ | $0$ | $4082$ s | $41.6$ and $23.9$ | $0.25$ ($0.12$ to $1.28$) |
| `neural` | $4$ | $163$ | $150$ | $13$ | $0$ | $12240$ s | $23.9$ and $14.7$ | $0.95$ ($0.33$ to $1.08$) |

- The $282$ rows are those of $21$ of the $25$ presets.
  The last column divides each run's time by its row's (`w4-compare-audit-times.py`, log `w4-compare-audit-times.log`): the same work, to the last digit, at another date and load, on a server of $128$ cores shared with other jobs; the lowest, $0.12$, is `FDMALBR` on T1, $65$ s against $548$ s ($0.13$ in the release audit of 0.4.0).
- MLflow: every rerun is one run in the experiment of its row, named as the table's runs (`comparison n=<n>`, `comparison seed=<s>`), tagged `benchmark=comparison` and `audit=issue-80` (through `MLFLOW_RUN_CONTEXT`), with the commit 88b745b of a clean checkout; the tag and the commit tell them from the table's runs.
  `w4-compare-audit-mlflow.py` (log `w4-compare-audit-mlflow.log`) finds $210$ runs with the tag, all finished, $60$ classical and $150$ neural.
- A/B of two commits for the other $82$ rows: `w4_compare_ab_digest.py`, the method of `rel040_ab_digest.py`, solved a reduced problem from a `git archive` of the rows' commit, calling the preset directly (side A), and from one of 88b745b through `compare`, with the factory `Preset` and the context `Environment` without MLflow, in one spawned worker (side B).
  Each side ran on one CPU thread and printed the SHA-256 of the solution on the shared grid, of the node values and of the metrics of every step, the scalars of `Result.info` and every field of `evaluate` but `time` to $17$ digits.
  `w4-compare-launch-ab.sh` started the pairs at a 1-minute load of $46.9$ (logs `w4-compare-ab-<name>-<commit>.log`), and `w4-compare-ab-diff.sh` (output `w4-compare-ab-diff.log`) compared the digests, the info and the fields of each pair; every pair is identical:

| Preset | Rows' commit | Reduced problem | Lines compared | Logs' `<name>` |
|---|---|---|---|---|
| `DirichletKAN` | d4a8a71 | T1, seed $0$, $300$ steps | $3$ | `kan` |
| `CPINN` | 41177cb | T1, seed $0$, $1050$ steps, on the CPU | $3$ | `cpinn` |
| `FEC0IP` | b0bf668 | $n = 8$ on T1, T2, T20 and T8 | $12$ | `c0ip` |
| `FEC0IP` | b0bf668 (T9's row ran at 025db41, with the same `src/`) | $n = 4$ on T9 | $3$ | `c0ip9` |
| `FEVanishingMoment` | 4a1019c | $n = 16$ on T1, T2 and T20 | $9$ | `vm` |

  `CPINN` ran on the CPU, as in the release audit (0.4.0), so that the rounding of a GPU can neither hide nor fake a difference.
  The A/B runs log nothing to MLflow: they produce digests, not numbers for a table.
- Names: `RELATIVE_THRESHOLD`, `unsupported_reason`, `STATUSES` and the columns of a row, `FIELDS`, are defined in `maesolvers.comparison` (`src/maesolvers/comparison.py`), from which `benchmarks/comparison.py` imports them; `GRIDS`, `PRESET_GRIDS`, `ACCELERATORS`, `merge`, `_times` and the receipt's `FIELDS`, which adds the machine columns, stay in `benchmarks/comparison.py`, the `comparison.py` of this file.

## Settings

- Classical presets: one run on $n = 361$ cells per side, the largest $N$ the papers print in 2D (test-set specification, Section 2; ADR 0001), so $h = 1/361$ on the unit square and $h = 2/361$ on the disk of T8 and on the square $[-1, 1]^2$ in which `FDTransport` embeds the disk of T12.
  The error is taken at the preset's own nodes, the literature's practice.
  Nine pairs run on other grids, `GRIDS` in `comparison.py`: `FDMonotone` on T9 at $n = 31$, the largest $N$ of the 3D paper table (SIAM Table 4), with $h = 1/n$ and $27000$ unknowns, a minute on one thread; $n = 361$ would be $46656000$ unknowns for a scheme that factorises a 3D Laplacian at every Newton step.
  `SplineElement` on T1, T2 and T20 at $n = 16$ and on T9 at $n = 2$, the smallest $h$ of the paper's tables for its configuration (its docstring in `comparison.py`).
  On T9 that mesh has a single interior vertex, and the boundary values are exact there, so the max error of `SplineElement` at its nodes, $9.98 \times 10^{-6}$, is the error at that vertex alone (the rms over the $27$ vertices, $1.92 \times 10^{-6}$, is that error over $\sqrt{27}$); on the shared grid it is $1.72 \times 10^{-4}$ (`max_grid`).
  `FEVanishingMoment` on T1, T2 and T20 at $n = 111$, the paper's finest mesh ($h = 0.009$, `feng_neilan.md`), with $111109$ unknowns, $4413$ s to $4796$ s on one thread on a server shared with other jobs; the Argyris space on $n$ cells has $6 (n + 1)^2 + 3 n^2 + 2 n$ degrees of freedom, about $1.18 \times 10^6$ at $n = 361$, and each Newton step factorises its Jacobian.
  `FETwoScaleFiltered` runs every problem at $n = 360$, the even neighbour of $361$ (`PRESET_GRIDS` in `comparison.py`): its quadratic elements live on the mesh of $n / 2$ cells per side, and its constructor refuses an odd $n$.
  `FEC0IP` runs on T9 at $n = 16$, $35937$ unknowns: at $n = 20$, the largest $1/h$ of the 3D paper's Table 1, one Newton step took $371.7$ s on one thread at a load of $44.5$ to $47.5$, besides $37.5$ s once per run to assemble the moment matrix (MLflow run `7aea6aed` in `maesolvers-c0ip-T9`), and on T9 its Newton's method does not converge from $n = 8$ on, so a run there would take its $85$ steps, about $9$ hours at that time per step (`c0ip.md`, Finding 6).
- Neural presets: seeds $0$ to $9$ with every other setting at the preset's default (ADR 0008); the error is taken on the shared evaluation grid ($201 \times 201$ in 2D, $51^3$ for T9, $21^4$ for T10).
  A cell gives the median and the $5$% to $95$% band of the max error over the seeds, then the number of successful seeds.
- Success threshold: a seed succeeds when its max error is below $1$% of the exact solution's oscillation $\max u - \min u$ on the shared grid (`RELATIVE_THRESHOLD` in `maesolvers.comparison`): $1.72 \times 10^{-2}$ on T1, $1.41 \times 10^{-2}$ on T2, $1.29 \times 10^{-3}$ on T20, $5.00 \times 10^{-3}$ on T8, $6.93 \times 10^{-2}$ on T12, $3.48 \times 10^{-2}$ on T9, $6.39 \times 10^{-2}$ on T10.
  ADR 0007 leaves the threshold to the caller; a relative one gives the same meaning to every row, where the solutions' oscillations differ by a factor of $50$ ($0.129$ on T20, $6.39$ on T10).
  The oscillation does not change when a constant is added to $u$, which the test-set specification says no metric may see (T8's $g = 0$ against $1/2$), and it is defined for T12, whose solution is unique only up to a constant; $\max \lvert u \rvert$ has neither property.
- Failed runs: a run that raises, has a non-finite error, or (neural) stops as `"diverged"` is a failed run, with error $+\infty$ in the band (ADR 0007, and `summarize` since this change).
- A classical run whose iteration stops before its tolerance (`converged` False) is kept at its last iterate and marked `\*`; a neural seed that stops at its step budget or stalls is a normal seed.
- Unsupported pairs: `unsupported_reason` in `maesolvers.comparison` names the first of the boundary condition, the dimension and the domain that the preset does not declare.
  No preset of 0.1 takes T12's transport boundary condition (`Dirichlet only`); in 0.2 two presets take only transport problems (`Transport only` on the other rows): `FDTransport` (#28) and `TransportICNN` (#29); the other presets, finite-difference and neural, stay `Dirichlet only`.
  On T12 the monotone start of `FDTransport` stalls (no step decreases its residual; the `RuntimeWarning` "FDTransport.start did not converge on T12" in the run's log, `/jczhang02/maesolvers-data/logs/comparison-0-2.log` on a100server, as `comparison.csv` has no column for it) and its Newton iteration on the filtered scheme stops at step $142$ of $200$, where no step decreases the max residual, so the cell is marked `\*` (`bfo2014.md`, Finding 2, and #56); it supports no other problem of the set (`Transport only`).
- Orientation: the problems are the rows and the presets the columns, as GLOSSARY (共用集) and the test-set specification say; the scope comment of #14 calls T12 a "column".

## Confirmed specification

JC confirmed these choices of the comparison on 2026-10-25:

- the success threshold is $1$% of the exact solution's oscillation $\max u - \min u$ (Settings);
- the problems are the rows and the presets the columns (Settings, Orientation);
- neural times are measured on the CPU with one thread, not on a GPU (next section); on 2026-12-05 JC made `CPINN` the exception, whose runs train on a GPU, with a note that their times come from one (Receipt);
- the MLflow experiments are named per preset and problem, `maesolvers-<preset in lower case>-<problem>` (Receipt);
- the iterations and the unknowns of a classical run are in the CSV only, not in README (next section).

## Differences from the test-set specification

- Device: the specification asks for neural times on one GPU; every neural run here but those of `CPINN` trained on the CPU, one thread per seed, the presets' default, because the networks are small and one A100 was no faster than one CPU thread (`penalty_mlp.md`, Device).
  So the time table compares one CPU thread with one CPU thread, except in the column of `CPINN`, whose runs took the Hessian of a $5 \times 64$ network at $10000$ points in every one of $40000$ steps and trained on A100s, ten at a time on each (Receipt); the notes under the table say so, and its times do not compare with the others'.
- The specification also asks for `rms`, `eigmin` and `eigmin_exact` in the appendix tables; they are in the CSV, not in README.
- The specification asks for the iterations and the unknowns of a classical run next to its time; they are in the CSV (columns `iterations` and `unknowns`), not in README, and Finding 6 gives the unknowns.

## Agreement with the reproduction receipts

Every value the reproduction receipts share with this one agrees to all digits, so the presets did not move between those receipts and this one:

- `FDNewton` on T1 ($5.276 \times 10^{-7}$) and T2 ($2.225 \times 10^{-2}$), `FDPoisson` on T2 ($5.409 \times 10^{-3}$): `standard_fd.md`, $N = 361$.
- `FDMonotone` on T1 ($4.400311 \times 10^{-4}$, $14$ steps), T2 ($3.261801 \times 10^{-4}$, $30$ steps) and T20 ($6.602350 \times 10^{-4}$, $43$ steps): `monotone17.csv`, $N = 361$, $h = 1/N$, $17$ points, narrow.
- `FDMonotone` on T9 ($1.246027 \times 10^{-2}$, $6$ steps): `monotone19.csv`, $N = 31$, $h = 1/N$, $19$ points.
- `FDHybrid` on T1 ($1.571050 \times 10^{-6}$), T2 ($4.177276 \times 10^{-5}$) and T20 ($2.970804 \times 10^{-5}$): `hybrid.csv`, $N = 361$, $h = 1/N$, narrow.
- `FDFiltered` on T1 ($9.677519 \times 10^{-5}$, $14$ steps, `converged` False): `filtered.csv`, $N = 361$, $h = 1/N$, $17$ points, narrow; its T2 and T20 rows there are at $h = 1/(N - 1)$ only.
- `PenaltyMLP` and `DirichletICNN` on T1, seeds $0$ to $9$: `penalty_mlp_t1.csv` and `icnn_t1.csv`, every seed's shared-grid max error.
- `DirichletKAN` on T1, seeds $0$ to $9$: `kan_table4_2.csv` (the column `grid_max`), every seed's shared-grid max error, the runs of Table 4.2 on the CPU with the paper's errors added to the logged loss terms.
- `CPINN` on T1, seeds $0$ to $9$: `c_pinn_t1.csv` (the column `grid_max`), every seed's shared-grid max error, the runs of Table 4.8 on one A100 at commit 0257ee1, before the merge of `main` that this receipt's commit includes.

`FEC0IP` has no value to agree with: its receipt, `c0ip.csv`, runs the papers' problems and T1 at $n \le 32$, none of them at the grids of this table.
Neither has `FETwoScaleFiltered`: its receipt, `two_scale_filtered.csv`, runs $n = 32$ to $512$, powers of $2$, with the paper's constants of each example.

One receipt differs by design: `icnn_t12.csv` trained `TransportICNN` on T12 on a GPU, and this table on the CPU, the preset's default.
The two devices round differently, and $1800$ L-BFGS steps carry the difference into the result: the CPU seeds' max error of $u$ is $0.79$ to $1.80$ times the GPU seeds' (median $1.7 \times 10^{-3}$ here, $2.0 \times 10^{-3}$ there), the same distribution, not the same numbers.

## What the table shows

### Finding 1: T8 does not separate the standard scheme's iterations by accuracy

The exact solution of T8, $(\lvert x \rvert^2 - 1) / 2$, is quadratic, and `FDNewton` and `FDPoisson` reach it to rounding at the nodes ($3.3 \times 10^{-13}$ and $1.6 \times 10^{-12}$): on this $u$ the discrete equations of `Standard9`, the Shortley-Weller stencils next to the circle included, hold exactly.
Their secondary value on the shared grid, $2.61 \times 10^{-6}$, is the error of the Clough-Tocher interpolant, not of the scheme.
Both reach the convex branch (non-convex fraction $0$), from the Poisson start; T8 tests branch selection, and on it neither iteration picks the concave solution.
`FDMonotone`, `FDHybrid`, `FDFiltered`, `FDMixed` and `FDMultigrid` are box-only (`not on a Disk`); the semi-Lagrangian scheme, monotone too, runs on the disk, with $9.0 \times 10^{-6}$ at the nodes, the error of its piecewise linear interpolation of the quadratic $u$ at the stencil ends (Finding 9).

### Finding 2: `FDFiltered` stops before its tolerance on T1, T2 and T20

At $n = 361$ the damped Newton iteration of `FDFiltered` stops after $14$, $21$ and $56$ steps with `converged` False on all three box problems, the known limit of `filtered.md` (Finding 4, #56); its cells are the last iterates and carry `\*`.

### Finding 3: most classical presets, `PenaltyMLP`, `DirichletKAN` and `CPINN` have non-convex points on T20; `DirichletICNN` has none

On T20, $f = 0$ on the disk $\lvert x - x_0 \rvert < 0.2$, where the exact Hessian is $0$; the discrete Hessian of every finite-difference preset that has one has a negative smallest eigenvalue at $3.4$% (`FDPoisson`) to $10.9$% (`FDMixed`) of the interior nodes (`FDMultigrid` $5.7$%, after cycles that do not converge, Finding 7; `FDMALBR` $9.0$%, after a Newton iteration that does not converge, Finding 10), as `monotone17.md` (Finding 6) and `filtered.md` record for single presets.
`DirichletICNN` is convex by construction ($0$ on every problem); `PenaltyMLP` penalises only negative $u_{xx}$ and $u_{yy}$ and has non-convex points on T1, T2 and T20.
`DirichletKAN` has no convexity term at all: its median non-convex fraction is $0.048$% on T1, $11.7$% on T2 and $39.6$% on T20, the largest of any preset on T20 (`kan.md`, Finding 3); `CPINN` has none on T1, $8.81$% on T20 and $63.9$% on T2, the largest on T2 after `FEC0IP`'s $87.5$% and `FEVanishingMoment`'s $83$% (Findings 14, 16 and 17).
On T2, `FDNewton` reaches its known non-convex root ($1.09$% of the nodes, `standard_fd.md`, Finding 2); the monotone, hybrid, filtered and MA-LBR schemes have $10$ non-convex nodes ($0.0077$%), while `FDPoisson` and `FDMultigrid` have none (`FDMultigrid` had $6$ when it stopped after two cycles, `multigrid.md`, Finding 4).
In one solve of `FDMonotone` outside this receipt, not recorded, these nodes lay within four grid steps of the corner $(1, 1)$, where the gradient blows up.
`FDSemiLagrangian`'s $8.8$% on T20 (smallest eigenvalue $-2.5 \times 10^{-2}$) measures its Hessian fit, not its solution: its discrete Hessian is the least-squares fit of a symmetric matrix to its second differences along $64$ directions, and a fit to nonnegative differences can be indefinite (one unit difference and the others $0$ fit the eigenvalues $-1/64$ and $3/64$), worst where they are nearly all $0$, in the flat disk and next to kinks.
At its root every second difference is at least $-8.1 \times 10^{-4}$ (a trace of Howard's stopping tolerance, $10^{-6}$ in $u$ divided by $k^2 / 2$), and at the $95.2$% of the nodes where all of them are at least $-10^{-8}$, $4.0$% still have a fitted eigenvalue below $-10^{-6}$, down to $-2.5 \times 10^{-2}$ (`feng_jensen2017_checks.csv`, row `fit` T20, a solve with $4$ threads whose fraction is $8.9$%, the rounding of the Krylov solves differing; `feng_jensen2017.md`, Finding 3).
So its cell in the non-convex column is not comparable with the other classical presets' centred Hessians; JC kept the fit, and the Hessian of the maximising frame, measured for #73, is a known limit of `docs/methods/feng_jensen2017.md`.
`FETwoScale`'s $5.1$% on T20 (smallest eigenvalue $-2.1 \times 10^{-2}$) and its $87$ nodes ($0.067$%) on T2 are fits of the same kind: P1 has no Hessian, and its `node_hessian` is the least-squares fit to the second differences along its $2 D = 32$ directions at the coarse scale (`docs/methods/two_scale.md`).
`FETwoScaleFiltered`'s $9.15$% on T20, $0.011$% on T1 and $1.13$% on T2 are not fits: they are taken by the Hessian of its quadratic function, constant on each coarse triangle, averaged at each vertex over the coarse triangles around it, weighted by their areas (`docs/methods/two_scale.md`; Finding 19).
`FEVanishingMoment` is not convex at $4$ of the $12100$ interior vertices on T20 ($0.033$%), by the Hessian degrees of freedom of its Argyris solution, and at none on T1 (Finding 14).
`FEC0IP` is not convex at $21.1$% of the vertices on T20, $87.5$% on T2 and $97.9$% on T9 ($3305$ of the $3375$ interior vertices at $n = 16$), all at iterates that did not converge, and at none on T1 and T8 (Finding 17).
`SplineElement` is not convex at $12$ of the $225$ interior vertices on T20 ($5.3$%) and at $3$ on T2 ($1.3$%), both at $n = 16$, by the Hessian of its spline at each vertex, averaged over the cells around it, and at none on T1 and T9.
Four classical presets report no non-convex point on T20: `FEAugmentedLagrangian` and `FELeastSquares` are convex at every vertex (Finding 13), and `OlikerPrussnerNewton` and `FDMeshfree` have no discrete Hessian, so their fraction is n/a (Findings 15 and 18).

### Finding 4: no neural seed meets the threshold on T2, and only `CPINN`'s on T20

On T2 the penalty MLP's median max error is $0.121$ ($8.6$% of the oscillation), and $9$ of $10$ `DirichletICNN` seeds stall (SciPy's line search fails) after $509$ to $7650$ steps, with errors from $0.066$ to $2.2 \times 10^{3}$; only seed $3$ reaches the step budget, at $0.049$.
On T20, whose solution is only $C^1$, the medians are $4.3 \times 10^{-3}$ (penalty MLP) and $1.4 \times 10^{-2}$ (ICNN) against a threshold of $1.3 \times 10^{-3}$.
`DirichletKAN`'s medians are $0.104$ on T2 and $4.17 \times 10^{-2}$ on T20; on T1 it succeeds in $9$ seeds of $10$ (seed $4$ ends at $7.45 \times 10^{-2}$, on a function non-convex at $21$% of the grid), and it does not run on the disk of T8.
On T1 and T8, which are smooth, `DirichletICNN` succeeds in every seed (on T8 eight seeds meet the gradient tolerance), and the penalty MLP in $9$ (seed $1$ ends at $1.79 \times 10^{-2}$, just above the threshold of $1.72 \times 10^{-2}$) and $5$.
`CPINN` succeeds in every seed on T20 ($9.33 \times 10^{-5}$) and fails in every seed on T2 ($0.199$), where its networks end non-convex on $48$% to $96$% of the grid (Finding 16).

### Finding 5: `DirichletICNN` in 3D works in $7$ seeds of $10$, in 4D in none

On T9 (3D) eight seeds reach the step budget, seven of them below the threshold of $3.48 \times 10^{-2}$ ($3.1 \times 10^{-3}$ to $2.9 \times 10^{-2}$) and seed $0$ above it ($9.2 \times 10^{-2}$); seed $4$ stalls after $1843$ steps at $0.83$ and seed $9$ after $3$ steps at $1.9 \times 10^{3}$.
On T10 (4D) nine seeds stall, four of them after one step (errors $1.6 \times 10^{4}$ to $4.8 \times 10^{4}$), and the best seed ends at $2.5$; `docs/methods/icnn.md` (Known limits) records first losses of $2 \times 10^{33}$ to $3 \times 10^{36}$ there, against $2 \times 10^{26}$ to $3 \times 10^{28}$ on T9.
The time median on T10 ($146$ s) is short because most seeds stop early, not because the solve is cheap.

### Finding 6: cost

At $n = 361$ the nine finite-difference presets of 0.2 take $0.77$ s (`FDMultigrid` on T1) to $258$ s (`FDMixed` on T20) on one thread, with $129600$ unknowns on the square and $102328$ on the disk, but for `FDTransport`, $310$ s on T12 with $131044$ unknowns on the square $[-1, 1]^2$, and `FDMultigrid`, $163$ s on T9 with $46656000$ unknowns; `FDMonotone` runs T9 at $n = 31$ in $47$ s, with $27000$ unknowns.
Of the later finite-difference presets and `OlikerPrussnerNewton`, `FDMALBR` takes $548$ s to $3598$ s on a server shared with other jobs, with $129600$ unknowns (Finding 10), `OlikerPrussnerNewton` $44$ s (T8) to $3503$ s (T2), with $129600$ unknowns on the square and $101780$ on the disk (Finding 15), and `FDMeshfree` $50$ s (T8) to $3157$ s (T20), with $129600$ and $101780$ unknowns (Finding 18).
Of the finite-element presets, `FETwoScale` takes $103$ s to $280$ s on a server shared with other jobs, with $129600$ unknowns on the square and $97741$ on the meshed disk (Finding 12); `FEAugmentedLagrangian` and `FELeastSquares` $119$ s (`FEAugmentedLagrangian` on T8) to $2838$ s (`FEAugmentedLagrangian` on T2), with the same unknowns (Finding 13); `SplineElement` $0.55$ s (T1) to $4.8$ s (T20) at $n = 16$, with $6241$ unknowns, and $2.1$ s on T9 at $n = 2$, with $729$; `FEVanishingMoment` $4413$ s to $4796$ s at $n = 111$, with $111109$ unknowns (Finding 14); `FEC0IP` $7975$ s (T8) to $22573$ s (T2), with $522729$ unknowns on the square and $394219$ on the disk, and $8425$ s on T9 at $n = 16$, with $35937$ (Finding 17); and `FETwoScaleFiltered` $172$ s (T20) to $787$ s (T1) at $n = 360$, with $128881$ unknowns (Finding 19).
The neural presets take $345$ s to $1186$ s per seed (medians), but for `DeepRitzSplitting`, $1154$ s to $1861$ s on a loaded server (Finding 11), and for `DirichletKAN`, $1.85 \times 10^4$ s to $1.89 \times 10^4$ s for its $10000$ Adam steps on $10^4$ grid points, on one thread with $30$ seeds at a time and other jobs on the server's $60$ CPUs, and except where their seeds stop early: `DirichletICNN` on T10 ($146$ s, Finding 5); `TransportICNN` runs its full $2000$ steps on T12 in $171$ s.
On T1, T2 and T20 the most accurate classical preset differs by problem: `SplineElement` on T1 ($1.40 \times 10^{-9}$ at $n = 16$), `FDMALBR` on T2 ($4.01 \times 10^{-6}$) and `OlikerPrussnerNewton` on T20 ($1.18 \times 10^{-6}$).
The neural presets' median errors are $3.7 \times 10^{4}$ to $6.7 \times 10^{6}$ times that error on T1, $2.3 \times 10^{4}$ to $2.1 \times 10^{5}$ times on T2 and $3.7 \times 10^{3}$ to $3.5 \times 10^{4}$ times on T20, but for `CPINN` on T1 ($1.66 \times 10^{-6}$, $1.2 \times 10^{3}$ times `SplineElement`'s and three times `FDPoisson`'s $5.28 \times 10^{-7}$) and T20 ($9.33 \times 10^{-5}$, $79$ times `OlikerPrussnerNewton`'s and six times `FDPoisson`'s $1.59 \times 10^{-5}$), whose $40000$ steps take $7168$ s to $7235$ s per seed (medians) on an A100 shared by ten runs, GPU times that do not compare with the others (Finding 16).
The cheapest accurate classical preset, here the fastest run that converged with a max error below $10^{-4}$, a bound chosen to describe this table and not a criterion of the comparison, differs by problem too: `SplineElement` on T1 ($1.40 \times 10^{-9}$ in $0.55$ s at $n = 16$, the fastest run there), `FDHybrid` on T2 ($4.18 \times 10^{-5}$ in $129$ s, against $5.41 \times 10^{-3}$ for `FDPoisson`), `FDPoisson` on T20 ($1.59 \times 10^{-5}$ in $33$ s; `FDMultigrid` reaches $1.69 \times 10^{-5}$ in $19$ s, but stops unconverged, Finding 7).
These times come from each preset's own run at its own commit, and the reruns of the 0.4.0 audit took $0.13$ to $1.57$ times them, so they rank presets only roughly (Release audit (0.4.0)).

### Finding 7: `FDMultigrid` is the classical preset that runs T9 at $n = 361$, and the fastest on the square at $n = 361$; it does not converge on T20

`FDMultigrid` solves T9 at $n = 361$ (the grid has $361$ cells per side, $362^3$ nodes and $360^3 = 46656000$ unknowns, as the CSV says) in one full multigrid cycle, with a max error of $9.09 \times 10^{-7}$ and no non-convex node.
On the square it stops after one cycle on T1 ($0.77$ s) and nine on T2 ($3.6$ s), and only `SplineElement`, on its grid of $n = 16$, is faster ($0.55$ s, $2.0$ s and $4.8$ s on T1, T2 and T20); its errors are those of the standard scheme it solves, close to `FDPoisson`'s: $6.81 \times 10^{-7}$ against $5.28 \times 10^{-7}$ on T1 (one cycle stops above the discrete solution, `multigrid.md`, Finding 1) and $5.41 \times 10^{-3}$ against $5.41 \times 10^{-3}$ on T2.
On T20, where $f = 0$ on a disk, its cycles stall: it runs its $50$ cycles in $19$ s and reports `converged` False, so its cell carries `\*`, with an error of $1.69 \times 10^{-5}$ (against $1.59 \times 10^{-5}$ for `FDPoisson`) and $5.7$% non-convex nodes; the paper warns that the method may break down on degenerate data (`docs/methods/multigrid.md`, Known limits).
The first receipt of these rows (fe47d9b) stopped by the paper's relative residual, which holds after one cycle on fine grids whatever the iterate (`multigrid.md`, Findings 2 and 5): it reported one cycle and `converged` True on T20 ($3.51 \times 10^{-5}$, $0.72$% non-convex nodes) and two cycles on T2 ($5.40 \times 10^{-3}$, $6$ non-convex nodes).
$n = 361$ is not a power of $2$, so its grids ($361, 181, 91, 46, 23, 12, 6, 3, 2$ cells) are not nested and the transfers interpolate linearly between them (`docs/methods/multigrid.md`); the paper's grids are powers of $2$.

### Finding 8: `FDMixed` on T2 ends on its second root

`FDMixed` reaches $7.0 \times 10^{-7}$ on T1 with the $7$-point stencil at every node, but $2.13 \times 10^{-4}$ on T2, the second root of `chen_wan_lin2018.md`, Finding 5: from the paper's start, policy iteration ends with the wide stencil at a few nodes next to the corner $(1, 1)$ ($28$ policy iterations; $18$ non-convex nodes, $0.014$%), as it does there from $N = 256$ on; its $7$-point root, which it reaches from the exact solution, is more accurate.

### Finding 9: `FDSemiLagrangian` at its default stencil factor is accurate to about $10^{-3}$

At $n = 361$ and $m = 4$, `FDSemiLagrangian` reaches $3.9 \times 10^{-3}$ on T1, $2.2 \times 10^{-3}$ on T2 and $1.1 \times 10^{-3}$ on T20, in $4$ to $8$ steps of Howard's algorithm and $20$ s to $31$ s; on T8, $9.0 \times 10^{-6}$ in $3$ steps and $17$ s.
The error is that of the interpolation at the stencil ends, of order $(h / k)^2 = 1/16$ times the second derivatives, which does not fall with $h$ at a fixed $m$; `feng_jensen2017.md` shows that the paper's best $m$ grows with the refinement for the same reason.
Of the classical presets that converge on T2 it is the sixth most accurate, after `FDMALBR`, `FDHybrid`, `FDMixed`, `FDMonotone` and `FDMeshfree`, and it is one of the three monotone presets that run on the disk of T8, with `FETwoScale` (Finding 12) and `FDMeshfree` (Finding 18).

### Finding 10: `FDMALBR` is the most accurate preset on T2 and the second on T20, and slower than most other classical presets

`FDMALBR` reaches $4.01 \times 10^{-6}$ on T2, ten times below `FDHybrid`'s $4.18 \times 10^{-5}$, in $3$ Newton steps from the monotone root, with $10$ non-convex nodes ($0.0077$%), as many as the monotone, hybrid and filtered schemes.
On T1 it reaches $7.01 \times 10^{-7}$, the error of `FDMixed` to six digits.
On T20 its error, $4.19 \times 10^{-6}$, is the second smallest, above `OlikerPrussnerNewton`'s $1.18 \times 10^{-6}$ (Finding 15) and below every other preset's ($1.59 \times 10^{-5}$ for `FDPoisson`, the next), but Newton stops after $23$ steps with `converged` False, so its cell carries `\*`: $f = 0$ on the disk, and the line search stalls as on the flat test of the reproduction, which has the same shape and whose stalls `ma_lbr.md` (Finding 4) leaves unexplained; $9.0$% of its nodes are non-convex (Finding 3).
Its times, $548$ s, $1141$ s and $3598$ s, were measured on a server shared with other jobs, whose load no log of the run records; on each problem at least $11$ of the other $17$ classical presets took less.
Their MLflow runs (`comparison n=361` in `maesolvers-fdmalbr-<problem>`, at 9ec7827) time each Newton step on `MALBR`, whose `residual` is logged when the step ends, but not the start, whose steps no callback sees.
On T1 the first of the $3$ steps ends $502.6$ s after the run opens, and the other two take $22.6$ s and $24.8$ s, in a run of $554.9$ s; on T2 the first ends at $1101.3$ s, and the other two take $21.9$ s and $19.9$ s, in a run of $1147.6$ s.
So on T1 and T2 the start `FDMonotone`, with the setup and the first step, takes more than nine tenths of the time.
It takes nine to ten times as long as `FDMonotone`'s own rows, $52.3$ s on T1 and $121.6$ s on T2, the same solver with the same parameters on one thread (at a717d42); we put the difference down to the load, which no run records.
The rerun of the 0.4.0 audit at 060e042 gave the same row to every digit in $69.2$ s, against $56.4$ s for `FDMonotone`'s rerun on T1 in the same hour (Release audit (0.4.0)).
The steps on `MALBR` were faster at another time too: on T1 from `Newton`'s Poisson start (commit cefc3be, in MLflow), on other iterates, the steps after the first took $6.3$ s to $8.6$ s each, against $22.6$ s and $24.8$ s here.
On T20 the steps on `MALBR` take most of the time instead: the first ends at $983.0$ s, and the other $22$ take $26$ s to $312$ s each, in a run of $3604.3$ s.
From the Poisson start T1 and T2 took $75.5$ s and $174.0$ s (`Result.info["time"]`), with the same errors to nine digits, but on T20 that run did not finish in an hour (`ma_lbr.md`, Finding 2).

### Finding 11: `DeepRitzSplitting` succeeds on T1 and T8, convex in every seed, at the highest cost of the neural presets but `DirichletKAN` and `CPINN`

The rows are the preset as it ships: its default is the adaptive variant with $S = 30$ cells, resampling every $10$ epochs, the paper's method.
`deep_ritz_splitting.md` reports the variant without resampling apart, as ADR 0008 asks.
`DeepRitzSplitting` meets the threshold in every seed on T1 (median $4.02 \times 10^{-3}$, band $[1.21 \times 10^{-3}, 8.62 \times 10^{-3}]$) and on T8 ($5.34 \times 10^{-4}$), below the penalty MLP's medians ($7.06 \times 10^{-3}$ and $5.04 \times 10^{-3}$) but about $80$ times above `DirichletICNN`'s ($5.14 \times 10^{-5}$ and $6.61 \times 10^{-6}$).
On T2 its median is $9.30 \times 10^{-2}$ and on T20 $9.32 \times 10^{-3}$, no seed below the threshold, as for the other neural presets but `CPINN` on T20 (Finding 4); unlike `DirichletICNN` on T2, every seed runs its whole schedule.
Its network is an input convex network, so it has no non-convex point on any problem.
Every seed runs the same $14729$ steps of the paper's schedule, $25$ iterations and $3500$ epochs (`deep_ritz_splitting.md`), which took $1055$ s to $1939$ s: T1 and T2 ran while the reproduction receipt kept $24$ more trainings on the server, T20 and T8 mostly after it, so the medians, $1861$ s and $1541$ s against $1321$ s and $1154$ s, measure the load more than the problems.
The earlier schedule, $16$ iterations of $200$ epochs ($15484$ steps), gave medians of $4.90 \times 10^{-3}$, $0.137$, $8.39 \times 10^{-3}$ and $5.56 \times 10^{-4}$ on T1, T2, T20 and T8, and the same successes.
The success threshold here is the comparison table's, $1$% of the oscillation in the max error, not the reproduction's $5$% relative Hessian error.

### Finding 12: `FETwoScale` is first order with its default coarse scale

`FETwoScale`, the two-scale method on P1 elements with $\delta = h^{1/2}$, reaches $5.49 \times 10^{-4}$ on T1, $2.84 \times 10^{-3}$ on T2, $3.66 \times 10^{-4}$ on T20 and $6.31 \times 10^{-4}$ on the disk of T8, converging in $6$, $31$, $11$ and $5$ Newton steps.
That is about a thousand times `FDPoisson`'s error on T1 and twenty times on T20, and below it on T2 ($5.41 \times 10^{-3}$) but above every other monotone preset's there, `FDSemiLagrangian`'s $2.25 \times 10^{-3}$ included: the stencil ends lie between the vertices, and the P1 interpolation there costs a consistency error of order $h^2 / \delta^2 = h$, so the method converges at order about $1$, as the paper's Table 1 shows (`two_scale.md`).
On T8 it runs on the meshed disk ($97741$ unknowns), where the other monotone presets there, `FDSemiLagrangian` and `FDMeshfree`, reach $9.0 \times 10^{-6}$ on the grid's nodes and $1.70 \times 10^{-9}$ at the points of its cloud (Finding 18).
Its times, $103$ s to $280$ s, were measured on a server shared with other jobs, at a load its log does not record; most of a solve is `discretize`, which locates the stencil ends of every vertex in the mesh (`two_scale.md`, Cost).
Its non-convex fractions measure a Hessian fit (Finding 3).

### Finding 13: `FEAugmentedLagrangian` is the third most accurate preset on T1, after `SplineElement` and `FEC0IP`, and stops at `max_iter` on T2 and T20

The two finite-element presets of Dean-Glowinski 2006 run on the $n = 361$ mesh of `MixedP1`, whose vertices on the square are the finite-difference grid's nodes, so their errors are taken at the same points.
`FEAugmentedLagrangian` reaches $3.74 \times 10^{-7}$ on T1 in $160$ steps, below `FDNewton`'s and `FDPoisson`'s $5.28 \times 10^{-7}$, the most accurate finite-difference runs, and above only `SplineElement`'s $1.40 \times 10^{-9}$ at $n = 16$ and `FEC0IP`'s $9.96 \times 10^{-8}$ (Finding 17); on T8 it reaches $3.50 \times 10^{-6}$ in $43$ steps.
On T2 and T20 it stops at its $1000$ steps with `converged` False and the measure (93), $\lVert D^2_h u - p \rVert_h$, at $2.59$ and $0.149$ against its tolerance $10^{-6}$, with max errors $8.64 \times 10^{-3}$ and $1.09 \times 10^{-2}$; the paper reports the algorithm divergent on its sphere through the corner, T2 (`dean_glowinski.md`).
`FELeastSquares` stops on the speed of its flow, $\lVert u^{n + 1} - u^n \rVert_h / \tau \le 10^{-6}$, on T1 ($2.70 \times 10^{-6}$, $686$ steps), T8 ($3.01 \times 10^{-6}$, $719$) and T2 ($7.78 \times 10^{-3}$, $1354$), and runs out of its $2000$ steps on T20 ($5.78 \times 10^{-3}$, speed $3.6 \times 10^{-5}$).
Before it stopped on that speed (commit 66f01a3, in MLflow) it stopped on the measure of the augmented Lagrangian, which the splitting meets far from its fixed point: on T8 after $382$ steps with $3.79 \times 10^{-4}$, a hundred times the error it reaches now (`dean_glowinski.md`, Finding 7).
Both are convex at every vertex on T1, T8 and T20, and non-convex at $3$ and $4$ of the $129600$ vertices of T2.
They took $119$ s to $2838$ s, $0.8$ s to $2.8$ s a step with the setup, on one thread of a shared server.

### Finding 14: `FEVanishingMoment` solves the regularised problem, so its error is that of $\varepsilon = h^2$; on T2 its continuation diverges

`FEVanishingMoment` runs at $n = 111$ (Settings) with its default $\varepsilon = h^2 = 8.12 \times 10^{-5}$, through the twelve levels of its continuation, $0.75$ down to $5 \times 10^{-4}$ and then $\varepsilon$; the per-level steps below are the `epsilon` and `update` metrics of its MLflow runs (`comparison n=111` in `maesolvers-fevanishingmoment-<problem>`, at 4a1019c).
On T1 its max error is $2.16 \times 10^{-4}$, $2.67 \varepsilon$, of the size of the regularisation error that the paper's Table 3 measures, $1.9 \varepsilon$ to $2.5 \varepsilon$ at $h = \sqrt{\varepsilon}$ (`feng_neilan.md`); $47$ Newton steps, $3$ or $4$ per level, in $4413$ s.
Its vertex Hessians are convex, but their smallest eigenvalue is $0.080$, against $1.0$ for the exact solution.
On T20 its error is $1.50 \times 10^{-3}$ in $45$ steps ($4603$ s), with $4$ non-convex interior vertices (Finding 3).
On T2 the levels converge down to $\varepsilon = 2.5 \times 10^{-3}$ in $3$ to $5$ steps each, and Newton diverges at $1.25 \times 10^{-3}$: its update grows to $2.71 \times 10^{3}$ by the $20$th step, so the run stops at `max_iter` (`converged` False, `\*`) on an iterate whose error is $1.33 \times 10^{2}$, $83$% of its interior vertices non-convex.
T2's $f$ blows up at the corner $(1, 1)$, which the paper's analysis, for smooth data, does not cover; the preset's Newton step is undamped.
It is the slowest classical or finite-element preset per problem but `FEC0IP` (Finding 17), though at $n = 111$ where most presets run at $n = 361$: each of its Newton steps assembles and factorises a sparse Jacobian in $111109$ unknowns.

### Finding 15: `OlikerPrussnerNewton` is the most accurate preset on T8 and T20, and stops unconverged on T2

`OlikerPrussnerNewton` solves T8 to $2.22 \times 10^{-16}$ in one Newton step ($44$ s, $101780$ unknowns): its solution $(\lvert x \rvert^2 - 1) / 2$ is a multiple of $\lvert x \rvert^2$ plus a constant, on which the masses $f(x_i) \lvert V_i \rvert$ are exact at any nodes, the rim nodes of the disk included.
On T20 it reaches $1.18 \times 10^{-6}$, below `FDMALBR`'s $4.19 \times 10^{-6}$, in $70$ Newton steps from the Poisson start ($1032$ s), and on T1 $6.94 \times 10^{-7}$ in $12$ steps ($342$ s), next to the standard scheme's $5.28 \times 10^{-7}$; neither needed the fallback (MLflow runs `rounds n=361` in `maesolvers-oliker_prussner-T1` and `-T20`, logs `op-info-t1.log` and `op-info-t20.log`).
Its discrete solution is the convex envelope of its values, so the centred Hessian of the other presets does not exist for it, and the non-convex fraction is n/a.
On T2 the line search finds no decrease at the first Newton step from the Poisson start, the fallback takes $142$ runs until every node is strict, and the second round of $100$ Newton steps leaves the max residual at $210$ ($359$ after its first step), so the run stops unconverged after $3503$ s with an error of $6.33 \times 10^{-3}$ (`oliker_prussner.md`, the section on the shared test set; MLflow run `rounds n=361` in `maesolvers-oliker_prussner-T2`).

### Finding 16: `CPINN` is the most accurate neural preset on T1 and T20, and fails on T2

`CPINN` meets the threshold in every seed on T1, with a median max error of $1.66 \times 10^{-6}$ (band $[1.02 \times 10^{-6}, 4.85 \times 10^{-5}]$), $30$ times below `DirichletICNN`'s $5.14 \times 10^{-5}$, and convex on the whole grid in every seed.
On T20 it is the one neural preset that meets the threshold, in every seed, at $9.33 \times 10^{-5}$ ($[6.42 \times 10^{-5}, 3.45 \times 10^{-4}]$), with $8.81$% of the grid non-convex (median), about the share of the classical presets (Finding 3).
On T2 every seed fails: the median is $0.199$ ($[0.111, 0.905]$) and the networks are non-convex on $48$% to $96$% of the grid (median $63.9$%, the largest median of any neural preset on any problem); `FEVanishingMoment` stops on T2 at an iterate non-convex at $83$% of its interior vertices (Finding 14).
On T1 the upper end of the band comes from seeds $2$ and $6$, whose last steps fell soon after a spike of Adam at a fixed learning rate (`c_pinn.md`, Finding 2).
Its runs trained on GPUs (Receipt), so its times measure an A100 shared by ten runs, not one CPU thread; the $13$ runs of the stopped CPU run took $21.5$ to $24.3$ hours each, and their errors agree with the GPU rows of the same seeds within a factor of $0.21$ to $2.71$, with the same failure on T2 (`c_pinn.md`, The comparison table's runs).
On T2 the preset's lift is already non-convex on $28$% of the grid and the Poisson warm-up leaves the network non-convex on $76$% to $97$% of it before the first linearisation (`c_pinn.md`, Finding 4).

### Finding 17: `FEC0IP` is accurate on T1 and T8 and does not converge on T2, T20 and T9

`FEC0IP`, quadratic elements on the $n = 361$ mesh ($522729$ unknowns on the square, $394219$ on the disk), reaches $9.96 \times 10^{-8}$ on T1 in $48$ Newton steps, below every other preset but `SplineElement` ($1.40 \times 10^{-9}$ at $n = 16$), and $1.86 \times 10^{-6}$ on T8 in $34$.
T8's solution is quadratic, so the elements hold it; the error is the polygon's: the data $g = 0$ of the circle are read on the inscribed polygon, and the error falls like $h^2$, from $4.07 \times 10^{-3}$ at $n = 8$ to $1.48 \times 10^{-5}$ at $n = 128$ (`c0ip-t8check.log` and its script in the logs dir, a scratch run of the code of b0bf668).
The row is the default, straight cells; with `curved=True` (#157) the boundary cells follow the circle and the polygon's error goes: on T8 at $h = 1/32$ the $L^2$ error of quadratic elements is $7.57 \times 10^{-8}$ on the curved cells against $1.05 \times 10^{-4}$ on the straight ones (`c0ip.md`, Finding 5).
On T20 it stops after $56$ steps with `converged` False, its last stage at the cap of $20$ steps, with an error of $1.22 \times 10^{-2}$ and a non-convex Hessian at $21$% of the vertices; on T2, whose Hessian is unbounded at the corner $(1, 1)$, it runs all $80$ steps of its four stages, every stage to the cap, `converged` False, with an error of $10.8$ and a non-convex Hessian at $87.5$% of the vertices, a known limit (`docs/methods/c0ip.md`).
On T9 at $n = 16$ it runs all $85$ steps of its five stages, `converged` False, as the reproduction finds on T9 from $n = 8$ on (`c0ip.md`, 3D Table 1), with an error of $12.8$ and a non-convex Hessian at $97.9$% of the interior vertices ($3305$ of $3375$).
Each Newton step factors a new Jacobian with SuperLU: at $n = 361$ a step took $235$ s to $307$ s on one thread of a shared server, so its rows are the slowest of the classical and finite-element presets, $7975$ s on T8 to $22573$ s on T2.
The papers' first iterate would not help: from $\lvert x \rvert^2$ the first stage converges at most on the coarsest meshes (`c0ip.md`, Finding 1).

### Finding 18: `FDMeshfree` is as accurate as `FDMonotone` on T1 and T20, and among the slowest classical presets

`FDMeshfree` on $n = 361$ ($h = 1/361$ and $K = 5$ frames on the unit square, $129600$ unknowns; $h = 2/361$ and $K = 4$ on the disk, $101780$) converges on all four problems, in $13$ Newton steps on T1, $19$ on T2, $51$ on T20 and $9$ on T8.
On T1 its max error is $5.72 \times 10^{-4}$, next to `FDMonotone`'s $4.40 \times 10^{-4}$, the monotone wide-stencil scheme on the grid, and about $1000$ times the standard scheme's $5.28 \times 10^{-7}$; on T20 it is $4.37 \times 10^{-4}$, against `FDMonotone`'s $6.60 \times 10^{-4}$.
On T2 it is $1.09 \times 10^{-3}$, $3.4$ times `FDMonotone`'s $3.26 \times 10^{-4}$ and a fifth of the standard scheme's $5.41 \times 10^{-3}$ under `FDPoisson`.
On T8, whose solution is quadratic, it is $1.70 \times 10^{-9}$ at the points of the cloud and $6.96 \times 10^{-6}$ on the evaluation grid, through the Clough-Tocher interpolant between the points (`max_grid`).
The scheme has no Hessian, so the non-convex fraction is n/a, as for `OlikerPrussnerNewton`.
Every Newton step factors the Jacobian of the wide stencils anew, $2074$ s for the $13$ steps on T1, so its rows on the square take $2074$ s to $3157$ s: the third longest classical run on T1, after `FEC0IP` and `FEVanishingMoment`, the fifth on T2 and the fourth on T20.

### Finding 19: `FETwoScaleFiltered` improves on `FETwoScale` on T1 and T20, not on T2, and stops unconverged on T1

`FETwoScaleFiltered` at $n = 360$, with its defaults, the constants of the paper's smooth example ($\delta_a = h^{1/2}$, $\theta_a = 3.5 h^{2/3}$, $\tau = 6 e^2 h$, $\sigma = 10^{-4}$) and the nonsymmetric filter on T20, where $f$ vanishes, reaches $9.74 \times 10^{-5}$ on T1, $2.84 \times 10^{-3}$ on T2 and $1.58 \times 10^{-4}$ on T20, against `FETwoScale`'s $5.49 \times 10^{-4}$, $2.84 \times 10^{-3}$ and $3.66 \times 10^{-4}$ at $n = 361$ (Finding 12).
On T2 the two agree to three digits, as the filtered scheme's error equals the monotone operator's in the reproduction (`two_scale.md`, Finding 11).
On T1 Newton stops after $85$ steps, when no halved step decreases the max residual, so the cell is marked `\*`; the reproduction finds such stops on T1 from every start (`two_scale.md`, Finding 9), and its error at $n = 360$ lies between the reproduction's at $n = 256$ and $512$.
On T2 it converges in $42$ steps and on T20 in $17$; its runs take $787$ s, $328$ s and $172$ s on one thread of a shared server, against `FETwoScale`'s $175$ s, $280$ s and $183$ s.
Its non-convex fractions, $0.011$%, $1.13$% and $9.15$%, are taken by the Hessian of its quadratic function, averaged at each vertex over the coarse triangles around it, not by a fit to second differences as `FETwoScale`'s are (Finding 3).

## Rerun

```sh
just push
just remote-bg comparison python benchmarks/run_comparison.py \
    --out /jczhang02/maesolvers-data/data/comparison.csv
# when the log ends with "wrote ...":
scp a100server:/jczhang02/maesolvers-data/data/comparison.csv benchmarks/
just comparison-table
```

`--solvers` and `--problems` rerun some pairs and replace only their rows of the CSV given by `--out`; copy the current `comparison.csv` there first.
