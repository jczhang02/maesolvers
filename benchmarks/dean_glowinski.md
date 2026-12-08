# Dean-Glowinski mixed finite elements: published versus ours

`AugmentedLagrangian` and `LeastSquaresSplitting` on `MixedP1(n)`, the iterations of the presets `FEAugmentedLagrangian` and `FELeastSquares`, against Dean and Glowinski, Comput. Methods Appl. Mech. Engrg. 195 (2006) 1344-1386, Tables 1 to 8 and the norms its text prints for the fourth test, read from the journal PDF (`sources.md`, section 13).
Every row runs the paper's settings ($r = 1$, its $\tau$, its number of steps) from the paper's start, $-\Delta_h \psi = \sqrt f$, and most also from the other start.
**Levels (ADR 0002):** exact on Tables 1 and 3; order of magnitude on Table 2, whose error column is $1$% off while its gap column agrees to every printed digit (Finding 2), on Table 4, one last digit off, and on the least-squares Tables 5, 7 and 8, where most values agree to all four printed digits; mismatch on Table 6, the least squares on the smooth sphere, where the paper's gaps are up to $18$ times below ours at small $\tau$ (Finding 5); and on the fourth test, `DG-fourth`, T7 mapped to the unit square, mismatch on the nine norms its text prints, and figure only on the value at the centre, T7's observable $u(0, 0)$, against the peaks of Figs. 11 and 12 (Finding 6).
The fourth test prints no step count, and we compare its norms after $2000$ steps and on the closed inner squares, both chosen because they fit the printed digits; there $7$ of the $9$ norms agree to the printed digits, an eighth is $1.01$ times the printed value and the ninth $0.59$ times, which breaks the orders of its column (Finding 6).
The paper shows the value at the centre only as the peaks of the curves of Figs. 11 and 12, which have no legend; paired with $h$ by their order, ours matches them within $0.05$% after those $2000$ steps and within $0.6$% after any of $1000$ to $10000$, and under any pairing within $1.9$% (Finding 6).
The paper's least-squares numbers are those of non-convex stationary points of the splitting, reached from its start; from the convex start the same splitting reaches errors $50$ to $400$ times smaller (Finding 3), which is why the presets start convex.

## Receipts

- `dean_glowinski.csv`, written by `run_dean_glowinski.py` on a100server at commit e4f660b, clean checkout (`just remote-bg dean-glowinski2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_dean_glowinski.py --processes 20 --out /jczhang02/maesolvers-data/data/feat-dean-glowinski-receipt.csv`), $20$ worker processes with one thread each, in $51$ minutes of wall time on a shared server.
  $87$ solves and $165$ rows: Tables 1 to 4 with the augmented Lagrangian ($24$ solves), the fourth test on `DG-fourth` and T7 at $h = 1/32$, $1/64$, $1/128$, each read after $14$ step counts from $100$ to $10000$ ($6$ solves, $84$ rows), and Tables 5 to 8 with the least squares ($57$ solves).
  Each row holds the paper's error norm (`l2`), the $L^2$ norm of the P1 function's error by quadrature (`l2_quadrature`), the paper's second column (`gap`), the residual $\lVert \det D^2_h \psi - f \rVert_h$, the share of interior vertices where $D^2_h \psi$ is not positive semidefinite (`nonconvex_fraction`), the last step's change $\lVert \psi^{n + 1} - \psi^n \rVert_h$, the max error at the vertices, for the augmented Lagrangian $\lVert \lambda \rVert_h$ (`multiplier`), for the fourth test the gap on $\Omega_1$ and $\Omega_2$ and the value at the centre, the printed values, the seconds and the commit.
  Every solve is an MLflow run named `table=<t> <AL or LS> n=<n> param=<r or tau> start=<start> rule=<rule>` in `maesolvers-dean_glowinski-<problem>`, with one metric step per read.
- `dean_glowinski_checks.csv`, written by `run_dean_glowinski.py --checks` on a100server at commit 203858d, clean checkout (`just remote-bg dean-glowinski-checks env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_dean_glowinski.py --checks --processes 20 --out /jczhang02/maesolvers-data/data/feat-dean-glowinski-checks.csv`), in $10$ minutes: $39$ solves, `DG-fourth` at the three $h$ read after $2000$ steps with the gap on the closed squares $\bar \Omega_1$ and $\bar \Omega_2$ as well (Finding 6), and the least squares on Tables 5, 7 and 8 from both starts until its own stopping rule holds, $\lVert \psi^{n + 1} - \psi^n \rVert_h / \tau \le 10^{-6}$ (`rate`, at most $20000$ steps; every solve stopped on the rule, Finding 3).
  Its MLflow runs are named `check <label>` in the same experiments.
  Between e4f660b and 203858d the library changed in one docstring only.
- A first run at commit 66f01a3 was stopped when $85$ of its $87$ solves had finished; their final metrics (`l2`, `l2_quadrature`, `gap`, `residual`, `nonconvex_fraction`) equal this receipt's in every digit, and the two unfinished runs, the fourth test at $h = 1/128$, are marked `KILLED`.
  That run's CSV compared Table 8 at $h = 1/64$, $\tau = 0.01$ with $0.3399 \times 10^{-2}$, a misreading of the printed $0.3399 \times 10^{-3}$, since corrected in `sources.md`.
- `tests/test_reproduction.py` pins the values at $h = 1/32$ that agree with the printed digits: both columns of Tables 1, 3 and 4, the gap of Table 2, the $78$ and $117$ steps of (93) on Tables 2 and 3, both columns of Table 5 at $\tau = 0.01$, and the errors of Table 7 at $\tau = 0.025$ and Table 8 at $\tau = 0.02$.

The tables below are columns of the CSVs, with the ratios ours over published.

## Conventions

- Grid: the paper's $h$ is "the length of the edges adjacent to the right angles" of its Fig. 2, so its triangulation is `MixedP1(n)` on the unit square with $h = 1/n$, the convention of ADR 0001, here stated by the paper.
- Norms: the paper's $\lVert \cdot \rVert_{0, \Omega}$ is the lumped norm (68)-(70) over the interior vertices, with weights $A_k / 3 = h^2$ and the Frobenius norm for matrices (`sources.md`); `l2` and `gap` are this norm.
  The $L^2$ norm of the P1 function's error, `l2_quadrature`, is $4$ to $26$ times larger on Tables 1 to 4: between the vertices the interpolation error dominates.
- Sign: the paper starts from $-\Delta_h \psi = \sqrt f$ on every test.
  On T1, T3 and T33, whose solutions are convex, that is `start="concave"`; its sphere $\sqrt{R^2 - \lvert x \rvert^2}$ and its fourth test have concave solutions, and $u \to -u$ maps them and every iterate onto the convex T32 (or the sphere with $R = \sqrt 2 + 0.1$, a problem of the runner) and `DG-fourth` from `start="convex"`, with the same norms.
- Steps: a `fixed` row runs the printed number of steps with `tol=0`; a `tol` row stops on (93), $\lVert D^2_h \psi - p \rVert_h \le 10^{-6}$, as Remark 6.1 does at $h = 1/32$ (at most $1000$ steps); a `gap` row stops the least squares at the first $\lVert D^2_h \psi^{n + 1} - p^{n + 1/2} \rVert_h \le 10^{-3}$ (at most $1000$, Finding 4).
- Solvers: the linear steps are factorised by SuperLU, where the paper uses conjugate gradients preconditioned by fast Poisson solvers (Remark 6.2); the projection (73) is `monge_ampere_projection`; the local step (132) is Newton's method from $p^n$ with a halving line search.

## Tables 1 to 4, augmented Lagrangian: exact on Tables 1 and 3, order of magnitude on Tables 2 and 4

"(paper's)" marks the paper's start; the paper prints two digits in Table 1 and three in the others.

Table 1, T1, $100$ steps: exact from the paper's start.

| $h$ | start | steps | error | published | ratio | gap | published | ratio |
|---|---|---|---|---|---|---|---|---|
| $1/32$ | concave (paper's) | $100$ | $2.6273 \times 10^{-5}$ | $2.6 \times 10^{-5}$ | $1.0105$ | $2.8109 \times 10^{-5}$ | $2.8 \times 10^{-5}$ | $1.0039$ |
| $1/32$ | convex | $100$ | $2.6280 \times 10^{-5}$ | $2.6 \times 10^{-5}$ | $1.0108$ | $3.0009 \times 10^{-5}$ | $2.8 \times 10^{-5}$ | $1.0717$ |
| $1/64$ | concave (paper's) | $100$ | $6.6758 \times 10^{-6}$ | $6.7 \times 10^{-6}$ | $0.9964$ | $4.0926 \times 10^{-5}$ | $4.1 \times 10^{-5}$ | $0.9982$ |
| $1/64$ | convex | $100$ | $6.6890 \times 10^{-6}$ | $6.7 \times 10^{-6}$ | $0.9984$ | $4.3765 \times 10^{-5}$ | $4.1 \times 10^{-5}$ | $1.0674$ |
| $1/128$ | concave (paper's) | $100$ | $1.8072 \times 10^{-6}$ | $1.8 \times 10^{-6}$ | $1.0040$ | $4.7838 \times 10^{-5}$ | $4.8 \times 10^{-5}$ | $0.9966$ |
| $1/128$ | convex | $100$ | $1.8276 \times 10^{-6}$ | $1.8 \times 10^{-6}$ | $1.0153$ | $5.1275 \times 10^{-5}$ | $4.8 \times 10^{-5}$ | $1.0682$ |

Table 2, T32 ($R = 2$), $78$ steps: the gaps agree to every printed digit, the errors within $1.0$%.

| $h$ | rule | steps | error | published | ratio | gap | published | ratio |
|---|---|---|---|---|---|---|---|---|
| $1/32$ | fixed | $78$ | $4.4946 \times 10^{-6}$ | $4.45 \times 10^{-6}$ | $1.0100$ | $9.4764 \times 10^{-7}$ | $9.48 \times 10^{-7}$ | $0.9996$ |
| $1/32$ | tol | $78$ | $4.4946 \times 10^{-6}$ | $4.45 \times 10^{-6}$ | $1.0100$ | $9.4764 \times 10^{-7}$ | $9.48 \times 10^{-7}$ | $0.9996$ |
| $1/64$ | fixed | $78$ | $1.1338 \times 10^{-6}$ | $1.14 \times 10^{-6}$ | $0.9946$ | $1.3535 \times 10^{-6}$ | $1.35 \times 10^{-6}$ | $1.0026$ |
| $1/64$ | tol | $81$ | $1.1302 \times 10^{-6}$ | $1.14 \times 10^{-6}$ | $0.9914$ | $9.2082 \times 10^{-7}$ | $1.35 \times 10^{-6}$ | $0.6821$ |
| $1/128$ | fixed | $78$ | $2.9441 \times 10^{-7}$ | $2.97 \times 10^{-7}$ | $0.9913$ | $1.5792 \times 10^{-6}$ | $1.58 \times 10^{-6}$ | $0.9995$ |
| $1/128$ | tol | $82$ | $2.8846 \times 10^{-7}$ | $2.97 \times 10^{-7}$ | $0.9713$ | $9.5150 \times 10^{-7}$ | $1.58 \times 10^{-6}$ | $0.6022$ |

Table 3, the sphere with $R = \sqrt 2 + 0.1$, $117$ steps: exact.

| $h$ | rule | steps | error | published | ratio | gap | published | ratio |
|---|---|---|---|---|---|---|---|---|
| $1/32$ | fixed | $117$ | $2.2034 \times 10^{-5}$ | $2.20 \times 10^{-5}$ | $1.0015$ | $9.6826 \times 10^{-7}$ | $9.68 \times 10^{-7}$ | $1.0003$ |
| $1/32$ | tol | $117$ | $2.2034 \times 10^{-5}$ | $2.20 \times 10^{-5}$ | $1.0015$ | $9.6826 \times 10^{-7}$ | $9.68 \times 10^{-7}$ | $1.0003$ |
| $1/64$ | fixed | $117$ | $5.5056 \times 10^{-6}$ | $5.51 \times 10^{-6}$ | $0.9992$ | $1.5373 \times 10^{-6}$ | $1.54 \times 10^{-6}$ | $0.9983$ |
| $1/64$ | tol | $123$ | $5.5068 \times 10^{-6}$ | $5.51 \times 10^{-6}$ | $0.9994$ | $9.3104 \times 10^{-7}$ | $1.54 \times 10^{-6}$ | $0.6046$ |
| $1/128$ | fixed | $117$ | $1.3729 \times 10^{-6}$ | $1.37 \times 10^{-6}$ | $1.0021$ | $2.0420 \times 10^{-6}$ | $2.04 \times 10^{-6}$ | $1.0010$ |
| $1/128$ | tol | $127$ | $1.3744 \times 10^{-6}$ | $1.37 \times 10^{-6}$ | $1.0032$ | $9.6240 \times 10^{-7}$ | $2.04 \times 10^{-6}$ | $0.4718$ |

Table 4, T3, $160$ steps: every value from the paper's start agrees to the printed digits but the error at $h = 1/128$, $3.93$ against $3.94$.

| $h$ | start | steps | error | published | ratio | gap | published | ratio |
|---|---|---|---|---|---|---|---|---|
| $1/32$ | concave (paper's) | $160$ | $5.5608 \times 10^{-5}$ | $5.56 \times 10^{-5}$ | $1.0001$ | $9.9067 \times 10^{-7}$ | $9.91 \times 10^{-7}$ | $0.9997$ |
| $1/32$ | convex | $160$ | $5.5608 \times 10^{-5}$ | $5.56 \times 10^{-5}$ | $1.0001$ | $1.0529 \times 10^{-6}$ | $9.91 \times 10^{-7}$ | $1.0625$ |
| $1/64$ | concave (paper's) | $160$ | $1.4979 \times 10^{-5}$ | $1.50 \times 10^{-5}$ | $0.9986$ | $1.6035 \times 10^{-6}$ | $1.60 \times 10^{-6}$ | $1.0022$ |
| $1/64$ | convex | $160$ | $1.4979 \times 10^{-5}$ | $1.50 \times 10^{-5}$ | $0.9986$ | $1.7019 \times 10^{-6}$ | $1.60 \times 10^{-6}$ | $1.0637$ |
| $1/128$ | concave (paper's) | $160$ | $3.9347 \times 10^{-6}$ | $3.94 \times 10^{-6}$ | $0.9986$ | $2.0247 \times 10^{-6}$ | $2.02 \times 10^{-6}$ | $1.0023$ |
| $1/128$ | convex | $160$ | $3.9350 \times 10^{-6}$ | $3.94 \times 10^{-6}$ | $0.9987$ | $2.1482 \times 10^{-6}$ | $2.02 \times 10^{-6}$ | $1.0635$ |

The orders between successive $h$ differ from the paper's by at most $0.022$ in either column on all four tables, from the paper's start at the printed steps.
The `tol` rows follow Remark 6.1: (93) stops at the printed $78$ and $117$ steps at $h = 1/32$, and later at $1/64$ and $1/128$, where the paper ran the same $78$ and $117$ steps and printed gaps above $10^{-6}$.

## Tables 5 to 8, least squares: order of magnitude on Tables 5, 7 and 8, mismatch on Table 6

From the paper's start at the printed steps; the last columns are the convex start at the same steps.

Table 5, T1:

| $h$ | $\tau$ | steps | error | published | ratio | gap | published | ratio | non-convex | error, convex start | non-convex |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/32$ | $0.01$ | $286$ | $5.7037 \times 10^{-3}$ | $5.704 \times 10^{-3}$ | $1.000$ | $1.2168 \times 10^{-3}$ | $1.217 \times 10^{-3}$ | $1.000$ | $5.2$% | $1.253 \times 10^{-4}$ | $0$ |
| $1/32$ | $0.005$ | $540$ | $2.7040 \times 10^{-3}$ | $2.705 \times 10^{-3}$ | $1.000$ | $2.6086 \times 10^{-3}$ | $2.553 \times 10^{-3}$ | $1.022$ | $3.3$% | $1.516 \times 10^{-4}$ | $0$ |
| $1/32$ | $0.0025$ | $1373$ | $3.1105 \times 10^{-3}$ | $3.110 \times 10^{-3}$ | $1.000$ | $1.9186 \times 10^{-4}$ | $1.917 \times 10^{-4}$ | $1.001$ | $3.4$% | $6.181 \times 10^{-5}$ | $0$ |
| $1/64$ | $0.01$ | $357$ | $2.7204 \times 10^{-3}$ | $2.720 \times 10^{-3}$ | $1.000$ | $1.1962 \times 10^{-3}$ | $1.212 \times 10^{-3}$ | $0.987$ | $2.7$% | $4.872 \times 10^{-5}$ | $0$ |
| $1/64$ | $0.005$ | $983$ | $7.7794 \times 10^{-4}$ | $7.775 \times 10^{-4}$ | $1.001$ | $1.1142 \times 10^{-4}$ | $1.059 \times 10^{-4}$ | $1.052$ | $1.3$% | $1.149 \times 10^{-5}$ | $0$ |
| $1/64$ | $0.0025$ | $1272$ | $6.0942 \times 10^{-4}$ | $6.096 \times 10^{-4}$ | $1.000$ | $1.0100 \times 10^{-4}$ | $9.992 \times 10^{-5}$ | $1.011$ | $1.0$% | $7.869 \times 10^{-5}$ | $0$ |

Table 7, T3, with the `gap` rule (Finding 4):

| $h$ | $\tau$ | rule | steps | published steps | error | published | ratio | gap | published | ratio | non-convex | error, convex start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/32$ | $0.05$ | fixed | $291$ | $291$ | $8.9558 \times 10^{-3}$ | $8.956 \times 10^{-3}$ | $1.000$ | $1.0047 \times 10^{-3}$ | $9.965 \times 10^{-4}$ | $1.008$ | $8.5$% | $5.573 \times 10^{-5}$ |
| $1/32$ | $0.05$ | gap | $292$ | $291$ | $8.9559 \times 10^{-3}$ | $8.956 \times 10^{-3}$ | $1.000$ | $9.8826 \times 10^{-4}$ | $9.965 \times 10^{-4}$ | $0.992$ | $8.5$% | -- |
| $1/32$ | $0.025$ | fixed | $306$ | $306$ | $4.8620 \times 10^{-3}$ | $4.862 \times 10^{-3}$ | $1.000$ | $9.9637 \times 10^{-4}$ | $9.970 \times 10^{-4}$ | $0.999$ | $5.5$% | $6.391 \times 10^{-5}$ |
| $1/32$ | $0.025$ | gap | $306$ | $306$ | $4.8620 \times 10^{-3}$ | $4.862 \times 10^{-3}$ | $1.000$ | $9.9637 \times 10^{-4}$ | $9.970 \times 10^{-4}$ | $0.999$ | $5.5$% | -- |
| $1/32$ | $0.0125$ | fixed | $570$ | $570$ | $3.0634 \times 10^{-3}$ | $3.064 \times 10^{-3}$ | $1.000$ | $9.9444 \times 10^{-4}$ | $9.957 \times 10^{-4}$ | $0.999$ | $3.9$% | $6.690 \times 10^{-5}$ |
| $1/32$ | $0.0125$ | gap | $569$ | $570$ | $3.0635 \times 10^{-3}$ | $3.064 \times 10^{-3}$ | $1.000$ | $9.9916 \times 10^{-4}$ | $9.957 \times 10^{-4}$ | $1.003$ | $3.9$% | -- |
| $1/64$ | $0.05$ | fixed | $1000$ | $1000$ | $6.0483 \times 10^{-3}$ | $6.048 \times 10^{-3}$ | $1.000$ | $2.0937 \times 10^{-3}$ | $2.093 \times 10^{-3}$ | $1.000$ | $5.0$% | $1.498 \times 10^{-5}$ |
| $1/64$ | $0.05$ | gap | $1000$ | $1000$ | $6.0483 \times 10^{-3}$ | $6.048 \times 10^{-3}$ | $1.000$ | $2.0937 \times 10^{-3}$ | $2.093 \times 10^{-3}$ | $1.000$ | $5.0$% | -- |
| $1/64$ | $0.025$ | fixed | $470$ | $470$ | $2.7096 \times 10^{-3}$ | $2.710 \times 10^{-3}$ | $1.000$ | $9.9065 \times 10^{-4}$ | $9.939 \times 10^{-4}$ | $0.997$ | $2.6$% | $1.555 \times 10^{-5}$ |
| $1/64$ | $0.025$ | gap | $470$ | $470$ | $2.7096 \times 10^{-3}$ | $2.710 \times 10^{-3}$ | $1.000$ | $9.9065 \times 10^{-4}$ | $9.939 \times 10^{-4}$ | $0.997$ | $2.6$% | -- |
| $1/64$ | $0.0125$ | fixed | $350$ | $350$ | $1.3990 \times 10^{-3}$ | $1.363 \times 10^{-3}$ | $1.026$ | $1.0510 \times 10^{-3}$ | $9.981 \times 10^{-4}$ | $1.053$ | $1.6$% | $2.317 \times 10^{-4}$ |
| $1/64$ | $0.0125$ | gap | $359$ | $350$ | $1.3655 \times 10^{-3}$ | $1.363 \times 10^{-3}$ | $1.002$ | $9.9502 \times 10^{-4}$ | $9.981 \times 10^{-4}$ | $0.997$ | $1.6$% | -- |

Table 8, T33:

| $h$ | $\tau$ | steps | error | published | ratio | gap | published | ratio | non-convex | error, convex start | non-convex |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $1/32$ | $0.02$ | $265$ | $3.9907 \times 10^{-3}$ | $3.991 \times 10^{-3}$ | $1.000$ | $1.8621 \times 10^{-3}$ | $1.857 \times 10^{-3}$ | $1.003$ | $5.6$% | $2.326 \times 10^{-5}$ | $0$ |
| $1/32$ | $0.01$ | $368$ | $2.5268 \times 10^{-3}$ | $2.527 \times 10^{-3}$ | $1.000$ | $3.0416 \times 10^{-3}$ | $3.035 \times 10^{-3}$ | $1.002$ | $3.9$% | $4.271 \times 10^{-5}$ | $0$ |
| $1/32$ | $0.005$ | $821$ | $2.0614 \times 10^{-3}$ | $2.062 \times 10^{-3}$ | $1.000$ | $6.4482 \times 10^{-4}$ | $6.453 \times 10^{-4}$ | $0.999$ | $3.4$% | $2.978 \times 10^{-5}$ | $0$ |
| $1/64$ | $0.02$ | $337$ | $1.7194 \times 10^{-3}$ | $1.720 \times 10^{-3}$ | $1.000$ | $2.8285 \times 10^{-3}$ | $2.840 \times 10^{-3}$ | $0.996$ | $2.6$% | $5.828 \times 10^{-6}$ | $0$ |
| $1/64$ | $0.01$ | $477$ | $5.7753 \times 10^{-4}$ | $5.778 \times 10^{-4}$ | $1.000$ | $3.4162 \times 10^{-4}$ | $3.399 \times 10^{-4}$ | $1.005$ | $1.3$% | $9.424 \times 10^{-6}$ | $0$ |
| $1/64$ | $0.005$ | $1096$ | $3.4494 \times 10^{-4}$ | $3.455 \times 10^{-4}$ | $0.998$ | $9.5435 \times 10^{-5}$ | $8.880 \times 10^{-5}$ | $1.075$ | $1.0$% | $6.554 \times 10^{-6}$ | $0$ |

On Tables 5, 7 and 8 the errors at the printed steps are within $0.2$% of the printed values but at $h = 1/64$, $\tau = 0.0125$ of Table 7 ($2.6$%, $0.2$% under the `gap` rule), and the gaps within $7.5$%; the orders between $h = 1/32$ and $1/64$ at fixed $\tau$ differ from the paper's by at most $0.04$ in the error and $0.11$ in the gap.

Table 6, T32 ($R = 2$), from the paper's start (`start="convex"`):

| $h$ | $\tau$ | steps | error | published | ratio | gap | published | ratio | residual |
|---|---|---|---|---|---|---|---|---|---|
| $1/32$ | $0.5$ | $76$ | $4.9241 \times 10^{-6}$ | $5.556 \times 10^{-6}$ | $0.886$ | $1.8341 \times 10^{-6}$ | $1.535 \times 10^{-7}$ | $11.948$ | $8.11 \times 10^{-6}$ |
| $1/32$ | $1$ | $54$ | $4.5368 \times 10^{-6}$ | $4.993 \times 10^{-6}$ | $0.909$ | $3.5732 \times 10^{-7}$ | $6.684 \times 10^{-8}$ | $5.346$ | $8.64 \times 10^{-7}$ |
| $1/32$ | $2$ | $41$ | $4.4954 \times 10^{-6}$ | $4.735 \times 10^{-6}$ | $0.949$ | $1.0956 \times 10^{-7}$ | $5.820 \times 10^{-8}$ | $1.882$ | $1.58 \times 10^{-7}$ |
| $1/32$ | $4$ | $36$ | $4.4900 \times 10^{-6}$ | $4.531 \times 10^{-6}$ | $0.991$ | $4.3002 \times 10^{-8}$ | $5.174 \times 10^{-8}$ | $0.831$ | $4.80 \times 10^{-8}$ |
| $1/32$ | $16$ | $34$ | $4.4896 \times 10^{-6}$ | $4.472 \times 10^{-6}$ | $1.004$ | $7.6584 \times 10^{-9}$ | $6.276 \times 10^{-9}$ | $1.220$ | $6.87 \times 10^{-9}$ |
| $1/64$ | $0.5$ | $82$ | $1.4244 \times 10^{-6}$ | $2.243 \times 10^{-6}$ | $0.635$ | $1.3063 \times 10^{-6}$ | $7.264 \times 10^{-8}$ | $17.983$ | $5.69 \times 10^{-6}$ |
| $1/64$ | $1$ | $59$ | $1.1511 \times 10^{-6}$ | $1.649 \times 10^{-6}$ | $0.698$ | $2.1835 \times 10^{-7}$ | $3.679 \times 10^{-8}$ | $5.935$ | $5.18 \times 10^{-7}$ |
| $1/64$ | $2$ | $44$ | $1.1290 \times 10^{-6}$ | $1.379 \times 10^{-6}$ | $0.819$ | $9.7703 \times 10^{-8}$ | $4.430 \times 10^{-8}$ | $2.205$ | $1.42 \times 10^{-7}$ |
| $1/64$ | $4$ | $42$ | $1.1245 \times 10^{-6}$ | $1.185 \times 10^{-6}$ | $0.949$ | $1.3077 \times 10^{-8}$ | $1.099 \times 10^{-8}$ | $1.190$ | $1.53 \times 10^{-8}$ |
| $1/64$ | $16$ | $39$ | $1.1243 \times 10^{-6}$ | $1.109 \times 10^{-6}$ | $1.014$ | $5.8716 \times 10^{-9}$ | $9.690 \times 10^{-9}$ | $0.606$ | $5.59 \times 10^{-9}$ |
| $1/128$ | $0.5$ | $90$ | $4.3987 \times 10^{-7}$ | $1.420 \times 10^{-6}$ | $0.310$ | $6.6629 \times 10^{-7}$ | $5.980 \times 10^{-8}$ | $11.142$ | $2.90 \times 10^{-6}$ |
| $1/128$ | $1$ | $51$ | $4.9821 \times 10^{-7}$ | $8.171 \times 10^{-7}$ | $0.610$ | $1.5612 \times 10^{-6}$ | $7.564 \times 10^{-7}$ | $2.064$ | $3.66 \times 10^{-6}$ |
| $1/128$ | $2$ | $52$ | $2.9153 \times 10^{-7}$ | $5.404 \times 10^{-7}$ | $0.539$ | $8.6869 \times 10^{-8}$ | $1.580 \times 10^{-8}$ | $5.498$ | $1.27 \times 10^{-7}$ |
| $1/128$ | $4$ | $49$ | $2.8894 \times 10^{-7}$ | $3.582 \times 10^{-7}$ | $0.807$ | $8.2416 \times 10^{-8}$ | $1.506 \times 10^{-8}$ | $5.473$ | $9.44 \times 10^{-8}$ |
| $1/128$ | $16$ | $41$ | $2.8738 \times 10^{-7}$ | $2.664 \times 10^{-7}$ | $1.079$ | $8.2343 \times 10^{-8}$ | $8.856 \times 10^{-9}$ | $9.298$ | $7.60 \times 10^{-8}$ |

## The fourth test

$\det D^2 u = 1$ on the unit square with $u = 0$ on its boundary (`DG-fourth`) has no classical solution, and the paper prints, for each $h$, the gap of the augmented Lagrangian on $\Omega$, $\Omega_1 = (1/8, 7/8)^2$ and $\Omega_2 = (1/4, 3/4)^2$, with no step count.
T7 is the same problem on $[-1, 1]^2$ with $g = 1$, $u_{T7}(y) = 1 + 4 u(\frac{y + 1}{2})$; its rows equal `DG-fourth`'s to five digits in every norm (halved for the side of $2$) and in the value at the centre up to $4000$ steps, and drift apart after that only at $h = 1/128$, where the iteration grows (Finding 6), by $3.4$% in the gap on $\Omega_2$ at $10000$ steps.
The table shows `DG-fourth`; T7's `u_origin` is $1 + 4$ times its centre value.

| $h$ | steps | gap on $\Omega$ | on $\Omega_1$ | on $\Omega_2$ | multiplier | change | centre | non-convex |
|---|---|---|---|---|---|---|---|---|
| $1/32$ | $1000$ | $2.889 \times 10^{-2}$ | $5.131 \times 10^{-4}$ | $5.446 \times 10^{-5}$ | $60.6$ | $1.11 \times 10^{-6}$ | $-0.1800$ | $0$ |
| $1/32$ | $2000$ | $1.786 \times 10^{-2}$ | $1.271 \times 10^{-4}$ | $3.428 \times 10^{-5}$ | $80.5$ | $3.66 \times 10^{-7}$ | $-0.1805$ | $0$ |
| $1/32$ | $4000$ | $1.000 \times 10^{-2}$ | $4.586 \times 10^{-5}$ | $1.472 \times 10^{-5}$ | $104.0$ | $1.18 \times 10^{-7}$ | $-0.1808$ | $0$ |
| $1/32$ | $10000$ | $3.041 \times 10^{-3}$ | $1.194 \times 10^{-5}$ | $4.214 \times 10^{-6}$ | $134.7$ | $2.59 \times 10^{-8}$ | $-0.1811$ | $0$ |
| $1/64$ | $1000$ | $4.587 \times 10^{-2}$ | $7.014 \times 10^{-4}$ | $6.759 \times 10^{-5}$ | $81.6$ | $1.42 \times 10^{-6}$ | $-0.1815$ | $2.77$% |
| $1/64$ | $2000$ | $3.258 \times 10^{-2}$ | $2.482 \times 10^{-4}$ | $2.270 \times 10^{-5}$ | $116.5$ | $4.97 \times 10^{-7}$ | $-0.1822$ | $2.02$% |
| $1/64$ | $4000$ | $2.270 \times 10^{-2}$ | $7.414 \times 10^{-5}$ | $1.065 \times 10^{-5}$ | $166.1$ | $1.78 \times 10^{-7}$ | $-0.1826$ | $0$ |
| $1/64$ | $10000$ | $1.351 \times 10^{-2}$ | $1.926 \times 10^{-5}$ | $4.712 \times 10^{-6}$ | $260.8$ | $4.47 \times 10^{-8}$ | $-0.1830$ | $0$ |
| $1/128$ | $1000$ | $5.637 \times 10^{-2}$ | $1.226 \times 10^{-3}$ | $1.317 \times 10^{-4}$ | $95.4$ | $1.64 \times 10^{-6}$ | $-0.1821$ | $4.49$% |
| $1/128$ | $2000$ | $4.194 \times 10^{-2}$ | $4.071 \times 10^{-4}$ | $4.495 \times 10^{-5}$ | $139.5$ | $5.62 \times 10^{-7}$ | $-0.1829$ | $3.56$% |
| $1/128$ | $4000$ | $3.085 \times 10^{-2}$ | $1.338 \times 10^{-4}$ | $1.465 \times 10^{-5}$ | $205.9$ | $2.10 \times 10^{-7}$ | $-0.1834$ | $2.65$% |
| $1/128$ | $5000$ | $5.469 \times 10^{-2}$ | $8.875 \times 10^{-5}$ | $1.107 \times 10^{-5}$ | $233.4$ | $6.65 \times 10^{-7}$ | $-0.1835$ | $2.48$% |
| $1/128$ | $10000$ | $7.470 \times 10^{-2}$ | $5.926 \times 10^{-5}$ | $6.517 \times 10^{-6}$ | $343.3$ | $1.22 \times 10^{-6}$ | $-0.1839$ | $1.55$% |

The gaps on $\Omega_1$ and $\Omega_2$ here are over the open squares; the CSV has every read from $100$ steps on.

## Finding 1: the gap column identifies the paper's start

On T1 and T3 the two starts reach the same error to two or more digits after $100$ and $160$ steps, but the gap from the convex start is $6$% to $7$% above the printed one at every $h$, and from the paper's concave start it agrees with every printed digit (Tables 1 and 4).
The augmented Lagrangian projects every step's target onto the positive semidefinite matrices with $\det p = f$, so from the concave start too it ends at the convex solution, convex at every vertex, and only the digits of the gap tell the starts apart.

## Finding 2: Table 2's errors are $1$% off while its gaps agree

On the sphere with $R = 2$ the gap agrees with all three printed digits at every $h$ after the printed $78$ steps, and (93) stops at $78$ steps at $h = 1/32$, as Remark 6.1 says, yet the errors are $1.0100$, $0.9946$ and $0.9913$ times the printed ones.
The same code agrees with every printed error on the sphere with $R = \sqrt 2 + 0.1$ (Table 3) and on T1 (Table 1), and with all but one last digit on T3 (Table 4), so neither the norm nor the grid explains it; the ratio crosses $1$ as $h$ falls, so it is no constant factor either.
We have no explanation; the orders, $1.987$ and $1.945$ against the paper's $1.965$ and $1.940$, agree.

## Finding 3: the least-squares tables are non-convex stationary points of the paper's start

From the paper's start on the convex T1, T3 and T33, $D^2_h \psi$ is not positive semidefinite at $1.0$% to $8.5$% of the interior vertices at the printed steps, and nothing in the splitting brings it back: the local step (132) and the projection (134) have no convexity constraint.
Run on to its own stopping rule (`dean_glowinski_checks.csv`), the speed $\lVert \psi^{n + 1} - \psi^n \rVert_h / \tau$ falls below $10^{-6}$ in $441$ to $3486$ steps, the non-convex share moves by at most $0.1$ percentage point, and the error stays within $4$% of its value at the printed steps but in two rows: $-16$% for Table 7 at $h = 1/64$, $\tau = 0.0125$ ($1.172 \times 10^{-3}$) and $-8$% for Table 5 at $h = 1/64$, $\tau = 0.0025$ ($5.603 \times 10^{-4}$).
The residual there is $4.5 \times 10^{-4}$ to $0.16$: these are stationary points of the flow that do not solve the discrete equation.
From the convex start the same splitting stays convex, stops on the same rule in $227$ to $2624$ steps, and reaches $2.24 \times 10^{-5}$ to $5.64 \times 10^{-5}$ at $h = 1/32$ and $6.04 \times 10^{-6}$ to $1.58 \times 10^{-5}$ at $h = 1/64$, within $0.4$% for every $\tau$ of a table: $54$ to $394$ times below the concave start's stationary points, and close to the augmented Lagrangian's (Table 1: $2.63 \times 10^{-5}$ and $6.68 \times 10^{-6}$ on T1).

| table | $h$ | $\tau$ | steps, paper's start | error | non-convex | residual | steps, convex start | error |
|---|---|---|---|---|---|---|---|---|
| 5 | $1/32$ | $0.01$ | $1027$ | $5.701 \times 10^{-3}$ | $5.2$% | $8.55 \times 10^{-4}$ | $639$ | $2.653 \times 10^{-5}$ |
| 5 | $1/32$ | $0.005$ | $1765$ | $2.775 \times 10^{-3}$ | $3.3$% | $9.28 \times 10^{-4}$ | $1269$ | $2.654 \times 10^{-5}$ |
| 5 | $1/32$ | $0.0025$ | $3486$ | $3.108 \times 10^{-3}$ | $3.4$% | $9.12 \times 10^{-4}$ | $2530$ | $2.654 \times 10^{-5}$ |
| 5 | $1/64$ | $0.01$ | $874$ | $2.721 \times 10^{-3}$ | $2.7$% | $3.93 \times 10^{-3}$ | $662$ | $6.909 \times 10^{-6}$ |
| 5 | $1/64$ | $0.005$ | $1560$ | $7.765 \times 10^{-4}$ | $1.3$% | $2.53 \times 10^{-3}$ | $1316$ | $6.904 \times 10^{-6}$ |
| 5 | $1/64$ | $0.0025$ | $3431$ | $5.603 \times 10^{-4}$ | $1.0$% | $1.83 \times 10^{-3}$ | $2624$ | $6.894 \times 10^{-6}$ |
| 7 | $1/32$ | $0.05$ | $441$ | $8.966 \times 10^{-3}$ | $8.5$% | $9.40 \times 10^{-4}$ | $227$ | $5.641 \times 10^{-5}$ |
| 7 | $1/32$ | $0.025$ | $555$ | $4.868 \times 10^{-3}$ | $5.5$% | $1.19 \times 10^{-3}$ | $437$ | $5.638 \times 10^{-5}$ |
| 7 | $1/32$ | $0.0125$ | $1183$ | $3.065 \times 10^{-3}$ | $3.9$% | $1.18 \times 10^{-3}$ | $858$ | $5.636 \times 10^{-5}$ |
| 7 | $1/64$ | $0.05$ | $856$ | $6.045 \times 10^{-3}$ | $5.0$% | $1.63 \times 10^{-1}$ | $233$ | $1.583 \times 10^{-5}$ |
| 7 | $1/64$ | $0.025$ | $728$ | $2.694 \times 10^{-3}$ | $2.6$% | $1.83 \times 10^{-3}$ | $449$ | $1.579 \times 10^{-5}$ |
| 7 | $1/64$ | $0.0125$ | $1354$ | $1.172 \times 10^{-3}$ | $1.5$% | $4.66 \times 10^{-3}$ | $880$ | $1.578 \times 10^{-5}$ |
| 8 | $1/32$ | $0.02$ | $526$ | $3.997 \times 10^{-3}$ | $5.6$% | $5.64 \times 10^{-4}$ | $301$ | $2.241 \times 10^{-5}$ |
| 8 | $1/32$ | $0.01$ | $979$ | $2.621 \times 10^{-3}$ | $3.9$% | $4.48 \times 10^{-4}$ | $587$ | $2.241 \times 10^{-5}$ |
| 8 | $1/32$ | $0.005$ | $1738$ | $2.057 \times 10^{-3}$ | $3.4$% | $7.31 \times 10^{-4}$ | $1159$ | $2.240 \times 10^{-5}$ |
| 8 | $1/64$ | $0.02$ | $676$ | $1.698 \times 10^{-3}$ | $2.6$% | $1.51 \times 10^{-3}$ | $310$ | $6.061 \times 10^{-6}$ |
| 8 | $1/64$ | $0.01$ | $815$ | $5.765 \times 10^{-4}$ | $1.3$% | $7.96 \times 10^{-4}$ | $605$ | $6.046 \times 10^{-6}$ |
| 8 | $1/64$ | $0.005$ | $1537$ | $3.421 \times 10^{-4}$ | $1.0$% | $8.89 \times 10^{-4}$ | $1194$ | $6.040 \times 10^{-6}$ |

So the presets start convex (`start="convex"`, not the paper's), and `FELeastSquares` stops on this speed.

## Finding 4: Table 7 stops where the gap falls below $10^{-3}$

Five of Table 7's six printed gaps lie between $0.9939 \times 10^{-3}$ and $0.9981 \times 10^{-3}$, and the sixth, $2.093 \times 10^{-3}$, is at $1000$ steps.
Stopping at the first gap at most $10^{-3}$ (rule `gap`, at most $1000$ steps) gives the printed step count at three settings, one step off at two ($292$ for $291$, where our gap at $291$ steps is $1.0047 \times 10^{-3}$, and $569$ for $570$), and $359$ for $350$ at $h = 1/64$, $\tau = 0.0125$, whose error there, $1.3655 \times 10^{-3}$, is closer to the printed $1.363 \times 10^{-3}$ than at the printed $350$ steps ($1.3990 \times 10^{-3}$).
Tables 5 and 8 follow no such rule: their gaps range from $8.9 \times 10^{-5}$ to $3.0 \times 10^{-3}$, and we found none that gives their step counts.

## Finding 5: Table 6 is a mismatch at small $\tau$

On the smooth sphere the paper's gaps are $2$ to $18$ times below ours at $\tau \le 1$ and, at $h = 1/128$, at every $\tau$; its errors are up to $3.2$ times above ours at small $\tau$ ($1.420 \times 10^{-6}$ against $4.399 \times 10^{-7}$ at $h = 1/128$, $\tau = 0.5$) and approach ours as $\tau$ grows, to within $8$% at $\tau = 16$.
From $\tau = 2$ on our errors change by at most $1.5$% with $\tau$ and are the augmented Lagrangian's of Table 2 within $2.5$%: in the printed steps our splitting has reached the discrete solution, the paper's apparently not; at $\tau = 0.5$ and $1$ ours are up to $1.7$ times larger, $4.40 \times 10^{-7}$ and $4.98 \times 10^{-7}$ against $2.87 \times 10^{-7}$ to $2.92 \times 10^{-7}$ at $h = 1/128$.
At $h = 1/128$ our gap stays at $8.2 \times 10^{-8}$ to $8.7 \times 10^{-8}$ for $\tau = 2$, $4$ and $16$ while the residual falls; we have not found why.
The ratio of the errors is outside $[1/2, 2]$ once ($0.310$), the ratio of the gaps at ten of the fifteen settings, and the orders differ by up to $1.0$ in the error and $3.9$ in the gap, so the table is a mismatch; we did not tune anything to it.

## Finding 6: the fourth test is a mismatch in its printed norms and agrees with Figs. 11 and 12 at the centre

The paper prints no step count for the fourth test; its gaps on $\Omega$, $1.8$, $3.3$ and $4.2 \times 10^{-2}$, agree with ours after $2000$ steps to the printed digits at all three $h$, and after $1000$ or $3000$ steps at none; our reads are $500$ steps apart there, so $2000$ is an inference, not a reading of the paper.
At $2000$ steps the gaps on the open squares $\Omega_1$ and $\Omega_2$ are $0.46$ to $0.88$ times the printed ones.
The paper does not say which vertices its norms on $\Omega_1$ and $\Omega_2$ count; with those on the squares' sides counted too (`dean_glowinski_checks.csv`), a choice made because it fits, four of the six agree with the printed digits, and a fifth, $\bar \Omega_2$ at $h = 1/128$, is $1.01$ times the printed value ($5.152$ against $5.1 \times 10^{-5}$):

| $h$ | on $\Omega$ | published | on $\bar \Omega_1$ | published | on $\bar \Omega_2$ | published |
|---|---|---|---|---|---|---|
| $1/32$ | $1.786 \times 10^{-2}$ | $1.8 \times 10^{-2}$ | $2.696 \times 10^{-4}$ | $2.7 \times 10^{-4}$ | $4.354 \times 10^{-5}$ | $4.4 \times 10^{-5}$ |
| $1/64$ | $3.258 \times 10^{-2}$ | $3.3 \times 10^{-2}$ | $4.147 \times 10^{-4}$ | $4.1 \times 10^{-4}$ | $2.888 \times 10^{-5}$ | $4.9 \times 10^{-5}$ |
| $1/128$ | $4.194 \times 10^{-2}$ | $4.2 \times 10^{-2}$ | $4.901 \times 10^{-4}$ | $4.9 \times 10^{-4}$ | $5.152 \times 10^{-5}$ | $5.1 \times 10^{-5}$ |

The sixth, $\bar \Omega_2$ at $h = 1/64$, is $0.59$ times the printed one, which breaks the orders of that column ($0.59$ and $-0.84$ against the paper's $-0.16$ and $-0.06$), so by ADR 0002 the printed norms of the fourth test are a mismatch, on the closed squares as on the open ones, where two of the six ratios, $0.47$ and $0.46$, are below $1/2$.
The text says the iterates converge "geometrically (albeit slowly)" and the multipliers diverge "arithmetically".
Ours grow without settling but slower than linearly, by about a third for each doubling of the steps ($60.6$, $80.5$, $104.0$ after $1000$, $2000$, $4000$ steps at $h = 1/32$), and the gap on $\Omega$ falls at $h = 1/32$ and $1/64$ to $3.0 \times 10^{-3}$ and $1.4 \times 10^{-2}$ after $10000$ steps; at $h = 1/128$ it falls to $3.1 \times 10^{-2}$ at $4000$ steps and then rises, to $7.5 \times 10^{-2}$ at $10000$, while the gaps on $\Omega_1$ and $\Omega_2$ keep falling, so the growth is near the boundary.
$D^2_h \psi$ is not positive semidefinite at $2$% to $4.5$% of the vertices at $h = 1/64$ and $1/128$ after $1000$ and $2000$ steps, though $p$ is by construction.
The paper prints no value at the centre: Figs. 11 and 12 plot $\psi^c_h$ along $x_1 = 1/2$ and $x_1 = x_2$ for the three $h$, without saying which curve is which, and the peaks of their curves, read from the PDF's vector paths (`sources.md`, section 13), are $0.1805$, $0.1822$ and $0.1829$ in Fig. 11 and $0.1805$, $0.1822$ and $0.1830$ in Fig. 12.
Ours, with the sign of the paper's concave solution, is $0.1805$, $0.1822$ and $0.1829$ after $2000$ steps at $h = 1/32$, $1/64$ and $1/128$, $0.9995$ to $1.0001$ times the peaks paired with $h$ by their order, and $0.9951$ to $1.0056$ times them after any of $1000$ to $10000$ steps; under any of the six pairings, the reverse one included, the ratios lie in $0.987$ to $1.013$ after $2000$ steps and in $0.984$ to $1.019$ after $1000$ to $10000$; the two figures differ from each other by up to $8 \times 10^{-5}$ and ours moves by $1.2$ to $1.9 \times 10^{-4}$ from $2000$ to $2500$ steps, so the figures do not fix the step count, and the value at the centre is at the figure-only level (log `/jczhang02/maesolvers-data/logs/dean-glowinski-figures.log` on a100server).
For T7 it gives $u(0, 0) = 0.2779$, $0.2713$ and $0.2685$ after $2000$ steps, against $0.2779$, $0.2710$ and $0.2682$ from the peaks of Fig. 12 paired by order, and $0.2757$, $0.2680$ and $0.2644$ after $10000$ steps, next to the $0.2734$ to $0.2621$ that Benamou-Froese-Oberman 2010 print for the standard scheme on its grids of $41$ to $141$ nodes (`standard_fd.md`), a different discretisation.

## Finding 7: the gap is no stopping rule for the least squares

The paper's second column for the least squares, $\lVert D^2_h \psi^{n + 1} - p^{n + 1/2} \rVert_h$, measures how far the local step's field is from a discrete Hessian, not how far the iterate is from a fixed point, and it can be small far from one.
`FELeastSquares` stopped on it at $10^{-6}$ at commit 66f01a3, and on T8 at $n = 361$ in the comparison table it stopped after $382$ steps with max error $3.79 \times 10^{-4}$; stopping on the speed of the flow at $10^{-6}$ (commit e4f660b), it runs $719$ steps to $3.01 \times 10^{-6}$, as accurate as `FEAugmentedLagrangian` ($3.50 \times 10^{-6}$).
On T1 the two rules stop at $700$ and $686$ steps, with $2.21 \times 10^{-6}$ and $2.70 \times 10^{-6}$ (`comparison.md`, Finding 13; both runs in MLflow, `comparison n=361` in `maesolvers-feleastsquares-<problem>`).
The speed does not depend on $\tau$ near a fixed point (`tests/test_dean_glowinski.py`); stopping on it at $10^{-6}$ leaves residuals of $5.4 \times 10^{-5}$ to $1.4 \times 10^{-4}$ from the convex start on Tables 5, 7 and 8 (Finding 3).

## Rerun

```sh
just push
just remote-bg dean-glowinski env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python benchmarks/run_dean_glowinski.py --processes 20 \
    --out /jczhang02/maesolvers-data/data/dean_glowinski.csv
just remote-bg dean-glowinski-checks env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python benchmarks/run_dean_glowinski.py --checks --processes 20 \
    --out /jczhang02/maesolvers-data/data/dean_glowinski_checks.csv
# when the logs end, copy both CSVs into benchmarks/
```

The fourth test at $h = 1/128$, $10000$ steps of the augmented Lagrangian at about $0.3$ s each on one thread, takes most of the receipt's $51$ minutes; the checks take $10$.
