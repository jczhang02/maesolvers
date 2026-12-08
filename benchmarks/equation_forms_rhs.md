# Right-hand sides $F(x, u, \nabla u)$: checks

Method: the equation form of ADR 0009 in which `Problem.f` is an `RHS`, solved by `FDNewton` (`Standard9` under `Newton`, `docs/methods/standard9.md`, section "A right-hand side in $u$ and $\nabla u$") and by `PenaltyMLP` and `DirichletICNN` through `PenaltyLoss` (issue #100).
No paper prints a table for these solvers on such a right-hand side, so none of the five levels of ADR 0002 applies: this file records observed orders, a comparison with T2 and the neural trainings, not a reproduction, and `tests/test_reproduction.py` pins nothing for it.

Raw data:

- `equation_forms_rhs.csv`, one row per solve of `FDNewton(n)`, written by `run_equation_forms_rhs.py` on a100server at commit 69f1944 (`just remote-bg rhs-fdnewton env OMP_NUM_THREADS=16 python benchmarks/run_equation_forms_rhs.py`, log `/jczhang02/maesolvers-data/logs/rhs-fdnewton.log`); each row is an MLflow run named `n=<n>` in `maesolvers-fdnewton-<problem>`.
- `equation_forms_rhs_neural.csv`, one row per training, written by `run_equation_forms_rhs_neural.py` on GPU 3 of a100server at commit 13e1048 (`just remote-bg rhs-neural env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_equation_forms_rhs_neural.py`, log `/jczhang02/maesolvers-data/logs/rhs-neural.log`); each row is an MLflow run named `<preset> seed=0` in the experiment `maesolvers-<class>-<problem>`, the solver's class name in lower case (`run_arm` in the runner), so the `DirichletICNN-std0.3` rows are logged beside the `DirichletICNN` ones, under `maesolvers-dirichleticnn-<problem>`.

$n$ is the number of cells per side of the grid over the domain's bounding box (ADR 0001), so $h = 1/n$ on every domain here but T8's unit disk, where $h = 2/n$.
Error: max over the nodes of $\lvert u_h - u \rvert$ (`evaluate`'s `max`), as in `shortley_weller.md`.
Defaults throughout: `Newton` `tol` $= 10^{-10}$ relative to $\max(1, \max \lvert F \rvert)$, $F$ the reference of `Standard9.rhs`.

## The test problems

Test problems 2 and 3 of #97 have no T id in the shared test-set specification yet, so they live in `tests/rhs.py` and the two scripts, not in the catalogue.
Both have the solution $u = -\sqrt{R^2 - \lvert x \rvert^2}$, a sphere of radius $R$ with Gaussian curvature $1 / R^2$: $\nabla u = x / (-u)$, $1 + \lvert \nabla u \rvert^2 = R^2 / u^2$ and $\det D^2 u = R^2 / u^4$.

| Problem | Domain | $R$ | $F(x, u, p)$ | Forms |
|---|---|---|---|---|
| `rhs2` (test problem 2) | $(0, 1)^2$ | $2$ | $(1 + \lvert p \rvert^2)^2 / R^2$, prescribed Gaussian curvature | `rhs_gradient` |
| `rhs2-T2` (test problem 2) | $(0, 1)^2$ | $\sqrt 2$ | the same: T2's solution, $\nabla u$ unbounded at the corner $(1, 1)$ | `rhs_gradient` |
| `rhs3` (test problem 3) | disk of radius $0.5$ about the origin | $1$ | $(-u)^{-4}$, $F_u = 4 (-u)^{-5} > 0$ | `rhs_u` |
| `rhs-mixed-square` | $(0, 1)^2$ | $2$ | $(1 + \lvert p \rvert^2) / u^2$ | both |
| `rhs-mixed-disk` | disk of radius $0.5$ about the origin | $1$ | $(1 + \lvert p \rvert^2) / u^2$ | both |

`rhs2-central` and `rhs3-central` are `rhs2` and `rhs3` without `derivative_p` and `derivative_u`, so that Newton's Jacobian takes them by central differences.

## A right-hand side of $x$ alone is unchanged

`Standard9` builds its first differences only for an `RHS`, so a right-hand side of $x$ alone runs the code of `main`.
`/jczhang02/maesolvers-data/logs/rhs_bitwise.sh` solved T1, T1's solution on the inscribed disk (`t1_exact_on_disk`), T8 and T2 with `FDNewton(n)` at $n = 16$ to $512$ from archives of `main` at 169abcb and of this branch at 69f1944, and printed a SHA-256 digest of the node values and of Newton's residual history with the errors and the residual of every solve: the two outputs, `rhs-bitwise-main-169abcb.txt` and `rhs-bitwise-branch-69f1944.txt` in the same directory, are identical.
Of the $24$ rows of these four problems in `equation_forms_rhs.csv`, the $18$ of T1, `t1_exact_on_disk` and T8 equal the `FDNewton` rows of `shortley_weller.csv` in every column the two share but the time; T2 is not in that file.
`fd_newton_ours.csv` holds T1 and T2 to $n = 256$, and its rows equal ours to the last digit in the max error, the smallest eigenvalue, the non-convex fraction, the Newton steps and the convergence, except T1 at $n = 128$, whose error differs in the eleventh significant digit ($4.196507501941227 \times 10^{-6}$ there, $4.196507501719182 \times 10^{-6}$ here and on `main`): that receipt was last written at 6d0e9cb, and `main` gives what this branch gives.
So T2 at $n = 512$ is covered by the bit-for-bit check above only.

## Orders: test problems 2 and 3 against T1

Issue #100 asks that `FDNewton` converge on test problem 2 at $R = 2$ at the order it shows on T1, and on test problem 3 at the order it shows on T8, a disk.
T8's solution $(\lvert x \rvert^2 - 1) / 2$ is a quadratic, on which the Shortley-Weller stencils are exact, so `FDNewton` reaches it to rounding in one step at every $n$ (error $3.3 \times 10^{-16}$ to $1.0 \times 10^{-13}$, `shortley_weller.md`) and shows no order.
We read the request as the order `FDNewton` shows on a disk with a smooth non-quadratic solution, T1's solution on the inscribed disk of `shortley_weller.md`, and keep T8's errors beside it.
JC confirmed this reading on 2026-12-07 (#131, item 1).

On the unit square, $h = 1/n$:

| $n$ | T1: max error | order | `rhs2`: max error | order | `rhs-mixed-square`: max error | order |
|---|---|---|---|---|---|---|
| $16$ | $2.664 \times 10^{-4}$ | | $1.736 \times 10^{-5}$ | | $2.543 \times 10^{-5}$ | |
| $32$ | $6.696 \times 10^{-5}$ | $1.99$ | $4.347 \times 10^{-6}$ | $2.00$ | $6.379 \times 10^{-6}$ | $2.00$ |
| $64$ | $1.678 \times 10^{-5}$ | $2.00$ | $1.088 \times 10^{-6}$ | $2.00$ | $1.598 \times 10^{-6}$ | $2.00$ |
| $128$ | $4.197 \times 10^{-6}$ | $2.00$ | $2.720 \times 10^{-7}$ | $2.00$ | $3.996 \times 10^{-7}$ | $2.00$ |
| $256$ | $1.049 \times 10^{-6}$ | $2.00$ | $6.802 \times 10^{-8}$ | $2.00$ | $9.992 \times 10^{-8}$ | $2.00$ |
| $512$ | $2.623 \times 10^{-7}$ | $2.00$ | $1.700 \times 10^{-8}$ | $2.00$ | $2.498 \times 10^{-8}$ | $2.00$ |

On a disk of radius $0.5$, $h = 1/n$:

| $n$ | `t1_exact_on_disk`: max error | order | `rhs3`: max error | order | `rhs-mixed-disk`: max error | order | T8 ($h = 2/n$): max error |
|---|---|---|---|---|---|---|---|
| $16$ | $2.230 \times 10^{-4}$ | | $1.259 \times 10^{-4}$ | | $1.268 \times 10^{-4}$ | | $5.0 \times 10^{-16}$ |
| $32$ | $5.533 \times 10^{-5}$ | $2.01$ | $3.257 \times 10^{-5}$ | $1.95$ | $3.286 \times 10^{-5}$ | $1.95$ | $9.4 \times 10^{-16}$ |
| $64$ | $1.398 \times 10^{-5}$ | $1.98$ | $8.409 \times 10^{-6}$ | $1.95$ | $8.510 \times 10^{-6}$ | $1.95$ | $8.3 \times 10^{-15}$ |
| $128$ | $3.491 \times 10^{-6}$ | $2.00$ | $2.126 \times 10^{-6}$ | $1.98$ | $2.153 \times 10^{-6}$ | $1.98$ | $3.0 \times 10^{-14}$ |
| $256$ | $8.730 \times 10^{-7}$ | $2.00$ | $5.348 \times 10^{-7}$ | $1.99$ | $5.422 \times 10^{-7}$ | $1.99$ | $1.0 \times 10^{-13}$ |
| $512$ | $2.182 \times 10^{-7}$ | $2.00$ | $1.341 \times 10^{-7}$ | $2.00$ | $1.360 \times 10^{-7}$ | $2.00$ | $3.3 \times 10^{-16}$ |

- `FDNewton` converges at second order on both test problems, the order it shows on T1 on the box and on the disk: the observed orders on `rhs2` agree with T1's to $0.01$, and on `rhs3` they rise from $1.95$ to $2.00$, where on `t1_exact_on_disk` they lie between $1.98$ and $2.01$ from the start.
  The right-hand side in both $u$ and $\nabla u$ converges at the same rate on both domains.
- Every solve took $4$ or $5$ Newton steps, as on T1 ($3$ to $5$), every discrete solution is convex at every node (`nonconvex_fraction` $0$, smallest Hessian eigenvalue $0.5$ on the square, where $u$'s is $1/R = 0.5$ at the origin, and $1$ on the disk), and Newton reached its tolerance at every $n$ but the three of Finding 2.
- `tests/test_rhs.py` checks the orders at $n = 16$, $32$ and $64$ on all four problems and on the right-hand side in both on the ellipse with centre $(0.1, 0)$ and semi-axes $0.6$ and $0.25$, and that the order on `rhs2` is T1's within $0.15$.
  The ellipse's bounding box is not square, so its grid has $h_x = 2.4 h_y$; there and on T6's domain the test of the first differences on a quadratic tells $1 / h_x$ from $1 / h_y$, which the disks, with $h_x = h_y$, cannot.

## Finding 1: at $R = \sqrt 2$, T2's solution, `FDNewton` fails as on T2, a little worse

Test problem 2 at $R = \sqrt 2$ has T2's solution, whose gradient is unbounded at the corner $(1, 1)$; T2 writes its right-hand side as $f(x) = 2 / (2 - \lvert x \rvert^2)^2$, test problem 2 as $F(p) = (1 + \lvert p \rvert^2)^2 / 2$.
On T2 `FDNewton` reaches a non-convex discrete root at every $n$ and its error does not fall (`standard_fd.md`, Finding 2); issue #100 asks for the comparison.

| $n$ | T2: max error | non-convex fraction | smallest eigenvalue | steps | `rhs2-T2`: max error | non-convex fraction | smallest eigenvalue | steps |
|---|---|---|---|---|---|---|---|---|
| $16$ | $0.02211$ | $0$ | $0.708$ | $6$ | $0.02514$ | $0.0089$ | $-9.19$ | $7$ |
| $32$ | $0.01775$ | $0.0031$ | $-12.9$ | $9$ | $0.02780$ | $0.0073$ | $-33.4$ | $8$ |
| $64$ | $0.01924$ | $0.0053$ | $-96.4$ | $9$ | $0.03373$ | $0.0242$ | $-93.0$ | $11$ |
| $128$ | $0.01687$ | $0.0076$ | $-257$ | $10$ | $0.04174$ | $0.0274$ | $-249$ | $19$ |
| $256$ | $0.02120$ | $0.0116$ | $-2374$ | $16$ | $0.03841$ | $0.0332$ | $-434$ | $27$ |
| $512$ | $0.02116$ | $0.0116$ | $-774$ | $25$ | $0.03897$ | $0.0374$ | $-1555$ | $42$ |

Every solve converged in Newton's residual.

- With $F$ in $\nabla u$ `FDNewton` fails the same way: a non-convex discrete root at every $n$, already at $n = 16$, where on T2 it is still convex, and an error that does not fall with $n$.
- It is worse by every measure: the error is $1.1$ to $2.5$ times T2's, the non-convex fraction $2.3$ to $4.6$ times from $n = 32$ on, and Newton takes up to $42$ steps against $25$.
  Near the corner the discrete gradient is large, and $F$ grows like its fourth power, where T2's $f(x)$ is given exactly at the nodes.
- We record it as a finding, not as something to tune: the scheme is not monotone, and nothing in Newton prefers the convex root (`docs/methods/standard9.md`, Known limits).

## Given against central-difference derivatives

Newton's Jacobian only steers the iterates; the discrete equation is the same, so the derivatives of $F$ by central differences reach the same discrete solution as the given ones, up to the stopping tolerance.
On `rhs2-central` every max error, residual and step count equals `rhs2`'s to the last digit, and only the RMS error and the smallest eigenvalue at $n = 64$ differ, in their last digits: $F$ is a polynomial of degree $4$ in $p$ and the relative step $\epsilon^{1/3} \max(1, \lvert p \rvert)$ makes the difference quotient exact to rounding at these $\lvert p \rvert \le 1$.
On `rhs3-central` the max errors differ from `rhs3`'s by at most $8.3 \times 10^{-10}$ in relative terms, with the same step counts.

## Finding 2: Newton's tolerance meets rounding at $n = 512$

At $n = 512$ Newton stops unconverged on `rhs2`, `rhs2-central` and `rhs-mixed-square`, after $5$, $5$ and $4$ steps, with the scaled residuals $1.97 \times 10^{-10}$, $1.97 \times 10^{-10}$ and $1.84 \times 10^{-10}$ against the tolerance $10^{-10}$: the reference $F$ of `Standard9.rhs` is below $1$ there ($\max \lvert F \rvert = 0.958$ on `rhs2` and $0.975$ on `rhs-mixed-square`, `/jczhang02/maesolvers-data/logs/rhs-fref-13e1048.txt`), so the scale $\max(1, \max \lvert F \rvert)$ is $1$.
It is Finding 3 of `shortley_weller.md`, which stops `t1_exact_on_disk` at $n = 512$ in this run too: the rounding floor of the nine-point stencil rises past an absolute $10^{-10}$ near $n = 512$.
The errors are not affected; they keep the order $2.00$ to the last row.
On the disk the scale is $1.78$ (`rhs3`) and $1.33$ (`rhs-mixed-disk`), and both converge at $n = 512$, the second with the residual $1.30 \times 10^{-10}$ just under its tolerance.
Pass a larger `tol` there.

## The neural solvers

`PenaltyLoss` evaluates $F$ at every evaluation of the loss through its linearisation at the detached current $u$ and $\nabla u$ (`docs/methods/penalty_mlp.md`); `tests/test_rhs_neural.py` checks that its parameter gradient equals that of the loss with $F$ in torch to $10^{-12}$ relative with the given derivatives, and to $10^{-7}$ with central differences, on both presets' losses and four problems.
The trainings below compare each problem with its twin `-fx`, the same solution with $f(x) = R^2 (R^2 - \lvert x \rvert^2)^{-2}$, its $\det D^2 u$: the same seed gives the same collocation points and the same initial network, so the form of the right-hand side is the only change.
The loss and its equation term are those of the final network (`Result.info["loss_terms"]`), the errors `evaluate`'s on the shared grid.
Each preset trains with its defaults, seed $0$, on one A100 (GPU 3) shared by the ten arms, with one thread per process; `DirichletICNN-std0.3` is `DirichletICNN(init_std=0.3)`.
A first launch of the script at the same commit ran ten threads per process and was stopped after three minutes; its nine unfinished MLflow runs are marked KILLED, and its finished run of `DirichletICNN` on `rhs2` is the same as the one here.

| Preset | Problem | max error | RMS error | non-convex fraction | loss | equation term | steps | stop |
|---|---|---|---|---|---|---|---|---|
| `PenaltyMLP` | `rhs2` | $3.321 \times 10^{-3}$ | $4.94 \times 10^{-4}$ | $0$ | $1.37$ | $1.37$ | $5000$ | `max_steps` |
| `PenaltyMLP` | `rhs2-fx` | $3.327 \times 10^{-3}$ | $4.58 \times 10^{-4}$ | $0$ | $0.518$ | $0.518$ | $5000$ | `max_steps` |
| `PenaltyMLP` | `rhs3` | $3.401 \times 10^{-3}$ | $8.33 \times 10^{-4}$ | $0$ | $0.130$ | $0.130$ | $5000$ | `max_steps` |
| `PenaltyMLP` | `rhs3-fx` | $3.410 \times 10^{-3}$ | $9.12 \times 10^{-4}$ | $0$ | $0.180$ | $0.180$ | $5000$ | `max_steps` |
| `DirichletICNN` | `rhs2` | $4.45 \times 10^{4}$ | $3.78 \times 10^{4}$ | $0$ | $1.64 \times 10^{34}$ | $1.64 \times 10^{34}$ | $1$ | `stalled` |
| `DirichletICNN` | `rhs2-fx` | $3.278 \times 10^{-5}$ | $4.79 \times 10^{-6}$ | $0$ | $2.30 \times 10^{-7}$ | $2.17 \times 10^{-7}$ | $10000$ | `max_steps` |
| `DirichletICNN` | `rhs3` | $1.78$ | $1.64$ | $0$ | $299$ | $7.04 \times 10^{-3}$ | $10000$ | `max_steps` |
| `DirichletICNN` | `rhs3-fx` | $4.251 \times 10^{-5}$ | $7.45 \times 10^{-6}$ | $0$ | $2.14 \times 10^{-7}$ | $1.80 \times 10^{-7}$ | $10000$ | `max_steps` |
| `DirichletICNN-std0.3` | `rhs2` | $1.573 \times 10^{-5}$ | $3.31 \times 10^{-6}$ | $0$ | $1.89 \times 10^{-8}$ | $1.38 \times 10^{-8}$ | $4241$ | `converged` |
| `DirichletICNN-std0.3` | `rhs2-fx` | $1.087 \times 10^{-5}$ | $2.11 \times 10^{-6}$ | $0$ | $1.87 \times 10^{-8}$ | $1.67 \times 10^{-8}$ | $4799$ | `converged` |

- `PenaltyMLP` trains as well on $F$ as on its twin: the max errors agree to $0.3$ % on both test problems, after the same $5000$ steps.
  The losses differ, as they should: the equation term measures $\det D^2 u - F(x, u, \nabla u)$, a different function of the network than $\det D^2 u - f(x)$ away from the solution.
- `DirichletICNN` with `init_std = 0.3` trains on test problem 2 to the same accuracy as on its twin, $1.6 \times 10^{-5}$ against $1.1 \times 10^{-5}$, and meets the stopping test in fewer steps ($4241$ against $4799$).
- The default `DirichletICNN` fails on both test problems, where it trains on both twins to $3$ to $4 \times 10^{-5}$: Findings 3 and 4.

## Finding 3: the default `DirichletICNN` stalls on test problem 2

With `init_std = 1` the initial network on the default collocation points of seed $0$ has $\lvert \nabla u \rvert$ up to $5.1 \times 10^4$ and $u$ up to $1.5 \times 10^5$ (`/jczhang02/maesolvers-data/logs/rhs-probe-icnn-13e1048.txt`; `docs/methods/icnn.md`, Known limits).
Test problem 2's $F = (1 + \lvert p \rvert^2)^2 / R^2$ grows like $\lvert p \rvert^4$, so the first loss is $3.4 \times 10^{39}$, against $6.0 \times 10^{19}$ for the twin's $f(x)$, and BFGS takes one step, to a loss of $1.6 \times 10^{34}$, and stalls at the second (`stalled`: `_training.py` records a step only when the parameters move, so the table's $1$ step is that one, and its loss of $1.64 \times 10^{34}$ is the network's after it; on $60$ interior points the first loss is $9.5 \times 10^{37}$ against $1.4 \times 10^{18}$, BFGS again stalls after one step, and the twin trains).
With `init_std = 0.3` the first $\lvert \nabla u \rvert$ is at most $0.88$, the first loss $2.9 \times 10^3$, and the training converges (table above).
The preset keeps the paper's `init_std = 1`; pass `init_std=0.3` for a right-hand side that grows fast in $\nabla u$.

## Finding 4: the default `DirichletICNN` lands on the positive branch of test problem 3

Test problem 3's $F = (-u)^{-4}$ is meant for $u \lt 0$, but numpy evaluates it for $u \gt 0$ too, where it is $u^{-4}$, and there the equation has convex solutions of its own: $w = \sqrt{1 + \lvert x \rvert^2}$ has $\det D^2 w = (1 + \lvert x \rvert^2)^{-2} = w^{-4}$.
The default `DirichletICNN` starts there, with $u$ of order $10^5$ (Finding 3) and positive, since the weights of its last layer and the softplus units are non-negative, and it trains into that branch: after $10000$ steps its equation term is $7.0 \times 10^{-3}$, but the boundary penalty holds the rest of the loss, $299$, a mean squared misfit of about $3$, and the RMS error is $1.64$.
A CPU probe with the same preset and $300$ steps (`/jczhang02/maesolvers-data/logs/rhs-probe-cap-13e1048.txt`) finds $u = 0.64$ at the centre and $0.84$ to $0.93$ on the boundary, where the solution is $-1$ and $-0.866$.
`PenaltyMLP`, whose ansatz meets the boundary data exactly, cannot leave the negative branch and trains as on the twin.
A right-hand side defined only for $u \lt 0$ is better written so that it says so, for example returning NaN for $u \ge 0$; the fixture keeps the formula of #97.
