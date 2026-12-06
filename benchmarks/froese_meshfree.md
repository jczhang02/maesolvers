# Meshfree monotone scheme of Froese 2017: published versus ours

The scheme `Meshfree` under `Newton` (the preset `FDMeshfree`) against B. D. Froese, "Convergent approximation of non-continuous surfaces of prescribed Gaussian curvature", arXiv 1601.06315v4 (2017), Table 1 (`sources.md`).
The examples are those of its Section 6.4 on the half of the unit disc where $x > 0$: the Lipschitz surface of curvature $0$ (T59), the unit hemisphere of curvature $1$ (T60), and the hemisphere with Dirichlet data that it does not attain.

**Scope (issue #44, ruling of 2026-12-06).**
The paper solves the prescribed Gaussian curvature equation $\det D^2 u = \kappa(x) (1 + \lvert \nabla u \rvert^2)^{(d + 2)/2}$, here with $d = 2$, whose right-hand side depends on $\nabla u$; the issue first left Table 1 out of scope, because the `Problem.f` of ADR 0007 is a function of $x$ alone.
The ruling of 2026-12-06 on #44 resolves that conflict through ADR 0009: the equation is written as a right-hand side $F(x, u, \nabla u)$, an `RHS` of $\nabla u$ with the equation form `rhs_gradient`, which #100 added to `Problem.f`, so neither `Problem` nor its `f` is changed for this paper.
T60 and the non-continuous example are such problems, with $F = (1 + \lvert \nabla u \rvert^2)^2$ at curvature $1$; T59, of curvature $0$, has $f = 0$, a `Field` with no equation form.
`Meshfree` declares `rhs_gradient` and not `rhs_u`, since the scheme is monotone in $u$ only where $F$ does not depend on $u$ (`docs/methods/froese_meshfree.md`), and under ADR 0009 it refuses a problem with a form it does not declare.
T59 and T60 keep their survey ids and are not in the shared specification yet; the non-continuous example has no id.
The preset also runs on the pure Monge-Ampere problems of the shared test set that it supports, for the comparison table, with no ADR 0002 level there (the last section).

**Level (ADR 0002): order of magnitude on all four columns of Table 1.**
Ours are $0.916$ to $1.069$ times the $20$ printed errors, and the least-squares orders differ from the paper's by at most $0.035$ (the $L^1$ column).
At $h = 2^{-3}$, on the point cloud of the paper's Figure 3, three of the four columns agree to the printed digits; T60's error there is $1.934 \times 10^{-1}$ against $1.94 \times 10^{-1}$, and at the finer $h$ ours are up to $8.4$% from the paper's, so the level is not exact.
The paper's printed $d\theta \approx 2\pi h^{1/4}$ leaves no direction at all; its errors on T59 step where $\lceil h^{-1/4} \rceil$ steps, and ours do with that many frames, while with one frame more ours are $0.235$ to $0.717$ times the paper's, outside the factor $2$ at the three finest $h$ (Finding 1).

The reading of the paper below was committed (16fecd4) before the runs of the receipt, but not before every error had been seen.
A standalone prototype of the scheme, not in the repo, ran the three examples at the five $h$ before that commit, with Table 1 at hand (log `froese-prototype.log` in `/jczhang02/maesolvers-data/logs/` on a100server, an extract of the session that ran it).
The number of frames $\lceil h^{-1/4} \rceil$ and the clearance $h/2$ were in its first run, before any error was seen.
Three choices were made after it, with its errors in view:

- the boundary points: its first cloud had $234$ of them at $h = 2^{-3}$ and gave $9.909 \times 10^{-2}$ on T59; we then counted those of Figure 3, $278$, which gave $9.449 \times 10^{-2}$, and made that count the default;
- the continuation of the determinant below zero in the residual: without it Newton did not converge from the Poisson start on T60 and the non-continuous example at $h = 2^{-3}$, nor on T60 at $2^{-5}$; it changes no root of the scheme, so no error of a converged run;
- the $L^1$ norm, chosen among six readings computed at $h = 2^{-3}$ to $2^{-6}$ (Finding 3); the $L^1$ error at $2^{-7}$ was not computed before.

Neither of the two choices that change an error decides the level: the text's boundary count and the area-weighted $L^1$ norm stay at the order-of-magnitude level (the section on the readings the paper leaves open, and Finding 3).

## Reading of the paper, committed before the receipt runs

The defaults of `Meshfree` are the reading; the level of each column is judged on them alone, and any other reading is reported as a labelled sensitivity, not as the result.

- Directions: the paper takes the frames $\{(\cos j\,d\theta, \sin j\,d\theta), (-\sin j\,d\theta, \cos j\,d\theta)\}$, $j = 1, \dots, \pi / (2\,d\theta)$, "where we take $d\theta \approx 2\pi h^{1/4}$" (Section 6.1, p. 22).
  Read literally this leaves no frame for any $h$ of Table 1, since $2\pi h^{1/4} > \pi/2$ for $h \le 2^{-3}$.
  We take $K = \lceil h^{-1/4} \rceil$ frames and $d\theta = \pi / (2K)$: $K = 2, 2, 3, 3, 4$ at $h = 2^{-3}, \dots, 2^{-7}$.
  The search radius is the paper's $\delta = h(1 + \cos(d\theta/2)\cot(d\theta/2) + \sin(d\theta/2))$, the minimum of the second differences $\lambda_1^h$ is over the $2K$ directions $i\,d\theta$, $i = 1, \dots, 2K$.
- Points: the grid points $(0, -1) + h k$, $k \in \mathbb{Z}^2$, in the open half disc and at distance at least $h/2$ from its boundary (`clearance=0.5`); on the boundary, with $M = \lceil 4 h^{-3/2} \rceil + 2$, $M$ equally spaced points on the straight side, ends included, and $2M - 1$ more on the arc, equally spaced in angle (`boundary_density=4.0`).
  At $h = 2^{-3}$ this gives the $81$ grid points and the $93$ and $187$ boundary points (the arc's count with its two ends) that we count in Figure 3; the text says "approximately $4/h^{3/2}$ points on the boundary", $91$ at $h = 2^{-3}$.
  A grid point whose stencil finds no neighbour in a quadrant within $\delta$ is left out, and the search repeated, as the paper's reference [17] does (B. D. Froese, "Meshfree finite difference approximations for functions of the eigenvalues of the Hessian", arXiv 1512.06287v1, Section 4.1: "we simply remove points if no monotone stencil can be found within the given search radius"); the paper does not say what it does with such a point.
- Stencils, weights and the upwind gradient: the paper's Section 6.1 as printed (pp. 23 and 24), in `Meshfree`'s docstrings.
- Discrete equation: eq. (24) at the grid points and the Dirichlet data at the boundary points, eq. (25).
  The paper solves it by an explicit iteration; we solve the same equations by Newton's method to a residual of $10^{-10}$ times the scale of the right-hand side, so the discrete solution is the same up to the stopping test.
- Errors: $\lVert u - u^h \rVert_\infty$ is the maximum over the points of the cloud (zero at the boundary points on T59 and T60).
  The paper does not define its $L^1$ norm; we take $h^2 \sum \lvert u - u^h \rvert$ over the grid points.
- The non-continuous example has no survey id; `run_froese_meshfree.py` builds it from T60 with the data $g = -\sqrt{1 - x^2 - y^2} + x/4$.

## Receipts

- `froese_meshfree.csv`, written by `run_froese_meshfree.py` on a100server at commit 3209552, clean checkout (`just remote-bg froese-table1 env OMP_NUM_THREADS=4 python benchmarks/run_froese_meshfree.py --out /jczhang02/maesolvers-data/data/froese_meshfree/table1-3209552.csv`, log `froese-table1.log`); the later commits of the branch change no line of `Meshfree`'s code, only its docstrings.
  One row per variant, example and $h = 2^{-k}$, $k = 3, \dots, 7$: the number $K$ of frames, the search radius, the grid and boundary points and the grid points dropped, $\lVert u - u^h \rVert_\infty$ over the cloud (`linf`) and over the grid points (`linf_grid`), the $L^1$ error, the published values and the ratios, Newton's steps and largest final residual, and the seconds.
- Every row is one MLflow run in `maesolvers-froese_meshfree-T59`, `maesolvers-froese_meshfree-T60` or `maesolvers-froese_meshfree-noncontinuous`, named `<variant>-k=<k>`, with the row's numbers as metrics and Newton's residual at every step.
- `comparison.csv`, the rows of `FDMeshfree` (the section on the shared test set).
- `tests/test_reproduction.py` pins the six cells that agree with the printed digits: T59 at $h = 2^{-3}$, T60 at $2^{-4}$, and the non-continuous example at $2^{-3}$ and $2^{-4}$ in both norms; `tests/test_meshfree.py` pins our four errors at $2^{-3}$ to four digits.

Newton converged in every row, from the Poisson start, to a largest residual of at most $7.2 \times 10^{-10}$ under the defaults: in $2$ to $30$ steps on T59, $11$ to $31$ on T60 and $9$ to $42$ on the non-continuous example, at most $48$ seconds at $h = 2^{-7}$ ($25423$ grid points, $17384$ boundary points, $K = 4$).
No grid point was dropped for want of a stencil in any row.

## Table 1, the $C^{0,1}$ and $C^0$ examples (T59, T60): order of magnitude

$\lVert u - u^h \rVert_\infty$ under the defaults; $K$ is the number of frames, and the order is the least-squares slope of $\log$ error against $\log h$ over the five $h$.

| $h$ | $K$ | grid points | boundary points | T59, published | ours | ratio | T60, published | ours | ratio |
|---|---|---|---|---|---|---|---|---|---|
| $2^{-3}$ | $2$ | $81$ | $278$ | $9.45 \times 10^{-2}$ | $9.449 \times 10^{-2}$ | $1.000$ | $1.94 \times 10^{-1}$ | $1.934 \times 10^{-1}$ | $0.997$ |
| $2^{-4}$ | $2$ | $359$ | $773$ | $9.27 \times 10^{-2}$ | $9.412 \times 10^{-2}$ | $1.015$ | $1.61 \times 10^{-1}$ | $1.607 \times 10^{-1}$ | $0.998$ |
| $2^{-5}$ | $3$ | $1531$ | $2180$ | $6.48 \times 10^{-2}$ | $6.643 \times 10^{-2}$ | $1.025$ | $1.28 \times 10^{-1}$ | $1.310 \times 10^{-1}$ | $1.023$ |
| $2^{-6}$ | $3$ | $6259$ | $6149$ | $6.41 \times 10^{-2}$ | $6.851 \times 10^{-2}$ | $1.069$ | $1.09 \times 10^{-1}$ | $1.105 \times 10^{-1}$ | $1.014$ |
| $2^{-7}$ | $4$ | $25423$ | $17384$ | $3.18 \times 10^{-2}$ | $2.914 \times 10^{-2}$ | $0.916$ | $8.80 \times 10^{-2}$ | $8.485 \times 10^{-2}$ | $0.964$ |
| order | | | | $0.367$ | $0.385$ | | $0.284$ | $0.292$ | |

Both columns are at the order-of-magnitude level: every ratio lies in $[0.916, 1.069]$, and the orders differ by $0.018$ and $0.008$.
The orders between consecutive $h$ differ from the paper's by at most $0.07$ on T60; on T59 they are $0.01, 0.50, -0.04, 1.23$ against the paper's $0.03, 0.52, 0.02, 1.01$, $0.22$ apart at the last step, so on T59 the level rests on ADR 0002's orders being read as least-squares slopes over all five $h$, as in the other comparison files.
The paper's T59 errors fall in steps, little from $2^{-3}$ to $2^{-4}$ and from $2^{-5}$ to $2^{-6}$, by $1.43$ and $2.02$ times at the other two refinements; ours fall by $1.00$, $1.42$, $0.97$ and $2.35$ times, with the same steps (Finding 1).

## Table 1, the non-continuous example: order of magnitude

The data $g = -\sqrt{1 - x^2 - y^2} + x/4$ with T60's right-hand side; the solution is T60's, which equals $g$ on the straight side $x = 0$ and lies up to $1/4$ below it on the arc, so the boundary points alone carry an error of up to $0.25$.
Our $L^\infty$ error is over the cloud, the paper's is not defined further; over the grid points alone (`linf_grid`) it is the same in every row, above the $0.25$ of the boundary points, so the largest error is at a grid point.

| $h$ | $L^\infty$, published | ours | ratio | $L^1$, published | ours | ratio |
|---|---|---|---|---|---|---|
| $2^{-3}$ | $3.55 \times 10^{-1}$ | $3.552 \times 10^{-1}$ | $1.001$ | $2.12 \times 10^{-1}$ | $2.119 \times 10^{-1}$ | $0.999$ |
| $2^{-4}$ | $3.33 \times 10^{-1}$ | $3.332 \times 10^{-1}$ | $1.001$ | $1.83 \times 10^{-1}$ | $1.826 \times 10^{-1}$ | $0.998$ |
| $2^{-5}$ | $3.05 \times 10^{-1}$ | $3.106 \times 10^{-1}$ | $1.018$ | $1.60 \times 10^{-1}$ | $1.560 \times 10^{-1}$ | $0.975$ |
| $2^{-6}$ | $2.90 \times 10^{-1}$ | $2.932 \times 10^{-1}$ | $1.011$ | $1.33 \times 10^{-1}$ | $1.235 \times 10^{-1}$ | $0.928$ |
| $2^{-7}$ | $2.74 \times 10^{-1}$ | $2.728 \times 10^{-1}$ | $0.996$ | $9.53 \times 10^{-2}$ | $8.743 \times 10^{-2}$ | $0.917$ |
| order | $0.095$ | $0.095$ | | $0.277$ | $0.312$ | |

Both columns are at the order-of-magnitude level: the ratios lie in $[0.917, 1.018]$, and the orders differ by less than $0.001$ in $L^\infty$ and by $0.035$ in $L^1$.
The $L^1$ ratio falls from $0.999$ at $h = 2^{-3}$ to $0.917$ at $2^{-7}$, while the $L^\infty$ ratio stays within $2$% of $1$ (Finding 3).

## Readings the paper leaves open

Each variant changes one reading of the defaults, on all three examples at all five $h$ (rows of `froese_meshfree.csv` under the variant's name); none of them sets the level.
Each cell gives the range of ours / published over the five $h$ and our least-squares order.

| Variant | T59 | T60 | non-continuous, $L^\infty$ | non-continuous, $L^1$ |
|---|---|---|---|---|
| published order | $0.367$ | $0.284$ | $0.095$ | $0.277$ |
| defaults | $0.916$ to $1.069$, order $0.385$ | $0.964$ to $1.023$, order $0.292$ | $0.996$ to $1.018$, order $0.095$ | $0.917$ to $0.999$, order $0.312$ |
| `boundary_density=4/3` | $0.917$ to $1.067$, order $0.394$ | $0.964$ to $1.023$, order $0.292$ | $0.996$ to $1.018$, order $0.095$ | $0.917$ to $1.000$, order $0.312$ |
| `clearance=0.25` | $0.916$ to $1.069$, order $0.385$ | $0.964$ to $1.021$, order $0.287$ | $0.998$ to $1.025$, order $0.092$ | $0.925$ to $1.068$, order $0.335$ |
| `frames` $= \lceil h^{-1/4} \rceil + 1$ | $0.235$ to $0.717$, order $0.754$ | $0.923$ to $0.973$, order $0.287$ | $0.942$ to $0.982$, order $0.084$ | $0.843$ to $1.005$, order $0.314$ |

- `boundary_density=4/3` puts about the text's $4/h^{3/2}$ points on the boundary instead of Figure 3's count (Finding 2).
- `clearance=0.25` keeps the grid points at least $h/4$ from the boundary instead of $h/2$: $85$ grid points instead of $81$ at $h = 2^{-3}$, $25495$ instead of $25423$ at $2^{-7}$, and Figure 3 shows $81$.
- `frames` one more than $\lceil h^{-1/4} \rceil$ (Finding 1).

Newton converged in every row of every variant, and no grid point was dropped in any.

## Finding 1: the printed $d\theta$ leaves no direction; the paper's errors step with $\lceil h^{-1/4} \rceil$

The paper takes the frames at the angles $j\,d\theta$, $j = 1, \dots, \pi / (2\,d\theta)$, "where we take $d\theta \approx 2\pi h^{1/4}$" (p. 22).
For every $h \le 2^{-3}$ of Table 1, $2\pi h^{1/4} > \pi / 2$, so read literally there is no frame at all.
Version 2 of the preprint has instead "approximately $1/h^{1/4}$ directions uniformly distributed on the unit circle, which yields $d\theta \approx 2\pi h^{1/4}$"; we read $h^{-1/4}$ as the number $K$ of frames, rounded up, with $d\theta = \pi / (2K)$, so $K = 2, 2, 3, 3, 4$ at $h = 2^{-3}, \dots, 2^{-7}$.

On T59, whose kink no direction follows, the error is set by $K$ more than by $h$ (the sensitivity table above):

| $K$ | ours, defaults | ours, one frame more | published, at the $h$ of the defaults |
|---|---|---|---|
| $2$ | $9.449 \times 10^{-2}$ ($2^{-3}$), $9.412 \times 10^{-2}$ ($2^{-4}$) |  | $9.45 \times 10^{-2}$, $9.27 \times 10^{-2}$ |
| $3$ | $6.643 \times 10^{-2}$ ($2^{-5}$), $6.851 \times 10^{-2}$ ($2^{-6}$) | $6.775 \times 10^{-2}$ ($2^{-3}$), $6.640 \times 10^{-2}$ ($2^{-4}$) | $6.48 \times 10^{-2}$, $6.41 \times 10^{-2}$ |
| $4$ | $2.914 \times 10^{-2}$ ($2^{-7}$) | $2.738 \times 10^{-2}$ ($2^{-5}$), $2.948 \times 10^{-2}$ ($2^{-6}$) | $3.18 \times 10^{-2}$ |
| $5$ |  | $7.465 \times 10^{-3}$ ($2^{-7}$) |  |

The paper's T59 errors fall little from $2^{-3}$ to $2^{-4}$ and from $2^{-5}$ to $2^{-6}$, where $\lceil h^{-1/4} \rceil$ stays, and by $1.43$ and $2.02$ times where it grows; ours fall at the same $h$.
With one frame more, $K = 3, 3, 4, 4, 5$, the steps stay at the same $h$, but the errors are $0.235$ to $0.717$ times the paper's, outside the factor $2$ at $h = 2^{-5}$, $2^{-6}$ and $2^{-7}$.
The nearest integer to $h^{-1/4}$ would give $K = 2, 2, 2, 3, 3$, and so one step, from $2^{-5}$ to $2^{-6}$, where the paper's error barely changes.

## Finding 2: the text's boundary points are a third of Figure 3's

Section 6.4 augments the grid "by approximately $4/h^{3/2}$ points on the boundary", $91$ at $h = 2^{-3}$, but Figure 3, the cloud at $h = 2^{-3}$, has $93$ points on the straight side and $187$ on the arc, $278$ distinct points.
The defaults follow the figure: `boundary_density=4.0` puts $M = \lceil 4 h^{-3/2} \rceil + 2 = 93$ points on the side of length $2$, ends included, and $2M - 1$ on the arc.
`boundary_density=4/3` (the variant `text-count`) gives $98$ points in all at $h = 2^{-3}$, near the text's count.
It changes T60 and the non-continuous example by less than $0.1$% at every $h$ and T59 by at most $3.7$% (at $h = 2^{-4}$), so either reading gives the same level.

## Finding 3: the $L^1$ norm is $h^2$ times the sum over the grid points

The paper does not define its $\lVert u - u^h \rVert_1$.
Read as $h^2 \sum \lvert u - u^h \rvert$ over the grid points, ours is $0.999$ and $0.998$ times the paper's at $h = 2^{-3}$ and $2^{-4}$.
Read as the mean over the grid points times the area $\pi/2$ of the half disc, which differs from the first reading by the area the grid points leave uncovered near the boundary, it would be $1.240$ and $1.118$ times the paper's there (from the same rows: $h^2$ times the number of grid points is $1.266$ and $1.402$).
We chose the first reading from these values, which the prototype computed at $h = 2^{-3}$ to $2^{-6}$ before the reading was committed; its ratio falls to $0.917$ at $h = 2^{-7}$, and we have no reading that explains the drift.
The level does not depend on the choice: under the area-weighted reading ours would be $0.929$ to $1.240$ times the paper's at the five $h$, with the order $0.383$ against the paper's $0.277$, still the order-of-magnitude level.

## Finding 4: the printed $a_4$ has a typo

The coefficients $a_1$ to $a_4$ of the second difference (p. 24) are the meshfree preprint's solution (10) of its system (8), $\sum a_j C_j = \sum a_j S_j = 0$ and $\tfrac12 \sum a_j C_j^2 = 1$.
In the paper the denominators of $a_1$ to $a_3$ are one expression, and that of $a_4$ has $C_1 S_4$ where theirs has $C_1^2 S_4$; that makes $a_4$ not scale as $1/h^2$ when the stencil is scaled by $h$, as every coefficient of a second difference must.
`second_difference_weights` takes the common denominator; `tests/test_meshfree.py` checks that the weights are nonnegative and solve (8), so the difference is exact on linear functions and on $\tfrac12 (x \cdot \nu)^2$.

## The preset on the shared test set

`FDMeshfree` with its defaults on $n = 361$, in `comparison.csv` (commit 3209552, log `froese-comparison.log`; MLflow runs `comparison n=361` in `maesolvers-fdmeshfree-T1`, `-T2`, `-T20` and `-T8`; `comparison.md`, Finding 18).
These rows carry no ADR 0002 level: the paper has no table on these problems.

| Problem | $K$ | unknowns | max error | Newton steps | converged | seconds |
|---|---|---|---|---|---|---|
| T1 | $5$ | $129600$ | $5.72 \times 10^{-4}$ | $13$ | yes | $2074$ |
| T2 | $5$ | $129600$ | $1.09 \times 10^{-3}$ | $19$ | yes | $2645$ |
| T20 | $5$ | $129600$ | $4.37 \times 10^{-4}$ | $51$ | yes | $3157$ |
| T8 | $4$ | $101780$ | $1.70 \times 10^{-9}$ | $9$ | yes | $50$ |

On the disk of T8, $h = 2/361$ across the diameter, so $K = \lceil (361/2)^{1/4} \rceil = 4$; on the unit square $K = \lceil 361^{1/4} \rceil = 5$.
T12 (transport), T9 and T10 (3D and 4D) are unsupported.
