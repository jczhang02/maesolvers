# Vanishing moment method: published versus ours

`FEVanishingMoment` (`MomentContinuation` on `ArgyrisMoment`) against Feng and Neilan, J. Sci. Comput. 47 (2011), Section 5, Tables 1 to 3, read from the journal PDF (`sources.md`, section 15).
Levels (ADR 0002), table by table:

- Table 1, Test 1a (T1): **exact** at every $\varepsilon > 0$, all $33$ printed values; **mismatch** at $\varepsilon = 0$: Newton does not converge from the level before, and from the projection of $u_0$ ours is $8.3 \times 10^{-5}$ times the paper's in $L^2$ (Findings 3 and 4).
- Table 1, Test 1b (T25): **order of magnitude** at every $\varepsilon > 0$: $L^2$ and $H^2$ agree to the printed digits but for one last digit, and $H^1$ is $1.03$ to $1.17$ times the paper's, its rates within $0.12$ of the printed ones; **mismatch** at $\varepsilon = 0$: Newton does not converge from the level before either, and from the projection of $u_0$ the paper's value is below ours, $1.69 \times 10^{-15}$ against $2.62 \times 10^{-13}$ in $L^2$.
- Table 2, Tests 2a and 2b: **mismatch**, the paper's errors $150$ to $5900$ times ours until ours levels off near the rounding level (Finding 4).
- Table 3, T1 at $h = \sqrt{\varepsilon}$: **order of magnitude** from the second row on; the first row is a **mismatch**, the paper's value ten times ours (Finding 6).

Where the error is that of the regularisation, $u_0 - u^\varepsilon$, ours matches the paper's; where it is the discretisation error alone, at $\varepsilon = 0$ and in Table 2, it does not.
`tests/test_reproduction.py` pins Test 1a's first row, $\varepsilon = 0.75$, behind the marker `slow`, since one level at $n = 111$ takes over two minutes on one thread (CI skips it; `pytest --slow -k feng_neilan` runs it), and Table 3's row at $n = 9$, which runs in seconds.

## Receipts

- `feng_neilan.csv`, written by `run_feng_neilan.py` on a100server, clean checkout, each process on one thread, on a server shared with other jobs, so the times are long and noisy:
  - at commit 4a1019c, Table 1 on T1 and T25 at $n = 111$, one row per level of one continuation (path `paper`), and for T25 four more levels from the $\varepsilon = 5 \times 10^{-4}$ level (path `tail`, Finding 3); Table 2 on Tests 2a and 2b at $\varepsilon = 10^{-3}$ and $n = 12$, $20$, $33$, $42$, $62$, $78$; Table 3 on T1 at $n = \operatorname{round}(\varepsilon^{-1/2})$:
    `just remote-bg fn-table1-T1 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/run_feng_neilan.py table1 --problem T1 --out /jczhang02/maesolvers-data/data/feat-vanishing-moment-feng-neilan-table1-T1.csv`, the same with `--problem T25`, and `table2 --workers 12` and `table3 --workers 8` in their own sessions;
  - at commit 9a7fbae, `diagnostics --problem T1` and `diagnostics --problem T25` in the same way (Finding 3): Newton at $\varepsilon = 0$ from the $L^2$ projection of $u_0$ (path `projection`), and for T1 the four levels of the T25 tail from its own $\varepsilon = 5 \times 10^{-4}$ level (path `tail`).

  Each row holds the Newton steps of its level, whether it converged, the $L^2$ error, the $H^1$ and $H^2$ errors as full norms and as the seminorms $\lvert \cdot \rvert_1$, $\lvert \cdot \rvert_2$, the max error over the vertices and the quadrature points and over the vertices alone, and the level's wall time in seconds.
  Every row is an MLflow run named `<table>-<path>-n=<n>-eps=<eps>` in `maesolvers-fevanishingmoment-<problem>` (`T1`, `T25`, `test2a`, `test2b`), tagged with its commit.
- `feng_neilan_element.csv`, written by `run_feng_neilan.py element` at commit 9a7fbae (Finding 1): the $L^2$ projection of a quintic on both Argyris elements at $n = 8$ to $64$, MLflow runs `element-<element>-n=<n>-eps=0` in `maesolvers-fevanishingmoment-quintic`.
- The pins in `tests/test_reproduction.py`, Test 1a's first row and Table 3's row at $n = 9$: `just remote-bg fn-pin-2345a98 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v -rs --slow -p no:cacheprovider --durations=0 tests/test_reproduction.py -k feng_neilan` at commit 2345a98, both passed, Test 1a's in $164$ s and Table 3's in $2.2$ s on one thread, on the shared server (`/jczhang02/maesolvers-data/logs/fn-pin-2345a98.log`).
- The cell quadrature diagnostic of Finding 4: `/jczhang02/maesolvers-data/logs/fn-quadrature.log` on a100server, from a scratch copy of commit 5a7450e (`git archive`) with the `intorder` of `argyris_basis` patched, from $4$ to $11$; not in MLflow.

The tables below are columns of the CSV, with the ratios ours over published.

## Conventions

- Grid: the paper prints $h$ and never $N$; ADR 0001 reads $h = 1/n$ on $n$ cells per side, each split along the same diagonal (`box_mesh`).
  Table 1's $h = 0.009$ is $n = 111$ ($h = 0.00901$).
  Table 2's $h$ are $1/n$ for $n = 12$, $20$, $42$, $78$ to the printed three digits; $3.07 \times 10^{-2}$ and $1.60 \times 10^{-2}$ are not, and we take the nearest $n$, $33$ and $62$ ($62.5$ rounded as Python does; Finding 5).
  Table 3 ties $h = \sqrt{\varepsilon}$, $n = \operatorname{round}(\varepsilon^{-1/2})$: $4$, $6$, $9$, $14$, $20$, $28$, $45$, $63$.
  Only $\sqrt{2.5 \times 10^{-3}} = 1/20$ is of the form $1/n$; our $1/n$ is $11.8$% coarser than $\sqrt{\varepsilon}$ at $\varepsilon = 5 \times 10^{-2}$ ($0.25$ for $0.224$), $5.4$% at $2.5 \times 10^{-2}$, and $0.4$% to $1.0$% off it in the other five rows.
  That does not change the comparison: the max error of Table 3 is the regularisation's, $u_0 - u^\varepsilon$, and the discretisation adds next to nothing to it, since at the same $\varepsilon$ Table 1's mesh, $n = 111$, gives a max error $0.30$% from ours at $n = 4$ ($\varepsilon = 5 \times 10^{-2}$), $0.10$% and $0.06$% from ours at $n = 6$ and $9$, and less than $0.003$% at $n = 14$ to $45$ (`feng_neilan.csv`, column `linf`; Table 1 has no $\varepsilon = 2.5 \times 10^{-4}$), while every ratio to the paper but the first row's is $1.00$.
- Norms: the paper's $L^2$, $H^1$ and $H^2$ are not defined further; the tables compare the full norms, $\lVert e \rVert_{H^2}^2 = \lVert e \rVert_{L^2}^2 + \lvert e \rvert_1^2 + \lvert e \rvert_2^2$, which match Test 1a to the printed digits, and the CSV has the seminorms too.
  They are integrated on the solution's mesh by a quadrature of degree $16$ against the exact derivatives.
  Table 3's $L^\infty$ is ours over the vertices and the quadrature points (the column "max error"); the CSV has the vertices alone.
- Rates: $\log$ of the ratio of consecutive errors over $\log$ of the ratio of their $\varepsilon$ (Tables 1 and 3) or $h$ (Table 2), against the finer row, as the paper prints them; the paper's columns are its printed rates.
- Scheme: the paper's Galerkin form (2.5) on Argyris elements with the boundary condition $\Delta u = \varepsilon$ (Tables 1 and 3) or $\Delta u = \phi^\varepsilon$ (Table 2); our cell quadrature integrates polynomials of degree $11$ exactly, the paper does not state its own.
  The boundary data are the $L^2$ projection of $g$ onto the traces of the Argyris functions, which the paper does not specify; for T25, whose $g$ is a quartic on each side, it is $g$.
- Solver: Newton with continuation in $\varepsilon$ through the paper's Table 1 list, $0.75$ down to $5 \times 10^{-4}$, each level from the one before, from the Poisson start; a level stops when no unknown, scaled by $h^k$ for a derivative of order $k$, changes by more than $10^{-8}$, or after $20$ steps.
  The paper's list is its Table 1's and its rule "1-3 Newton iterations at the finer level" (p. 321); it does not state its first guess or its stopping rule.

## Table 1, Tests 1a and 1b: exact on T1 and order of magnitude on T25 for $\varepsilon > 0$

$u_0 - u_h^\varepsilon$ at $h = 0.009$ ($n = 111$, $111109$ unknowns) against $\varepsilon$, each row one level of one continuation, from the Poisson start at $\varepsilon = 0.75$ down to $5 \times 10^{-4}$, then $\varepsilon = 0$ from the $5 \times 10^{-4}$ level.
The column $\lvert \cdot \rvert_2$ is our $H^2$ seminorm.

Test 1a, T1:

| $\varepsilon$ | Newton steps | $L^2$ | paper | ratio | $H^1$ | paper | ratio | $H^2$ | paper | ratio | $\lvert \cdot \rvert_2$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $7.50 \times 10^{-1}$ | $4$ | $1.09 \times 10^{-1}$ | $1.09 \times 10^{-1}$ | $1.00$ | $5.29 \times 10^{-1}$ | $5.29 \times 10^{-1}$ | $1.00$ | $3.40$ | $3.40$ | $1.00$ | $3.36$ |
| $5.00 \times 10^{-1}$ | $3$ | $1.13 \times 10^{-1}$ | $1.13 \times 10^{-1}$ | $1.00$ | $5.48 \times 10^{-1}$ | $5.48 \times 10^{-1}$ | $1.00$ | $3.52$ | $3.52$ | $1.00$ | $3.48$ |
| $1.00 \times 10^{-1}$ | $4$ | $8.04 \times 10^{-2}$ | $8.04 \times 10^{-2}$ | $1.00$ | $4.02 \times 10^{-1}$ | $4.02 \times 10^{-1}$ | $1.00$ | $3.07$ | $3.07$ | $1.00$ | $3.05$ |
| $7.50 \times 10^{-2}$ | $4$ | $6.93 \times 10^{-2}$ | $6.93 \times 10^{-2}$ | $1.00$ | $3.52 \times 10^{-1}$ | $3.52 \times 10^{-1}$ | $1.00$ | $2.90$ | $2.90$ | $1.00$ | $2.88$ |
| $5.00 \times 10^{-2}$ | $4$ | $5.39 \times 10^{-2}$ | $5.39 \times 10^{-2}$ | $1.00$ | $2.84 \times 10^{-1}$ | $2.84 \times 10^{-1}$ | $1.00$ | $2.66$ | $2.66$ | $1.00$ | $2.64$ |
| $2.50 \times 10^{-2}$ | $4$ | $3.22 \times 10^{-2}$ | $3.22 \times 10^{-2}$ | $1.00$ | $1.86 \times 10^{-1}$ | $1.86 \times 10^{-1}$ | $1.00$ | $2.27$ | $2.27$ | $1.00$ | $2.26$ |
| $1.25 \times 10^{-2}$ | $4$ | $1.80 \times 10^{-2}$ | $1.80 \times 10^{-2}$ | $1.00$ | $1.18 \times 10^{-1}$ | $1.18 \times 10^{-1}$ | $1.00$ | $1.93$ | $1.93$ | $1.00$ | $1.92$ |
| $5.00 \times 10^{-3}$ | $4$ | $7.87 \times 10^{-3}$ | $7.87 \times 10^{-3}$ | $1.00$ | $6.27 \times 10^{-2}$ | $6.27 \times 10^{-2}$ | $1.00$ | $1.54$ | $1.54$ | $1.00$ | $1.54$ |
| $2.50 \times 10^{-3}$ | $4$ | $4.12 \times 10^{-3}$ | $4.12 \times 10^{-3}$ | $1.00$ | $3.85 \times 10^{-2}$ | $3.85 \times 10^{-2}$ | $1.00$ | $1.30$ | $1.30$ | $1.00$ | $1.30$ |
| $1.25 \times 10^{-3}$ | $4$ | $2.12 \times 10^{-3}$ | $2.12 \times 10^{-3}$ | $1.00$ | $2.35 \times 10^{-2}$ | $2.35 \times 10^{-2}$ | $1.00$ | $1.10$ | $1.10$ | $1.00$ | $1.09$ |
| $5.00 \times 10^{-4}$ | $4$ | $8.75 \times 10^{-4}$ | $8.75 \times 10^{-4}$ | $1.00$ | $1.21 \times 10^{-2}$ | $1.21 \times 10^{-2}$ | $1.00$ | $8.71 \times 10^{-1}$ | $8.71 \times 10^{-1}$ | $1.00$ | $8.71 \times 10^{-1}$ |
| $0$ | $20$ (not converged) | $3.62 \times 10^{-1}$ | $3.66 \times 10^{-9}$ | $9.9 \times 10^{7}$ | $1.65 \times 10^{1}$ | $4.05 \times 10^{-6}$ | $4.1 \times 10^{6}$ | $1.87 \times 10^{4}$ | $4.07 \times 10^{-3}$ | $4.6 \times 10^{6}$ | $1.87 \times 10^{4}$ |

Ours agrees with each of the $33$ printed values at $\varepsilon > 0$, and its rates with the printed rates to within $0.01$:

| $\varepsilon$ | $L^2$ rate | paper | $H^1$ rate | paper | $H^2$ rate | paper |
|---|---|---|---|---|---|---|
| $5.00 \times 10^{-1}$ | $-0.10$ | $-0.10$ | $-0.09$ | $-0.09$ | $-0.09$ | $-0.09$ |
| $1.00 \times 10^{-1}$ | $0.21$ | $0.21$ | $0.19$ | $0.19$ | $0.09$ | $0.09$ |
| $7.50 \times 10^{-2}$ | $0.52$ | $0.52$ | $0.46$ | $0.46$ | $0.20$ | $0.20$ |
| $5.00 \times 10^{-2}$ | $0.62$ | $0.62$ | $0.53$ | $0.53$ | $0.22$ | $0.22$ |
| $2.50 \times 10^{-2}$ | $0.74$ | $0.74$ | $0.61$ | $0.61$ | $0.23$ | $0.23$ |
| $1.25 \times 10^{-2}$ | $0.84$ | $0.84$ | $0.66$ | $0.66$ | $0.24$ | $0.23$ |
| $5.00 \times 10^{-3}$ | $0.90$ | $0.90$ | $0.69$ | $0.69$ | $0.24$ | $0.24$ |
| $2.50 \times 10^{-3}$ | $0.94$ | $0.94$ | $0.70$ | $0.70$ | $0.25$ | $0.25$ |
| $1.25 \times 10^{-3}$ | $0.95$ | $0.95$ | $0.72$ | $0.72$ | $0.25$ | $0.25$ |
| $5.00 \times 10^{-4}$ | $0.97$ | $0.97$ | $0.73$ | $0.73$ | $0.25$ | $0.25$ |

At $\varepsilon = 0$ Newton stopped after $20$ steps unconverged, on an iterate $0.362$ from $u_0$ in $L^2$, where the paper prints $3.66 \times 10^{-9}$ (Finding 3).

Test 1b, T25:

| $\varepsilon$ | Newton steps | $L^2$ | paper | ratio | $H^1$ | paper | ratio | $H^2$ | paper | ratio | $\lvert \cdot \rvert_2$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $7.50 \times 10^{-1}$ | $4$ | $1.80 \times 10^{-1}$ | $1.80 \times 10^{-1}$ | $1.00$ | $8.96 \times 10^{-1}$ | $8.96 \times 10^{-1}$ | $1.00$ | $5.99$ | $5.99$ | $1.00$ | $5.92$ |
| $5.00 \times 10^{-1}$ | $3$ | $1.77 \times 10^{-1}$ | $1.77 \times 10^{-1}$ | $1.00$ | $8.84 \times 10^{-1}$ | $8.84 \times 10^{-1}$ | $1.00$ | $5.98$ | $5.98$ | $1.00$ | $5.92$ |
| $1.00 \times 10^{-1}$ | $5$ | $1.03 \times 10^{-1}$ | $1.03 \times 10^{-1}$ | $1.00$ | $5.50 \times 10^{-1}$ | $5.33 \times 10^{-1}$ | $1.03$ | $4.82$ | $4.82$ | $1.00$ | $4.79$ |
| $7.50 \times 10^{-2}$ | $4$ | $8.55 \times 10^{-2}$ | $8.55 \times 10^{-2}$ | $1.00$ | $4.73 \times 10^{-1}$ | $4.43 \times 10^{-1}$ | $1.07$ | $4.54$ | $4.54$ | $1.00$ | $4.51$ |
| $5.00 \times 10^{-2}$ | $4$ | $6.40 \times 10^{-2}$ | $6.40 \times 10^{-2}$ | $1.00$ | $3.75 \times 10^{-1}$ | $3.65 \times 10^{-1}$ | $1.03$ | $4.15$ | $4.15$ | $1.00$ | $4.13$ |
| $2.50 \times 10^{-2}$ | $4$ | $3.68 \times 10^{-2}$ | $3.68 \times 10^{-2}$ | $1.00$ | $2.45 \times 10^{-1}$ | $2.35 \times 10^{-1}$ | $1.04$ | $3.55$ | $3.55$ | $1.00$ | $3.54$ |
| $1.25 \times 10^{-2}$ | $4$ | $2.03 \times 10^{-2}$ | $2.03 \times 10^{-2}$ | $1.00$ | $1.58 \times 10^{-1}$ | $1.48 \times 10^{-1}$ | $1.07$ | $3.03$ | $3.03$ | $1.00$ | $3.03$ |
| $5.00 \times 10^{-3}$ | $4$ | $8.97 \times 10^{-3}$ | $8.97 \times 10^{-3}$ | $1.00$ | $8.74 \times 10^{-2}$ | $8.14 \times 10^{-2}$ | $1.07$ | $2.45$ | $2.45$ | $1.00$ | $2.45$ |
| $2.50 \times 10^{-3}$ | $4$ | $4.76 \times 10^{-3}$ | $4.76 \times 10^{-3}$ | $1.00$ | $5.54 \times 10^{-2}$ | $5.04 \times 10^{-2}$ | $1.10$ | $2.08$ | $2.08$ | $1.00$ | $2.08$ |
| $1.25 \times 10^{-3}$ | $4$ | $2.50 \times 10^{-3}$ | $2.50 \times 10^{-3}$ | $1.00$ | $3.49 \times 10^{-2}$ | $3.09 \times 10^{-2}$ | $1.13$ | $1.76$ | $1.76$ | $1.00$ | $1.76$ |
| $5.00 \times 10^{-4}$ | $4$ | $1.05 \times 10^{-3}$ | $1.06 \times 10^{-3}$ | $0.99$ | $1.87 \times 10^{-2}$ | $1.60 \times 10^{-2}$ | $1.17$ | $1.41$ | $1.41$ | $1.00$ | $1.41$ |
| $0$ | $20$ (not converged) | $4.73 \times 10^{-1}$ | $1.69 \times 10^{-15}$ | $2.8 \times 10^{14}$ | $2.99 \times 10^{1}$ | $6.48 \times 10^{-14}$ | $4.6 \times 10^{14}$ | $3.42 \times 10^{4}$ | $5.84 \times 10^{-12}$ | $5.9 \times 10^{15}$ | $3.42 \times 10^{4}$ |

$L^2$ and $H^2$ agree with the printed digits but for $L^2$ at $5 \times 10^{-4}$, $1.05 \times 10^{-3}$ against $1.06 \times 10^{-3}$ (ours $1.0546 \times 10^{-3}$).
$H^1$ agrees at the two largest $\varepsilon$ and is $1.03$ to $1.17$ times the paper's from $\varepsilon = 0.1$ on, the ratio growing as $\varepsilon$ falls; our seminorm $\lvert \cdot \rvert_1$ (in the CSV) is $1.01$ to $1.17$ times the paper's $H^1$ there, so the paper's is neither of ours; the cause is open.
In seven of the nine rows ours and the printed value share the first and the last digit and differ in the middle one ($4.73$ against $4.43$, $3.75$ against $3.65$, $2.45$ against $2.35$, $1.58$ against $1.48$, $8.74$ against $8.14$, $5.54$ against $5.04$, $3.49$ against $3.09$); the page (p. 321) prints the values as transcribed, and the printed rates follow from them.
The printed $H^1$ rates jump, $0.65$ then $0.48$ at $\varepsilon = 0.075$ and $0.05$, where ours are $0.53$ and $0.57$; that pair is the largest difference, $0.12$:

| $\varepsilon$ | $L^2$ rate | paper | $H^1$ rate | paper | $H^2$ rate | paper |
|---|---|---|---|---|---|---|
| $5.00 \times 10^{-1}$ | $0.04$ | $0.04$ | $0.03$ | $0.03$ | $0.00$ | $0.00$ |
| $1.00 \times 10^{-1}$ | $0.34$ | $0.34$ | $0.30$ | $0.31$ | $0.13$ | $0.13$ |
| $7.50 \times 10^{-2}$ | $0.64$ | $0.64$ | $0.53$ | $0.65$ | $0.21$ | $0.21$ |
| $5.00 \times 10^{-2}$ | $0.71$ | $0.71$ | $0.57$ | $0.48$ | $0.22$ | $0.22$ |
| $2.50 \times 10^{-2}$ | $0.80$ | $0.80$ | $0.61$ | $0.64$ | $0.22$ | $0.22$ |
| $1.25 \times 10^{-2}$ | $0.86$ | $0.86$ | $0.63$ | $0.67$ | $0.23$ | $0.23$ |
| $5.00 \times 10^{-3}$ | $0.89$ | $0.89$ | $0.64$ | $0.65$ | $0.23$ | $0.23$ |
| $2.50 \times 10^{-3}$ | $0.91$ | $0.91$ | $0.66$ | $0.69$ | $0.24$ | $0.24$ |
| $1.25 \times 10^{-3}$ | $0.93$ | $0.93$ | $0.67$ | $0.71$ | $0.24$ | $0.24$ |
| $5.00 \times 10^{-4}$ | $0.94$ | $0.94$ | $0.68$ | $0.72$ | $0.24$ | $0.24$ |

At $\varepsilon = 0$ Newton stopped after $20$ steps unconverged, $0.473$ from $u_0$ in $L^2$, where the paper prints $1.69 \times 10^{-15}$ (Finding 3).

## Table 2, Tests 2a and 2b: mismatch

$u^\varepsilon - u_h^\varepsilon$ at $\varepsilon = 10^{-3}$, where $f^\varepsilon$ and the boundary value $\phi^\varepsilon$ of $\Delta u$ are manufactured so that $u^\varepsilon$ is known.
Each row is the last level of a continuation from $0.75$; the target took $4$ Newton steps on Test 2a and $3$ on Test 2b at every $n$.
The rate columns are ours on our $h = 1/n$ and the paper's printed ones.

Test 2a, $u^\varepsilon = 20 x^6 + y^6$:

| $n$ | $L^2$ | paper | rate | paper | $H^1$ | paper | rate | paper | $H^2$ | paper | rate | paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $12$ | $7.07 \times 10^{-9}$ | $4.10 \times 10^{-5}$ |  |  | $8.76 \times 10^{-7}$ | $2.69 \times 10^{-3}$ |  |  | $1.39 \times 10^{-4}$ | $1.70 \times 10^{-1}$ |  |  |
| $20$ | $3.52 \times 10^{-10}$ | $1.08 \times 10^{-6}$ | $5.87$ | $7.11$ | $6.97 \times 10^{-8}$ | $9.92 \times 10^{-5}$ | $4.96$ | $6.46$ | $1.79 \times 10^{-5}$ | $1.17 \times 10^{-2}$ | $4.01$ | $5.24$ |
| $33$ | $1.83 \times 10^{-11}$ | $3.65 \times 10^{-8}$ | $5.91$ | $6.93$ | $5.79 \times 10^{-9}$ | $5.43 \times 10^{-6}$ | $4.97$ | $5.94$ | $2.41 \times 10^{-6}$ | $9.86 \times 10^{-4}$ | $4.00$ | $5.05$ |
| $42$ | $4.39 \times 10^{-12}$ | $7.67 \times 10^{-9}$ | $5.91$ | $6.21$ | $1.74 \times 10^{-9}$ | $1.29 \times 10^{-6}$ | $4.98$ | $5.71$ | $9.20 \times 10^{-7}$ | $3.13 \times 10^{-4}$ | $4.00$ | $4.57$ |
| $62$ | $1.92 \times 10^{-12}$ | $4.51 \times 10^{-10}$ | $2.12$ | $7.09$ | $2.52 \times 10^{-10}$ | $1.09 \times 10^{-7}$ | $4.96$ | $6.19$ | $1.94 \times 10^{-7}$ | $4.04 \times 10^{-5}$ | $4.00$ | $5.13$ |
| $78$ | $3.26 \times 10^{-12}$ | $8.88 \times 10^{-11}$ | $-2.31$ | $7.38$ | $8.86 \times 10^{-11}$ | $2.44 \times 10^{-8}$ | $4.56$ | $6.80$ | $7.75 \times 10^{-8}$ | $1.19 \times 10^{-5}$ | $3.99$ | $5.56$ |

Test 2b, $u^\varepsilon = x \sin x + y \sin y$:

| $n$ | $L^2$ | paper | rate | paper | $H^1$ | paper | rate | paper | $H^2$ | paper | rate | paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $12$ | $3.60 \times 10^{-12}$ | $2.11 \times 10^{-8}$ |  |  | $4.28 \times 10^{-10}$ | $4.92 \times 10^{-7}$ |  |  | $6.63 \times 10^{-8}$ | $4.17 \times 10^{-5}$ |  |  |
| $20$ | $1.77 \times 10^{-13}$ | $5.17 \times 10^{-10}$ | $5.89$ | $7.26$ | $3.39 \times 10^{-11}$ | $1.90 \times 10^{-8}$ | $4.96$ | $6.37$ | $8.56 \times 10^{-9}$ | $2.72 \times 10^{-6}$ | $4.01$ | $5.34$ |
| $33$ | $4.18 \times 10^{-14}$ | $1.77 \times 10^{-11}$ | $2.89$ | $6.90$ | $2.83 \times 10^{-12}$ | $1.05 \times 10^{-9}$ | $4.96$ | $5.93$ | $1.16 \times 10^{-9}$ | $2.40 \times 10^{-7}$ | $4.00$ | $4.96$ |
| $42$ | $1.87 \times 10^{-13}$ | $3.60 \times 10^{-12}$ | $-6.23$ | $6.34$ | $1.60 \times 10^{-12}$ | $2.62 \times 10^{-10}$ | $2.38$ | $5.50$ | $4.76 \times 10^{-10}$ | $7.51 \times 10^{-8}$ | $3.68$ | $4.62$ |
| $62$ | $9.00 \times 10^{-13}$ | $2.03 \times 10^{-13}$ | $-4.03$ | $7.19$ | $5.73 \times 10^{-12}$ | $2.24 \times 10^{-11}$ | $-3.28$ | $6.16$ | $1.92 \times 10^{-10}$ | $9.52 \times 10^{-9}$ | $2.33$ | $5.17$ |
| $78$ | $7.37 \times 10^{-13}$ | $3.64 \times 10^{-14}$ | $0.87$ | $7.81$ | $5.92 \times 10^{-12}$ | $4.96 \times 10^{-12}$ | $-0.14$ | $6.85$ | $2.51 \times 10^{-10}$ | $2.70 \times 10^{-9}$ | $-1.16$ | $5.73$ |

Ours converges at the orders of quintic elements, $6$ in $L^2$, $5$ in $H^1$ and $4$ in $H^2$, until the errors level off, at $10^{-13}$ to $10^{-12}$ in $L^2$ (Test 2a from $n = 62$, Test 2b from $n = 33$; Test 2b's $H^1$ and $H^2$ from $n = 42$).
In every norm on Test 2a but $L^2$ from $n = 62$, and on Test 2b to $n = 33$, the paper's errors are $150$ to $5900$ times ours, and they fall one order faster, about $7$, $6$ and $5$, which the paper calls superconvergence "due to the fact that we use uniform meshes" (p. 322); at $n = 12$ ours over the paper's is $1.7 \times 10^{-4}$ in $L^2$ on both tests.
Past our floor the paper's errors keep falling: on Test 2b at $n = 62$ and $78$ its $L^2$ errors are $0.23$ and $0.05$ times ours ($3.64 \times 10^{-14}$ against $7.37 \times 10^{-13}$ at $h = 1.28 \times 10^{-2}$), and at $n = 78$ its $H^1$ error is $0.84$ times ours, the one cell of the table within a factor $2$.
So the ratio is outside $[1/2, 2]$ at every $n$ in at least two of the three norms, and Table 2 is a mismatch (Finding 4).

## Table 3, T1 with $h = \sqrt{\varepsilon}$: order of magnitude but for the first row

$\lVert u_0 - u_h^\varepsilon \rVert_{L^\infty}$ on T1, Test 1a's data, against $\varepsilon$, each row a continuation from $0.75$ on $n = \operatorname{round}(\varepsilon^{-1/2})$ cells.
The max error is over the vertices and the quadrature points; the column "at the vertices" is the vertices alone.

| $\varepsilon$ | $n$ | Newton steps | max error | at the vertices | paper | ratio | rate | paper |
|---|---|---|---|---|---|---|---|---|
| $5.00 \times 10^{-2}$ | $4$ | $4$ | $8.45 \times 10^{-2}$ | $7.91 \times 10^{-2}$ | $8.46 \times 10^{-1}$ | $0.10$ |  |  |
| $2.50 \times 10^{-2}$ | $6$ | $4$ | $4.72 \times 10^{-2}$ | $4.69 \times 10^{-2}$ | $4.71 \times 10^{-2}$ | $1.00$ | $0.84$ | $4.17$ |
| $1.25 \times 10^{-2}$ | $9$ | $4$ | $2.49 \times 10^{-2}$ | $2.49 \times 10^{-2}$ | $2.49 \times 10^{-2}$ | $1.00$ | $0.92$ | $0.92$ |
| $5.00 \times 10^{-3}$ | $14$ | $4$ | $1.04 \times 10^{-2}$ | $1.03 \times 10^{-2}$ | $1.04 \times 10^{-2}$ | $1.00$ | $0.96$ | $0.95$ |
| $2.50 \times 10^{-3}$ | $20$ | $4$ | $5.47 \times 10^{-3}$ | $5.46 \times 10^{-3}$ | $5.46 \times 10^{-3}$ | $1.00$ | $0.92$ | $0.93$ |
| $1.25 \times 10^{-3}$ | $28$ | $4$ | $2.88 \times 10^{-3}$ | $2.88 \times 10^{-3}$ | $2.88 \times 10^{-3}$ | $1.00$ | $0.92$ | $0.92$ |
| $5.00 \times 10^{-4}$ | $45$ | $4$ | $1.22 \times 10^{-3}$ | $1.22 \times 10^{-3}$ | $1.23 \times 10^{-3}$ | $1.00$ | $0.93$ | $0.93$ |
| $2.50 \times 10^{-4}$ | $63$ | $3$ | $6.36 \times 10^{-4}$ | $6.34 \times 10^{-4}$ | $6.36 \times 10^{-4}$ | $1.00$ | $0.95$ | $0.95$ |

From the second row on, ours over the paper's is $1.00$ to two digits, and the max error agrees with the printed one to the three printed digits in four rows of seven ($n = 9$, $14$, $28$, $63$) and differs by one in the last digit in the other three; the rates agree to within $0.01$ from the third row on.
The first row is a mismatch as printed: the paper's $8.46 \times 10^{-1}$ is ten times ours, $8.45 \times 10^{-2}$, and the printed rate $4.17$ of the second row follows from it; read as $8.46 \times 10^{-2}$ it would give the rate $0.84$, as ours does (Finding 6).

## Findings

### Finding 1: scikit-fem's Argyris element loses digits on fine meshes

scikit-fem's `ElementTriArgyris` (an `ElementGlobal`) builds the basis of each cell from the global monomials $x^a y^b$, $a + b \le 5$, by inverting the $21 \times 21$ matrix of its degrees of freedom on them; that matrix mixes values and first and second derivatives of monomials of degree $0$ to $5$ at points $h$ apart, and grows worse conditioned as $h$ shrinks.
`ArgyrisElement` keeps scikit-fem's degrees of freedom and its global-to-local construction, but in the scaled local coordinates $(x - c)/s$ of each cell, with the derivatives divided by $s^k$, and the scheme solves for the unknowns times $h^k$ (`docs/methods/feng_neilan.md`).
The paper's element is the Argyris element too, with the same $21$ degrees of freedom; it does not say how its basis is computed.
On the $L^2$ projection of the quintic $x^5 - 2 x^2 y^3 + y + 0.5$, which both spaces hold exactly, solved in the same equilibrated unknowns (`feng_neilan_element.csv`):

| $n$ | ours, $L^2$ | $H^2$ | max | scikit-fem, $L^2$ | $H^2$ | max |
|---|---|---|---|---|---|---|
| $8$ | $1.17 \times 10^{-13}$ | $2.09 \times 10^{-9}$ | $5.92 \times 10^{-12}$ | $1.64 \times 10^{-10}$ | $8.71 \times 10^{-7}$ | $1.38 \times 10^{-9}$ |
| $16$ | $8.47 \times 10^{-14}$ | $5.20 \times 10^{-9}$ | $8.04 \times 10^{-12}$ | $5.13 \times 10^{-9}$ | $1.03 \times 10^{-4}$ | $4.37 \times 10^{-8}$ |
| $24$ | $9.10 \times 10^{-14}$ | $1.17 \times 10^{-8}$ | $9.69 \times 10^{-12}$ | $3.93 \times 10^{-8}$ | $1.42 \times 10^{-3}$ | $5.09 \times 10^{-7}$ |
| $32$ | $1.00 \times 10^{-13}$ | $2.35 \times 10^{-8}$ | $1.38 \times 10^{-11}$ | $1.67 \times 10^{-7}$ | $1.10 \times 10^{-2}$ | $2.08 \times 10^{-6}$ |
| $48$ | $1.28 \times 10^{-13}$ | $7.24 \times 10^{-8}$ | $3.58 \times 10^{-11}$ | $1.27 \times 10^{-6}$ | $1.70 \times 10^{-1}$ | $1.57 \times 10^{-5}$ |
| $64$ | $1.24 \times 10^{-13}$ | $1.03 \times 10^{-7}$ | $4.43 \times 10^{-11}$ | $5.30 \times 10^{-6}$ | $1.27$ | $6.88 \times 10^{-5}$ |

The stock element's error grows about like $h^{-5}$, to $5.30 \times 10^{-6}$ in $L^2$ and $1.27$ in $H^2$ at $n = 64$, $10^4$ times the paper's Table 2 errors at $h = 1/62.5$ or more, while ours stays near $10^{-13}$ in $L^2$; so the stock element was not used.
`tests/test_vanishing_moment.py` keeps the comparison at $n = 32$.

### Finding 2: the issue and the survey map the paper's tests to the wrong problems

Issue #36 and the survey (`writing/notes/reviews/test-problems-survey.md`, line 194, in the research repository) give "T1 (Test 1a, 2a, 3, 4), T25 (1b, 2b, 3b)".
The paper's tests are (pp. 321-326): Test 1a and Test 4 on T1; Test 1b and Test 3a on T25 ($x^4 + y^2$); Test 2a and Test 3b on $20 x^6 + y^6$ (Test 2a with the manufactured $f^\varepsilon$ and $\phi^\varepsilon$); Test 2b on $x \sin x + y \sin y$.
Tests 2a, 2b and 3b have no T id, so the runner builds Tests 2a and 2b itself; Test 3 is in Figures 1 to 6 only and is not reproduced.
The survey's own line 92 has T25 right, "Feng-Neilan 2011 Test 1b".

### Finding 3: at $h = 0.009$ Newton at $\varepsilon = 0$ does not converge from $\varepsilon = 5 \times 10^{-4}$; on T1 three more levels reach it

The paper solves each $\varepsilon$ from the one before, "needing only 1-3 Newton iterations at the finer level" (p. 321), and its Table 1 prints an $\varepsilon = 0$ row on both tests.
From our $\varepsilon = 5 \times 10^{-4}$ level at $n = 111$, Newton at $\varepsilon = 0$ does not converge in $20$ steps on either: its last iterates are $0.362$ (T1) and $0.473$ (T25) from $u_0$ in $L^2$, with $H^2$ errors of $1.87 \times 10^{4}$ and $3.42 \times 10^{4}$.
On coarser meshes the same step converges on T1: at $n = 12$ and $24$ (`fn-quadrature.log`, cell quadrature of degree $11$, the default) its $L^2$ errors are $2.88 \times 10^{-10}$ and $4.37 \times 10^{-12}$.
From the $L^2$ projection of $u_0$ (path `projection`, a start the paper does not use), Newton at $\varepsilon = 0$ converges in one step on both, to $L^2$ errors of $3.05 \times 10^{-13}$ (T1) and $2.62 \times 10^{-13}$ (T25): the Galerkin form at $\varepsilon = 0$ has a solution next to $u_0$ at $n = 111$, and the step from $5 \times 10^{-4}$ does not reach it.
On T25 three more levels, $10^{-4}$, $10^{-5}$ and $10^{-6}$ (path `tail`), converge in $4$ steps each, and Newton at $\varepsilon = 0$ from $10^{-6}$ again stops unconverged after $20$ steps, though at $1.01 \times 10^{-7}$ in $L^2$:

| $\varepsilon$ | Newton steps | $L^2$ | $H^1$ | $H^2$ | max error | time (s) |
|---|---|---|---|---|---|---|
| $1.00 \times 10^{-4}$ | $4$ | $2.25 \times 10^{-4}$ | $6.09 \times 10^{-3}$ | $9.51 \times 10^{-1}$ | $6.13 \times 10^{-4}$ | $145$ |
| $1.00 \times 10^{-5}$ | $4$ | $2.38 \times 10^{-5}$ | $1.19 \times 10^{-3}$ | $5.34 \times 10^{-1}$ | $8.20 \times 10^{-5}$ | $248$ |
| $1.00 \times 10^{-6}$ | $4$ | $2.48 \times 10^{-6}$ | $2.46 \times 10^{-4}$ | $2.50 \times 10^{-1}$ | $1.70 \times 10^{-5}$ | $297$ |
| $0$ | $20$ (not converged) | $1.01 \times 10^{-7}$ | $7.72 \times 10^{-5}$ | $9.80 \times 10^{-2}$ | $1.36 \times 10^{-5}$ | $655$ |

On T1 the same three levels (path `tail`, after its own continuation to $5 \times 10^{-4}$) converge in $4$ steps each, and from $10^{-6}$ Newton at $\varepsilon = 0$ converges in $4$ steps, to the solution the projection start reaches, $3.05 \times 10^{-13}$ in $L^2$:

| $\varepsilon$ | Newton steps | $L^2$ | $H^1$ | $H^2$ | max error | time (s) |
|---|---|---|---|---|---|---|
| $1.00 \times 10^{-4}$ | $4$ | $1.80 \times 10^{-4}$ | $3.70 \times 10^{-3}$ | $5.83 \times 10^{-1}$ | $2.65 \times 10^{-4}$ | $101$ |
| $1.00 \times 10^{-5}$ | $4$ | $1.83 \times 10^{-5}$ | $6.68 \times 10^{-4}$ | $3.26 \times 10^{-1}$ | $2.82 \times 10^{-5}$ | $114$ |
| $1.00 \times 10^{-6}$ | $4$ | $1.84 \times 10^{-6}$ | $1.27 \times 10^{-4}$ | $1.49 \times 10^{-1}$ | $3.04 \times 10^{-6}$ | $144$ |
| $0$ | $4$ | $3.05 \times 10^{-13}$ | $2.25 \times 10^{-12}$ | $1.30 \times 10^{-9}$ | $6.93 \times 10^{-13}$ | $142$ |

From $5 \times 10^{-4}$ the step fails on T1 too, whose $f$ is positive, so that failure does not need a vanishing $f$; after the longer schedule it remains on T25 alone, whose $f = 24 x^2$ vanishes on the side $x = 0$, outside the paper's analysis, which takes $f > 0$.
So at this $h$ Newton reaches our $\varepsilon = 0$ solution on T1 only through a schedule that ends below the paper's $5 \times 10^{-4}$ or from a start the paper does not state, and that solution is $8.3 \times 10^{-5}$ times the paper's in $L^2$ (Finding 4).

### Finding 4: where the discretisation error dominates, the paper's errors are far larger than ours

On Table 1's rows with $\varepsilon > 0$ and on Table 3 the error is that of the regularisation, $u_0 - u^\varepsilon$, and ours matches the paper's: to the printed digits on Test 1a, within $17$% in Test 1b's $H^1$ and to the last digit elsewhere, and to two digits on Table 3 from its second row on, even on its coarse grids.
Where the discretisation error is all there is, it does not: on Table 2 the paper's errors are $150$ to $5900$ times ours until ours levels off, with rates one order above the quintic element's $6$, $5$, $4$; on Test 1a at $\varepsilon = 0$ the paper prints $3.66 \times 10^{-9}$ in $L^2$, where ours from the projection of $u_0$ is $3.05 \times 10^{-13}$ (Finding 3).
On Test 1b, whose $u_0$ the space holds exactly, the paper's $\varepsilon = 0$ errors are below ours instead, $1.69 \times 10^{-15}$ against $2.62 \times 10^{-13}$ in $L^2$, as on Test 2b at the finest $h$.
The paper does not state its quadrature, its boundary data, or its Newton tolerance, and any of them could add an error of its own.
A lower cell quadrature does not explain them (`fn-quadrature.log`, Test 2a at $n = 12$): degrees $8$ to $11$ give the same $L^2$ error, $7.07 \times 10^{-9}$, and degrees $6$ and $7$ give $7.91 \times 10^{-9}$; degree $5$ gives $6.57 \times 10^{-7}$ and degree $4$ $1.73 \times 10^{-6}$, still $24$ times below the paper's $4.10 \times 10^{-5}$, and from $n = 12$ to $20$ degree $4$ falls at the rate $3.3$, not $7$.
The cause is open; the rows are a mismatch.

### Finding 5: two of Table 2's mesh sizes are not $1/N$

Table 2 prints $h = 8.33 \times 10^{-2}$, $5.00 \times 10^{-2}$, $3.07 \times 10^{-2}$, $2.38 \times 10^{-2}$, $1.60 \times 10^{-2}$, $1.28 \times 10^{-2}$: $1/12$, $1/20$, $1/42$ and $1/78$ to three digits, but $1/32.6$ and $1/62.5$, which no uniform mesh of the unit square with $h = 1/N$ has.
We ran $n = 33$ and $n = 62$, $1.2$% and $0.8$% off in $h$, which at the rates of Table 2 moves an error by under $10$%, far less than the distance of every ratio in those rows from $[1/2, 2]$, so the choice does not change the verdict.

### Finding 6: a misprinted $f$, and a first row of Table 3 ten times ours

Test 1a prints $f = (1 + x^2 + y^2) e^{(x^2 + y^2)/2}$ (p. 321), but $\det D^2 u_0 = (1 + x^2 + y^2) e^{x^2 + y^2}$ for $u_0 = e^{(x^2 + y^2)/2}$; with the printed $f$, $u_0$ would not solve the problem, and ours with T1's $f$ matches every printed value of Test 1a at $\varepsilon > 0$, so the computation used the right one.
Table 3's first row prints $8.46 \times 10^{-1}$ at $\varepsilon = 5 \times 10^{-2}$, ten times ours, $8.45 \times 10^{-2}$, and the printed rate $4.17$ of the next row is computed from it, so the row is graded a mismatch as printed; every other row agrees with ours to two digits, and with the exponent $-2$ the row would be ours up to one in the last digit, with the rate $0.84$, ours.
