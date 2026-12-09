# Published finite-difference and finite-element benchmarks for the Monge-Ampere equation

This file holds the published finite-difference tables that maesolvers reproduces, in 2D and 3D, with Dirichlet data and with the transport boundary condition: sections 1 to 9 transcribe them here, section 10 the curves of a paper that prints figures only, sections 11 and 12 the tables of the two-scale method on finite elements, section 13 the tables of a mixed finite-element method, section 14 the tables of a spline element (finite-element) method, section 15 the finite-element tables of Feng-Neilan 2011, section 16 the tables of the first discretisation of the Monge-Ampere measure, on hexagonal nodes, sections 17 and 18 the tables of the C0 interior penalty method, section 19 the table of a meshfree monotone scheme for prescribed Gaussian curvature, and section 20 the definitions of the Gaussian transport problems of two neural papers, which show figures only for them.
Most of the 2D Dirichlet tables share two problems, $\det D^2 u = f$ on $(0,1)^2$ with Dirichlet data from the exact solution:
solution (a), T1: $u = \exp(\lvert x \rvert^2 / 2)$, $f = (1 + \lvert x \rvert^2) \exp(\lvert x \rvert^2)$;
solution (b), T2: $u = -\sqrt{2 - \lvert x \rvert^2}$, $f = 2 (2 - \lvert x \rvert^2)^{-2}$, gradient unbounded at the corner $(1,1)$.

All numbers below were copied from the journal versions, read from local PDF copies in the Zotero library.
Each value was checked against a rendered image of the printed page.
The arXiv and Numdam links are public equivalents; their tables were not checked against the journal tables.
Values keep the printed scaling (for example $24.45 \times 10^{-5}$, not $2.445 \times 10^{-4}$).
A "--" means the paper printed a dash: the run was not done, or it was too slow to report.
The neural sources are transcribed next to their comparison: Nystrom-Vestberg 2023 in `penalty_mlp.md` (the penalty MLP) and `icnn.md` (the input convex network), Caboussat-Peruso 2025 in `icnn.md` (T12) and section 20 below (the definitions of T14, T15a and T15b), Hu-Jin-Li 2025 in `kan.md` (the Legendre-KAN, Tables 4.1 to 4.8), Caboussat-Leclercq-Peruso 2026 (Table 2, T1 and T1b) in `deep_ritz_splitting.md`, and Hu-Jin-Li 2026 in `c_pinn.md` (Table 4.8, T1).

## Grid convention (settled by ADR 0001)

ADR 0001 settles the convention at $h = 1/N$, $N$ cells per side: on T1 at $N = 31$ only $h = 1/N$ matches the published $7.14 \times 10^{-5}$ (`standard_fd.md`, Finding 1).
The quotes below are what the papers say; the two lines on BFO 2010 Table 7 and Froese-Oberman 2013 list the tables that count nodes instead.

Benamou-Froese-Oberman 2010, Section 3.3, says verbatim: "The solutions are computed on an $N \times N$ grid ... By convention, $h$ is the spatial discretization parameter $h = L/N$ where $L$ is the length of one side of the square domain."
Froese-Oberman JCP 2011, Section 8, says only: "These computations are performed on an $N \times N$ grid on the square $[0, 1]^2$."
Froese-Oberman SIAM 2011, Section 6, says only: "We perform the computations using a 17 point stencil on an $N \times N$ grid on a square."
SIAM Table 2 adds: "Here $M = N^2$ is the total number of grid points."
None of the 2011 papers defines $h$ in terms of $N$.
The odd $N$ values ($21$, $41$, ...; $31$, $63$, $127$, $255$) suggest $N$ points per side including the boundary, so $h = 1/(N-1)$, but no paper says so.
The check that decided it: the standard-scheme max error for (a) at $N = 31$ is $7.14 \times 10^{-5}$, which tells $h = 1/(N-1)$ apart from $h = 1/N$ or $h = 1/(N+1)$.
One table does not follow $h = L/N$: on $[-1, 1]^2$, BFO 2010 Table 7 matches our solvers at $n = N - 1$ cells (`standard_fd.md`, Finding 3).
Froese-Oberman 2013 (section 5 below) counts nodes too, in every table: its values match $n = N - 1$ cells (`filtered.md`, Finding 1).
Froese 2017 (section 19) states its spacing $h$ directly, "a uniform Cartesian grid with spacing $h$", with $h = 2^{-3}$ to $2^{-7}$; on its half disc that is $n = 1/h$ cells across the shorter side of the bounding box, and the fit agrees: T59 at $h = 2^{-3}$ is $9.449 \times 10^{-2}$ against the printed $9.45 \times 10^{-2}$ (`froese_meshfree.md`).

## 1. Benamou, Froese, Oberman (2010)

J.-D. Benamou, B. D. Froese, A. M. Oberman, "Two numerical methods for the elliptic Monge-Ampere equation", ESAIM: M2AN 44 (2010) 737-758, DOI 10.1051/m2an/2010017.
Read: local journal PDF (Zotero item RLL6V439).
Open copy: https://www.numdam.org/item/M2AN_2010__44_4_737_0 (Numdam, not checked).
No arXiv version was found.

Methods: both solve the same standard 9-point central-difference discretisation $(D_{xx} u)(D_{yy} u) - (D_{xy} u)^2 = f$, with $D_{xy}$ on the four diagonal neighbours divided by $4h^2$.
(M1) is the explicit Gauss-Seidel iteration: at each point solve the local quadratic for $u_{ij}$ and take the smaller root.
(M2) is the Poisson iteration: $\Delta u^{n+1} = \sqrt{(u^n_{xx})^2 + (u^n_{yy})^2 + 2 (u^n_{xy})^2 + 2f}$, with central differences and Dirichlet data.
The paper states that both methods reach the same discrete solution, so the error depends only on $N$ (Section 3, item 1).
Stopping rule: the max difference between two successive iterates is less than $10^{-14}$.
Initial guess for the timings: the solution of $u_{xx} + u_{yy} = \sqrt{2f}$.

Name map for this paper:
- Solution (a) is Section 4.1, "An exact radial solution".
- Solution (b) is Section 5.4, "Surface of ball", on the domain $[0,1] \times [0,1]$.
- Watch out: Section 4.2 is titled "Blow-up at boundary", but it is a different solution, $u = (2 \sqrt{2}/3)(x^2+y^2)^{3/4}$, $f = 1/\sqrt{x^2+y^2}$, where $f$ blows up at the corner $(0,0)$. Its Table 3 is not a table for (b).

The paper prints no error table for (a) or (b).
For (a), the error is only shown in Figure 2(a), and the text says the accuracy is $O(h^2)$.
For (b), the error is only shown in Figure 8(b), with the label "Slope $\sim -0.45$", and the text says "the convergence rate is about $.5$".
The tables for (a) and (b) give iteration counts and CPU time only.

### Solution (a): Table 2, computation times on an $N \times N$ grid

The paper skips rows between $N = 261$ and $N = 341$ (printed as a vertical ellipsis).

| $N$ | Iterations (M1) | Iterations (M2) | CPU time s (M1) | CPU time s (M2) |
|---|---|---|---|---|
| $21$ | $1014$ | $54$ | $0.9$ | $0.1$ |
| $81$ | $14\thinspace 621$ | $59$ | $39.8$ | $3.4$ |
| $141$ | $42\thinspace 746$ | $60$ | $350.0$ | $11.7$ |
| $201$ | $84\thinspace 611$ | $60$ | $1540.0$ | $27.2$ |
| $261$ | -- | $65$ | -- | $57.8$ |
| ... | ... | ... | ... | ... |
| $341$ | -- | $65$ | -- | $118.0$ |
| $421$ | -- | $78$ | -- | $249.0$ |
| $501$ | -- | $151$ | -- | $804.0$ |
| $581$ | -- | $284$ | -- | $2120.0$ |

Table 1 also gives the CPU time ratio (M1)/(M2) for (a) (Section 4.1 column): $6.3$, $4.1$, $7.7$, $11.7$, $14.1$, $23.5$, $29.9$ at $N = 21$, $41$, $61$, $81$, $101$, $121$, $141$.

### Solution (b): Table 9, computation times on an $N \times N$ grid

| $N$ | Iterations (M1) | Iterations (M2) | CPU time s (M1) | CPU time s (M2) |
|---|---|---|---|---|
| $21$ | $1009$ | $67$ | $0.2$ | $0.2$ |
| $41$ | $3833$ | $79$ | $1.9$ | $1.0$ |
| $61$ | $8343$ | $89$ | $8.5$ | $2.7$ |
| $81$ | $14\thinspace 480$ | $99$ | $26.3$ | $5.2$ |
| $101$ | $22\thinspace 189$ | $106$ | $60.2$ | $10.0$ |
| $121$ | $31\thinspace 445$ | $113$ | $120.1$ | $15.0$ |
| $141$ | $42\thinspace 202$ | $119$ | $218.3$ | $21.3$ |

### T7 (Section 5.3): Table 7, minimum value of $u$ when $f = 1$ with constant boundary values $1$ on an $N \times N$ grid

| $N$ | (M1), (M2) | 9-point stencil | 17-point stencil | 33-point stencil |
|---|---|---|---|---|
| $21$ | $0.2892$ | $0.3115$ | $0.2815$ | $0.2839$ |
| $41$ | $0.2734$ | $0.3090$ | $0.2807$ | $0.2732$ |
| $61$ | $0.2682$ | $0.3082$ | $0.2803$ | $0.2711$ |
| $81$ | $0.2655$ | $0.3078$ | $0.2802$ | $0.2704$ |
| $101$ | $0.2639$ | $0.3076$ | $0.2800$ | $0.2700$ |
| $121$ | $0.2629$ | $0.3075$ | $0.2798$ | $0.2697$ |
| $141$ | $0.2621$ | $0.3074$ | $0.2796$ | $0.2695$ |

### T7 (Section 5.3): Table 8, computation times

| $N$ | Iterations (M1) | Iterations (M2) | CPU time (s) (M1) | CPU time (s) (M2) |
|---|---|---|---|---|
| $21$ | $1615$ | $535$ | $0.1$ | $1.7$ |
| $41$ | $6366$ | $1917$ | $0.6$ | $33.6$ |
| $61$ | $14\thinspace 049$ | $4070$ | $2.8$ | $254.0$ |
| $81$ | $24\thinspace 560$ | $6944$ | $8.1$ | $1170.0$ |
| $101$ | $37\thinspace 824$ | $10\thinspace 503$ | $19.9$ | $3730.0$ |
| $121$ | $53\thinspace 778$ | $14\thinspace 711$ | $41.2$ | $6820.0$ |
| $141$ | $72\thinspace 377$ | $19\thinspace 571$ | $99.7$ | $8560.0$ |

Our comparison, and the node-count convention of Table 7: `standard_fd.md`, section "T7" and Finding 3.

### Other test solutions in this paper

- Section 4.2: $u = (2 \sqrt{2}/3)(x^2+y^2)^{3/4}$ on $[0,1]^2$, $f = 1/\sqrt{x^2+y^2}$; max error in Table 3 ($5.5 \times 10^{-4}$ at $N = 21$ to $1.5 \times 10^{-5}$ at $N = 221$), order $1.5$.
- Section 5.1: solution (a) with high-frequency sinusoidal noise added to $f$ and to the boundary data (Table 5, times only).
- Section 5.2: discontinuous $f$ ($1$ outside a circle of radius $0.16$ about $(0.5,0.5)$, $0$ inside), $u = \max(\lvert x - (0.5,0.5) \rvert^2 / 2, 0.08)$ (Table 6, times only).
- Section 5.3 (T7): $f = 1$ with boundary value $1$ on $[-1,1]^2$, no exact solution; Tables 7 and 8 above; the 9-, 17- and 33-point columns of Table 7 are the monotone wide-stencil method of the paper's reference [21].
- Section 6.1: the cone $u = \sqrt{x^2+y^2}$, $f = 4/h^2$ at the origin grid point; max error in Tables 10 and 13, order about $0.8$.
- Section 6.2: $u = \lvert x \rvert$, $f = 0$; the discrete error goes to zero (Table 12, times only).

### Caveat on the printed solution (maesolvers catalogue, T4)

- Section 5.2 (T4): the printed $u = \max(\lvert x - x_0 \rvert^2 / 2, 0.08)$ does not solve the printed problem.
  Its gradient jumps from $0$ to the radial vector of length $0.4$ on the circle $r = 0.4$, so its Monge-Ampere measure has a singular part of mass $0.16 \pi$ on that circle, and the printed $f$ (integral $1 - 0.16 \pi$ on the unit square) omits it.
  A correct solver of the printed $f$ with the trace of the printed $u$ as Dirichlet data converges to a different function, with no known closed form, so the printed $u$ is no reference for an error.
  The catalogue's T4 keeps the printed $f$ and replaces $u$ with the $C^1$ radial Alexandrov solution of that $f$, $0.08$ on the disk and $0.08 + (r s - 0.16 \ln((r + s)/0.4))/2$ with $s = \sqrt{r^2 - 0.16}$ beyond, and takes its Dirichlet data from it; so T4's boundary data differ from the paper's.
  `tests/test_catalogue.py` checks that the area of $\nabla u(\Omega)$ equals the integral of $f$, which fails for the printed $u$ (area $1$ against $1 - 0.16 \pi$).

## 2. Froese, Oberman, SIAM J. Numer. Anal. (2011)

B. D. Froese, A. M. Oberman, "Convergent finite difference solvers for viscosity solutions of the elliptic Monge-Ampere equation in dimensions two and higher", SIAM J. Numer. Anal. 49 (2011) 1692-1714, DOI 10.1137/100803092.
Read: local journal PDF from the Zotero folder (two copies of the same journal version).
Open copy: https://arxiv.org/abs/1007.0765 (not checked).

Method: a wide-stencil monotone discretisation $MA_M[u] = \min$ over orthogonal grid-direction pairs $(\nu_1, \nu_2)$ of the product of the positive parts of $D_{\nu \nu} u$.
Section 3.5 defines a regularised scheme $MA^\delta$, with $\max^\delta(a, b) = (a + b + \sqrt{(a - b)^2 + \delta^2})/2$ and $\min^\delta$ likewise ($\delta^2$ read in arXiv 1007.0765; the journal text layer garbles it), the positive parts $\max^\delta(D u, 0)$ and the minimum over pairs a succession of $\min^\delta$; Theorem 9 proves that Newton converges for $MA^\delta$.
No value of $\delta$ is printed, and Section 5 states Newton for $MA_M$ itself, with Danskin's theorem for the Jacobian, so the tables need not come from $MA^\delta$.
The equations are solved by damped Newton, with the step reduced until the residual decreases.
The linear systems are solved by MATLAB backslash (sparse LU).
The initial guess is one step of the semi-implicit scheme, $\Delta u^0 = \sqrt{2f}$ in 2D, convexified only for the most singular example.
The Jacobian is regularised by $u_{\nu \nu} \to \max(u_{\nu \nu}, \epsilon)$, with $\epsilon = 10^{-8} / (2 dx^2)$ (Section 5.3, read from the page image; the text layer garbles it).
Section 6 uses a 17-point stencil for Table 1; Table 3 also uses 9- and 33-point stencils.
No Newton stopping tolerance is stated.
The "F.D." columns of Table 3 are the standard 9-point scheme "using the results of [5]" ([5] is Benamou-Froese-Oberman 2010).
That $N$ sequence does not appear in the 2010 paper's tables, so these values were recomputed for this paper, not copied from 2010.
The same applies to the Poisson and Gauss-Seidel CPU columns of Table 1.

Name map for this paper:
- Solution (a) is $C^2$ example, eq. (10).
- Solution (b) is "Example with blowup", eq. (12).

### Solution (a), $C^2$ example (10)

Table 3: max error.

| $N$ | Monotone 9 Point | Monotone 17 Point | Monotone 33 Point | Standard F.D. |
|---|---|---|---|---|
| $31$ | $17.9 \times 10^{-4}$ | $8.9 \times 10^{-4}$ | $7.0 \times 10^{-4}$ | $7.14 \times 10^{-5}$ |
| $63$ | $16.2 \times 10^{-4}$ | $5.1 \times 10^{-4}$ | $3.1 \times 10^{-4}$ | $1.73 \times 10^{-5}$ |
| $127$ | $15.9 \times 10^{-4}$ | $4.6 \times 10^{-4}$ | $1.8 \times 10^{-4}$ | $4.3 \times 10^{-6}$ |
| $255$ | $15.9 \times 10^{-4}$ | $4.4 \times 10^{-4}$ | $1.5 \times 10^{-4}$ | $1.1 \times 10^{-6}$ |
| $361$ | $15.9 \times 10^{-4}$ | $4.4 \times 10^{-4}$ | $1.5 \times 10^{-4}$ | $0.5 \times 10^{-6}$ |

Table 1: Newton on the 17-point monotone scheme; Poisson and Gauss-Seidel are the 2010 methods (M2) and (M1).

| $N$ | Newton iterations | CPU s Newton | CPU s Poisson | CPU s Gauss-Seidel |
|---|---|---|---|---|
| $31$ | $3$ | $0.2$ | $0.7$ | $2.2$ |
| $63$ | $6$ | $0.9$ | $1.9$ | $15.0$ |
| $127$ | $7$ | $4.9$ | $9.6$ | $236.7$ |
| $255$ | $7$ | $43.5$ | $52.6$ | -- |
| $361$ | $7$ | $172.8$ | $162.6$ | -- |

### Solution (b), "Example with blowup (12)"

Table 3: max error.

| $N$ | Monotone 9 Point | Monotone 17 Point | Monotone 33 Point | Standard F.D. |
|---|---|---|---|---|
| $31$ | $1.7 \times 10^{-3}$ | $1.7 \times 10^{-3}$ | $1.7 \times 10^{-3}$ | $17.15 \times 10^{-3}$ |
| $63$ | $0.9 \times 10^{-3}$ | $0.6 \times 10^{-3}$ | $0.6 \times 10^{-3}$ | $12.53 \times 10^{-3}$ |
| $127$ | $0.8 \times 10^{-3}$ | $0.3 \times 10^{-3}$ | $0.2 \times 10^{-3}$ | $9.00 \times 10^{-3}$ |
| $255$ | $0.8 \times 10^{-3}$ | $0.3 \times 10^{-3}$ | $0.2 \times 10^{-3}$ | $6.42 \times 10^{-3}$ |
| $361$ | $0.8 \times 10^{-3}$ | $0.3 \times 10^{-3}$ | $0.2 \times 10^{-3}$ | $5.41 \times 10^{-3}$ |

Table 1: Newton on the 17-point monotone scheme.

| $N$ | Newton iterations | CPU s Newton | CPU s Poisson | CPU s Gauss-Seidel |
|---|---|---|---|---|
| $31$ | $4$ | $0.3$ | $0.5$ | $0.8$ |
| $63$ | $4$ | $0.5$ | $2.9$ | $19.4$ |
| $127$ | $5$ | $3.7$ | $17.7$ | $293.3$ |
| $255$ | $7$ | $41.4$ | $128.2$ | -- |
| $361$ | $9$ | $184.1$ | $374.5$ | -- |

Table 2 gives the CPU time scaling, with $M = N^2$: Gauss-Seidel about $O(M^{1.8})$ on $C^{2,\alpha}$ and $O(M^{1.9})$ on $C^{1,\alpha}$; Poisson about $O(M^{1.4})$, "blowup" on less regular solutions; Newton about $O(M^{1.3})$ for all regularities.

### $C^1$ example (11), T20 in the catalogue

Table 3: max error; the F.D. column prints a dash at $N = 255$ and $361$.

| $N$ | Monotone 9 Point | Monotone 17 Point | Monotone 33 Point | F.D. |
|---|---|---|---|---|
| $31$ | $3.0 \times 10^{-3}$ | $1.7 \times 10^{-3}$ | $1.5 \times 10^{-3}$ | $2.6 \times 10^{-4}$ |
| $63$ | $2.5 \times 10^{-3}$ | $1.0 \times 10^{-3}$ | $0.6 \times 10^{-3}$ | $1.5 \times 10^{-4}$ |
| $127$ | $2.3 \times 10^{-3}$ | $0.8 \times 10^{-3}$ | $0.3 \times 10^{-3}$ | $0.6 \times 10^{-4}$ |
| $255$ | $2.2 \times 10^{-3}$ | $0.7 \times 10^{-3}$ | $0.3 \times 10^{-3}$ | -- |
| $361$ | $2.2 \times 10^{-3}$ | $0.7 \times 10^{-3}$ | $0.3 \times 10^{-3}$ | -- |

Table 1, Newton iterations on the 17-point scheme: $4$, $7$, $11$, $16$, $20$ at $N = 31$, $63$, $127$, $255$, $361$.

### $C^{0,1}$ (Lipschitz) example (13), the cone T21

Table 3: max error; the Standard F.D. column prints a dash at $N = 255$ and $361$.
$f$ is the Dirac mass $\pi \delta_{x_0}$ averaged over the disk $\lvert x - x_0 \rvert \le h/2$: $4/h^2$ there, $0$ elsewhere (Section 6.1).

| $N$ | Monotone 9 Point | Monotone 17 Point | Monotone 33 Point | Standard F.D. |
|---|---|---|---|---|
| $31$ | $12 \times 10^{-3}$ | $3 \times 10^{-3}$ | $3 \times 10^{-3}$ | $10 \times 10^{-3}$ |
| $63$ | $11 \times 10^{-3}$ | $3 \times 10^{-3}$ | $2 \times 10^{-3}$ | $6 \times 10^{-3}$ |
| $127$ | $11 \times 10^{-3}$ | $4 \times 10^{-3}$ | $2 \times 10^{-3}$ | $3 \times 10^{-3}$ |
| $255$ | $11 \times 10^{-3}$ | $4 \times 10^{-3}$ | $1 \times 10^{-3}$ | -- |
| $361$ | $11 \times 10^{-3}$ | $4 \times 10^{-3}$ | $1 \times 10^{-3}$ | -- |

Table 1, Newton iterations on the 17-point scheme: $9$, $15$, $32$, $34$, $29$ at $N = 31$, $63$, $127$, $255$, $361$.

### Other test solutions in this paper

- $C^1$ example (11): $u = ((\lvert x - x_0 \rvert - 0.2)^+)^2 / 2$, $f = (1 - 0.2/\lvert x - x_0 \rvert)^+$, $x_0 = (0.5, 0.5)$.
- $C^{0,1}$ (Lipschitz) example (13): the cone $u = \lvert x - x_0 \rvert$, $f = \pi \delta_{x_0}$, discretised as $4/h^2$ on $\lvert x - x_0 \rvert \le h/2$.
- 3D (Table 4, 19-point stencil, $N^3$ grid on $[0,1]^3$): $u = \exp(\lvert x \rvert^2/2)$ with $f = (1+\lvert x \rvert^2) \exp(3\lvert x \rvert^2/2)$; a $C^1$ example; and the ball $u = -\sqrt{3 - \lvert x \rvert^2}$, $f = 3 (3 - \lvert x \rvert^2)^{-5/2}$.

### Table 4, three dimensions (`monotone19.md`)

Section 7: "These computations are done using a 19 point stencil on an $N^3$ grid on the square $[0, 1]^3$", by Newton's method; $x_0 = (.5, .5, .5)$.
$N^3$ grid does not say whether $N$ counts nodes or cells per side.
The examples: (14) $u = \exp(\lvert x \rvert^2/2)$, $f = (1 + \lvert x \rvert^2) \exp(3 \lvert x \rvert^2/2)$, T9 in the catalogue; (15) $u = ((\lvert x - x_0 \rvert - 0.2)^+)^2 / 2$, $f = 1 - 0.4/\lvert x - x_0 \rvert + 0.04/\lvert x - x_0 \rvert^2$ for $\lvert x - x_0 \rvert > 0.2$ and $0$ otherwise, no T id (`C1_3D` in `run_monotone19.py`); (16) $u = -\sqrt{3 - \lvert x \rvert^2}$, $f = 3 (3 - \lvert x \rvert^2)^{-5/2}$, T22.
Max error, Newton iterations and CPU seconds, as printed (checked against the page image, p. 1712):

| $N$ | (14) max error | its | CPU s | (15) max error | its | CPU s | (16) max error | its | CPU s |
|---|---|---|---|---|---|---|---|---|---|
| $7$ | $0.0151$ | $2$ | $0.1$ | $0.0034$ | $1$ | $0.02$ | $9.6 \times 10^{-3}$ | $1$ | $0.02$ |
| $11$ | $0.0140$ | $3$ | $0.1$ | $0.0022$ | $1$ | $0.06$ | $5.3 \times 10^{-3}$ | $3$ | $0.12$ |
| $15$ | $0.0132$ | $5$ | $0.5$ | $0.0019$ | $1$ | $0.17$ | $4.7 \times 10^{-3}$ | $3$ | $0.34$ |
| $21$ | $0.0127$ | $6$ | $3.6$ | $0.0020$ | $2$ | $1.42$ | $4.3 \times 10^{-3}$ | $6$ | $3.65$ |
| $31$ | $0.0125$ | $5$ | $34.7$ | $0.0019$ | $2$ | $16.70$ | $3.9 \times 10^{-3}$ | $8$ | $54.70$ |

## 3. Froese, Oberman, J. Comput. Phys. (2011)

B. D. Froese, A. M. Oberman, "Fast finite difference solvers for singular solutions of the elliptic Monge-Ampere equation", J. Comput. Phys. 230 (2011) 818-834, DOI 10.1016/j.jcp.2010.10.020.
Read: local journal PDF (Zotero item N9IMUP7B).
Open copy: https://arxiv.org/abs/1006.5748 (not checked).

Methods: three discretisations, each solved by damped Newton.
"Standard" is the natural 9-point scheme ($MA_N$).
"Monotone" is the wide-stencil scheme ($MA_M$) with a 17-point stencil.
"Hybrid" is $w(x) MA_N + (1 - w(x)) MA_M$, with the weight $w$ fixed a priori: $w = 0$ near possible singular sets ($f$ near $0$ or infinity, or a flat or non-smooth boundary), and $w$ goes to $1$ elsewhere.
On the square, the monotone scheme is used near the boundary, so the hybrid scheme is less accurate than the standard one for (a).
The linear systems are solved by LU decomposition.
The initial guess is one semi-implicit step followed by a convex envelope on a coarse grid, interpolated to the fine grid.
The Jacobian is regularised by $u_{mm} \to \max(u_{mm}, \epsilon)$, with $\epsilon = 10^{-8} / (2 dx^2)$ as in the SIAM paper (Section 7.2).
Hardware: a laptop with a $2$ GHz Intel processor, MATLAB, Windows Vista.
No Newton stopping tolerance is stated.
Section 8.1 reports that Newton on the standard scheme fails for solution (b): started from the exact solution, after two iterations it oscillates and becomes non-convex (Fig. 2).
The "Standard" column of Table 3 is credited to [29], which is Benamou-Froese-Oberman 2010, so it comes from the (M1)/(M2) iterations, not from Newton.
That $N$ sequence does not appear in the 2010 paper's tables, so these values were recomputed, not copied.
The same applies to the Poisson and Gauss-Seidel CPU columns of Table 1.
Where the two 2011 papers share $N$ values, their standard-scheme errors agree (for (a) at $N = 127$, $0.43 \times 10^{-5}$ here and $4.3 \times 10^{-6}$ in SIAM).

Name map for this paper:
- Solution (a) is $C^2$ Example, eq. (14).
- Solution (b) is "Example with blow-up", eq. (16); it is also the Section 8.1 example.

### Solution (a), $C^2$ Example (14)

Table 3: maximum error.

| $N$ | Standard | Monotone | Hybrid |
|---|---|---|---|
| $31$ | $7.14 \times 10^{-5}$ | $89.09 \times 10^{-5}$ | $24.45 \times 10^{-5}$ |
| $45$ | $3.39 \times 10^{-5}$ | $60.50 \times 10^{-5}$ | $15.29 \times 10^{-5}$ |
| $63$ | $1.73 \times 10^{-5}$ | $50.88 \times 10^{-5}$ | $9.06 \times 10^{-5}$ |
| $89$ | $0.87 \times 10^{-5}$ | $47.51 \times 10^{-5}$ | $5.32 \times 10^{-5}$ |
| $127$ | $0.43 \times 10^{-5}$ | $45.53 \times 10^{-5}$ | $3.02 \times 10^{-5}$ |
| $181$ | $0.21 \times 10^{-5}$ | $44.65 \times 10^{-5}$ | $1.61 \times 10^{-5}$ |
| $255$ | $0.11 \times 10^{-5}$ | $44.22 \times 10^{-5}$ | $0.87 \times 10^{-5}$ |
| $361$ | $0.05 \times 10^{-5}$ | $44.00 \times 10^{-5}$ | $0.46 \times 10^{-5}$ |

Table 1: Newton on the hybrid scheme; Poisson and Gauss-Seidel are the 2010 methods (M2) and (M1).

| $N$ | Newton iterations | CPU s Newton | CPU s Poisson | CPU s Gauss-Seidel |
|---|---|---|---|---|
| $31$ | $3$ | $0.2$ | $0.7$ | $2.2$ |
| $45$ | $4$ | $0.2$ | $1.1$ | $4.1$ |
| $63$ | $4$ | $0.4$ | $1.9$ | $15.0$ |
| $89$ | $4$ | $1.0$ | $4.8$ | $57.6$ |
| $127$ | $5$ | $2.9$ | $9.6$ | $236.7$ |
| $181$ | $5$ | $9.0$ | $23.2$ | $1004.0$ |
| $255$ | $5$ | $30.5$ | $52.6$ | -- |
| $361$ | $6$ | $131.4$ | $162.6$ | -- |

### Solution (b), "Example with blow-up (16)"

Table 3: maximum error.
The text gives the rates: hybrid $O(h^{1.5})$, standard $O(h^{0.5})$, monotone limited by the stencil width.

| $N$ | Standard | Monotone | Hybrid |
|---|---|---|---|
| $31$ | $17.15 \times 10^{-3}$ | $1.74 \times 10^{-3}$ | $1.74 \times 10^{-3}$ |
| $45$ | $14.59 \times 10^{-3}$ | $0.98 \times 10^{-3}$ | $0.98 \times 10^{-3}$ |
| $63$ | $12.53 \times 10^{-3}$ | $0.59 \times 10^{-3}$ | $0.59 \times 10^{-3}$ |
| $89$ | $10.67 \times 10^{-3}$ | $0.37 \times 10^{-3}$ | $0.35 \times 10^{-3}$ |
| $127$ | $9.00 \times 10^{-3}$ | $0.35 \times 10^{-3}$ | $0.20 \times 10^{-3}$ |
| $181$ | $7.59 \times 10^{-3}$ | $0.34 \times 10^{-3}$ | $0.12 \times 10^{-3}$ |
| $255$ | $6.42 \times 10^{-3}$ | $0.33 \times 10^{-3}$ | $0.07 \times 10^{-3}$ |
| $361$ | $5.41 \times 10^{-3}$ | $0.33 \times 10^{-3}$ | $0.04 \times 10^{-3}$ |

Table 1: Newton on the hybrid scheme.

| $N$ | Newton iterations | CPU s Newton | CPU s Poisson | CPU s Gauss-Seidel |
|---|---|---|---|---|
| $31$ | $4$ | $0.2$ | $0.5$ | $0.8$ |
| $45$ | $4$ | $0.4$ | $1.4$ | $5.3$ |
| $63$ | $4$ | $0.7$ | $2.9$ | $19.4$ |
| $89$ | $5$ | $1.8$ | $8.1$ | $74.1$ |
| $127$ | $7$ | $5.1$ | $17.7$ | $293.3$ |
| $181$ | $7$ | $12.9$ | $51.4$ | $1637.1$ |
| $255$ | $7$ | $36.1$ | $128.2$ | -- |
| $361$ | $8$ | $152.9$ | $374.5$ | -- |

Table 2 gives the same CPU time scalings as the SIAM paper (Newton about $O(M^{1.3})$, $M = N^2$).

### $C^1$ Example (15), T20 in the catalogue

Table 3: maximum error; the Standard column prints a dash at $N = 255$ and $361$.

| $N$ | Standard | Monotone | Hybrid |
|---|---|---|---|
| $31$ | $2.6 \times 10^{-4}$ | $17.5 \times 10^{-4}$ | $12.2 \times 10^{-4}$ |
| $45$ | $1.8 \times 10^{-4}$ | $11.6 \times 10^{-4}$ | $5.9 \times 10^{-4}$ |
| $63$ | $1.5 \times 10^{-4}$ | $9.8 \times 10^{-4}$ | $4.2 \times 10^{-4}$ |
| $89$ | $0.9 \times 10^{-4}$ | $8.4 \times 10^{-4}$ | $2.6 \times 10^{-4}$ |
| $127$ | $0.6 \times 10^{-4}$ | $7.9 \times 10^{-4}$ | $2.0 \times 10^{-4}$ |
| $181$ | $0.4 \times 10^{-4}$ | $7.4 \times 10^{-4}$ | $1.2 \times 10^{-4}$ |
| $255$ | -- | $7.2 \times 10^{-4}$ | $1.0 \times 10^{-4}$ |
| $361$ | -- | $7.0 \times 10^{-4}$ | $0.7 \times 10^{-4}$ |

### $C^{0,1}$ (Lipschitz) Example (17), the cone T21

Table 3: maximum error; the Standard column prints a dash at $N = 255$ and $361$.

| $N$ | Standard | Monotone | Hybrid |
|---|---|---|---|
| $31$ | $10 \times 10^{-3}$ | $3 \times 10^{-3}$ | $3 \times 10^{-3}$ |
| $45$ | $8 \times 10^{-3}$ | $3 \times 10^{-3}$ | $3 \times 10^{-3}$ |
| $63$ | $6 \times 10^{-3}$ | $3 \times 10^{-3}$ | $3 \times 10^{-3}$ |
| $89$ | $4 \times 10^{-3}$ | $4 \times 10^{-3}$ | $4 \times 10^{-3}$ |
| $127$ | $3 \times 10^{-3}$ | $4 \times 10^{-3}$ | $4 \times 10^{-3}$ |
| $181$ | $2 \times 10^{-3}$ | $4 \times 10^{-3}$ | $4 \times 10^{-3}$ |
| $255$ | -- | $4 \times 10^{-3}$ | $4 \times 10^{-3}$ |
| $361$ | -- | $4 \times 10^{-3}$ | $4 \times 10^{-3}$ |

### Other test solutions in this paper

- $C^1$ Example (15): $u = ((\lvert x - x_0 \rvert - 0.2)^+)^2 / 2$, $f = (1 - 0.2/\lvert x - x_0 \rvert)^+$, $x_0 = (0.5, 0.5)$; hybrid accuracy $O(h)$.
- $C^{0,1}$ (Lipschitz) Example (17): the cone centred at $x_0$ with $f = \pi \delta_{x_0}$, discretised as $4/h^2$ on $\lvert x - x_0 \rvert \le h/2$; the hybrid scheme equals the monotone scheme there.
- 3D (Table 4, hybrid Newton, 19-point stencil, $N^3$ grid on $[0,1]^3$): $\exp(\lvert x \rvert^2/2)$, a $C^1$ example, and the ball $-\sqrt{3 - \lvert x \rvert^2}$.

### Table 4, three dimensions, hybrid scheme (`monotone19.md`, cross-check only)

Section 9: "These computations are performed on an $N \times N \times N$ grid on the square $[0, 1]^3$. The monotone scheme used a 19 point stencil."
The examples are the SIAM paper's (14), (15) and (16), numbered (18), (19) and (20) here; the paper calls the single Newton step on (19) "simply an artifact".
Max error, Newton iterations and CPU seconds of the hybrid Newton's method, as printed (text layer of the PDF, p. 831):

| $N$ | (18) max error | its | CPU s | (19) max error | its | CPU s | (20) max error | its | CPU s |
|---|---|---|---|---|---|---|---|---|---|
| $7$ | $0.0151$ | $2$ | $0.04$ | $0.0034$ | $1$ | $0.02$ | $9.6 \times 10^{-3}$ | $1$ | $0.03$ |
| $11$ | $0.0140$ | $3$ | $0.10$ | $0.0022$ | $1$ | $0.09$ | $5.2 \times 10^{-3}$ | $3$ | $0.11$ |
| $15$ | $0.0129$ | $5$ | $0.71$ | $0.0016$ | $1$ | $0.22$ | $4.6 \times 10^{-3}$ | $3$ | $0.48$ |
| $21$ | $0.0121$ | $6$ | $6.72$ | $0.0009$ | $1$ | $1.03$ | $4.0 \times 10^{-3}$ | $6$ | $7.42$ |
| $31$ | $0.0111$ | $5$ | $86.63$ | $0.0005$ | $1$ | $17.12$ | $2.9 \times 10^{-3}$ | $8$ | $138.74$ |

## 4. Loeper, Rapetti (2005)

G. Loeper, F. Rapetti, "Numerical solution of the Monge-Ampere equation by a Newton's algorithm", C. R. Acad. Sci. Paris Ser. I 340 (2005) 319-324, DOI 10.1016/j.crma.2004.12.018.
Read: local journal PDF (Zotero item ZH56SNIU).
It is not paywalled for this project because a local copy exists; no arXiv version was found.

This paper does not test (a) or (b), and it has no tables.
It solves the periodic problem $\det(I + D^2 u) = \rho$ on the torus $[0,1]^2$ (or $[0,1]^3$), not the Dirichlet problem.
Method: Newton with step $1/\tau$ on the linearised operator (cofactor matrix of $I + D^2 u$), centred second-order finite differences, $h = 1/N$, $N^d$ points, and unpreconditioned BiCG with residual tolerance $10^{-8}$.
Test density: $\rho = 1 + \beta \sin(2 \pi k x) \sin(2 \pi k y)$, with $\beta = 0.8$, $k = 2$ in most runs and $\beta = 0.99$, $k = 1$ for the near-degenerate run; the start is $u_0 = 0$, $\rho_0 = 1$.
Results are only in figures: about $10$ Newton iterations reach an $L^2$ error on $\rho$ of about $10^{-10}$ for $N = 16$ to $512$ (Fig. 1).
The only printed numbers are in the Fig. 2 caption ($\beta = 0.8$, $k = 2$, $N = 64$): "The highest absolute value is $0.0609$ ($n = 1$, top left), $0.0239$ ($n = 2$, top right), $0.00949$ ($n = 3$, bottom left) and $0.00379$ ($n = 4$, bottom right)".
Fig. 4 shows the $L^2$ and $L^\infty$ error of $u$ for $u_{ex} = \beta \sin(2 \pi k x) \sin(2 \pi k y)$, $\beta = 0.02$, $k = 1$, at $N = 16$, $32$, $64$, $128$, $256$ after $10$ Newton iterations; the text gives order $O(1/N^2)$ but prints no values.

## 5. Froese, Oberman, SIAM J. Numer. Anal. (2013)

B. D. Froese, A. M. Oberman, "Convergent filtered schemes for the Monge-Ampere partial differential equation", SIAM J. Numer. Anal. 51(1) (2013) 423-444, DOI 10.1137/120875065.
Read: local journal PDF (Zotero item Y55FLDKL, attachment 2BQN6YP2); every value below was checked against a rendered image of pp. 438-442 (journal page numbers).

Method (Section 4.1): the filtered scheme $F_H = F_M + \varepsilon S((F_A - F_M) / \varepsilon)$, with $F_M$ the monotone wide-stencil scheme of their Section 1.7 ($\min$ over pairs of $\prod \max\lbrace D_{vv} u, \delta\rbrace + \sum \min\lbrace D_{vv} u, \delta\rbrace$, $\delta$ not printed), $F_A$ the standard 9-point scheme ("see [FO11b] for details"), the filter $S$ of eq. (1.3) (identity on $[-1, 1]$, $\operatorname{sign}(x)(2 - \lvert x \rvert)$ for $1 \le \lvert x \rvert \le 2$, zero beyond) and $\varepsilon(h, d\theta) = \sqrt{h} + d\theta / 10$.
$d\theta$ is not given a value, neither here nor in FO 2011 (SINUM p. 1700 names it the parameter of the directional discretisation); Oberman 2008, eq. (3.3), defines it as $\max_\theta \min_i \lvert \theta - \theta_i \rvert$, the largest angle between a direction and the nearest stencil direction, half the largest gap between stencil directions.
maesolvers takes the full gap ($\pi/4$, $\arctan(1/2)$, $\arctan{(1/3)}$), which the T2 filtered columns of Table 4.1 fit (`filtered.md`, Finding 3).
Solved by Newton, $u^{n+1} = u^n - (\nabla F_H[u^n])^{-1} F_H[u^n]$, with the Jacobian approximated by $(1 - S') \nabla F_M + \max\lbrace S', 0\rbrace \nabla F_A$ "because negative values [of S'] can lead to poorly conditioned or ill-posed linear systems".
"We have regularized the max operator to allow the gradient to be computed, as in [FO11b]."
[FO11b] is the JCP 2011 hybrid paper (section 3 above; the reference list, and p. 424, "In [FO11b] a hybrid solver was built"), not the SINUM paper [FO11a]; its Section 7.2 replaces $u_{vv}$ by $\max\lbrace u_{vv}, \varepsilon\rbrace$ in the Jacobian, $\varepsilon = 10^{-8} / (2 dx^2)$, which leaves the scheme and its roots unchanged.
The Newton iteration is printed with the full step, no damping; no start or stopping rule is stated.
Section 4.2: "All computations are performed on the domain $[0, 1] \times [0, 1]$, which is discretized on an $N \times N$ grid."
No definition of $h$ in terms of $N$; the values match $h = 1/(N - 1)$, $N$ nodes per side (`filtered.md`, Finding 1).

Name map (Section 4.2, $x_0 = {(0.5, 0.5)}$):
- $C^2$ example, eq. (4.1): $u = \exp(\lvert x - x_0 \rvert^2 / 2)$, $f = (1 + \lvert x - x_0 \rvert^2) \exp(\lvert x - x_0 \rvert^2)$. Centred at $x_0$, so not T1 ($\exp{(\lvert x \rvert^2 / 2)}$), although the text says the four examples are those of [FO11a].
- $C^1$ example, eq. (4.2): T20.
- "Example with blow-up", eq. (4.3): T2, $u = -\sqrt{2 - \lvert x \rvert^2}$, uncentred.
- $C^{0,1}$ (Lipschitz) example, eq. (4.4): the cone T21, $f = 4/h^2$ on $\lvert x - x_0 \rvert \le h/2$, $0$ elsewhere.

### Table 4.1, "Accuracy of the monotone and filtered schemes", max error

$C^2$ example (4.1), all values $\times 10^{-5}$:

| $N$ | 9 Monotone | 9 Filtered | 17 Monotone | 17 Filtered | 33 Monotone | 33 Filtered |
|---|---|---|---|---|---|---|
| $31$ | $9.45$ | $4.54$ | $9.12$ | $4.54$ | $9.38$ | $4.54$ |
| $63$ | $4.91$ | $1.04$ | $3.42$ | $1.04$ | $3.40$ | $1.04$ |
| $127$ | $3.79$ | $0.26$ | $1.67$ | $0.26$ | $1.39$ | $0.26$ |
| $255$ | $3.51$ | $0.06$ | $1.17$ | $0.06$ | $0.66$ | $0.06$ |
| $361$ | $3.48$ | $0.03$ | $1.08$ | $0.03$ | $0.51$ | $0.03$ |

$C^1$ example (4.2), all values $\times 10^{-4}$:

| $N$ | 9 Monotone | 9 Filtered | 17 Monotone | 17 Filtered | 33 Monotone | 33 Filtered |
|---|---|---|---|---|---|---|
| $31$ | $21.54$ | $3.73$ | $8.66$ | $3.99$ | $6.39$ | $3.67$ |
| $63$ | $21.33$ | $1.51$ | $6.82$ | $1.40$ | $3.18$ | $1.46$ |
| $127$ | $21.55$ | $0.92$ | $6.63$ | $0.76$ | $2.49$ | $0.78$ |
| $255$ | $21.51$ | $0.38$ | $6.58$ | $0.46$ | $2.36$ | $0.37$ |
| $361$ | $21.53$ | $0.23$ | $6.62$ | $0.31$ | $2.37$ | $0.28$ |

Example with blow-up (4.3), all values $\times 10^{-3}$:

| $N$ | 9 Monotone | 9 Filtered | 17 Monotone | 17 Filtered | 33 Monotone | 33 Filtered |
|---|---|---|---|---|---|---|
| $31$ | $1.74$ | $1.74$ | $1.74$ | $1.74$ | $1.74$ | $1.74$ |
| $63$ | $0.86$ | $0.59$ | $0.59$ | $0.59$ | $0.59$ | $0.59$ |
| $127$ | $0.83$ | $0.20$ | $0.35$ | $0.20$ | $0.20$ | $0.20$ |
| $255$ | $0.83$ | $0.15$ | $0.33$ | $0.13$ | $0.16$ | $0.08$ |
| $361$ | $0.83$ | $0.17$ | $0.33$ | $0.13$ | $0.15$ | $0.08$ |

$C^{0,1}$ (Lipschitz) example (4.4), all values $\times 10^{-3}$:

| $N$ | 9 Monotone | 9 Filtered | 17 Monotone | 17 Filtered | 33 Monotone | 33 Filtered |
|---|---|---|---|---|---|---|
| $31$ | $11.83$ | $10.42$ | $3.56$ | $4.16$ | $1.61$ | $1.23$ |
| $63$ | $11.10$ | $11.56$ | $3.49$ | $2.82$ | $1.65$ | $1.90$ |
| $127$ | $11.80$ | $10.97$ | $3.45$ | $2.83$ | $1.64$ | $1.11$ |
| $255$ | $10.47$ | $11.03$ | $3.46$ | $3.06$ | $1.64$ | $1.15$ |
| $361$ | $10.40$ | $10.37$ | $3.45$ | $3.22$ | $1.64$ | $1.12$ |

### Table 4.2, "Newton iterations, computation time, and accuracy for the hybrid and filtered schemes on a 17-point stencil"

The "Standard" column prints a dash at $N = 255$ and $361$ for the $C^1$ and the Lipschitz examples.
The hybrid columns are the a priori hybrid scheme of FO 2011 JCP.

| Example | $N$ | Iterations Hybrid | Iterations Filtered | CPU s Hybrid | CPU s Filtered | Max error Hybrid | Max error Filtered | Max error Standard |
|---|---|---|---|---|---|---|---|---|
| $C^2$ ($\times 10^{-5}$) | $31$ | $3$ | $2$ | $0.1$ | $0.1$ | $6.76$ | $4.54$ | $4.54$ |
| | $63$ | $3$ | $2$ | $0.6$ | $0.5$ | $1.46$ | $1.06$ | $1.06$ |
| | $127$ | $3$ | $2$ | $2.4$ | $2.0$ | $0.35$ | $0.26$ | $0.26$ |
| | $255$ | $3$ | $2$ | $12.5$ | $9.9$ | $0.09$ | $0.06$ | $0.06$ |
| | $361$ | $3$ | $2$ | $28.2$ | $22.5$ | $0.04$ | $0.03$ | $0.03$ |
| $C^1$ ($\times 10^{-4}$) | $31$ | $2$ | $2$ | $0.1$ | $0.1$ | $6.62$ | $3.99$ | $3.78$ |
| | $63$ | $3$ | $2$ | $0.6$ | $0.5$ | $2.75$ | $1.40$ | $1.34$ |
| | $127$ | $5$ | $3$ | $3.8$ | $2.6$ | $1.68$ | $0.76$ | $0.59$ |
| | $255$ | $5$ | $3$ | $19.1$ | $12.9$ | $0.85$ | $0.46$ | -- |
| | $361$ | $5$ | $6$ | $48.3$ | $50.6$ | $0.60$ | $0.31$ | -- |
| Blow-up ($\times 10^{-3}$) | $31$ | $6$ | $7$ | $0.3$ | $0.3$ | $1.74$ | $1.74$ | $17.38$ |
| | $63$ | $9$ | $9$ | $1.4$ | $1.5$ | $0.59$ | $0.59$ | $12.62$ |
| | $127$ | $11$ | $11$ | $8.6$ | $8.4$ | $0.20$ | $0.20$ | $9.04$ |
| | $255$ | $7$ | $8$ | $30.5$ | $32.4$ | $0.07$ | $0.13$ | $6.43$ |
| | $361$ | $11$ | $12$ | $101.5$ | $108.7$ | $0.04$ | $0.13$ | $5.42$ |
| Lipschitz ($\times 10^{-3}$) | $31$ | $6$ | $7$ | $0.2$ | $0.2$ | $3.57$ | $4.16$ | $5.19$ |
| | $63$ | $6$ | $9$ | $1.0$ | $1.4$ | $3.49$ | $2.82$ | $2.86$ |
| | $127$ | $8$ | $8$ | $6.6$ | $6.4$ | $3.45$ | $2.83$ | $1.54$ |
| | $255$ | $9$ | $10$ | $47.1$ | $38.2$ | $3.46$ | $3.06$ | -- |
| | $361$ | $10$ | $9$ | $155.8$ | $81.7$ | $3.45$ | $3.22$ | -- |

The two tables print different filtered values for the $C^2$ example at $N = 63$ ($1.04$ in Table 4.1, $1.06$ in Table 4.2); every other filtered 17-point value appears in both and agrees.

## 6. Liu, Froese, Oberman, Xiao, Int. J. Comput. Math. (2017)

J. Liu, B. D. Froese, A. M. Oberman, M. Xiao, "A multigrid scheme for 3D Monge-Ampere equations", Int. J. Comput. Math. 94(9) (2017) 1850-1866, DOI 10.1080/00207160.2016.1247443.
Read: local journal PDF (Zotero item RWA942I8, attachment EEEVIK3A); every value below was checked against a rendered image of pp. 1861-1864 (journal page numbers).
The PDF's text layer garbles the first row of Tables 5 to 7 ("86.8e -08") and prints Example 4.5's $\lvert x \rvert^2 / 2$ as $(x + y + z) / 2$; the page image has $(x^2 + y^2 + z^2) / 2$.

Method (Sections 2 and 3): the standard centred differences (9 points in 2D, 19 in 3D) in $\det D^2 u = f$, solved by FMG-FAS multigrid (Algorithms 1 and 2) with the nonlinear Gauss-Seidel smoother that takes the smallest real root of each node's quadratic (2D, from [2], BFO 2010) or cubic (3D, eq. (12)); $2$ pre- and $2$ post-sweeps, one sweep on the coarsest grid $h_0 = 1/2$ from $0$, half-weighting and injection down, (tri)linear interpolation up, "cubic interpolation" in the FMG step.
Stopping rule: $\lVert r_l \rVert_2 / \lVert r_0 \rVert_2 \le 10^{-6}$, $r_0$ not defined for FMG-FAS.
Grid: $x_i = i h$, $h = 1/N$ (Section 2, p. 1853), so ADR 0001's convention is printed here; Example 4.5 is on $(0, \pi)^3$.
The paper prints the grid's index range as $i, j, k = 1, \ldots, N$ and then sets the values with $i$, $j$ or $k$ in $\lbrace 0, N \rbrace$ from the Dirichlet data, so its nodes run over $i = 0, \ldots, N$, as read here.
The stand-alone Gauss-Seidel solver starts from $1.01 u$.

Name map: Example 4.1 is T1, 4.2 T3, 4.3 T2 (2D); 4.4 is T9, 4.5 T46, 4.6 T28, 4.7 T22 (3D).

### Tables 1 and 2, FMG-FAS in 2D: max error, iterations, CPU s

Table 1, red-black ordering:

| $N$ | 4.1 Error | Iter | CPU | 4.2 Error | Iter | CPU | 4.3 Error | Iter | CPU |
|---|---|---|---|---|---|---|---|---|---|
| $128$ | $4.5 \times 10^{-06}$ | $1$ | $0.1$ | $3.8 \times 10^{-05}$ | $1$ | $0.1$ | $8.9 \times 10^{-03}$ | $2$ | $0.1$ |
| $256$ | $1.1 \times 10^{-06}$ | $1$ | $0.1$ | $1.3 \times 10^{-05}$ | $1$ | $0.1$ | $6.4 \times 10^{-03}$ | $2$ | $0.2$ |
| $512$ | $2.8 \times 10^{-07}$ | $1$ | $0.3$ | $4.7 \times 10^{-06}$ | $1$ | $0.3$ | $4.5 \times 10^{-03}$ | $1$ | $0.3$ |
| $1024$ | $7.0 \times 10^{-08}$ | $1$ | $1.0$ | $1.7 \times 10^{-06}$ | $1$ | $1.1$ | $3.2 \times 10^{-03}$ | $1$ | $1.1$ |
| $2048$ | $1.7 \times 10^{-08}$ | $1$ | $3.6$ | $5.9 \times 10^{-07}$ | $1$ | $4.0$ | $2.3 \times 10^{-03}$ | $1$ | $3.8$ |
| $4096$ | $4.3 \times 10^{-09}$ | $1$ | $16.2$ | $2.1 \times 10^{-07}$ | $1$ | $16.5$ | $1.6 \times 10^{-03}$ | $1$ | $18.0$ |
| $8192$ | $1.0 \times 10^{-09}$ | $1$ | $67.1$ | $7.4 \times 10^{-08}$ | $1$ | $69.1$ | $1.1 \times 10^{-03}$ | $1$ | $70.3$ |

Table 2, lexicographic ordering:

| $N$ | 4.1 Error | Iter | CPU | 4.2 Error | Iter | CPU | 4.3 Error | Iter | CPU |
|---|---|---|---|---|---|---|---|---|---|
| $128$ | $5.1 \times 10^{-06}$ | $1$ | $0.1$ | $4.3 \times 10^{-05}$ | $1$ | $0.1$ | $8.9 \times 10^{-03}$ | $3$ | $0.1$ |
| $256$ | $1.3 \times 10^{-06}$ | $1$ | $0.2$ | $1.5 \times 10^{-05}$ | $1$ | $0.3$ | $6.3 \times 10^{-03}$ | $2$ | $0.2$ |
| $512$ | $3.3 \times 10^{-07}$ | $1$ | $0.8$ | $5.4 \times 10^{-06}$ | $1$ | $0.9$ | $4.4 \times 10^{-03}$ | $1$ | $0.8$ |
| $1024$ | $8.2 \times 10^{-08}$ | $1$ | $3.2$ | $1.9 \times 10^{-06}$ | $1$ | $3.27$ | $3.2 \times 10^{-03}$ | $1$ | $3.1$ |
| $2048$ | $2.1 \times 10^{-08}$ | $1$ | $12.7$ | $6.8 \times 10^{-07}$ | $1$ | $12.9$ | $2.2 \times 10^{-03}$ | $1$ | $12.6$ |
| $4096$ | $5.1 \times 10^{-09}$ | $1$ | $53.2$ | $2.4 \times 10^{-07}$ | $1$ | $54.6$ | $1.6 \times 10^{-03}$ | $1$ | $53.5$ |
| $8192$ | $1.3 \times 10^{-09}$ | $1$ | $245.6$ | $8.5 \times 10^{-08}$ | $1$ | $259.4$ | $1.1 \times 10^{-03}$ | $1$ | $250.7$ |

The order columns print $2.0$ (4.1; $2.1$ at $N = 8192$ in Table 1), $1.5$ (4.2) and $0.5$ (4.3).

### Tables 3, 5, 6 and 7, 3D: FMG-FAS and Gauss-Seidel

RelRes, max error, iterations and CPU s for FMG-FAS, then for the stand-alone Gauss-Seidel solver ($N \le 32$ only); Table 3 alone prints a DOFs column.
Its DOFs are $(N - 2)^3$ ($6^3 = 216$ to $126^3 = 2{,}000{,}376$), not the $(N - 1)^3$ interior nodes of the grid of Section 2 ($h = 1/N$, nodes $i = 0, \ldots, N$ as read under Grid above, though the paper prints $1, \ldots, N$), which Table 4's DOFs column is (`multigrid.md`, Conventions).

| Example | $N$ | DOFs | RelRes | Error | Iter | CPU | GS RelRes | GS Error | GS Iter | GS CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| 4.4 (T9) | $8$ | $216$ | $3.1 \times 10^{-07}$ | $1.2 \times 10^{-03}$ | $1$ | $0.1$ | $9.3 \times 10^{-07}$ | $1.2 \times 10^{-03}$ | $72$ | $0.4$ |
| | $16$ | $2{,}744$ | $9.5 \times 10^{-09}$ | $2.7 \times 10^{-04}$ | $1$ | $0.2$ | $9.9 \times 10^{-07}$ | $3.0 \times 10^{-04}$ | $270$ | $11.5$ |
| | $32$ | $27{,}000$ | $2.1 \times 10^{-10}$ | $5.7 \times 10^{-05}$ | $1$ | $2.0$ | $1.0 \times 10^{-06}$ | $8.1 \times 10^{-05}$ | $867$ | $324.6$ |
| | $64$ | $238{,}328$ | $4.1 \times 10^{-12}$ | $1.4 \times 10^{-05}$ | $1$ | $16.9$ | | | | |
| | $128$ | $2{,}000{,}376$ | $5.2 \times 10^{-13}$ | $6.2 \times 10^{-06}$ | $1$ | $136.9$ | | | | |
| 4.5 (T46) | $8$ | | $6.8 \times 10^{-08}$ | $1.7 \times 10^{-02}$ | $2$ | $0.1$ | $9.2 \times 10^{-07}$ | $1.7 \times 10^{-02}$ | $82$ | $0.4$ |
| | $16$ | | $2.1 \times 10^{-08}$ | $3.3 \times 10^{-03}$ | $1$ | $0.2$ | $9.8 \times 10^{-07}$ | $4.3 \times 10^{-03}$ | $296$ | $12.9$ |
| | $32$ | | $2.7 \times 10^{-10}$ | $8.1 \times 10^{-04}$ | $1$ | $2.0$ | $1.0 \times 10^{-06}$ | $1.1 \times 10^{-03}$ | $954$ | $356.2$ |
| | $64$ | | $3.7 \times 10^{-12}$ | $2.1 \times 10^{-04}$ | $1$ | $16.4$ | | | | |
| | $128$ | | $4.8 \times 10^{-13}$ | $5.2 \times 10^{-05}$ | $1$ | $134.1$ | | | | |
| 4.6 (T28) | $8$ | | $2.7 \times 10^{-07}$ | $5.3 \times 10^{-04}$ | $1$ | $0.1$ | $9.7 \times 10^{-07}$ | $4.0 \times 10^{-04}$ | $86$ | $0.4$ |
| | $16$ | | $1.1 \times 10^{-08}$ | $2.1 \times 10^{-04}$ | $1$ | $0.2$ | $9.9 \times 10^{-07}$ | $1.4 \times 10^{-04}$ | $312$ | $13.2$ |
| | $32$ | | $4.8 \times 10^{-10}$ | $7.4 \times 10^{-05}$ | $1$ | $2.0$ | $9.9 \times 10^{-07}$ | $5.1 \times 10^{-05}$ | $925$ | $345.8$ |
| | $64$ | | $2.0 \times 10^{-11}$ | $2.6 \times 10^{-05}$ | $1$ | $16.4$ | | | | |
| | $128$ | | $1.2 \times 10^{-12}$ | $9.3 \times 10^{-06}$ | $1$ | $133.9$ | | | | |
| 4.7 (T22) | $8$ | | $1.7 \times 10^{-07}$ | $1.4 \times 10^{-03}$ | $1$ | $0.1$ | $8.9 \times 10^{-07}$ | $1.4 \times 10^{-03}$ | $75$ | $0.4$ |
| | $16$ | | $2.1 \times 10^{-08}$ | $1.4 \times 10^{-03}$ | $1$ | $0.2$ | $9.7 \times 10^{-07}$ | $1.4 \times 10^{-03}$ | $266$ | $12.2$ |
| | $32$ | | $2.7 \times 10^{-08}$ | $4.3 \times 10^{-03}$ | $1$ | $2.0$ | $9.9 \times 10^{-07}$ | $1.1 \times 10^{-03}$ | $854$ | $320.2$ |
| | $64$ | | $4.9 \times 10^{-09}$ | $2.2 \times 10^{-03}$ | $1$ | $16.3$ | | | | |
| | $128$ | | $1.7 \times 10^{-09}$ | $1.6 \times 10^{-03}$ | $1$ | $133.1$ | | | | |

Table 4 reprints, for Example 4.4, the wide-stencil hybrid finite differences of FO 2011 JCP ($N = 8$ to $32$, $1.51 \times 10^{-2}$ to $1.11 \times 10^{-2}$) and the quadratic and cubic interior-penalty elements of Brenner-Neilan 2012; it is not transcribed here.
`multigrid.md` compares the tables with ours.

## 7. Feng, Jensen, SIAM J. Numer. Anal. (2017)

X. Feng, M. Jensen, "Convergent semi-Lagrangian methods for the Monge-Ampere equation on unstructured grids", SIAM J. Numer. Anal. 55(2) (2017) 691-712, DOI 10.1137/16M1061709.
Read: local journal PDF (Zotero item PVLY7QYE, attachment YSSATHUT); every value below was checked against a rendered image of pp. 709-711 (journal page numbers).

Method (Sections 3, 4, 7, 8): the HJB form $\sup_{B \ge 0, \operatorname{tr} B = 1} (-B : D^2 u + f (\det B)^{1/d}) = 0$ of $\det D^2 u = (f/d)^d$, so the paper's $f$ is $2 \sqrt{f}$ in maesolvers' convention $\det D^2 u = f$ (2D).
Each $B = \sigma \lambda \sigma^T$; the second derivatives along the columns of $\sigma$ are the semi-Lagrangian differences $(u(x - k \sigma_j) - 2 u(x) + u(x + k \sigma_j)) / k^2$ (eq. (18)), whose ends take the value of the continuous piecewise linear finite element function.
Section 8: the control set is $SO(2) \times \lbrace \operatorname{diag}(a, 1 - a): a \in [0, 1/2)\rbrace$ together with $(\mathrm{Id}, \mathrm{Id}/2)$; $SO(2)$ is discretised by the rotation angles $i \pi / 64$, $i = 0, \ldots, 63$, and nothing is said about discretising $a$.
The stencil size is $k = m h$ with $h$ the average mesh size, reduced near the boundary to stay inside the triangulated domain (Fig. 5(b)).
Solved by Howard's algorithm (Algorithm 1), started with the control $B_0 = \mathrm{Id} / d$, stopped when a step is below $10^{-6}$ in the max norm.
The domain is the union of the unit disk and the unit square $(0, 1)^2$; the quasi-uniform grid has $91$ nodes at the coarsest level and $1{,}214{,}465$ after $7$ uniform refinements, computed with FEniCS.
Problems: the quartic $u = \lvert x \rvert^4$ (T39) and the nonsmooth $u = \lvert x_1 \rvert$ with $f = 0$ (T40), whose kink "is not aligned with the computational mesh".

The paper prints no numbered table, but its Figure 6 is a table: the smallest relative error over $m \in \lbrace 2, 4, 8, 16, 32, 64\rbrace$ at each level, with the minimising $m$.
The errors are relative to the norm of $u$ ($\lVert u - u_h \rVert / \lVert u \rVert$, the axis label of Figure 7).

### Figure 6, quartic problem (T39)

| DoFs | $L^2$ error | $m$ | $L^\infty$ error | $m$ | $H^1$ error | $m$ |
|---|---|---|---|---|---|---|
| $91$ | $6.92 \times 10^{-2}$ | $2$ | $9.26 \times 10^{-2}$ | $2$ | $1.86 \times 10^{-1}$ | $2$ |
| $329$ | $2.99 \times 10^{-2}$ | $2$ | $3.85 \times 10^{-2}$ | $2$ | $9.08 \times 10^{-2}$ | $2$ |
| $1{,}249$ | $1.69 \times 10^{-2}$ | $4$ | $2.15 \times 10^{-2}$ | $2$ | $4.93 \times 10^{-2}$ | $4$ |
| $4{,}865$ | $7.12 \times 10^{-3}$ | $4$ | $9.59 \times 10^{-3}$ | $4$ | $2.28 \times 10^{-2}$ | $4$ |
| $19{,}201$ | $4.18 \times 10^{-3}$ | $8$ | $5.63 \times 10^{-3}$ | $4$ | $1.28 \times 10^{-2}$ | $8$ |
| $76{,}289$ | $1.78 \times 10^{-3}$ | $8$ | $2.44 \times 10^{-3}$ | $8$ | $5.82 \times 10^{-3}$ | $8$ |
| $304{,}129$ | $1.06 \times 10^{-3}$ | $16$ | $1.51 \times 10^{-3}$ | $8$ | $3.36 \times 10^{-3}$ | $8$ |
| $1{,}214{,}465$ | $4.82 \times 10^{-4}$ | $16$ | $6.59 \times 10^{-4}$ | $16$ | $1.59 \times 10^{-3}$ | $16$ |

### Figure 6, nonsmooth problem (T40)

| DoFs | $L^2$ error | $m$ | $L^\infty$ error | $m$ | $H^1$ error | $m$ |
|---|---|---|---|---|---|---|
| $91$ | $4.50 \times 10^{-2}$ | $4$ | $1.03 \times 10^{-1}$ | $4$ | $2.02 \times 10^{-1}$ | $2$ |
| $329$ | $1.62 \times 10^{-2}$ | $4$ | $5.69 \times 10^{-2}$ | $4$ | $1.51 \times 10^{-1}$ | $4$ |
| $1{,}249$ | $7.11 \times 10^{-3}$ | $8$ | $3.08 \times 10^{-2}$ | $8$ | $1.21 \times 10^{-1}$ | $8$ |
| $4{,}865$ | $3.35 \times 10^{-3}$ | $16$ | $2.03 \times 10^{-2}$ | $16$ | $9.80 \times 10^{-2}$ | $16$ |
| $19{,}201$ | $1.70 \times 10^{-3}$ | $32$ | $1.38 \times 10^{-2}$ | $32$ | $7.91 \times 10^{-2}$ | $32$ |
| $76{,}289$ | $9.63 \times 10^{-4}$ | $32$ | $9.12 \times 10^{-3}$ | $32$ | $6.33 \times 10^{-2}$ | $32$ |
| $304{,}129$ | $5.10 \times 10^{-4}$ | $64$ | $6.04 \times 10^{-3}$ | $64$ | $5.12 \times 10^{-2}$ | $64$ |
| $1{,}214{,}465$ | $3.12 \times 10^{-4}$ | $64$ | $4.51 \times 10^{-3}$ | $64$ | $4.25 \times 10^{-2}$ | $64$ |

### Rates (p. 711), "across the seven levels of refinement"

| | quartic, in $h$ | quartic, in $k$ | nonsmooth, in $h$ | nonsmooth, in $k$ |
|---|---|---|---|---|
| $L^2$ | $h^{1.02}$ | $k^{1.79}$ | $h^{1.02}$ | $k^{2.39}$ |
| $L^\infty$ | $h^{1.02}$ | $k^{1.78}$ | $h^{0.64}$ | $k^{1.50}$ |
| $H^1$ | $h^{0.98}$ | $k^{1.72}$ | $h^{0.33}$ | $k^{1.22}$ |

The $L^\infty$ rates are the end-to-end slopes of the Figure 6 columns: $\log_2(9.26 \times 10^{-2} / 6.59 \times 10^{-4}) / 7 = 1.02$ and $\log_2(1.03 \times 10^{-1} / 4.51 \times 10^{-3}) / 7 = 0.64$ in $h$, which halves at each refinement; in $k = m h$, which the best $m$ makes shrink $16$ and $8$ times less, $7.13 / 4 = 1.78$ and $4.51 / 3 = 1.50$.

### Figure 8, Howard steps to a step below $10^{-6}$

Over all levels and all $m$, $4$ to $16$ steps; at the $m$ that minimises the $L^\infty$ error (the boxed entries), $5$ to $8$ on the quartic problem and $5$ to $9$ on the nonsmooth one.

## 8. Benamou, Froese, Oberman, J. Comput. Phys. (2014)

J.-D. Benamou, B. D. Froese, A. M. Oberman, "Numerical solution of the optimal transportation problem using the Monge-Ampere equation", J. Comput. Phys. 260 (2014) 107-126, DOI 10.1016/j.jcp.2013.12.015.
Read: local journal PDF (Zotero item W5FIFMRA, attachment ZGDPYBIE).

The transport boundary condition as an upwind Hamilton-Jacobi equation on the boundary, the filtered scheme inside, solved by Newton.
Our values next to these are in `bfo2014.md`, which states each table's grid convention (Table 1's max column counts $N$ nodes per side, Finding 1 there).
Every value below was read from the text layer and checked against rendered images of pp. 118-123.

Grid: the paper's $N_X$ is "the number of grid points $N_X$ along each dimension" (Section 5.2.1, p. 117), so it counts nodes; Table 4 says "$N_X$" in the header too.
Norm: the maximum over $x \in X$ of $\lVert \nabla u_{ex}(x) - \nabla u_{comp}(x) \rVert_2$ (Section 6, p. 118); the $L^2$ column of Table 1 does not say over which nodes it is summed.
Each of Tables 1 to 3 gives the number of Newton iterations and the time for the largest $N_Y$ ($512$) only; the paper notes that the time hardly varies with $N_Y$.
The time is MATLAB on a $2.2$ GHz Intel Core i7 laptop with $8$ GB (Section 6.6).

Text-layer problems: the matrix $M_Y = ((0.6, 0.2), (0.2, 0.8))$ prints as "0.60.2 / 0.20.8"; the radii and centres of the half-disks ($0.2$, $0.1$, $0.85$) are dropped from the formulas of Section 6.3 and printed in the image only; Section 6.2 prints $Y = M_y B_2$ in the text layer, while the image has $Y = M_y B_1$; the CPU column of Table 4 loses digits ("$.2$", "$0 .8$").

### Table 1 (Section 6.1, p. 118): the square onto itself (T16)

The square $(-0.5, 0.5)^2$ onto a uniform density in the same square, $f$ built from $q(z)$ of the paper; exact map $(x_1 + 4 q'(x_1) q(x_2), x_2 + 4 q(x_1) q'(x_2))$.
The target is a square, so its boundary is not discretised and $N_Y$ does not apply.

| $N_X$ | Maximum error | $L^2$ error | Iterations | CPU time (s) |
|---|---|---|---|---|
| $32$ | $0.0220$ | $0.0127$ | $2$ | $0.05$ |
| $64$ | $0.0110$ | $0.0064$ | $2$ | $0.18$ |
| $128$ | $0.0055$ | $0.0032$ | $3$ | $1.16$ |
| $256$ | $0.0028$ | $0.0016$ | $3$ | $6.44$ |
| $512$ | $0.0014$ | $0.0008$ | $3$ | $32.86$ |

### Table 2 (Section 6.2, p. 119): an ellipse onto an ellipse

$X = M_X B_1$, $Y = M_Y B_1$ with $M_X = ((0.8, 0), (0, 0.4))$ and $M_Y = ((0.6, 0.2), (0.2, 0.8))$, constant densities; exact map $\nabla u(x) = M_Y R_\theta M_X^{-1} x$.
The size of the square that holds $X$ is not printed (Finding 4 in `bfo2014.md`).

| $N_X$ | $N_Y = 32$ | $64$ | $128$ | $256$ | $512$ | Iterations | Time (s) |
|---|---|---|---|---|---|---|---|
| $32$ | $0.0691$ | $0.0667$ | $0.0662$ | $0.0660$ | $0.0660$ | $4$ | $0.2$ |
| $64$ | $0.0306$ | $0.0284$ | $0.0279$ | $0.0277$ | $0.0277$ | $4$ | $0.5$ |
| $128$ | $0.0203$ | $0.0176$ | $0.0169$ | $0.0167$ | $0.0167$ | $4$ | $1.7$ |
| $256$ | $0.0127$ | $0.0096$ | $0.0088$ | $0.0086$ | $0.0088$ | $5$ | $10.1$ |
| $512$ | $0.0086$ | $0.0056$ | $0.0047$ | $0.0045$ | $0.0047$ | $5$ | $52.2$ |

### Table 3 (Section 6.3, p. 120): two half-disks onto a disk

$X = \lbrace x_1 < -0.2, (x_1 + 0.2)^2 + x_2^2 < 0.85^2 \rbrace \cup \lbrace x_1 > 0.1, (x_1 - 0.1)^2 + x_2^2 < 0.85^2 \rbrace$ onto $Y = \lbrace y_1^2 + y_2^2 < 0.85^2 \rbrace$; the paper calls the problem degenerate, and notes that with a fixed stencil width the error need not tend to zero.

| $N_X$ | $N_Y = 32$ | $64$ | $128$ | $256$ | $512$ | Iterations | Time (s) |
|---|---|---|---|---|---|---|---|
| $32$ | $0.0280$ | $0.0284$ | $0.0286$ | $0.0286$ | $0.0286$ | $3$ | $0.2$ |
| $64$ | $0.0158$ | $0.0164$ | $0.0165$ | $0.0165$ | $0.0165$ | $3$ | $0.4$ |
| $128$ | $0.0092$ | $0.0093$ | $0.0092$ | $0.0092$ | $0.0092$ | $3$ | $1.3$ |
| $256$ | $0.0047$ | $0.0036$ | $0.0036$ | $0.0036$ | $0.0036$ | $4$ | $8.3$ |
| $512$ | $0.0049$ | $0.0040$ | $0.0034$ | $0.0033$ | $0.0033$ | $5$ | $51.7$ |

### Table 4 (Section 6.4, p. 121): forward map against the inverse of the inverse map

Gaussian densities, four Gaussians at the corners as the source and one at the centre as the target; the paper says "the unit square" but writes the quadrant $[-1, 0] \times [-1, 0]$, so the domain is $[-1, 1]^2$.
The target density is $\rho_Y(y) = 2 + \frac{1}{0.2^2} \exp\bigl(-\frac{0.5 \lvert y \rvert^2}{0.2^2}\bigr)$, and in the quadrant $[-1, 0] \times [-1, 0]$ the source density is $\rho_X(x) = 2 + \frac{1}{0.2^2} \exp\bigl(-\frac{0.5 \lvert x - (-1, -1) \rvert^2}{0.2^2}\bigr)$, "for example", the Gaussian of the quadrant's corner in each quadrant (p. 120, read from the rendered page; the text layer loses the fractions).
Both have the mass $8 + 2 \pi \operatorname{erf}(1 / (0.2 \sqrt 2))^2$ on the square.
The map is computed twice: (1) "by solving the problem directly", $\rho_X$ onto $\rho_Y$, and (2) "by solving the inverse problem (mapping $\rho_Y$ to $\rho_X$), then inverting the resulting gradient map".
Distance: $\max_{x \in X} \lVert \nabla u(\nabla u^*(x)) - x \rVert$, which the paper says "depends linearly on the spatial resolution $h$"; it does not say at which points $x$, nor how it evaluates $\nabla u$ at $\nabla u^*(x)$, which is not a grid node.
The target is a square, so the boundary condition is a Neumann condition and the results do not depend on $N_Y$.
Our values next to these are in `bfo2014.md` (Table 4).

| $N_X$ | Max distance | Iterations, forward | Iterations, inverse | CPU (s), forward | CPU (s), inverse |
|---|---|---|---|---|---|
| $32$ | $0.2337$ | $4$ | $5$ | $0.2$ | $0.2$ |
| $64$ | $0.1252$ | $5$ | $6$ | $0.4$ | $0.8$ |
| $128$ | $0.0649$ | $5$ | $6$ | $1.9$ | $3.4$ |
| $256$ | $0.0329$ | $8$ | $8$ | $15.7$ | $20.8$ |
| $512$ | $0.0165$ | $9$ | $10$ | $91.3$ | $128.4$ |

### Table 5 (Section 6.6, p. 123): Pogorelov solutions, normalised errors in percent, $N_X = 256$

A Lebesgue source onto $N_d$ weighted Dirac masses; the errors are those of the cell areas against the optimality condition (9).
Not compared: the target is a sum of Dirac masses.

| $N_d$ | $L^\infty$ error | $L^2$ error | CPU time (s) |
|---|---|---|---|
| $3$ | $0.05$ | $0.02$ | $10.48$ |
| $30$ | $0.48$ | $0.21$ | $10.56$ |
| $300$ | $0.56$ | $0.18$ | $11.8$ |

### Table 6 (Section 6.6, p. 123): $300$ Dirac masses, increasing resolution, errors in percent

| $N_X$ | $L^\infty$ error | $L^2$ error | CPU time (s) |
|---|---|---|---|
| $64$ | $0.93$ | $0.28$ | $1.48$ |
| $128$ | $0.96$ | $0.24$ | $2.6$ |
| $256$ | $0.83$ | $0.21$ | $11.7$ |
| $512$ | $0.66$ | $0.20$ | $46.76$ |
| $1024$ | $0.64$ | $0.20$ | $281.53$ |

The paper's text says the cost is linear until $N_X = 1024$, where out-of-core memory overheads set in.

## 9. Chen, Wan, Lin, J. Sci. Comput. (2018)

Y. Chen, J. W. L. Wan, J. Lin, "Monotone mixed finite difference scheme for Monge-Ampere equation", J. Sci. Comput. 76 (2018) 1839-1867, DOI 10.1007/s10915-018-0685-y.
Read: local journal PDF (Zotero attachments 3XWEWWT6, 9WII8MMM; the survey calls the paper "Chen-Wan-Wang 2018").

The HJB form, each control on the standard 7-point stencil where it is monotone and on the semi-Lagrangian wide stencil elsewhere, solved by policy iteration; grid: $N$ cells per side (ADR 0001), so $h = 1/N$ except on Table 1's $[-1, 1]^2$, where $h = 2/N$ (Finding 1 there).
Our values next to these are in `chen_wan_lin2018.md`.
Every value below was read from the text layer and checked against rendered images of pp. 1861-1866 (PDF pages 23 to 28).

Grid: Section 4 sets up "an $N \times N$ square grid" with the unknowns at $i, j = 1, \ldots, N$ and the boundary at $0$ and $N + 1$, and Section 7 takes "the grid size $N^2 = 32^2, 64^2, \ldots, 512^2$", so the paper's words give $N + 1$ cells per side; its values match $N$ cells (Finding 1 there).
Norm: the tables print $\lVert u - u_h \rVert_2$ and $\lVert u - u_h \rVert_\infty$ without a definition; the order is $\log_2$ of the ratio of the errors at $N$ and $2N$, printed against the finer $N$.
Every example uses the initial guess $\Delta u = 2 \sqrt{f}$ with the Dirichlet data (eq. (50)) and the tolerance $10^{-6}$ on the residual of the policy iteration.
The control set is $M \times M$; Section 7 does not state $M$, Section 5.2 says that a typical choice is $M = N$, and Section 6.1 chooses it for consistency.

Text-layer problems: the square roots of the exact solutions and of $f$ drop out (Example 2's $u = -\sqrt{2 - x^2 - y^2}$, Example 3's $f = \max(1 - 0.1/\sqrt{x^2 + y^2}, 0)$, $g$ and $u$, Example 4's $u = \sqrt{x^2 + y^2}$, and the exponent of Example 1's $u = e^{(x^2 + y^2)/2}$ prints as "e 2 (x +y )" with the $1/2$ detached); the minus signs of the exponents ($\times 10^{-3}$) print as the Unicode minus and survive, but Tables 2 and 4 print some rows as "$4.084 \times 10^{-6}$" without the spaces around the multiplication sign; the rate formula of Section 7 loses its fraction bar.

Problems:
Example 1: $f = (1 + x^2 + y^2) e^{x^2 + y^2}$, $g = u = e^{(x^2 + y^2)/2}$ on $[-1, 1]^2$ (T1 moved from $(0, 1)^2$).
Example 2: $f = 2 / (2 - x^2 - y^2)^2$, $g = u = -\sqrt{2 - x^2 - y^2}$ on $[0, 1]^2$ (T2); $f$ is singular at $(1, 1)$.
Example 3: $f = \max(1 - 0.1 / \lvert x \rvert, 0)$, $g = u = \tfrac12 (\max(\lvert x \rvert - 0.1, 0))^2$ on $[-0.5, 0.5]^2$ (T20c).
Example 4: $f = \pi \delta(0, 0)$, $g = u = \lvert x \rvert$ on $[-0.5, 0.5]^2$ (the cone T21); the paper does not say how the Dirac mass is discretised (Finding 3 in `chen_wan_lin2018.md`).
Example 5: $f = 1$, $g = 0$ on $[-0.5, 0.5]^2$; no closed form, so $u_h(0, 0)$ is tabulated.

In Tables 1 to 3, rows (1) are the proposed mixed stencil scheme and rows (2) the pure semi-Lagrangian wide stencil scheme of Feng and Jensen; Table 4 has the mixed scheme only.
Columns: $\lVert u - u_h \rVert_2$, its order, $\lVert u - u_h \rVert_\infty$, its order, the number of policy iterations; a blank order is blank in the paper.

### Table 1, Example 1

(1) Proposed mixed stencil scheme:

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $1.201 \times 10^{-3}$ |  | $9.598 \times 10^{-4}$ |  | $4$ |
| $64$ | $3.009 \times 10^{-4}$ | $2.00$ | $2.404 \times 10^{-4}$ | $2.00$ | $4$ |
| $128$ | $7.526 \times 10^{-5}$ | $2.00$ | $6.013 \times 10^{-5}$ | $2.00$ | $4$ |
| $256$ | $1.882 \times 10^{-5}$ | $2.00$ | $1.504 \times 10^{-5}$ | $2.00$ | $4$ |
| $512$ | $4.705 \times 10^{-6}$ | $2.00$ | $3.759 \times 10^{-6}$ | $2.00$ | $4$ |

(2) Pure semi-Lagrangian wide stencil scheme:

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $1.868 \times 10^{-2}$ |  | $1.557 \times 10^{-2}$ |  | $5$ |
| $64$ | $1.020 \times 10^{-2}$ | $0.87$ | $8.364 \times 10^{-3}$ | $0.90$ | $5$ |
| $128$ | $5.263 \times 10^{-3}$ | $0.95$ | $4.240 \times 10^{-3}$ | $0.98$ | $6$ |
| $256$ | $2.801 \times 10^{-3}$ | $0.91$ | $2.259 \times 10^{-3}$ | $0.91$ | $5$ |
| $512$ | $1.600 \times 10^{-3}$ | $0.81$ | $1.268 \times 10^{-3}$ | $0.83$ | $5$ |

### Table 2, Example 2

(1) Proposed mixed stencil scheme:

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $6.450 \times 10^{-5}$ |  | $2.359 \times 10^{-4}$ |  | $4$ |
| $64$ | $1.628 \times 10^{-5}$ | $1.99$ | $8.211 \times 10^{-5}$ | $1.52$ | $5$ |
| $128$ | $4.084 \times 10^{-6}$ | $2.00$ | $2.882 \times 10^{-5}$ | $1.51$ | $5$ |
| $256$ | $1.022 \times 10^{-6}$ | $2.00$ | $1.015 \times 10^{-5}$ | $1.51$ | $5$ |
| $512$ | $2.557 \times 10^{-7}$ | $2.00$ | $3.583 \times 10^{-6}$ | $1.50$ | $5$ |

(2) Pure semi-Lagrangian wide stencil scheme:

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $1.493 \times 10^{-3}$ |  | $5.799 \times 10^{-3}$ |  | $5$ |
| $64$ | $9.634 \times 10^{-4}$ | $0.63$ | $4.394 \times 10^{-3}$ | $0.40$ | $4$ |
| $128$ | $5.166 \times 10^{-4}$ | $0.90$ | $2.697 \times 10^{-3}$ | $0.70$ | $5$ |
| $256$ | $3.153 \times 10^{-4}$ | $0.71$ | $1.824 \times 10^{-3}$ | $0.56$ | $5$ |
| $512$ | $1.583 \times 10^{-4}$ | $0.99$ | $1.120 \times 10^{-3}$ | $0.70$ | $5$ |

### Table 3, Example 3

(1) Proposed mixed stencil scheme:

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $1.270 \times 10^{-4}$ |  | $4.298 \times 10^{-4}$ |  | $4$ |
| $64$ | $4.273 \times 10^{-5}$ | $1.57$ | $1.520 \times 10^{-4}$ | $1.50$ | $6$ |
| $128$ | $1.835 \times 10^{-5}$ | $1.22$ | $6.907 \times 10^{-5}$ | $1.14$ | $7$ |
| $256$ | $1.544 \times 10^{-5}$ | $0.25$ | $5.959 \times 10^{-5}$ | $0.21$ | $9$ |
| $512$ | $3.396 \times 10^{-6}$ | $2.18$ | $1.513 \times 10^{-5}$ | $1.98$ | $20$ |

(2) Pure semi-Lagrangian wide stencil scheme:

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $1.337 \times 10^{-3}$ |  | $6.604 \times 10^{-3}$ |  | $5$ |
| $64$ | $9.084 \times 10^{-4}$ | $0.56$ | $3.304 \times 10^{-3}$ | $1.00$ | $6$ |
| $128$ | $6.940 \times 10^{-4}$ | $0.39$ | $1.901 \times 10^{-3}$ | $0.80$ | $7$ |
| $256$ | $3.815 \times 10^{-4}$ | $0.86$ | $9.335 \times 10^{-4}$ | $1.03$ | $7$ |
| $512$ | $1.998 \times 10^{-4}$ | $0.93$ | $4.563 \times 10^{-4}$ | $1.03$ | $9$ |

### Table 4, Example 4 (the cone), mixed scheme

| $N$ | $\lVert u - u_h \rVert_2$ | order | $\lVert u - u_h \rVert_\infty$ | order | policy iterations |
|---|---|---|---|---|---|
| $32$ | $1.156 \times 10^{-3}$ |  | $3.868 \times 10^{-3}$ |  | $9$ |
| $64$ | $6.484 \times 10^{-4}$ | $0.83$ | $2.583 \times 10^{-3}$ | $0.58$ | $15$ |
| $128$ | $3.803 \times 10^{-4}$ | $0.77$ | $1.848 \times 10^{-3}$ | $0.48$ | $17$ |
| $256$ | $2.159 \times 10^{-4}$ | $0.82$ | $1.305 \times 10^{-3}$ | $0.50$ | $23$ |
| $512$ | $1.148 \times 10^{-4}$ | $0.91$ | $9.203 \times 10^{-4}$ | $0.50$ | $27$ |

### Table 5, Example 5: $u_h(0, 0)$

| $N$ | monotone scheme (mixed) | non-monotone scheme |
|---|---|---|
| $32$ | $-0.18380$ | $0.18063$ |
| $64$ | $-0.18444$ | $0.18312$ |
| $128$ | $-0.18461$ | $0.18436$ |
| $256$ | $-0.18485$ | $0.18499$ |
| $512$ | $-0.18507$ | $0.18530$ |

The caption calls the first column the minimum values $u_{\min}$ of the numerical solutions (convex, the viscosity solution) and the second the maximum values $u_{\max}$ (concave, not a viscosity solution), while the header says $u_h(0, 0)$.
The non-monotone scheme is the standard central $9$-point discretisation of $u_{xx} u_{yy} - u_{xy}^2 = f$.

## 10. Benamou, Collino, Mirebeau, Math. Comp. (2016)

J.-D. Benamou, F. Collino, J.-M. Mirebeau, "Monotone and consistent discretization of the Monge-Ampere operator", Math. Comp. 85(302) (2016) 2743-2775, doi 10.1090/mcom/3080.
Read: local journal PDF (Zotero item JQP9ZV47, attachment WSFTNKNW); the definitions below were checked against rendered images of pp. 2767-2770.
Our values next to these are in `ma_lbr.md`.

The paper prints no table: Section 4 reports its results in Figures 7 and 8, log-log plots of the error and of the number of damped Newton iterations against $n$ for an "$n \times n$" grid, $n$ from $5$ to $200$, for MA-LBR (black solid), the finite-difference scheme of Loeper-Rapetti (grey solid) and the wide-stencil scheme of Froese-Oberman with $8$, $16$, $24$ and $48$ points (dashed).
The dotted line in each panel has slope $-2$.
The values below are read off the black curve by pixel from the raster figures embedded in the PDF (extracted with `pdfimages`; $2940 \times 1833$ pixels for Figure 7, $2532 \times 2537$ for Figure 8), each axis calibrated on its major tick marks; they hold to about $5$% where the curve is a single line, and an iteration count to about $\pm 0.5$.
In the singular $L^2$ panel the label $0.01$ is printed beside the minor tick of $5 \times 10^{-3}$; the major ticks decide the scale.

Grid: the paper says "grid sizes $n \times n$" and never defines $h$; ADR 0001 reads such an $N$ as cells per side, $h = 1/n$, but these curves fit $n \times n$ interior nodes, $n + 1$ cells and $h = 1/(n + 1)$, the size of the set $X$ of the unknowns (`ma_lbr.md`, Finding 1).
Norms: "$L^\infty$ error" and "$L^2$ error", undefined; the max over the grid nodes, and the root mean square over the $n \times n$ interior nodes, fit the curves (`ma_lbr.md`, Finding 1).
Scheme (Section 4): the operator of Algorithm 2 with the 8-point stencil $V_8$ at every node except on "a layer of 4 pixels along the domain boundary", which starts from the 48-point stencil (Figure 1, right); arms that leave the domain end on the boundary with the Dirichlet data (eq. (1.3)).
Solver: damped Newton, $u \leftarrow u + \delta^k v$ with $\delta = 0.7$ and $k \ge 0$ the smallest integer such that the operator is positive on the grid and $\lVert f - D(u + \delta^k v) \rVert_{L^\infty}$ is a local minimum in $k$ (footnote 2), started from the convex extension of the boundary data of Remark 4.1; no stopping rule is printed.
Cost: one evaluation of the adaptive operator takes "about $0.2$ second" on the smoothed cone at $100 \times 100$, against $55$ seconds for the extended stencils without refinement (machine not stated).

Problems, on $\Omega = \, ]0, 1[^2$, with $f = \det D^2 U$ and the Dirichlet data $U|_{\partial \Omega}$:

- Quadratic: $U(x) = \tfrac12 \langle x, M x \rangle$, $M = M(\kappa, \theta)$ of eq. (1.12) with $\kappa = 10$, $\theta = \pi/3$, so $f = 1$ (T23); eq. (1.12) gives $M$ the eigenvalues $1/\kappa$ and $\kappa$, so its condition number is $\kappa^2 = 100$, where the survey says $10$.
- Smoothed cone: $U(x) = \sqrt{\delta^2 + \lVert x - x_0 \rVert^2}$, $\delta = 0.1$, $x_0 = (1/2, 1/2)$ (T24).
- Flat, "[10]": printed as $U(x) = (\lVert x - x_0 \rVert_+ - r_0)^2 + \tfrac{\varepsilon}{2} \lVert x - x_0 \rVert^2$, $r_0 = 0.2$, $\varepsilon = 10^{-6}$; the positive part belongs outside, $((\lVert x - x_0 \rVert - r_0)^+)^2$, since a norm is already nonnegative and $(r - r_0)^2$ is not convex, and the text calls $U$ "(almost) identically $0$ on a disk".
  That is twice T20's solution plus the perturbation; no T id (the survey lists it as a T20 variant, with the perturbation as $2 \varepsilon \lVert x - x_0 \rVert^2$, which is not what the paper prints).
  We take $x_0 = (1/2, 1/2)$, defined for the cone just above.
- Singular, "[10]": $U(x) = -\sqrt{2 - \lVert x \rVert^2}$ (T2).

### Figure 7, MA-LBR

Quadratic, $L^\infty$ error: between $2 \times 10^{-16}$ and $1 \times 10^{-15}$ at every $n$ ("recovers this solution exactly, up to floating point errors").

Singular, $L^2$ error:

| $n$ | $6$ | $8$ | $10$ | $15$ | $20$ | $30$ | $50$ | $70$ | $100$ | $150$ |
|---|---|---|---|---|---|---|---|---|---|---|
| $L^2$ | $1.33 \times 10^{-3}$ | $8.2 \times 10^{-4}$ | $5.57 \times 10^{-4}$ | $2.68 \times 10^{-4}$ | $1.56 \times 10^{-4}$ | $7.13 \times 10^{-5}$ | $2.59 \times 10^{-5}$ | $1.32 \times 10^{-5}$ | $6.46 \times 10^{-6}$ | $2.86 \times 10^{-6}$ |

The curve leaves the plot through its floor, about $1.6 \times 10^{-6}$, near $n = 200$; its slope between $n = 20$ and $100$ is $-1.98$.

### Figure 8, MA-LBR

$L^\infty$ errors:

| $n$ | Cone | Flat | Singular |
|---|---|---|---|
| $6$ | $5.6 \times 10^{-2}$ | $3.05 \times 10^{-3}$ | $2.58 \times 10^{-3}$ |
| $8$ | $2.1 \times 10^{-2}$ | $2.19 \times 10^{-3}$ | $1.72 \times 10^{-3}$ |
| $10$ | $8.68 \times 10^{-3}$ | $1.50 \times 10^{-3}$ | $1.25 \times 10^{-3}$ |
| $15$ | $2.31 \times 10^{-3}$ | $8.91 \times 10^{-4}$ | $6.9 \times 10^{-4}$ |
| $20$ | $1.50 \times 10^{-3}$ | $5.37 \times 10^{-4}$ | $4.53 \times 10^{-4}$ |
| $30$ | $7.39 \times 10^{-4}$ | $3.27 \times 10^{-4}$ | $2.47 \times 10^{-4}$ |
| $50$ | $2.80 \times 10^{-4}$ | $1.31 \times 10^{-4}$ | $1.15 \times 10^{-4}$ |
| $70$ | $1.45 \times 10^{-4}$ | $7.75 \times 10^{-5}$ | $7.03 \times 10^{-5}$ |
| $100$ | $7.17 \times 10^{-5}$ | $4.24 \times 10^{-5}$ | $3.30 \times 10^{-5}$ |
| $150$ | $3.23 \times 10^{-5}$ | $2.10 \times 10^{-5}$ | $1.57 \times 10^{-5}$ |
| $200$ | $1.87 \times 10^{-5}$ | $1.26 \times 10^{-5}$ | $1.03 \times 10^{-5}$ |

Slopes between $n = 20$ and $200$: cone $-1.90$, flat $-1.63$, singular $-1.64$.

Damped Newton iterations: cone $7$ up to $n = 10$, $8$ at $n = 20$ and $30$, then $9$, $10$, $11$, $12$, $13$ at $n = 50$, $70$, $100$, $150$, $200$; flat $13$ at $n = 6$, $12$ from $n = 10$ to $20$, then about $14.5$, $15.6$, $21$, $24$, $32$, $35$ at $n = 30$, $50$, $70$, $100$, $150$, $200$; singular below the plot's floor of $4$ up to $n = 50$, then $5$, and the text: "never needs more than $5$ iterations".

## 11. Nochetto, Ntogkas, Zhang, Math. Comp. (2019)

R. H. Nochetto, D. Ntogkas, W. Zhang, "Two-scale method for the Monge-Ampere equation: convergence to the viscosity solution", Math. Comp. 88(316) (2019) 637-664, doi 10.1090/mcom/3353.
Read: local journal PDF (Zotero item 26H2AHTT, attachment QR8B3X2S); the text and the tables below were checked against rendered images of pp. 639-640 and 658-661, and Figure 2 (right) against the raster image embedded in the PDF ($1374 \times 1110$ pixels, extracted with `pdfimages`).
Our values next to these are in `two_scale.md`.

Scheme (Section 2): $u_\varepsilon$ is continuous and piecewise linear on a triangulation of $\Omega_h$, with the Dirichlet data at the boundary vertices; at an interior vertex $x_i$ the second difference at the coarse scale $\delta$ along a unit vector $v_j$ is (2.1)

$$
\nabla^2_\delta w(x_i; v_j) = \frac{w(x_i + \rho \delta v_j) - 2 w(x_i) + w(x_i - \rho \delta v_j)}{\rho^2 \delta^2},
$$

"where $0 < \rho \le 1$ is the largest number such that both $x_i \pm \rho \delta v_j \in \Omega_h$ for all $v_j \in \mathbb{S}$", one $\rho$ per vertex, and the equation is (2.4)

$$
T_\varepsilon[u_\varepsilon](x_i) = \min_{v \in \mathbb{S}^\perp_\theta} \Big( \prod_{j=1}^d \nabla^{2,+}_\delta u_\varepsilon(x_i; v_j) - \sum_{j=1}^d \nabla^{2,-}_\delta u_\varepsilon(x_i; v_j) \Big) = f(x_i),
$$

with $\nabla^{2,\pm}_\delta$ the positive and negative parts, $\mathbb{S}_\theta$ a set of unit vectors within $\theta$ of every unit vector, and $\mathbb{S}^\perp_\theta$ orthonormal frames from it; the paper does not say how it builds $\mathbb{S}_\theta$ in 2D.
"The computation of $\rho$ in (2.1) is exact, because $\Omega_h$ is a square" (Section 6.2).

Grid: $\Omega = (0, 1)^2$; the tables print "$N = 1089$, $h = 2^{-5}$" to "$N = 66049$, $h = 2^{-8}$", so $N = (n + 1)^2$ vertices with $n = 1/h$ cells per side: the convention of ADR 0001, here stated by the paper itself.
The mesh is not described in the text; Figure 2 (right) shows a uniform mesh of right triangles, each square cut by its diagonal from lower left to upper right.
Norm: "$L^\infty$-error" in the tables, "Error in the Sup Norm" in Figure 1; whether it is taken at the vertices or over $\Omega$ is not stated.

Solver (Section 6.1): damped semi-smooth Newton, $D T_\varepsilon[u^n] w^n = f - T_\varepsilon[u^n]$, $u^{n+1} = u^n + \tau w^n$ with $\tau \in (0, 1]$ such that the $L^2$ norm of the residual decreases, with the slant derivatives $H^+$ ("assigns $1$ to a strictly positive component and zero otherwise") and $H^-$ ("assigns $-1$ to a nonpositive component and $0$ otherwise") of the positive and negative parts, by Danskin's theorem at the minimising frame.
Start: "the Galerkin solution in $V_h$ to the auxiliary problem $\Delta u_0 = (d! f)^{1/d}$ in $\Omega$ and $u_0 = g$ on $\partial \Omega$", in 2D $\Delta u_0 = \sqrt{2 f}$, "but only for the coarser mesh $h = 2^{-5}$"; on the finer meshes of Table 1 the interpolant of the solution on the previous mesh, and in Table 2 the Galerkin start at every $h$.
Stop: $\lVert f - T_\varepsilon[u^{n+1}] \rVert_{L^2} < 10^{-8} \lVert f - T_\varepsilon[u^0] \rVert_{L^2}$.
The linear systems are solved by MATLAB's backslash, and FELICITY locates the stencil ends in the mesh.

$P$: "The number $P = 4(D - 1)$ stands for the number of points $x_i \pm \delta v_j$ used in the evaluation of the operator $T_\varepsilon$ at each interior node $x_i \in \mathcal{N}^0_h$ and for $D$ directions $v_j$ in a quarter circle dictated by $\theta$."

Scales (Section 6.2, p. 659): "For the first two examples we choose $\delta = h^\alpha$ and $\theta = h^\beta$ for appropriate $\alpha, \beta > 0$ which yield provable rates of convergence according to theory [30]. We stress that smaller values of $\theta$ lead to similar convergence rates but affect the sparsity pattern of the matrix in the semi-smooth Newton iteration because the number of search directions within $\mathbb{S}_\theta$ increase. We thus choose $\theta$ consistent with theory [30]."
Read literally, both constants are $1$; the sentences of each example below give the rates only, with "$\approx$" and "$O(\cdot)$".
The paper's own $P$ and Figure 2 rule the constant $1$ out for $\theta$ on every example and for $\delta$ on T20 (below, and `two_scale.md`, Finding 5).

### Table 1 (top), smooth Hessian, T1

$u = e^{\lvert x \rvert^2 / 2}$, $f = (1 + \lvert x \rvert^2) e^{\lvert x \rvert^2}$; "We choose $\delta, \theta \approx h^{1/2}$ on the basis of [30, Theorem 5.3]".

| $h$ | $N$ | $P$ | $L^\infty$ error | Newton steps |
|---|---|---|---|---|
| $2^{-5}$ | $1089$ | $16$ | $5.4 \times 10^{-3}$ | $8$ |
| $2^{-6}$ | $4225$ | $24$ | $2.8 \times 10^{-3}$ | $7$ |
| $2^{-7}$ | $16641$ | $36$ | $1.5 \times 10^{-3}$ | $7$ |
| $2^{-8}$ | $66049$ | $52$ | $7.8 \times 10^{-4}$ | $8$ |

### Table 1 (bottom), discontinuous Hessian, T20

$u = \tfrac12 (\max(\lvert x - x_0 \rvert - 0.2, 0))^2$, $f = \max(1 - 0.2 / \lvert x - x_0 \rvert, 0)$, $x_0 = (0.5, 0.5)$; "We choose $\delta = O(h^{4/5})$ and $\theta = O(h^{2/5})$ on the basis of [30, Theorem 5.6]", and "This time [30] suggests a larger $\theta$, but we choose a smaller $\theta$ without compromising the sparsity pattern of the Newton matrix".

| $h$ | $N$ | $P$ | $L^\infty$ error | Newton steps |
|---|---|---|---|---|
| $2^{-5}$ | $1089$ | $20$ | $4.0 \times 10^{-3}$ | $10$ |
| $2^{-6}$ | $4225$ | $28$ | $1.9 \times 10^{-3}$ | $9$ |
| $2^{-7}$ | $16641$ | $36$ | $9.0 \times 10^{-4}$ | $9$ |
| $2^{-8}$ | $66049$ | $48$ | $5.7 \times 10^{-4}$ | $9$ |

Figure 2 (right) shows the stencil of the vertex $(0.76562, 0.53906)$ in this example at $h = 2^{-7}$, "the thirty-six directions $v_j$ in $\mathbb{S}_\theta$ scaled by $\delta$"; text and caption: "$\delta / h \approx 7$".

### Table 2, unbounded $f$, T2

$u = -\sqrt{2 - \lvert x \rvert^2}$, $f = 2 (2 - \lvert x \rvert^2)^{-2}$; "We choose $\delta$ and $\theta$ similarly to the smooth Hessian case, but without any theoretical justification".

| $h$ | $N$ | $P$ | $L^\infty$ error | Newton steps |
|---|---|---|---|---|
| $2^{-5}$ | $1089$ | $16$ | $8.3 \times 10^{-3}$ | $8$ |
| $2^{-6}$ | $4225$ | $24$ | $5.0 \times 10^{-3}$ | $15$ |
| $2^{-7}$ | $16641$ | $36$ | $3.3 \times 10^{-3}$ | $18$ |
| $2^{-8}$ | $66049$ | $52$ | $2.0 \times 10^{-3}$ | $50$ |

### The constants, as we read them

The paper's general sentence reads as the constant $1$ for both scales, but its own $P$ and Figure 2 contradict that, except for $\delta = h^{1/2}$ on T1 and T2:

- $\theta = h^{1/2}$ gives $D = \lceil (\pi / 2) / \theta \rceil = 9$, $13$, $18$, $26$ frames, so $P = 4 (D - 1) = 32$, $48$, $68$, $100$ against the printed $16$, $24$, $36$, $52$ of Tables 1 (top) and 2;
- $\theta = h^{2/5}$ gives $D = 7$, $9$, $11$, $15$, so $P = 24$, $32$, $40$, $56$ against the printed $20$, $28$, $36$, $48$ of Table 1 (bottom), and $11$ frames at $h = 2^{-7}$ where Figure 2 draws $10$;
- $\delta = h^{4/5}$ gives $\delta / h = 2.64$ at $h = 2^{-7}$, against the "$\delta / h \approx 7$" of the text and the $6.45$ of Figure 2.

So the constants below depart from the literal statement wherever it contradicts the printed $P$ or Figure 2; we fixed them before the logged runs, from $P$ and Figure 2, and `run_two_scale.py` asserts the printed $P$ in every row of the main setting.
`two_scale.csv` also runs the literal statement (`two_scale.md`, Finding 5).

- Figure 2 (right): the mesh lines calibrate $h$; the centre and the stencil ends were located by blob detection.
  The figure draws $40$ ends; $36$ were located (the other four, at $0^\circ$, $265^\circ$, $270^\circ$ and $355^\circ$, merge with a neighbour or with the label), at radii $6.42 h$ to $6.47 h$, mean $6.45 h$, and at angles $9.45^\circ$ apart except for one gap of $4.9^\circ$ just below $90^\circ$ and its images under $v \mapsto v^\perp$ and $v \mapsto -v$.
  So the directions are $k \theta$, $k = 0, \dots, D - 1$, with their perpendiculars, $D = 10$ frames and $\theta = 9.45^\circ = 0.165$, which is $(\sqrt 2 h)^{2/5}$ at $h = 2^{-7}$ ($\sqrt 2 h$ is the diameter of the triangles); the last frame stops short of $90^\circ$.
  The figure has $4 D = 40$ ends where the paper's $P = 4 (D - 1)$ gives $36$, the "thirty-six directions" of the text: $P$ undercounts by $4$.
- Table 1 (bottom): $\theta = (\sqrt 2 h)^{2/5}$ gives $D = \lceil (\pi / 2) / \theta \rceil = 6$, $8$, $10$, $13$, so $P = 20$, $28$, $36$, $48$, the printed values; $\delta = 6.45 h_7 (h / h_7)^{4/5}$ with $h_7 = 2^{-7}$, the radius of Figure 2 at the stated rate, so $\delta / h = 4.89$, $5.62$, $6.45$, $7.41$.
  The SISC paper's "$\delta_m = 2.44\, h$", read as $2.44\, h^{4/5}$, is $6.44 h$ at $h = 2^{-7}$, inside the spread of the figure (section 12); the printed digits of Table 1 (bottom) hold at $6.45 h_7$ but not across that spread (`two_scale.md`, Finding 2).
- Tables 1 (top) and 2: $\delta = h^{1/2}$, the literal statement, which no printed number contradicts ($\delta / h = 5.66$, $8$, $11.3$, $16$), and $\theta = (\pi / 2) (\sqrt 2 h)^{1/2}$, which gives $D = 5$, $7$, $10$, $14$ and $P = 16$, $24$, $36$, $52$, the printed values.

## 12. Nochetto, Ntogkas, SIAM J. Sci. Comput. (2019)

R. H. Nochetto, D. Ntogkas, "Convergent two-scale filtered scheme for the Monge-Ampere equation", SIAM J. Sci. Comput. 41(2) (2019) B295-B319, doi 10.1137/18M1191634.
Read: local journal PDF (Zotero item 5F4XNECW, attachment G22RDHWY); the tables, the filters and the sentences below were checked against rendered images of pp. B300 to B302, B304, B305, B308 and B311, and the sentences from pp. B303, B309 and B312 against the PDF's text layer.
Our values next to these are in `two_scale.md`.

Operators: $T_{\varepsilon,m}$ (1.4) is the monotone operator of section 11 ((2.4) of the Math. Comp. paper, the paper's reference [25]), at a coarse scale $\delta_m$ and an angle step $\theta_m$ on continuous piecewise linear functions; it is `FETwoScale`.
$T_{\varepsilon,a}$ (1.6), the accurate operator, takes the same min over frames of five-point second differences (1.5) of continuous piecewise quadratic functions on a mesh of size $2 h$ with the same nodes, at its own $\delta_a$ and $\theta_a$; the filtered scheme $T_{\varepsilon,f}$ (1.7) combines the two through a filter function of their difference over a scale $\tau$.
$T_{\varepsilon,a}$ is `TwoScaleAccurate` and $T_{\varepsilon,f}$ is `TwoScaleFiltered`, solved by `FETwoScaleFiltered`; the columns of all three are transcribed below, and our values next to them are in `two_scale.md` and `two_scale_filtered.csv`.

Grid: $\Omega = [0, 1]^2$, "$N = 4225$, $h = 2^{-6}$" to "$N = 263169$, $h = 2^{-9}$", so $N = (n + 1)^2$ vertices with $n = 1/h$ cells per side, as in section 11.
Norm: "$L^\infty$ error" in the tables; Section 3.1 compares $\lVert u - u^1_\varepsilon \rVert_{L^\infty(\Omega)}$ and $\lVert u - u^2_\varepsilon \rVert_{L^\infty(\Omega)}$, "where $u^1_\varepsilon \in \mathbb{V}^1_h$ solves (1.4) and $u^2_\varepsilon \in \mathbb{V}^2_{2h}$ solves (1.6), whence the number of degrees of freedom is the same in both examples", and Section 4.2 "the $\ell^\infty$-norm of the difference between $\mathbf{U}_\varepsilon$ and $u$ at the nodes".
Mesh (Section 3.1): "Since $\Omega$ is polygonal, the computational domain $\Omega_h = \Omega$ and the isoparametric maps of $\mathcal{T}^2_{2h}$ for boundary elements are simply affine."

### Table 1, $T_{\varepsilon,m}$ column, T1 and T20

Caption (p. B302): "$L^\infty$ error for monotone and accurate operators, $T_{\varepsilon,m}$ and $T_{\varepsilon,a}$, for the smooth Hessian (top) and the discontinuous Hessian (bottom). $P$: Number of points $x_i \pm \delta_a v_j, x_i \pm \frac{\delta_a}{2} v_j$ used for $T_{\varepsilon,a}$ at each $x_i \in \mathcal{N}^0_h$; $P = 8(D - 1)$ ... The number of Newton iterations corresponds to $T_{\varepsilon,a}$."
So the table prints neither $P$ nor Newton steps for $T_{\varepsilon,m}$, nor its $\delta_m$ and $\theta_m$.

| $h$ | $N$ | T1, $T_{\varepsilon,m}$ | T20, $T_{\varepsilon,m}$ |
|---|---|---|---|
| $2^{-6}$ | $4225$ | $2.8 \times 10^{-3}$ | $1.9 \times 10^{-3}$ |
| $2^{-7}$ | $16641$ | $1.5 \times 10^{-3}$ | $9.0 \times 10^{-4}$ |
| $2^{-8}$ | $66049$ | $7.8 \times 10^{-4}$ | $5.7 \times 10^{-4}$ |
| $2^{-9}$ | $263169$ | $6.4 \times 10^{-4}$ | $3.83 \times 10^{-4}$ |

At $h = 2^{-6}$ to $2^{-8}$ these are the values of section 11's Table 1; the row $h = 2^{-9}$ is new.
The text on T1 (p. B302): "It is worth noting that the accuracy improvement for the monotone operator for the smooth example exhibits saturation in the last refinement. Upon examining where the error is largest, we realize that it appears on the boundary layer that arises from the definition of $T_{\varepsilon,m}$. As shown in [26, Theorem 5.3], this error does not obey operator consistency, but is instead bounded by $C \lVert u \rVert_{W^2_\infty(\Omega)} \delta_m$ through a barrier argument. This effect manifests in our experiments, where for $h = 2^{-9}$ the above upper bound is already of order $10^{-2}$."
Tables 2 and 3 (pp. B304, B305) repeat these $T_{\varepsilon,m}$ columns from $h = 2^{-5}$, with section 11's $5.4 \times 10^{-3}$ and $4.0 \times 10^{-3}$ there.

### Table 4, $T_{\varepsilon,m}$ column, T2

Caption (p. B308): "Unbounded $f$, $\tau = 13 e^2 h^{2/5}$."; the text: "we choose the same parameters as for the smooth example".

| $h$ | T2, $T_{\varepsilon,m}$ |
|---|---|
| $2^{-5}$ | $8.3 \times 10^{-3}$ |
| $2^{-6}$ | $5.0 \times 10^{-3}$ |
| $2^{-7}$ | $3.3 \times 10^{-3}$ |
| $2^{-8}$ | $2.0 \times 10^{-3}$ |

These are the values of section 11's Table 2.

### The constants of $T_{\varepsilon,m}$

- Remark 5.6 (p. B311), for a smooth $u$: "Lemma 5.5 gives a consistency error of order $h$ upon equating $\delta_m^2$, $\theta_m^2$, and $\frac{h^2}{\delta_m^2}$ and taking $\delta_m = h^{1/2}$", the $\delta$ of section 11 for T1.
- Section 4.2, Experiment 2 (p. B304), on T20: "we choose $\tau = 0.62\, h^{2/5}$, which is motivated by the theoretical consistency error of the monotone operator for $\delta_m = 2.44\, h$".
  Read literally, $\delta_m / h = 2.44$ at every $h$, against the "$\delta / h \approx 7$" of the Math. Comp. paper's Figure 2 at $h = 2^{-7}$.
  Lemma 5.5 bounds the consistency error of $T_{\varepsilon,m}$ for $u \in W^2_\infty$ by a constant times $h^2 / \delta_m^2 + \theta_m^2$ (and a term that does not vanish), which falls like the $h^{2/5}$ of $\tau$ when $\delta_m$ is a multiple of $h^{4/5}$, and not at all when $\delta_m = 2.44\, h$.
  Read as $\delta_m = 2.44\, h^{4/5}$, it gives $\delta / h = 2.44 \cdot 2^{7/5} = 6.44$ at $h = 2^{-7}$, inside the $6.42$ to $6.47$ of Figure 2 (section 11); our main setting, $6.45\, h_7 (h / h_7)^{4/5}$, is $2.444\, h^{4/5}$.
  `two_scale.csv` runs both readings (`two_scale.md`, Finding 2).
- At $h = 2^{-9}$ the paper prints no $P$, $\delta_m$ or $\theta_m$ for $T_{\varepsilon,m}$; we extend the rules of section 11, which give $\delta / h = 22.6$ and $D = 20$ frames on T1, $\delta / h = 8.51$ and $D = 17$ on T20.

### Table 1, $T_{\varepsilon,a}$ columns, T1 and T20

The caption is quoted above; $P = 8(D - 1)$ counts the stencil ends $x_i \pm \delta_a v_j$ and $x_i \pm \frac{\delta_a}{2} v_j$ of $D$ frames, as section 11's $P = 4(D - 1)$ counts three-point ends, and the Newton steps are those of $T_{\varepsilon,a}$.

| $h$ | T1, $P$ | T1, $T_{\varepsilon,a}$ | T1, Newton | T20, $P$ | T20, $T_{\varepsilon,a}$ | T20, Newton |
|---|---|---|---|---|---|---|
| $2^{-6}$ | $56$ | $1.91 \times 10^{-4}$ | $6$ | $40$ | $2.48 \times 10^{-4}$ | $9$ |
| $2^{-7}$ | $88$ | $8.60 \times 10^{-5}$ | $5$ | $56$ | $1.51 \times 10^{-4}$ | $12$ |
| $2^{-8}$ | $144$ | $4.17 \times 10^{-5}$ | $5$ | $72$ | $8.34 \times 10^{-5}$ | $14$ |
| $2^{-9}$ | $224$ | $2.42 \times 10^{-5}$ | $7$ | $96$ | $5.31 \times 10^{-5}$ | $20$ |

So $D = 8, 12, 19, 29$ on T1 and $D = 6, 8, 10, 13$ on T20.
The text (p. B302): "For the smooth case, we observe that the accurate operator exhibits a significant improvement beyond one order of magnitude. Although there is no theoretical result to support this fact, it can be formally explained by the regularity of the solution and the higher order operator consistency error in Lemma 5.8", and on T20, "We also notice, in contrast to [25], an increase in the number of Newton iterations with each refinement for $T_{\varepsilon,a}$. This may be attributed to the lack of monotonicity of $T_{\varepsilon,a}$."

### Tables 2 and 3, the filtered scheme, T1 and T20

Table 2 (p. B304), caption: "Smooth Hessian, $\tau = 6 e^2 h$. The $L^\infty$ error for $T_{\varepsilon,f}$ is up to an order of magnitude smaller than $T_{\varepsilon,m}$. Active set is the number of nodes where the low-accuracy operator $T_{\varepsilon,m}$ dominates. The number of Newton iterations for the filtered scheme is also displayed."
Table 3 (p. B305), caption: "Discontinuous Hessian, $\tau = 0.62\, h^{2/5}$. The $L^\infty$ error for $T_{\varepsilon,f}$ is about one order of magnitude better than that of $T_{\varepsilon,m}$ and slightly better than of $T_{\varepsilon,a}$. The latter is explained in Figure 3."

| Table | $h$ | $T_{\varepsilon,m}$ | $T_{\varepsilon,a}$ | $T_{\varepsilon,f}$ | $T_{\varepsilon,f}$ Newton | Active set |
|---|---|---|---|---|---|---|
| 2, T1 | $2^{-5}$ | $5.4 \times 10^{-3}$ | $5.16 \times 10^{-4}$ | $1.01 \times 10^{-3}$ | $6$ | $17$ |
| 2, T1 | $2^{-6}$ | $2.8 \times 10^{-3}$ | $1.91 \times 10^{-4}$ | $3.16 \times 10^{-4}$ | $6$ | $57$ |
| 2, T1 | $2^{-7}$ | $1.5 \times 10^{-3}$ | $8.60 \times 10^{-5}$ | $1.20 \times 10^{-4}$ | $6$ | $214$ |
| 2, T1 | $2^{-8}$ | $7.8 \times 10^{-4}$ | $4.17 \times 10^{-5}$ | $5.00 \times 10^{-5}$ | $7$ | $918$ |
| 2, T1 | $2^{-9}$ | $6.4 \times 10^{-4}$ | $2.42 \times 10^{-5}$ | $1.99 \times 10^{-5}$ | $8$ | $5035$ |
| 3, T20 | $2^{-5}$ | $4.0 \times 10^{-3}$ | $5.67 \times 10^{-4}$ | $5.50 \times 10^{-4}$ | $5$ | $22$ |
| 3, T20 | $2^{-6}$ | $1.9 \times 10^{-3}$ | $2.48 \times 10^{-4}$ | $2.48 \times 10^{-4}$ | $8$ | $8$ |
| 3, T20 | $2^{-7}$ | $9.0 \times 10^{-4}$ | $1.51 \times 10^{-4}$ | $1.40 \times 10^{-4}$ | $12$ | $248$ |
| 3, T20 | $2^{-8}$ | $5.7 \times 10^{-4}$ | $8.34 \times 10^{-5}$ | $7.58 \times 10^{-5}$ | $14$ | $1904$ |
| 3, T20 | $2^{-9}$ | $3.83 \times 10^{-4}$ | $5.31 \times 10^{-5}$ | $4.89 \times 10^{-5}$ | $16$ | $10825$ |

The rows at $h = 2^{-5}$ of the $T_{\varepsilon,a}$ column are not in Table 1.
Experiment 1 (p. B304), T1: "This choice is motivated by the theoretical truncation error of $T_{\varepsilon,m}$ for the corresponding choice of $\delta_m$. For this example we use the original, symmetric, filter $F_\sigma$ with $\sigma = 10^{-4}$. This falls under the existence and convergence results of section 6, since $f(x) = (1 + \lvert x \rvert^2) e^{\lvert x \rvert^2} \ge e > \tau$ in $\Omega$ for all values of $h$ that are used in Table 2. We observe a small active set, with relative size around 1%-2% for all refinements."
On $\Omega = [0, 1]^2$ that $f$ is $1$ at the origin, so $f \ge 1$, not $e$; and $\tau = 6 e^2 / 32 = 1.39$ at $h = 2^{-5}$, so $\tau > \min f$ in the first row, outside the condition $\tau < f_0$ of Lemma 6.2, and $\tau < 1$ from $h = 2^{-6}$.
Figure 2 (p. B305), the active set at $h = 2^{-8}$: "The active set is concentrated on the upper corner and, less, on the lower and left side."
The text (p. B304): "We observe the aforementioned boundary layer effect, especially close to the upper-right corner, where $u$ and its derivatives are larger."
Experiment 2 (p. B304), T20: "we choose $\tau = 0.62\, h^{2/5}$ ... We use the nonsymmetric filter $\widetilde F_\sigma$ with $\sigma = 10^{-4}$ in (2.5)."
Figure 3 and the text (p. B305): "the circle of discontinuity of the Hessian dominates the active set and is precisely the set of nodes where the accurate operator exhibits the biggest error"; at $h = 2^{-7}$ (Figure 4) the active set "includes the layer $\delta_m$, away from the circle of discontinuity, the center of the domain, where $f = 0$ and the problem degenerates, and a small boundary layer at the corners".

### Table 4, the filtered scheme, T2

Caption (p. B308): "Unbounded $f$, $\tau = 13 e^2 h^{2/5}$. The $L^\infty$ error for $T_{\varepsilon,f}$ is slightly better than that of $T_{\varepsilon,m}$, but one order of magnitude better than $T_{\varepsilon,a}$."

| $h$ | $T_{\varepsilon,m}$ | $T_{\varepsilon,a}$ | $T_{\varepsilon,f}$ | Newton, $T_{\varepsilon,a}$ | Newton, $T_{\varepsilon,f}$ | Active set |
|---|---|---|---|---|---|---|
| $2^{-5}$ | $8.3 \times 10^{-3}$ | $6.4 \times 10^{-2}$ | $4.5 \times 10^{-3}$ | $20$ | $13$ | $6$ |
| $2^{-6}$ | $5.0 \times 10^{-3}$ | $4.6 \times 10^{-2}$ | $2.9 \times 10^{-3}$ | $13$ | $36$ | $19$ |
| $2^{-7}$ | $3.3 \times 10^{-3}$ | $3.3 \times 10^{-2}$ | $3.1 \times 10^{-3}$ | $33$ | $49$ | $89$ |
| $2^{-8}$ | $2.0 \times 10^{-3}$ | $2.3 \times 10^{-2}$ | $1.9 \times 10^{-3}$ | $75$ | $51$ | $336$ |

The text (p. B308): "we choose the same parameters as for the smooth example, due to the high regularity of $u$ away from the boundary ... We also follow [25] in terms of the initial guess; i.e., we use the solution of $\Delta u_0 = (d! f)^{1/d}$ ... Lastly, we choose $\tau \approx 13 e^2 h^{2/5}$. This is a large parameter which, we observe numerically, allows for the accurate operator to take over away from the singular corner."
The paper does not say which filter Table 4 uses; $f = 2 / (2 - \lvert x \rvert^2)^2 \ge 1/2$ does not touch zero, so the convention after (2.5) gives $F_\sigma$.

### The filter

(2.1) and (1.7): $A[\mathbf{U}_\varepsilon](x_i) := T_{\varepsilon,a}[u^2_\varepsilon](x_i) - T_{\varepsilon,m}[u^1_\varepsilon](x_i)$ and $T_{\varepsilon,f}[\mathbf{U}_\varepsilon](x_i) := T_{\varepsilon,m}[u^1_\varepsilon](x_i) + \tau F(A[\mathbf{U}_\varepsilon](x_i) / \tau) = f(x_i)$, where $u^1_\varepsilon$ and $u^2_\varepsilon$ are the piecewise linear and the piecewise quadratic functions with the nodal values $\mathbf{U}_\varepsilon$.
(2.2), the symmetric filter:

$$
F_\sigma(s) := \begin{cases} s, & \lvert s \rvert \le 1, \\ 0, & \lvert s \rvert \ge 1 + \sigma, \\ -\frac{s}{\sigma} + \frac{1 + \sigma}{\sigma}, & 1 < s < 1 + \sigma, \\ -\frac{s}{\sigma} - \frac{1 + \sigma}{\sigma}, & -1 - \sigma < s < -1. \end{cases}
$$

(2.5), the nonsymmetric filter, equal to $F_\sigma$ for $s \le 0$ and to $0$ for $s > 0$:

$$
\widetilde F_\sigma(s) := \begin{cases} s, & -1 \le s \le 0, \\ -\frac{s}{\sigma} - \frac{1 + \sigma}{\sigma}, & -1 - \sigma \le s \le -1, \\ 0, & \text{otherwise}. \end{cases}
$$

The convention (p. B301): "(2.2) is used in (1.7) whenever the right-hand side $f(x) \ge f_0 > 0$ for all $x \in \Omega$, whereas (2.5) is our choice provided $f$ touches zero. We emphasize that this decision depends on $f$ but not on the space location $x$."
At $\sigma = 1$, $F_\sigma$ is the filter $S$ of section 5 (Froese-Oberman 2013), `filter_function`.
Section 4.1 (p. B303): "In practice, we take $\sigma = 10^{-4}$, which leads to such a tiny window for the last two cases in (2.2) that they do not occur in practice ... The use of semismooth Newton for the range $1 \le \lvert s \rvert \le 1 + \sigma$ is however questionable ... we observe computationally that the semismooth Newton becomes very slow and for very fine meshes it does not even converge [for $\sigma = 1$] ... For any fixed value of $\sigma$, we still employ a semismooth Newton iteration and treat all the corners of the filter $F_\sigma$ similarly to the min and max functions in [25]. Moreover, using $\sigma = 10^{-4}$ the likelihood of $\lvert T_{\varepsilon,a}[u^2_\varepsilon](x_i) - T_{\varepsilon,m}[u^1_\varepsilon](x_i) \rvert \in [1, 1 + \sigma]$ is rather small and indeed it rarely occurs in practice."
The active set is, in the paper's words, "the region where the monotone operator dominates" (p. B303) and "the number of nodes where the low-accuracy operator $T_{\varepsilon,m}$ dominates" (Table 2); we count the nodes where the filter is not the identity, $\lvert A / \tau \rvert > 1$ (with $A / \tau > 0$ too for $\widetilde F_\sigma$), and report those in the band $1 < \lvert A / \tau \rvert < 1 + \sigma$ apart.

### The constants of $T_{\varepsilon,a}$, the start and the solver

- Remark 5.9 (p. B312): "for a smooth function $u \in C^{5,1}(\Omega)$ Lemma 5.8 gives a consistency error of order $h^2$, instead of only order $h$, which corresponds again to the optimal choice $\delta_a = h^{1/2}$."
- The paper prints neither $\delta_a$ nor $\theta_a$, only $P$; Section 4.4 (p. B309): "we may choose $\delta_m$ and $\theta_m$ as well as $\delta_a$ and $\theta_a$ (with some modifications) on the basis of [26, Theorem 5.3] ... Note that the ensuing constants are not accessible in either case."
  On T20 the printed $D = 6, 8, 10, 13$ of $T_{\varepsilon,a}$ at $h$ are section 11's $D$ of $T_{\varepsilon,m}$ at $2 h$, the size of the quadratic elements' mesh; on T1 they are not ($D = 5$ there at $h = 2^{-5}$ against $8$ at $h = 2^{-6}$).
  The rules we fixed are in `two_scale.md`.
- Start, Section 4.5 (p. B309): "To construct the initial guess, we solve a Laplace problem on the coarsest mesh and, for each subsequent refinement, we interpolate the solution of (1.7) on the previous mesh. This is an efficient choice from [25], suggested earlier in [18], that we preserve for both the accurate and filtered schemes. To achieve this, we need to interpolate a quadratic function on a finer mesh. We thus create the new mesh $\mathcal{T}^2_h$ at the end of each iteration and use the searching and interpolation capabilities of FELICITY to associate each node of $\mathcal{T}^2_h$ with a simplex of $\mathcal{T}^2_{2h}$ and interpolate $u^2_\varepsilon$ in $\mathcal{T}^2_h$."
  The Laplace problem is section 11's $\Delta u_0 = \sqrt{2 f}$; on T2 that start at every $h$ (Table 4's text above).
- The Newton iteration is section 11's (Section 4.1 above); Section 3.2 (p. B302) on the linear solver: "The monotone operator $T_{\varepsilon,m}$ in [25] was implemented using a direct solver for the linear system, i.e., the MATLAB backslash operator. However, for very fine meshes which yield many directions an iterative method like conjugate gradient may be more appropriate. The situation is more critical for the accurate operator $T_{\varepsilon,a}$ due to its worse sparsity pattern discussed above."

## 13. Dean, Glowinski, Comput. Methods Appl. Mech. Engrg. (2006)

E. J. Dean, R. Glowinski, "Numerical methods for fully nonlinear elliptic equations of the Monge-Ampere type", Comput. Methods Appl. Mech. Engrg. 195 (2006) 1344-1386, doi 10.1016/j.cma.2005.05.023.
Read: local journal PDF (Zotero item KVWDYFQP, attachment NB5ZMIE3); every number below was checked against rendered images of pp. 1360-1365 and 1371-1374.
The ETNA paper of the same authors (2006) prints other numbers for related tests; none of them is used here.
Our values next to these are in `dean_glowinski.md`.

Discretisation (Section 5.2): continuous piecewise linear elements on the uniform triangulation of $\Omega = (0, 1)^2$ in Fig. 2, each square of side $h$ cut by its diagonal from the lower left to the upper right corner, with $h$ "the length of the edges adjacent to the right angles", so $h = 1/N$ for $N$ cells per side, as ADR 0001 reads it.
The discrete Hessian $D^2_h \psi$ lives at the interior vertices $P_k$ (eqs. (55)-(56)); on this triangulation it is the finite differences (59)-(61).
Norms: $\lVert \cdot \rVert_{0, \Omega}$, written $L^2(\Omega)$ or $(L^2(\Omega))^4$, is the lumped norm $(\sum_k (A_k / 3) \lvert v(P_k) \rvert^2)^{1/2}$ of (68)-(70) over the interior vertices, with the Frobenius norm for a matrix field; $A_k / 3 = h^2$ on this triangulation.
Columns: $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$, the error, and $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$, the distance between the discrete Hessian and the auxiliary field $p$ with $\det p = f$.
Start: the discrete Poisson-Dirichlet problem $-\Delta \varphi = \sqrt f$ in $\Omega$, $\varphi = g$ on $\Gamma$, with the lumped load, for the augmented Lagrangian (eq. (76), and in the text of the first test) and for the least squares (eqs. (127)-(128)).

### Augmented Lagrangian, Section 6, $r = 1$

Algorithm (72)-(75), with the step (74) solved by a conjugate gradient method preconditioned by fast Poisson solvers (Remark 6.2).

Table 1, first test (T1), "after 100 iterations":

| $h$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|
| $1/32$ | $2.6 \times 10^{-5}$ | $2.8 \times 10^{-5}$ |
| $1/64$ | $6.7 \times 10^{-6}$ | $4.1 \times 10^{-5}$ |
| $1/128$ | $1.8 \times 10^{-6}$ | $4.8 \times 10^{-5}$ |

Second test: $\det D^2 \psi = R^2 / (R^2 - \lvert x \rvert^2)^2$ with $\psi = \sqrt{R^2 - \lvert x \rvert^2}$ on $\Gamma$, the concave solution $\psi = \sqrt{R^2 - \lvert x \rvert^2}$; our T32 is its negative for $R = 2$.
For $R = \sqrt 2$ (T2 negated), where $\psi$ is not in $H^2$, and for $R = \sqrt 2 + 10^{-2}$ the text reports algorithm (72)-(75) "divergent for any value of $r$".
Remark 6.1: at $h = 1/32$ the iterations stop on (93), $\lVert D^2_h \psi^n_h - p^n_h \rVert_{0, \Omega} \le 10^{-6}$, after $78$ steps for $R = 2$ and $117$ for $R = \sqrt 2 + 10^{-1}$, and at $h = 1/64$ and $1/128$ after the same numbers of steps.

Table 2, $R = 2$, $78$ iterations:

| $h$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|
| $1/32$ | $4.45 \times 10^{-6}$ | $9.48 \times 10^{-7}$ |
| $1/64$ | $1.14 \times 10^{-6}$ | $1.35 \times 10^{-6}$ |
| $1/128$ | $2.97 \times 10^{-7}$ | $1.58 \times 10^{-6}$ |

Table 3, $R = \sqrt 2 + 10^{-1}$, $117$ iterations:

| $h$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|
| $1/32$ | $2.20 \times 10^{-5}$ | $9.68 \times 10^{-7}$ |
| $1/64$ | $5.51 \times 10^{-6}$ | $1.54 \times 10^{-6}$ |
| $1/128$ | $1.37 \times 10^{-6}$ | $2.04 \times 10^{-6}$ |

Table 4, third test (T3, $\psi = \frac{2 \sqrt 2}{3} \lvert x \rvert^{3/2}$, $f = 1 / \lvert x \rvert$), "after 160 iterations":

| $h$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|
| $1/32$ | $5.56 \times 10^{-5}$ | $9.91 \times 10^{-7}$ |
| $1/64$ | $1.50 \times 10^{-5}$ | $1.60 \times 10^{-6}$ |
| $1/128$ | $3.94 \times 10^{-6}$ | $2.02 \times 10^{-6}$ |

Fourth test, problem (1): $\det D^2 \psi = 1$ in $\Omega$, $\psi = 0$ on $\Gamma$, which has no classical solution; its concave generalised solution is the negative of the affine image $(u(2 y - 1) - 1) / 4$ of T7's.
No table: the text says that $\lbrace \psi^n_h, p^n_h \rbrace$ "converges geometrically (albeit slowly)" while $\lbrace \lambda^n_h \rbrace$ "diverges arithmetically", and gives, for $h = 1/32$, $1/64$ and $1/128$, without a number of iterations,

| $h$ | on $\Omega$ | on $\Omega_1 = (1/8, 7/8)^2$ | on $\Omega_2 = (1/4, 3/4)^2$ |
|---|---|---|---|
| $1/32$ | $1.8 \times 10^{-2}$ | $2.7 \times 10^{-4}$ | $4.4 \times 10^{-5}$ |
| $1/64$ | $3.3 \times 10^{-2}$ | $4.1 \times 10^{-4}$ | $4.9 \times 10^{-5}$ |
| $1/128$ | $4.2 \times 10^{-2}$ | $4.9 \times 10^{-4}$ | $5.1 \times 10^{-5}$ |

of $\lVert D^2_h \psi^c_h - p^c_h \rVert$ on each set.
Fig. 10 is a raster image of $\psi^c_h$ at $h = 1/64$; Figs. 11 and 12 plot $\psi^c_h$ along $x_1 = 1/2$ and $x_1 = x_2$ for $h = 1/32$, $1/64$ and $1/128$, in three curves, one solid, one dashed and one dash-dot, with no legend to say which $h$ each is.
The journal PDF draws Figs. 11 and 12 as vector paths, and the peaks of their curves, at $x_2 = 1/2$ and at the centre, in the units of the axes, are

| curve | Fig. 11 | Fig. 12 |
|---|---|---|
| solid | $0.18288$ | $0.18296$ |
| dashed | $0.18219$ | $0.18225$ |
| dash-dot | $0.18052$ | $0.18054$ |

read with `mutool draw -F trace` from p. 1366 (PDF page 23 of NB5ZMIE3): in Fig. 11 the top of the Bézier segment that spans $x_2 = 1/2$, in Fig. 12 the path's vertex at the centre, against the axes' ticks $0$ to $0.25$ (script and output: `/jczhang02/maesolvers-data/logs/dean-glowinski-figures.log` on a100server).
The two figures, which show the same values at the centre, differ by up to $8 \times 10^{-5}$, the precision of this reading.

### Least squares, Section 7

The Marchuk-Yanenko splitting (129)-(131) of the flow (125) with time step $\tau$, the local step (132) solved by Newton's method at each interior vertex; $n_{\text{stop}}$ is "the number of time steps which have been performed", and no stopping rule is printed.
Values keep the printed scaling.

Table 5, first test (T1):

| $h$ | $\tau$ | $n_{\text{stop}}$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|---|---|
| $1/32$ | $0.01$ | $286$ | $0.5704 \times 10^{-2}$ | $0.1217 \times 10^{-2}$ |
| $1/32$ | $0.005$ | $540$ | $0.2705 \times 10^{-2}$ | $0.2553 \times 10^{-2}$ |
| $1/32$ | $0.0025$ | $1373$ | $0.3110 \times 10^{-2}$ | $0.1917 \times 10^{-3}$ |
| $1/64$ | $0.01$ | $357$ | $0.2720 \times 10^{-2}$ | $0.1212 \times 10^{-2}$ |
| $1/64$ | $0.005$ | $983$ | $0.7775 \times 10^{-3}$ | $0.1059 \times 10^{-3}$ |
| $1/64$ | $0.0025$ | $1272$ | $0.6096 \times 10^{-3}$ | $0.9992 \times 10^{-4}$ |

Table 6, second test, $R = 2$ (T32 negated):

| $h$ | $\tau$ | $n_{\text{stop}}$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|---|---|
| $1/32$ | $0.5$ | $76$ | $0.5556 \times 10^{-5}$ | $0.1535 \times 10^{-6}$ |
| $1/32$ | $1$ | $54$ | $0.4993 \times 10^{-5}$ | $0.6684 \times 10^{-7}$ |
| $1/32$ | $2$ | $41$ | $0.4735 \times 10^{-5}$ | $0.5820 \times 10^{-7}$ |
| $1/32$ | $4$ | $36$ | $0.4531 \times 10^{-5}$ | $0.5174 \times 10^{-7}$ |
| $1/32$ | $16$ | $34$ | $0.4472 \times 10^{-5}$ | $0.6276 \times 10^{-8}$ |
| $1/64$ | $0.5$ | $82$ | $0.2243 \times 10^{-5}$ | $0.7264 \times 10^{-7}$ |
| $1/64$ | $1$ | $59$ | $0.1649 \times 10^{-5}$ | $0.3679 \times 10^{-7}$ |
| $1/64$ | $2$ | $44$ | $0.1379 \times 10^{-5}$ | $0.4430 \times 10^{-7}$ |
| $1/64$ | $4$ | $42$ | $0.1185 \times 10^{-5}$ | $0.1099 \times 10^{-7}$ |
| $1/64$ | $16$ | $39$ | $0.1109 \times 10^{-5}$ | $0.9690 \times 10^{-8}$ |
| $1/128$ | $0.5$ | $90$ | $0.1420 \times 10^{-5}$ | $0.5980 \times 10^{-7}$ |
| $1/128$ | $1$ | $51$ | $0.8171 \times 10^{-6}$ | $0.7564 \times 10^{-6}$ |
| $1/128$ | $2$ | $52$ | $0.5404 \times 10^{-6}$ | $0.1580 \times 10^{-7}$ |
| $1/128$ | $4$ | $49$ | $0.3582 \times 10^{-6}$ | $0.1506 \times 10^{-7}$ |
| $1/128$ | $16$ | $41$ | $0.2664 \times 10^{-6}$ | $0.8856 \times 10^{-8}$ |

Table 7, third test (T3):

| $h$ | $\tau$ | $n_{\text{stop}}$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|---|---|
| $1/32$ | $0.05$ | $291$ | $0.8956 \times 10^{-2}$ | $0.9965 \times 10^{-3}$ |
| $1/32$ | $0.025$ | $306$ | $0.4862 \times 10^{-2}$ | $0.9970 \times 10^{-3}$ |
| $1/32$ | $0.0125$ | $570$ | $0.3064 \times 10^{-2}$ | $0.9957 \times 10^{-3}$ |
| $1/64$ | $0.05$ | $1000$ | $0.6048 \times 10^{-2}$ | $0.2093 \times 10^{-2}$ |
| $1/64$ | $0.025$ | $470$ | $0.2710 \times 10^{-2}$ | $0.9939 \times 10^{-3}$ |
| $1/64$ | $0.0125$ | $350$ | $0.1363 \times 10^{-2}$ | $0.9981 \times 10^{-3}$ |

Table 8, fourth least-squares test (T33, $\psi = \lvert x \rvert^{5/3}$, $f = \frac{50}{27} \lvert x \rvert^{-2/3}$):

| $h$ | $\tau$ | $n_{\text{stop}}$ | $\lVert \psi^c_h - \psi \rVert_{0, \Omega}$ | $\lVert D^2_h \psi^c_h - p^c_h \rVert_{0, \Omega}$ |
|---|---|---|---|---|
| $1/32$ | $0.02$ | $265$ | $0.3991 \times 10^{-2}$ | $0.1857 \times 10^{-2}$ |
| $1/32$ | $0.01$ | $368$ | $0.2527 \times 10^{-2}$ | $0.3035 \times 10^{-2}$ |
| $1/32$ | $0.005$ | $821$ | $0.2062 \times 10^{-2}$ | $0.6453 \times 10^{-3}$ |
| $1/64$ | $0.02$ | $337$ | $0.1720 \times 10^{-2}$ | $0.2840 \times 10^{-2}$ |
| $1/64$ | $0.01$ | $477$ | $0.5778 \times 10^{-3}$ | $0.3399 \times 10^{-3}$ |
| $1/64$ | $0.005$ | $1096$ | $0.3455 \times 10^{-3}$ | $0.8880 \times 10^{-4}$ |

## 14. Awanou, BIT Numer. Math. (2015)

G. Awanou, "Spline element method for Monge-Ampere equations", BIT Numer. Math. 55 (2015) 625-646, doi 10.1007/s10543-014-0524-y; preprint arXiv:1012.1775v2.
Read: local journal PDF (Zotero item RJ9NFR53, attachment UC6KFAD3) and the arXiv preprint (item VCCSB2BR, attachment J3F7DQ2E); the tables below were checked against rendered images of pp. 641-644.
Our values next to these are in `awanou_splines.md`.

Method (Sections 4.1 to 4.3): the spline element method, piecewise polynomials of degree $d$ in Bernstein-Bezier form whose continuity, smoothness and boundary conditions are linear constraints $R c = G$ on the coefficients, solved with the discrete equations by an augmented Lagrangian iteration with "$\mu$ in the order of $10^{-5}$" and an unstated matrix $M$.
The load of $\int f v$ is printed as $M F$ with $F$ "the spline interpolant of $f$"; the boundary data $g_h$ is "the natural interpolant in $V_h$ of a smooth extension of $g$".
Iterations: the vanishing moment problem $-\varepsilon \Delta^2 u + \det D^2 u = f$, $u = g$ and $\Delta u = \varepsilon^2$ on $\partial \Omega$, by Newton's method (3), $\varepsilon = 0$ giving Newton's method for (2); and the subharmonicity preserving iterations (21), $\Delta u^{k+1} = ((\Delta u^k)^n + a (f - \det D^2 u^k))^{1/n}$ with $a = n^n$ (the natural iteration (22)), $a = 2$ in 2D (BFO, (24)) and $a = 9$ in 3D ((26)).
Start (Section 4.3): for (21), the solution of $\Delta u = n^n f^{1/n}$, as both the journal and the preprint print it; for the vanishing moment method, of $-\varepsilon \Delta^2 u + \Delta u = n f^{1/n}$.
No stopping rule is printed.

Meshes: in 2D the unit square is divided into squares of side $h$, "each square divided into two triangles by the diagonal with negative slope" (Section 4.4); in 3D the unit cube is divided into six tetrahedra (Domain 1) or twelve (Domain 2), a partition $T_1$, refined uniformly "following a strategy introduced in [2] similar to the one of [47]" (Ong 1994) into $T_k$.
The paper does not say which six tetrahedra; Kuhn's six around a diagonal, refined by Ong's or Bey's red refinement, are the Kuhn mesh with $2^{k-1}$ cells per side, $h = 2^{1-k}$.
Grid: $h$ is the side of the squares or cubes, $h = 1/n$ with $n$ cells per side (ADR 0001).
Norms: the $L^2$, $H^1$ and $H^2$ norms of $u - u_h$ (Section 2 defines the $H^m$ norm as the full norm, the sum over the derivatives of order up to $m$); Tables 1 and 2 use "Lagrange finite elements", the $C^0$ splines.
Tables 3 to 7 print the degree $d$ and no smoothness; that they use $C^1$ splines, the paper's $C^1$ conforming approximations, is our reading.
For the 3D Tables 5 to 7 the text supports it: Section 4.5 (p. 642) says that "the possibility of using $C^1$ finite elements in three dimension" had "no numerical evidence" and "can be addressed with the spline element method", and Test 4 (p. 643) is solved "with $C^1$ splines", which supports the reading only indirectly, since Tables 5 to 7 are Test 3 and Test 4 has Figure 3 and no table (the text layer of the Zotero PDF).
Table 4 prints only $d = 3$, and Section 4.4 says that "the subharmonicity preserving iterations can be used with $C^0$ approximations", so its BFO half may be $C^0$; BFO on $C^0$ cubics drifts further from it as $h$ falls from $1/4$ (`awanou_splines.md`, Conventions), so we read $C^1$ there too.
Iterations: "It" is the number of iterations.

Problems:
Test 1 is T1 on $(0,1)^2$;
Test 2 is T2 on $(0,1)^2$;
Test 3 is $u = e^{\lvert x \rvert^2/3}$, $f = \tfrac{8}{81} (3 + 2 \lvert x \rvert^2) e^{\lvert x \rvert^2}$ on $(0,1)^3$, T35 in the catalogue (not in the shared test set);
Test 4 is $f = 0$ on $(0,1)^3$ with the printed $g(x, y, z) = \lvert x - 1/2 \rvert$ (Domain 2, Figure 3 only); its most natural reading is a wedge in the first coordinate, not the cone $\lvert x - (1/2, 1/2, 1/2) \rvert$ about the centre, but either is a reading.
The survey's row T63 is a 2D cone, $u = \lvert x \rvert$ or $\lvert x - x_0 \rvert$ in the plane, while Test 4 is 3D, so the paper prints no table for T63.

### Table 1, BFO iteration (24), Test 1, Lagrange elements, $d = 5$

| $h$ | It | $L^2$ | rate | $H^1$ | rate |
|---|---|---|---|---|---|
| $1/2$ | $35$ | $1.3558 \times 10^{-5}$ | | $1.1212 \times 10^{-4}$ | |
| $1/4$ | $36$ | $9.2704 \times 10^{-7}$ | $3.87$ | $5.5654 \times 10^{-6}$ | $4.33$ |
| $1/8$ | $35$ | $5.8359 \times 10^{-8}$ | $3.99$ | $3.0329 \times 10^{-7}$ | $4.20$ |
| $1/16$ | $35$ | $3.6861 \times 10^{-9}$ | $3.98$ | $1.8180 \times 10^{-8}$ | $4.06$ |

### Table 2, natural iteration (22), Test 1, Lagrange elements, $d = 5$

| $h$ | It | $L^2$ | rate | $H^1$ | rate |
|---|---|---|---|---|---|
| $1/2$ | $14$ | $3.4383 \times 10^{-6}$ | | $8.8363 \times 10^{-5}$ | |
| $1/4$ | $17$ | $1.1022 \times 10^{-7}$ | $4.96$ | $3.1305 \times 10^{-6}$ | $4.82$ |
| $1/8$ | $18$ | $7.5096 \times 10^{-9}$ | $3.87$ | $1.0762 \times 10^{-7}$ | $4.86$ |
| $1/16$ | $18$ | $4.9561 \times 10^{-10}$ | $3.92$ | $4.1682 \times 10^{-9}$ | $4.69$ |

### Table 3, vanishing moment methodology, Test 2, $d = 5$

| $h$ | $L^2$, $\varepsilon = 10^{-3}$ | $H^1$, $\varepsilon = 10^{-3}$ | $L^2$, $\varepsilon = 10^{-2}$ | $H^1$, $\varepsilon = 10^{-2}$ |
|---|---|---|---|---|
| $1/2$ | $7.6680 \times 10^{-3}$ | $7.4491 \times 10^{-2}$ | $7.8254 \times 10^{-3}$ | $9.3184 \times 10^{-2}$ |
| $1/4$ | $1.4536 \times 10^{-3}$ | $3.9244 \times 10^{-2}$ | $1.0646 \times 10^{-2}$ | $9.5201 \times 10^{-2}$ |
| $1/8$ | $9.8727 \times 10^{-3}$ | $2.5112 \times 10^{-1}$ | $1.1306 \times 10^{-2}$ | $9.6154 \times 10^{-2}$ |
| $1/16$ | $5.6819 \times 10^{-3}$ | $2.4927 \times 10^{-1}$ | $1.1500 \times 10^{-2}$ | $9.1336 \times 10^{-2}$ |
| $1/32$ | $1.9830 \times 10^{4}$ | $1.1812 \times 10^{6}$ | $1.1625 \times 10^{-2}$ | $8.7785 \times 10^{-2}$ |
| $1/64$ | | | $1.1681 \times 10^{-2}$ | $8.5632 \times 10^{-2}$ |

The table prints no iteration counts; Figure 1 plots them against $d$ at $h = 1/2$.

### Table 4, Newton's method (top) and the BFO iteration (24) (bottom), Test 2, $d = 3$

| $h$ | It, Newton | $L^2$, Newton | $H^1$, Newton | It, BFO | $L^2$, BFO | $H^1$, BFO |
|---|---|---|---|---|---|---|
| $1/2$ | $6$ | $2.1954 \times 10^{-2}$ | $1.6409 \times 10^{-1}$ | $50$ | $2.3921 \times 10^{-1}$ | $1.1900$ |
| $1/4$ | $5$ | $3.6097 \times 10^{-3}$ | $6.1405 \times 10^{-2}$ | $159$ | $1.2585 \times 10^{-1}$ | $7.1292 \times 10^{-1}$ |
| $1/8$ | $6$ | $1.0685 \times 10^{-3}$ | $4.0978 \times 10^{-2}$ | $151$ | $1.0341 \times 10^{-1}$ | $6.4299 \times 10^{-1}$ |
| $1/16$ | $3$ | $5.0838 \times 10^{-3}$ | $2.8048 \times 10^{-1}$ | $160$ | $9.6031 \times 10^{-2}$ | $6.2088 \times 10^{-1}$ |
| $1/32$ | $2$ | $2.5797 \times 10^{3}$ | $2.2688 \times 10^{5}$ | $199$ | $9.4551 \times 10^{-2}$ | $6.2453 \times 10^{-1}$ |
| $1/64$ | $1$ | $1.8452 \times 10^{4}$ | $3.5922 \times 10^{6}$ | $8$ | $1.6977 \times 10^{-2}$ | $2.2925 \times 10^{-1}$ |

The table prints $h$ as $1/2^1$ to $1/2^6$; the $L^2$ entry of BFO at $h = 1/8$ is printed with a doubled "$\times$".

### Tables 5 and 6, Newton's method, Test 3, Domain 1, on $T_1$ ($h = 1$) and $T_2$ ($h = 1/2$)

| $h$ | $d$ | It | $L^2$ | $H^1$ | $H^2$ |
|---|---|---|---|---|---|
| $1$ | $3$ | $1$ | $1.2338 \times 10^{-2}$ | $7.6984 \times 10^{-2}$ | $4.4411 \times 10^{-1}$ |
| $1$ | $4$ | $3$ | $1.6289 \times 10^{-3}$ | $1.4719 \times 10^{-2}$ | $1.3983 \times 10^{-1}$ |
| $1$ | $5$ | $4$ | $1.5333 \times 10^{-3}$ | $8.7312 \times 10^{-3}$ | $6.0412 \times 10^{-2}$ |
| $1$ | $6$ | $5$ | $1.2324 \times 10^{-4}$ | $9.7171 \times 10^{-4}$ | $1.0584 \times 10^{-2}$ |
| $1/2$ | $3$ | $1$ | $3.1739 \times 10^{-3}$ | $2.3005 \times 10^{-2}$ | $2.4496 \times 10^{-1}$ |
| $1/2$ | $4$ | $7$ | $3.2786 \times 10^{-4}$ | $3.5626 \times 10^{-3}$ | $5.2079 \times 10^{-2}$ |
| $1/2$ | $5$ | $5$ | $2.4027 \times 10^{-5}$ | $3.9210 \times 10^{-4}$ | $8.8868 \times 10^{-3}$ |
| $1/2$ | $6$ | $6$ | $1.3821 \times 10^{-6}$ | $2.2369 \times 10^{-5}$ | $6.0918 \times 10^{-4}$ |

Each table ends with a fitted rate in $d$: on $T_1$, $0.18 \times 0.25^{d-1}$, $4.58 \times 0.25^{d}$ and $59.96 \times 0.3^{d+1}$; on $T_2$, $0.65 \times 0.075^{d-1}$, $28.96 \times 0.1^{d}$ and $849.85 \times 0.14^{d+1}$.

### Table 7, robustness of the vanishing moment methodology, Test 3, Domain 1 on $T_2$, $h = 1/2$, $d = 5$

| $\varepsilon$ | $L^2$ | $H^1$ | $H^2$ |
|---|---|---|---|
| $10^{-1}$ | $6.6870 \times 10^{-2}$ | $3.9292 \times 10^{-1}$ | $2.8852$ |
| $10^{-2}$ | $1.8832 \times 10^{-2}$ | $1.3137 \times 10^{-1}$ | $1.5882$ |
| $10^{-3}$ | $2.4237 \times 10^{-3}$ | $2.5273 \times 10^{-2}$ | $5.3206 \times 10^{-1}$ |
| $10^{-4}$ | $2.5661 \times 10^{-4}$ | $3.2633 \times 10^{-3}$ | $7.9936 \times 10^{-2}$ |
| $10^{-5}$ | $3.1058 \times 10^{-5}$ | $5.0367 \times 10^{-4}$ | $1.2543 \times 10^{-2}$ |
| $10^{-6}$ | $2.3519 \times 10^{-5}$ | $3.9165 \times 10^{-4}$ | $8.9744 \times 10^{-3}$ |
| $10^{-7}$ | $2.3964 \times 10^{-5}$ | $3.9193 \times 10^{-4}$ | $8.8921 \times 10^{-3}$ |
| $10^{-10}$ | $2.4027 \times 10^{-5}$ | $3.9210 \times 10^{-4}$ | $8.8868 \times 10^{-3}$ |
| $0$ | $2.4027 \times 10^{-5}$ | $3.9210 \times 10^{-4}$ | $8.8868 \times 10^{-3}$ |

Figure 1 (iterations against $d$ for Test 2) and Figure 3 (Test 4 by iteration (26), Domain 2 on $T_3$, $h = 1/8$, $d = 5$, $r = 1$) print no numbers.

## 15. Feng, Neilan, J. Sci. Comput. (2011)

X. Feng, M. Neilan, "Analysis of Galerkin methods for the fully nonlinear Monge-Ampere equation", J. Sci. Comput. 47 (2011) 303-327, DOI 10.1007/s10915-010-9439-1.
Read: local journal PDF (Zotero item SQME7R4K, attachment 642FT9UK); every value below was read from the text layer and checked against rendered images of pp. 321, 322 and 326 (PDF pages 19, 20 and 24).
Our values next to these are in `feng_neilan.md`.

The method: the vanishing moment regularisation $-\varepsilon \Delta^2 u^\varepsilon + \det D^2 u^\varepsilon = f$ with $u^\varepsilon = g$ and $\Delta u^\varepsilon = \varepsilon$ on $\partial\Omega$, in the Galerkin form (2.5) on Argyris elements, solved by Newton's method from the solution at the next larger $\varepsilon$ ("1-3 Newton iterations at the finer level", p. 321).
Domain: "All tests given below are done on the domain $\Omega = (0, 1)^2$" (p. 320).
Grid: the paper prints $h$, never $N$, and never says how its mesh is built beyond "uniform meshes" (p. 322); four of the six $h$ of Table 2 are $1/N$ to three digits ($N = 12$, $20$, $42$, $78$), two are not ($3.07 \times 10^{-2}$ lies between $1/33$ and $1/32$, $1.60 \times 10^{-2}$ between $1/63$ and $1/62$), and Table 1's $h = 0.009$ is $1/111.1$.
Norms: $L^2$, $H^1$ and $H^2$, not defined further (full norms or seminorms); Table 3's $L^\infty$ is not said to be at the vertices or everywhere.
The rate is printed against the finer row: $\log$ of the ratio of the errors over $\log$ of the ratio of the $\varepsilon$ (Tables 1 and 3) or of the $h$ (Table 2).
Text-layer problems: the Laplacians of the boundary conditions drop out ("$u^\varepsilon = \varepsilon$ on $\partial$" for $\Delta u^\varepsilon = \varepsilon$ on $\partial\Omega$), and the minus signs of the exponents print as the Unicode minus.

Problems (p. 321-323):
Test 1a: $u_0 = e^{(x^2 + y^2)/2}$, $f = (1 + x^2 + y^2) e^{x^2 + y^2}$ (printed with the exponent $(x^2 + y^2)/2$, a typo: $\det D^2 u_0$ has $e^{x^2 + y^2}$), $g = u_0$; T1.
Test 1b: $u_0 = x^4 + y^2$, $f = 24 x^2$, $g = u_0$; T25 in the catalogue, from the survey (not in the shared specification yet).
Test 2a: $u^\varepsilon = 20 x^6 + y^6$, $f^\varepsilon = 18000 x^4 y^4 - \varepsilon (7200 x^2 + 360 y^2)$, $g^\varepsilon = u^\varepsilon$ and $\Delta u^\varepsilon = \phi^\varepsilon = 600 x^4 + 30 y^4$ on $\partial\Omega$ in place of $\Delta u^\varepsilon = \varepsilon$: $u^\varepsilon$ solves the regularised problem exactly.
Test 2b: $u^\varepsilon = x \sin x + y \sin y$, $f^\varepsilon = (2 \cos x - x \sin x)(2 \cos y - y \sin y) - \varepsilon (x \sin x - 4 \cos x + y \sin y - 4 \cos y)$, $g^\varepsilon = u^\varepsilon$, $\phi^\varepsilon = 2 \cos x - x \sin x + 2 \cos y - y \sin y$.
Test 3a: Test 1b's data; Test 3b: $u_0 = 20 x^6 + y^6$, $f = 18000 x^4 y^4$; both with $h$ tied to $\varepsilon$, in Figures 1 to 6 only.
Test 4: Test 1a's data with $h = \sqrt{\varepsilon}$, Table 3.

### Table 1, Test 1: $u_0 - u_h^\varepsilon$ against $\varepsilon$ at $h = 0.009$

Test 1a:

| $\varepsilon$ | $\lVert \cdot \rVert_{L^2}$ | rate | $\lVert \cdot \rVert_{H^1}$ | rate | $\lVert \cdot \rVert_{H^2}$ | rate |
|---|---|---|---|---|---|---|
| $7.50 \times 10^{-1}$ | $1.09 \times 10^{-1}$ |  | $5.29 \times 10^{-1}$ |  | $3.40 \times 10^{0}$ |  |
| $5.00 \times 10^{-1}$ | $1.13 \times 10^{-1}$ | $-0.10$ | $5.48 \times 10^{-1}$ | $-0.09$ | $3.52 \times 10^{0}$ | $-0.09$ |
| $1.00 \times 10^{-1}$ | $8.04 \times 10^{-2}$ | $0.21$ | $4.02 \times 10^{-1}$ | $0.19$ | $3.07 \times 10^{0}$ | $0.09$ |
| $7.50 \times 10^{-2}$ | $6.93 \times 10^{-2}$ | $0.52$ | $3.52 \times 10^{-1}$ | $0.46$ | $2.90 \times 10^{0}$ | $0.20$ |
| $5.00 \times 10^{-2}$ | $5.39 \times 10^{-2}$ | $0.62$ | $2.84 \times 10^{-1}$ | $0.53$ | $2.66 \times 10^{0}$ | $0.22$ |
| $2.50 \times 10^{-2}$ | $3.22 \times 10^{-2}$ | $0.74$ | $1.86 \times 10^{-1}$ | $0.61$ | $2.27 \times 10^{0}$ | $0.23$ |
| $1.25 \times 10^{-2}$ | $1.80 \times 10^{-2}$ | $0.84$ | $1.18 \times 10^{-1}$ | $0.66$ | $1.93 \times 10^{0}$ | $0.23$ |
| $5.00 \times 10^{-3}$ | $7.87 \times 10^{-3}$ | $0.90$ | $6.27 \times 10^{-2}$ | $0.69$ | $1.54 \times 10^{0}$ | $0.24$ |
| $2.50 \times 10^{-3}$ | $4.12 \times 10^{-3}$ | $0.94$ | $3.85 \times 10^{-2}$ | $0.70$ | $1.30 \times 10^{0}$ | $0.25$ |
| $1.25 \times 10^{-3}$ | $2.12 \times 10^{-3}$ | $0.95$ | $2.35 \times 10^{-2}$ | $0.72$ | $1.10 \times 10^{0}$ | $0.25$ |
| $5.00 \times 10^{-4}$ | $8.75 \times 10^{-4}$ | $0.97$ | $1.21 \times 10^{-2}$ | $0.73$ | $8.71 \times 10^{-1}$ | $0.25$ |
| $0$ | $3.66 \times 10^{-9}$ |  | $4.05 \times 10^{-6}$ |  | $4.07 \times 10^{-3}$ |  |

Test 1b:

| $\varepsilon$ | $\lVert \cdot \rVert_{L^2}$ | rate | $\lVert \cdot \rVert_{H^1}$ | rate | $\lVert \cdot \rVert_{H^2}$ | rate |
|---|---|---|---|---|---|---|
| $7.50 \times 10^{-1}$ | $1.80 \times 10^{-1}$ |  | $8.96 \times 10^{-1}$ |  | $5.99 \times 10^{0}$ |  |
| $5.00 \times 10^{-1}$ | $1.77 \times 10^{-1}$ | $0.04$ | $8.84 \times 10^{-1}$ | $0.03$ | $5.98 \times 10^{0}$ | $0.00$ |
| $1.00 \times 10^{-1}$ | $1.03 \times 10^{-1}$ | $0.34$ | $5.33 \times 10^{-1}$ | $0.31$ | $4.82 \times 10^{0}$ | $0.13$ |
| $7.50 \times 10^{-2}$ | $8.55 \times 10^{-2}$ | $0.64$ | $4.43 \times 10^{-1}$ | $0.65$ | $4.54 \times 10^{0}$ | $0.21$ |
| $5.00 \times 10^{-2}$ | $6.40 \times 10^{-2}$ | $0.71$ | $3.65 \times 10^{-1}$ | $0.48$ | $4.15 \times 10^{0}$ | $0.22$ |
| $2.50 \times 10^{-2}$ | $3.68 \times 10^{-2}$ | $0.80$ | $2.35 \times 10^{-1}$ | $0.64$ | $3.55 \times 10^{0}$ | $0.22$ |
| $1.25 \times 10^{-2}$ | $2.03 \times 10^{-2}$ | $0.86$ | $1.48 \times 10^{-1}$ | $0.67$ | $3.03 \times 10^{0}$ | $0.23$ |
| $5.00 \times 10^{-3}$ | $8.97 \times 10^{-3}$ | $0.89$ | $8.14 \times 10^{-2}$ | $0.65$ | $2.45 \times 10^{0}$ | $0.23$ |
| $2.50 \times 10^{-3}$ | $4.76 \times 10^{-3}$ | $0.91$ | $5.04 \times 10^{-2}$ | $0.69$ | $2.08 \times 10^{0}$ | $0.24$ |
| $1.25 \times 10^{-3}$ | $2.50 \times 10^{-3}$ | $0.93$ | $3.09 \times 10^{-2}$ | $0.71$ | $1.76 \times 10^{0}$ | $0.24$ |
| $5.00 \times 10^{-4}$ | $1.06 \times 10^{-3}$ | $0.94$ | $1.60 \times 10^{-2}$ | $0.72$ | $1.41 \times 10^{0}$ | $0.24$ |
| $0$ | $1.69 \times 10^{-15}$ |  | $6.48 \times 10^{-14}$ |  | $5.84 \times 10^{-12}$ |  |

### Table 2, Test 2: $u^\varepsilon - u_h^\varepsilon$ against $h$ at $\varepsilon = 0.001$

Test 2a:

| $h$ | $\lVert \cdot \rVert_{L^2}$ | rate | $\lVert \cdot \rVert_{H^1}$ | rate | $\lVert \cdot \rVert_{H^2}$ | rate |
|---|---|---|---|---|---|---|
| $8.33 \times 10^{-2}$ | $4.10 \times 10^{-5}$ |  | $2.69 \times 10^{-3}$ |  | $1.70 \times 10^{-1}$ |  |
| $5.00 \times 10^{-2}$ | $1.08 \times 10^{-6}$ | $7.11$ | $9.92 \times 10^{-5}$ | $6.46$ | $1.17 \times 10^{-2}$ | $5.24$ |
| $3.07 \times 10^{-2}$ | $3.65 \times 10^{-8}$ | $6.93$ | $5.43 \times 10^{-6}$ | $5.94$ | $9.86 \times 10^{-4}$ | $5.05$ |
| $2.38 \times 10^{-2}$ | $7.67 \times 10^{-9}$ | $6.21$ | $1.29 \times 10^{-6}$ | $5.71$ | $3.13 \times 10^{-4}$ | $4.57$ |
| $1.60 \times 10^{-2}$ | $4.51 \times 10^{-10}$ | $7.09$ | $1.09 \times 10^{-7}$ | $6.19$ | $4.04 \times 10^{-5}$ | $5.13$ |
| $1.28 \times 10^{-2}$ | $8.88 \times 10^{-11}$ | $7.38$ | $2.44 \times 10^{-8}$ | $6.80$ | $1.19 \times 10^{-5}$ | $5.56$ |

Test 2b:

| $h$ | $\lVert \cdot \rVert_{L^2}$ | rate | $\lVert \cdot \rVert_{H^1}$ | rate | $\lVert \cdot \rVert_{H^2}$ | rate |
|---|---|---|---|---|---|---|
| $8.33 \times 10^{-2}$ | $2.11 \times 10^{-8}$ |  | $4.92 \times 10^{-7}$ |  | $4.17 \times 10^{-5}$ |  |
| $5.00 \times 10^{-2}$ | $5.17 \times 10^{-10}$ | $7.26$ | $1.90 \times 10^{-8}$ | $6.37$ | $2.72 \times 10^{-6}$ | $5.34$ |
| $3.07 \times 10^{-2}$ | $1.77 \times 10^{-11}$ | $6.90$ | $1.05 \times 10^{-9}$ | $5.93$ | $2.40 \times 10^{-7}$ | $4.96$ |
| $2.38 \times 10^{-2}$ | $3.60 \times 10^{-12}$ | $6.34$ | $2.62 \times 10^{-10}$ | $5.50$ | $7.51 \times 10^{-8}$ | $4.62$ |
| $1.60 \times 10^{-2}$ | $2.03 \times 10^{-13}$ | $7.19$ | $2.24 \times 10^{-11}$ | $6.16$ | $9.52 \times 10^{-9}$ | $5.17$ |
| $1.28 \times 10^{-2}$ | $3.64 \times 10^{-14}$ | $7.81$ | $4.96 \times 10^{-12}$ | $6.85$ | $2.70 \times 10^{-9}$ | $5.73$ |

### Table 3, Test 4: $u_0 - u_h^\varepsilon$ against $\varepsilon$ with $h = \sqrt{\varepsilon}$, Test 1a's data

| $\varepsilon$ | $h$ | $\lVert u_0 - u_h^\varepsilon \rVert_{L^\infty}$ | rate |
|---|---|---|---|
| $5.00 \times 10^{-2}$ | $2.24 \times 10^{-1}$ | $8.46 \times 10^{-1}$ |  |
| $2.50 \times 10^{-2}$ | $1.58 \times 10^{-1}$ | $4.71 \times 10^{-2}$ | $4.17$ |
| $1.25 \times 10^{-2}$ | $1.12 \times 10^{-1}$ | $2.49 \times 10^{-2}$ | $0.92$ |
| $5.00 \times 10^{-3}$ | $7.10 \times 10^{-2}$ | $1.04 \times 10^{-2}$ | $0.95$ |
| $2.50 \times 10^{-3}$ | $5.00 \times 10^{-2}$ | $5.46 \times 10^{-3}$ | $0.93$ |
| $1.25 \times 10^{-3}$ | $3.50 \times 10^{-2}$ | $2.88 \times 10^{-3}$ | $0.92$ |
| $5.00 \times 10^{-4}$ | $2.20 \times 10^{-2}$ | $1.23 \times 10^{-3}$ | $0.93$ |
| $2.50 \times 10^{-4}$ | $1.60 \times 10^{-2}$ | $6.36 \times 10^{-4}$ | $0.95$ |

The printed $h$ is $\sqrt{\varepsilon}$ rounded to two or three digits ($\sqrt{1.25 \times 10^{-3}} = 0.0354$ prints as $3.50 \times 10^{-2}$).

## 16. Oliker, Prussner, Numer. Math. (1988)

V. I. Oliker, L. D. Prussner, "On the numerical solution of the equation $\frac{\partial^2 z}{\partial x^2} \frac{\partial^2 z}{\partial y^2} - \left(\frac{\partial^2 z}{\partial x \partial y}\right)^2 = f$ and its discretizations, I", Numer. Math. 54 (1988) 271-293, the title from the PDF header (the Zotero title is truncated).
Read: local PDF, a scan (Zotero item HHWECHN6, attachment 4VZ8KXVP); every value below was read from rendered images of pp. 289-292, not from the OCR layer.
Our values next to these are in `oliker_prussner.md`.

Domain and grids (Appendix B, pp. 289-290): the text says "the initial domain $\Omega$ is a unit disk", but the nodes of every example lie on regular hexagons inscribed in the unit circle, and the boundary nodes are the six corners of the outer one; we solve on that hexagon (T34).
Fig. 1: $13$ nodes, the corners $1$ to $6$ on the unit circle, $7$ to $12$ on the circle of radius $\tfrac12$, and the origin, $13$; "the two hexagons are homothetic and the angle between two consecutive rays on which the vertices lie is $\pi/3$".
Fig. 2: $25$ nodes, "four homothetic hexagons whose vertices are correspondingly at distance $\tfrac14$, $\tfrac12$, $\tfrac34$ and $1$ from the origin", and the origin, numbered $1$ to $25$ from the outside in; the survey's $37$ nodes for this grid are not in the paper.
So a node is a corner of one of the hexagons; there are no nodes on their sides.
The examples: $z = x^2 + y^2$ on Fig. 1 (Example 1) and Fig. 2 (Example 3), and $z = \tan(x^2 + y^2)$ on Fig. 1 (Example 2) and Fig. 2 (Example 4), with the boundary data of $z$; $f$ is not printed, and neither are the masses $\mu_i$ of the interior nodes (for the example of Fig. 3, the quarter disk, which prints no table, they are "$h(u_i)$", the Hessian determinant at the node, times the area of a polygon $\omega_i \ni u_i$ of a partition of $\Omega$).
The survey files both solutions under T34; we add the first as T34 and the second as T34b, neither in the shared specification yet.

The first algorithm (Section 3, Appendix A `main`, p. 289): a run is "a complete sweep through all nodes one time"; at each interior node a new value is computed by `newz()` from the old values of its neighbours and stored apart (`z2`), and at the end of the run every value is replaced by its `z2` (step S3).
The run does not lower the values it stores onto their convex envelope, but the next one starts from it: its step S1 calls `build_triangulation()` and `find_adj()`, and `find_adj()` moves a value off the envelope onto it ("Also if $b_i$ does not lie on $S$, then $b_i(z)$ is changed so it does", p. 288), so the next run's values and neighbours are those of the envelope of the stored values.
The neighbours come from a triangulation of that envelope (p. 287): "The graph of $S$ is triangulated so that all faces are recorded by giving three vertices"; `build_triangulation()` records the faces as triples and the edges at each node from them, and `find_adj()` takes a node's adjacencies from those edges; how a flat polygon is split into triangles is not printed.
"In all examples the initial approximation was constructed using only the data on the boundary."
Errors: $\lvert z_m - z_{m-1} \rvert_\infty$ and $\lvert z_m - \bar z \rvert_\infty$, with $z_m$ the approximation after $m$ runs and $\bar z$ "the true solution"; the max is over the nodes (the interior ones, since the boundary values are fixed).

The second algorithm (Appendix A, p. 289, and Appendix B, p. 290): runs of the first algorithm "until $(u_{N+1}, (z_m)_{N+1}), \dots, (u_n, (z_m)_n)$ lie on $S_{z_m}$", the convex surface of $z_m$, then the Newton algorithm, which "returns $0$ when: 1. $A$ is not invertible, 2. the error between successive approximations increases, 3. a predetermined number of iterations are completed"; then "the first process is repeated a predetermined number of times to get a better approximation" before Newton is attempted again.
Neither predetermined number is printed, nor the rule that stops Newton on success ("when the error between successive solutions is sufficiently small").

### Table 1 (p. 291)

| Example | $m$ | $\lvert z_m - z_{m-1} \rvert_\infty$ | $\lvert z_m - \bar z \rvert_\infty$ |
|---|---|---|---|
| 1 | $5$ | $5.3 \times 10^{-2}$ | $1.1 \times 10^{-1}$ |
| 1 | $10$ | $7.4 \times 10^{-3}$ | $1.6 \times 10^{-2}$ |
| 1 | $15$ | $1.1 \times 10^{-3}$ | $2.4 \times 10^{-3}$ |
| 1 | $20$ | $1.6 \times 10^{-4}$ | $3.5 \times 10^{-4}$ |
| 1 | $25$ | $2.4 \times 10^{-5}$ | $5.2 \times 10^{-5}$ |
| 2 | $5$ | $8.3 \times 10^{-2}$ | $1.7 \times 10^{-1}$ |
| 2 | $10$ | $1.1 \times 10^{-2}$ | $2.3 \times 10^{-2}$ |
| 2 | $15$ | $1.6 \times 10^{-3}$ | $3.3 \times 10^{-3}$ |
| 2 | $20$ | $2.2 \times 10^{-4}$ | $4.7 \times 10^{-4}$ |
| 2 | $25$ | $3.2 \times 10^{-5}$ | $6.8 \times 10^{-5}$ |
| 3 | $10$ | $2.7 \times 10^{-2}$ | $1.8 \times 10^{-1}$ |
| 3 | $20$ | $6.6 \times 10^{-3}$ | $5.2 \times 10^{-2}$ |
| 3 | $30$ | $2.0 \times 10^{-3}$ | $1.6 \times 10^{-2}$ |
| 3 | $40$ | $6.0 \times 10^{-4}$ | $4.8 \times 10^{-3}$ |
| 3 | $50$ | $1.9 \times 10^{-4}$ | $1.5 \times 10^{-3}$ |
| 4 | $10$ | $2.9 \times 10^{-2}$ | $1.6 \times 10^{-1}$ |
| 4 | $20$ | $5.4 \times 10^{-3}$ | $3.2 \times 10^{-2}$ |
| 4 | $30$ | $1.2 \times 10^{-3}$ | $7.2 \times 10^{-3}$ |
| 4 | $40$ | $2.6 \times 10^{-4}$ | $1.6 \times 10^{-3}$ |
| 4 | $50$ | $5.9 \times 10^{-5}$ | $3.7 \times 10^{-4}$ |

### Table 2 (p. 291)

$m$: "the number of times the first algorithm must be iterated so that successive errors are smaller than $5 \times 10^{-6}$"; $p$: "the number of runs of the first algorithm before the Newton scheme is attempted"; $K$: "the number of times the Newton step is repeated to find a solution"; the last two columns: "the approximation errors at the time when the Newton scheme begins".

| Example | $m$ | $p$ | $K$ | $\lvert z_p - z_{p-1} \rvert_\infty$ | $\lvert z_p - \bar z \rvert_\infty$ |
|---|---|---|---|---|---|
| 1 | $31$ | $2$ | $5$ | $1.9 \times 10^{-1}$ | $3.8 \times 10^{-1}$ |
| 2 | $31$ | $3$ | $5$ | $2.2 \times 10^{-1}$ | $3.7 \times 10^{-1}$ |
| 3 | $82$ | $5$ | $7$ | $6.4 \times 10^{-2}$ | $3.8 \times 10^{-1}$ |
| 4 | $68$ | $8$ | $5$ | $4.5 \times 10^{-2}$ | $2.3 \times 10^{-1}$ |

On the quarter disk of Fig. 3 (p. 292, no table) Newton "began to diverge" after $27$ runs and $4$ repetitions, and converged in $6$ steps after $5$ more runs.

## 17. Brenner, Gudi, Neilan, Sung, Math. Comp. (2011)

S. C. Brenner, T. Gudi, M. Neilan, L.-Y. Sung, "$C^0$ penalty methods for the fully nonlinear Monge-Ampère equation", Math. Comp. 80(276) (2011) 1979-1995, doi 10.1090/S0025-5718-2011-02487-7.
Read: local journal PDF (Zotero item U7QZ6BDY, whose record has no year or journal; the citation is the PDF's title page); the tables below, with their rate columns, were checked against rendered images of pp. 1992-1994.
Our values next to these are in `c0ip.md`.

Method: the $C^0$ interior penalty equations (2.7) with Lagrange elements of degree $k$ and the penalty $\sigma = 100$, solved "using the COMSOL Multiphysics software package" by Newton's method (4.1), started from the vanishing moment continuation (4.3)-(4.4) with $\varepsilon = 10^{-2}, 10^{-4}, 10^{-6}, 0$ from $u_0 = x_1^2 + x_2^2$ (Section 4.1).
COMSOL's nonlinear solver settings (damping, tolerance) are not given.
Grid: "$h$" only; the mesh is COMSOL's and neither its construction nor its number of cells is printed.
Norms: $L^2$, the $H^1$ seminorm, and the piecewise $H^2$ seminorm $\lvert v \rvert_{H^2(\mathcal{T}_h)}^2 = \sum_T \lvert v \rvert_{H^2(T)}^2$ (footnote 1), the standard seminorm with each second derivative counted once.

Problems:

- Example 1 (T26): $u = 20 \exp(x_1^6/6 + x_2)$ on $(0,1)^2$; the survey prints $x_2^2$ for $x_2$, the paper's exponent is checked on the rendered p. 1992.
  The paper prints no $f$ for it, only that it chooses "our data such that the exact solution ... is" this $u$ (p. 1992, rechecked in the text layer of the Zotero PDF, attachment EI99FN9N); $f = \det D^2 u = 2000 x_1^4 \exp(x_1^6/3 + 2 x_2)$, derived from $u$, vanishes on $x_1 = 0$.
- Example 2 (T26b): the same $u$ on the unit disk; on the curved cells the paper uses "polynomial functions of degree $\le k$ in the curvilinear coordinates for $T$, which in this case, are isoparametric/subparametric finite elements" (Section 4.2, p. 1993, text layer of the Zotero PDF), and does not state the degree of its maps.
- Example 3 (T3): $u = (4 (x_1^2 + x_2^2))^{3/4} / 3 = (2 \sqrt 2 / 3) \lvert x \rvert^{3/2}$ on $(0,1)^2$, $k = 2$; the paper prints $u$ alone (p. 1993), and $f = \det D^2 u = 1 / \lvert x \rvert$ is derived from it.

### Table 1, Example 1

| $k$ | $h$ | $\lVert u - u_h \rVert_{L^2}$ | rate | $\lvert u - u_h \rvert_{H^1}$ | rate | $\lvert u - u_h \rvert_{H^2(\mathcal{T}_h)}$ | rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $2$ | $1/8$ | $3.06 \times 10^{-3}$ |  | $7.69 \times 10^{-2}$ |  | $7.88 \times 10^{0}$ |  |
| $2$ | $1/16$ | $1.62 \times 10^{-3}$ | $0.92$ | $4.74 \times 10^{-2}$ | $0.70$ | $6.33 \times 10^{0}$ | $0.31$ |
| $2$ | $1/32$ | $1.96 \times 10^{-4}$ | $3.05$ | $1.13 \times 10^{-2}$ | $2.06$ | $3.18 \times 10^{0}$ | $0.99$ |
| $2$ | $1/64$ | $2.79 \times 10^{-5}$ | $2.81$ | $2.77 \times 10^{-3}$ | $2.03$ | $1.59 \times 10^{0}$ | $1.00$ |
| $2$ | $1/128$ | $7.07 \times 10^{-6}$ | $1.98$ | $6.88 \times 10^{-4}$ | $2.01$ | $7.97 \times 10^{-1}$ | $1.00$ |
| $2$ | $1/256$ | $2.03 \times 10^{-6}$ | $1.80$ | $1.72 \times 10^{-4}$ | $2.00$ | $3.99 \times 10^{-1}$ | $1.00$ |
| $3$ | $1/8$ | $1.47 \times 10^{-4}$ |  | $1.87 \times 10^{-3}$ |  | $4.27 \times 10^{-1}$ |  |
| $3$ | $1/16$ | $5.62 \times 10^{-5}$ | $1.38$ | $9.45 \times 10^{-4}$ | $0.98$ | $2.72 \times 10^{-1}$ | $0.65$ |
| $3$ | $1/32$ | $3.89 \times 10^{-6}$ | $3.85$ | $9.51 \times 10^{-5}$ | $3.31$ | $6.82 \times 10^{-2}$ | $2.00$ |
| $3$ | $1/64$ | $2.55 \times 10^{-7}$ | $3.93$ | $1.00 \times 10^{-5}$ | $3.25$ | $1.71 \times 10^{-2}$ | $2.00$ |
| $3$ | $1/128$ | $1.64 \times 10^{-8}$ | $3.96$ | $1.13 \times 10^{-6}$ | $3.14$ | $4.27 \times 10^{-3}$ | $2.00$ |
| $3$ | $1/256$ | $1.08 \times 10^{-9}$ | $3.92$ | $1.35 \times 10^{-7}$ | $3.07$ | $1.07 \times 10^{-3}$ | $2.00$ |
| $4$ | $1/8$ | $5.21 \times 10^{-6}$ |  | $7.99 \times 10^{-5}$ |  | $1.23 \times 10^{-2}$ |  |
| $4$ | $1/16$ | $1.68 \times 10^{-6}$ | $1.63$ | $3.09 \times 10^{-5}$ | $1.37$ | $6.22 \times 10^{-3}$ | $0.99$ |
| $4$ | $1/32$ | $6.06 \times 10^{-8}$ | $4.79$ | $1.79 \times 10^{-6}$ | $4.11$ | $7.80 \times 10^{-4}$ | $3.00$ |
| $4$ | $1/64$ | $2.04 \times 10^{-9}$ | $4.89$ | $1.06 \times 10^{-7}$ | $4.07$ | $9.72 \times 10^{-5}$ | $3.01$ |
| $4$ | $1/128$ | $6.47 \times 10^{-11}$ | $4.98$ | $6.52 \times 10^{-9}$ | $4.03$ | $1.22 \times 10^{-5}$ | $3.00$ |

### Table 2, Example 2 (unit disk)

| $k$ | $h$ | $\lVert u - u_h \rVert_{L^2}$ | rate | $\lvert u - u_h \rvert_{H^1}$ | rate | $\lvert u - u_h \rvert_{H^2(\mathcal{T}_h)}$ | rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $2$ | $1/8$ | $3.30 \times 10^{-3}$ |  | $1.35 \times 10^{-1}$ |  | $9.73 \times 10^{0}$ |  |
| $2$ | $1/16$ | $1.03 \times 10^{-3}$ | $1.68$ | $3.50 \times 10^{-2}$ | $1.95$ | $4.90 \times 10^{0}$ | $0.99$ |
| $2$ | $1/32$ | $1.66 \times 10^{-4}$ | $2.64$ | $1.01 \times 10^{-2}$ | $1.79$ | $2.41 \times 10^{0}$ | $1.02$ |
| $2$ | $1/64$ | $3.06 \times 10^{-5}$ | $2.44$ | $1.89 \times 10^{-3}$ | $2.42$ | $1.12 \times 10^{0}$ | $1.10$ |
| $2$ | $1/128$ | $1.11 \times 10^{-5}$ | $1.46$ | $4.66 \times 10^{-4}$ | $2.02$ | $5.54 \times 10^{-1}$ | $1.02$ |
| $3$ | $1/8$ | $9.40 \times 10^{-4}$ |  | $4.91 \times 10^{-3}$ |  | $8.73 \times 10^{-1}$ |  |
| $3$ | $1/16$ | $7.85 \times 10^{-5}$ | $3.58$ | $5.82 \times 10^{-4}$ | $3.08$ | $2.24 \times 10^{-1}$ | $1.96$ |
| $3$ | $1/32$ | $4.63 \times 10^{-6}$ | $4.08$ | $5.66 \times 10^{-5}$ | $3.36$ | $4.89 \times 10^{-2}$ | $2.20$ |
| $3$ | $1/64$ | $2.99 \times 10^{-7}$ | $3.95$ | $6.51 \times 10^{-6}$ | $3.12$ | $1.16 \times 10^{-2}$ | $2.07$ |
| $3$ | $1/128$ | $1.89 \times 10^{-8}$ | $3.98$ | $7.91 \times 10^{-7}$ | $3.04$ | $2.84 \times 10^{-3}$ | $2.04$ |

### Table 3, Example 3

| $k$ | $h$ | $\lVert u - u_h \rVert_{L^2}$ | rate | $\lvert u - u_h \rvert_{H^1}$ | rate | $\lvert u - u_h \rvert_{H^2(\mathcal{T}_h)}$ | rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $2$ | $1/8$ | $2.96 \times 10^{-5}$ |  | $2.61 \times 10^{-3}$ |  | $2.52 \times 10^{-1}$ |  |
| $2$ | $1/16$ | $6.33 \times 10^{-6}$ | $2.22$ | $9.46 \times 10^{-4}$ | $1.46$ | $1.79 \times 10^{-1}$ | $0.49$ |
| $2$ | $1/32$ | $1.48 \times 10^{-6}$ | $2.09$ | $3.44 \times 10^{-4}$ | $1.46$ | $1.27 \times 10^{-1}$ | $0.49$ |
| $2$ | $1/64$ | $3.73 \times 10^{-7}$ | $1.99$ | $1.26 \times 10^{-4}$ | $1.45$ | $9.03 \times 10^{-2}$ | $0.50$ |
| $2$ | $1/128$ | $9.74 \times 10^{-8}$ | $1.94$ | $4.66 \times 10^{-5}$ | $1.43$ | $6.41 \times 10^{-2}$ | $0.50$ |

## 18. Brenner, Neilan, ESAIM: M2AN (2012)

S. C. Brenner, M. Neilan, "Finite element approximations of the three dimensional Monge-Ampère equation", ESAIM: M2AN 46 (2012) 979-1001, doi 10.1051/m2an/2011067.
Read: local journal PDF (Zotero item ZTYLGU5H); the tables below were checked against rendered images of pp. 996-998.
Our values next to these are in `c0ip.md`.

Method: the 3D form (3.10) of section 17's equations with $\sigma = 150$, solved as there, with the schedule $\varepsilon = 10^{-1}, 10^{-3}, 10^{-5}, 10^{-7}, 0$ from $u = x_1^2 + x_2^2 + x_3^2$ "in all of our numerical tests" (Section 5.1).
Grid: "$h$" again, but Table 2 prints the meshes: $943$ tetrahedra at $h = 1/4$, where $n = 4$ cells per side split into Kuhn tetrahedra give $6 n^3 = 384$.
Norms: $L^2$, the $H^1$ seminorm, and $\lVert D_h^2 (u - u_h) \rVert_{L^2}$, the Frobenius norm of the piecewise Hessian, each mixed derivative counted twice; Table 2's "$L^\infty$" is not defined further.

Problems:

- Example 1 (T9): $u = \exp(\lvert x \rvert^2 / 2)$ on $(0,1)^3$.
- Example 2 (T27): $u = \exp(x^6/6 + (y^2 + z^2)/2)$ on the ellipsoid $x^2 + 4 y^2 + 4 z^2 < 1$, isoparametric elements.
- Example 3 (T28): $u = \lvert x \rvert^{3/2} / 3$ on $(0,1)^3$, $k = 2$.

### Table 1, Example 1

| $k$ | $h$ | $\lVert u - u_h \rVert_{L^2}$ | $\lvert u - u_h \rvert_{H^1}$ | $\lVert D_h^2 (u - u_h) \rVert_{L^2}$ |
| --- | --- | --- | --- | --- |
| $2$ | $1/4$ | $3.60 \times 10^{-4}$ | $1.32 \times 10^{-2}$ | $4.56 \times 10^{-1}$ |
| $2$ | $1/8$ | $4.05 \times 10^{-5}$ | $3.23 \times 10^{-3}$ | $2.24 \times 10^{-1}$ |
| $2$ | $1/12$ | $1.06 \times 10^{-5}$ | $1.29 \times 10^{-3}$ | $1.43 \times 10^{-1}$ |
| $2$ | $1/16$ | $4.88 \times 10^{-6}$ | $7.26 \times 10^{-4}$ | $1.07 \times 10^{-1}$ |
| $2$ | $1/20$ | $2.67 \times 10^{-6}$ | $4.50 \times 10^{-4}$ | $8.44 \times 10^{-2}$ |
| $3$ | $1/4$ | $1.63 \times 10^{-5}$ | $3.85 \times 10^{-4}$ | $3.23 \times 10^{-2}$ |
| $3$ | $1/8$ | $9.86 \times 10^{-7}$ | $4.89 \times 10^{-5}$ | $7.58 \times 10^{-3}$ |
| $3$ | $1/12$ | $1.53 \times 10^{-7}$ | $1.15 \times 10^{-5}$ | $3.00 \times 10^{-3}$ |
| $3$ | $1/16$ | $4.71 \times 10^{-8}$ | $4.88 \times 10^{-6}$ | $1.67 \times 10^{-3}$ |

### Table 2, Example 1: cells, unknowns, max error and CPU time

| $k$ | $h$ | cells | unknowns | $\lVert u - u_h \rVert_{L^\infty}$ | CPU (s) |
| --- | --- | --- | --- | --- | --- |
| $2$ | $1/4$ | $943$ | $1581$ | $9.12 \times 10^{-3}$ | $3.89$ |
| $2$ | $1/8$ | $8434$ | $12611$ | $2.29 \times 10^{-3}$ | $38.55$ |
| $2$ | $1/12$ | $29761$ | $42798$ | $4.49 \times 10^{-4}$ | $140.89$ |
| $2$ | $1/16$ | $70418$ | $99436$ | $2.73 \times 10^{-4}$ | $355.78$ |
| $2$ | $1/20$ | $139588$ | $195110$ | $1.21 \times 10^{-4}$ | $803.47$ |
| $3$ | $1/4$ | $943$ | $4952$ | $4.14 \times 10^{-4}$ | $28.78$ |
| $3$ | $1/8$ | $8434$ | $40985$ | $5.71 \times 10^{-5}$ | $140.52$ |
| $3$ | $1/12$ | $29761$ | $140861$ | $7.52 \times 10^{-6}$ | $874.57$ |
| $3$ | $1/16$ | $70418$ | $329244$ | $6.36 \times 10^{-6}$ | $2758.98$ |

### Table 3, the wide-stencil scheme of Froese-Oberman on Example 1, as quoted

The paper quotes these from reference [16] for comparison; `monotone19.md` reproduces that scheme, so this table is a cross-check of section 2's Table 4, not a target here.

| $N$ | unknowns | $\lVert u - u_N \rVert_{L^\infty}$ | CPU (s) |
| --- | --- | --- | --- |
| $7$ | $343$ | $1.51 \times 10^{-2}$ | $0.1$ |
| $11$ | $1331$ | $1.40 \times 10^{-2}$ | $0.1$ |
| $15$ | $3375$ | $1.32 \times 10^{-2}$ | $0.5$ |
| $21$ | $9261$ | $1.27 \times 10^{-2}$ | $3.6$ |
| $31$ | $29791$ | $1.25 \times 10^{-2}$ | $34.7$ |

### Table 4, Example 2 (ellipsoid)

| $k$ | $h$ | $\lVert u - u_h \rVert_{L^2}$ | $\lvert u - u_h \rvert_{H^1}$ | $\lVert D_h^2 (u - u_h) \rVert_{L^2}$ |
| --- | --- | --- | --- | --- |
| $2$ | $1/2$ | $6.34 \times 10^{-2}$ | $3.60 \times 10^{-1}$ | $1.71 \times 10^{0}$ |
| $2$ | $1/4$ | $5.17 \times 10^{-2}$ | $2.91 \times 10^{-1}$ | $1.43 \times 10^{0}$ |
| $2$ | $1/8$ | $2.79 \times 10^{-3}$ | $2.89 \times 10^{-2}$ | $5.44 \times 10^{-1}$ |
| $2$ | $1/12$ | $8.46 \times 10^{-4}$ | $1.26 \times 10^{-2}$ | $3.38 \times 10^{-1}$ |
| $2$ | $1/16$ | $3.18 \times 10^{-4}$ | $5.70 \times 10^{-3}$ | $2.12 \times 10^{-1}$ |
| $3$ | $1/2$ | $1.72 \times 10^{-3}$ | $2.44 \times 10^{-2}$ | $4.76 \times 10^{-1}$ |
| $3$ | $1/4$ | $3.62 \times 10^{-4}$ | $7.30 \times 10^{-3}$ | $2.17 \times 10^{-1}$ |
| $3$ | $1/8$ | $2.80 \times 10^{-5}$ | $1.14 \times 10^{-3}$ | $7.14 \times 10^{-2}$ |
| $3$ | $1/12$ | $1.05 \times 10^{-5}$ | $5.69 \times 10^{-4}$ | $4.27 \times 10^{-2}$ |
| $3$ | $1/14$ | $4.88 \times 10^{-6}$ | $3.01 \times 10^{-4}$ | $2.98 \times 10^{-2}$ |

### Table 5, Example 3

| $k$ | $h$ | $\lVert u - u_h \rVert_{L^2}$ | $\lvert u - u_h \rvert_{H^1}$ | $\lVert D_h^2 (u - u_h) \rVert_{L^2}$ |
| --- | --- | --- | --- | --- |
| $2$ | $1/2$ | $1.73 \times 10^{-4}$ | $3.55 \times 10^{-3}$ | $8.82 \times 10^{-2}$ |
| $2$ | $1/4$ | $4.68 \times 10^{-5}$ | $1.59 \times 10^{-3}$ | $6.01 \times 10^{-2}$ |
| $2$ | $1/8$ | $5.66 \times 10^{-6}$ | $3.80 \times 10^{-4}$ | $3.04 \times 10^{-2}$ |
| $2$ | $1/12$ | $2.32 \times 10^{-6}$ | $1.84 \times 10^{-4}$ | $2.21 \times 10^{-2}$ |
| $2$ | $1/16$ | $1.15 \times 10^{-6}$ | $1.04 \times 10^{-4}$ | $1.67 \times 10^{-2}$ |
| $2$ | $1/20$ | $7.12 \times 10^{-7}$ | $6.63 \times 10^{-5}$ | $1.32 \times 10^{-2}$ |

## 19. Froese, arXiv 1601.06315 (2017)

B. D. Froese, "Convergent approximation of non-continuous surfaces of prescribed Gaussian curvature", arXiv 1601.06315v4 [math.NA], 22 Mar 2017.
Read: local PDF of v4 (Zotero item CLNDRVW6, attachment 2BCF9WLR); Table 1 was checked against a rendered image of p. 29, and the scheme was read from pp. 22 to 25.
Our values next to these are in `froese_meshfree.md`.

Equation: prescribed Gaussian curvature, $\det D^2 u = \kappa(x) (1 + \lvert \nabla u \rvert^2)^{(n+2)/2}$, with $n = 2$ in every example, in the convexified form $\max\lbrace -\det^+ (D^2 u) + \kappa(x) (1 + \lvert \nabla u \rvert^2)^{(n+2)/2}, -\lambda_1(D^2 u) \rbrace = 0$, with Dirichlet data $g$ in the weak (viscosity) sense.
Scheme (Section 6.1, eq. (24)): at an interior point, $\max\lbrace -\det^h(D^2 u) + \kappa(x) (1 + \lvert D^h u \rvert^2)^{(n+2)/2}, -\lambda_1^h(D^2 u) \rbrace$, with $\det^h = \min_{\lbrace \nu_1, \nu_2 \rbrace \in V^h} \prod_{i=1}^2 \max\lbrace D^h_{\nu_i \nu_i} u, 0 \rbrace$ over the frames $V^h = \lbrace (\cos j\,d\theta, \sin j\,d\theta), (-\sin j\,d\theta, \cos j\,d\theta) \rbrace$, $j = 1, \dots, \pi / (2\,d\theta)$, "where we take $d\theta \approx 2\pi h^{1/4}$" (p. 22), and $\lambda_1^h = \min \lbrace D^h_{\nu_i \nu_i} u \mid \nu_i = i\,d\theta, i = 1, \dots, \pi / d\theta \rbrace$ (p. 24).
Version 2 of the preprint wrote instead "we make use of approximately $1/h^{1/4}$ directions uniformly distributed on the unit circle, which yields $d\theta \approx 2\pi h^{1/4}$".
The second difference $D^h_{\nu\nu} u(x_0) = \sum_{j=1}^4 a_j (u(x_j) - u(x_0))$ takes one neighbour $x_j$ in each quadrant of the axes $\nu$, $\nu^\perp$, within the search radius $\delta = h(1 + \cos(d\theta/2) \cot(d\theta/2) + \sin(d\theta/2))$, the one with the least $\sin^2 \phi$ (p. 23), with $C_j = r_j \cos \phi_j$, $S_j = r_j \sin \phi_j$ and the coefficients of p. 24; the printed denominator of $a_4$ has $C_1 S_4$ where those of $a_1$ to $a_3$ have $C_1^2 S_4$.
The gradient term is the monotone eikonal approximation $\lvert D^h u(x_0) \rvert^2 = \sum_{i=1}^2 \max\lbrace b_{i1} (u(x_{i1}) - u(x_0)) + b_{i4} (u(x_{i4}) - u(x_0)), b_{i2} (u(x_{i2}) - u(x_0)) + b_{i3} (u(x_{i3}) - u(x_0)), 0 \rbrace^2$ on the four neighbours that best align with $e_i$, with $b_1 = S_4 / (S_1 C_4 - C_1 S_4)$, $b_2 = -S_3 / (S_2 C_3 - C_2 S_3)$, $b_3 = S_2 / (S_2 C_3 - C_2 S_3)$ and $b_4 = -S_1 / (S_1 C_4 - C_1 S_4)$.
At a boundary point the scheme is $u(x) - g(x)$, eq. (25).
Points (Section 6.4, p. 27): "Each of the following examples is posed on a domain $\Omega \subset \mathbb{R}^2$ that consists of the half of the unit disc where $x > 0$. The equations are discretised on a uniform Cartesian grid with spacing $h$ inside the domain, augmented by approximately $4/h^{3/2}$ points on the boundary $\partial\Omega$. The resulting point cloud is pictured in Figure 3."
Figure 3 ($h = 2^{-3}$, p. 28) shows $81$ grid points, $93$ points on the straight side and $187$ on the arc, its two ends included; the paper does not say which grid points near the boundary it leaves out.
Solver: "The discrete equations were solved in Matlab using an explicit iterative scheme as in [30]"; no stopping rule is printed.
Norms: $\lVert u - u^h \rVert_\infty$ and $\lVert u - u^h \rVert_1$, neither defined further.

Problems (Section 6.4):

- Lipschitz, $C^{0,1}$ (T59): $u = \lvert -x \sin(\pi/10) + y \cos(\pi/10) \rvert$, $\kappa = 0$; "the line of non-differentiability does not align with any grid direction", and "the error is not expected to decrease monotonically to zero as the grid is refined" (p. 28).
- Unbounded gradient, $C^0$ (T60): $u = -\sqrt{1 - x^2 - y^2}$, $\kappa = 1$.
- Dirichlet data not attained (no survey id): $g = -\sqrt{1 - x^2 - y^2} + \tfrac14 x$, $\kappa = 1$, with the exact solution of T60; "it is not possible to obtain convergence in $L^\infty$ since the computed solution must contain an error of $0.25$ at the boundary".

The survey files the first two as T59 and T60; we add them under those ids, neither in the shared specification yet.

### Table 1 (p. 29)

| $h$ | $C^{0,1}$: $\lVert u - u^h \rVert_\infty$ | $C^0$: $\lVert u - u^h \rVert_\infty$ | Non-continuous: $\lVert u - u^h \rVert_\infty$ | Non-continuous: $\lVert u - u^h \rVert_1$ |
|---|---|---|---|---|
| $2^{-3}$ | $9.45 \times 10^{-2}$ | $1.94 \times 10^{-1}$ | $3.55 \times 10^{-1}$ | $2.12 \times 10^{-1}$ |
| $2^{-4}$ | $9.27 \times 10^{-2}$ | $1.61 \times 10^{-1}$ | $3.33 \times 10^{-1}$ | $1.83 \times 10^{-1}$ |
| $2^{-5}$ | $6.48 \times 10^{-2}$ | $1.28 \times 10^{-1}$ | $3.05 \times 10^{-1}$ | $1.60 \times 10^{-1}$ |
| $2^{-6}$ | $6.41 \times 10^{-2}$ | $1.09 \times 10^{-1}$ | $2.90 \times 10^{-1}$ | $1.33 \times 10^{-1}$ |
| $2^{-7}$ | $3.18 \times 10^{-2}$ | $8.80 \times 10^{-2}$ | $2.74 \times 10^{-1}$ | $9.53 \times 10^{-2}$ |

## 20. Caboussat, Peruso (2025) and Caboussat, Leclercq, Peruso (2026): the Gaussian transports

A. Caboussat, A. Peruso, "Convex physics informed neural networks for the Monge-Ampère optimal transport problem", arXiv 2501.10162v2 [math.NA], 16 Aug 2025; journal Eng. Comput. 43(8), not compared.
A. Caboussat, M. Leclercq, A. Peruso, "An adaptive Deep Ritz framework for second-order fully nonlinear partial differential equations", arXiv 2604.27731v2 [math.NA], 29 Sep 2026.
Read: the local PDFs of 2501.10162v2 (Zotero attachment YG62XJ8G) and of 2604.27731v2 (Zotero item MTP6LCPI, attachment DBZ4WALR); the definitions below were checked against rendered images of pp. 14 and 15 of the first, with the quote of Section 4.6 (p. 16) and eq. (4.3) (p. 17) read from its text layer, and pp. 19 and 20 of the second.
The text layer of 2501.10162v3 (29 Sep 2026, attachment PXJJFNXI) prints the same definitions in the same sections.
Neither paper prints a table for these problems: each shows histograms of points sampled from the source and pushed forward by the computed map (Figures 11, 13 and 14 of the first, Figure 21 of the second), so a reproduction is at most figure only (ADR 0002).
The catalogue's T14, T15a and T15b follow these definitions.

As printed, with $\Omega = [0, 1]^2$ in the 2026 paper:

- 2025, Section 4.4, eq. (4.1): $f(x) = c_0 \exp\lbrace -\frac{1}{2\sigma^2} (x - x_0)^2 \rbrace \chi_{[0,1]^2}(x)$, "where $c_0$ is a normalization constant, $\sigma^2 = 0.25$ and $x_0 = (0.25, 0.75)$", onto $g(x) = \chi_{[0,1]^2}(x)$; the text compares with "the exact map $\nabla u$" and gives no formula for it.
- 2025, Section 4.5: the same $f$, "and $g(x)$ defined similarly, with $\sigma^2 = 0.25$ and $x_0 = (0.75, 0.25)$"; "there is no analytical solution".
- 2025, Section 4.6, eq. (4.2): $f(x) = c_0 \left( \exp\lbrace -\frac{1}{2\sigma_{xx}^2} (x_1 - 0.5)^2 - \frac{1}{2\sigma_{yy}^2} (x_2 - 0.2)^2 \rbrace + \exp\lbrace -\frac{1}{2\sigma_{xx}^2} (x_1 - 0.5)^2 - \frac{1}{2\sigma_{yy}^2} (x_2 - 0.8)^2 \rbrace \right) \chi_{[0,1]^2}(x)$, "where $c_0$ is a normalization constant, $\sigma_{xx}^2 = 0.25$ and $\sigma_{yy}^2 = 0.015625$", onto $g(x) = \chi_{[0,1]^2}(x)$; "the exact solution $u$ is unknown".
- 2025, Section 4.7, eq. (4.3): Section 4.4 on $[0, 1]^3$ with $\sigma^2 = 0.125$ and $x_0 = (0.75, 0.75, 0.75)$, the survey's T15c, not in the catalogue.
- 2026, eq. (7.1): $f_1(x) = c_1 \exp\left(-\frac{\lvert x - x_0 \rvert^2}{2\sigma^2}\right) \chi_\Omega(x)$, $x_0 = (0.25, 0.75)$, $\sigma^2 = 0.25$, onto $g_{\mathrm{unif}}(x) = \chi_\Omega(x)$, "where $c_1$ is chosen so that $f_1$ has unit mass".
- 2026, eq. (7.2): $f_2(x) = c_2 \left[ \exp\left(-\frac{(x_1 - 0.5)^2}{2\sigma_{xx}^2} - \frac{(x_2 - 0.2)^2}{2\sigma_{yy}^2}\right) + \exp\left(-\frac{(x_1 - 0.5)^2}{2\sigma_{xx}^2} - \frac{(x_2 - 0.8)^2}{2\sigma_{yy}^2}\right) \right] \chi_\Omega(x)$, "with $\sigma_{xx}^2 = 0.25$, $\sigma_{yy}^2 = 0.015625$", onto $g_{\mathrm{unif}}$; $c_2$ is not described further.
- 2026, eq. (7.3): the same $f_2$ onto $g_G(x) = c_g \exp\left(-\frac{(x_1 - 0.5)^2 + (x_2 - 0.5)^2}{2\sigma_g^2}\right) \chi_\Omega(x)$, $\sigma_g = 0.2$, "where $c_g$ is the corresponding normalization constant".

What the definitions settle:

- Centres: $(0.25, 0.75)$ for the Gaussian source of both papers, $(0.75, 0.25)$ for the Gaussian target of the 2025 paper, $(0.5, 0.2)$ and $(0.5, 0.8)$ for the two modes, $(0.5, 0.5)$ for the Gaussian target of eq. (7.3).
- Widths: printed squared, $\sigma^2 = 0.25$ ($\sigma = 0.5$), $\sigma_{xx}^2 = 0.25$ and $\sigma_{yy}^2 = 0.015625 = 1/64$ ($\sigma_{xx} = 0.5$, $\sigma_{yy} = 0.125$), except $\sigma_g = 0.2$ of eq. (7.3), printed unsquared.
  Issue #110 read them as $\sigma = 0.25$, $\sigma_{xx} = 0.25$ and $\sigma_{yy} = 0.015625$; the page images show the squares, and the survey has $\sigma^2 = 0.25$ for T14.
- Truncation: every density, source and target, carries the indicator of the square, the Gaussian target of Section 4.5 included.
- Normalisation: the constants $c_0$, $c_1$, $c_2$ and $c_g$ are named and not printed; the 2026 paper gives unit mass for $c_1$, and with $g = \chi_\Omega$ of mass $1$ each of them makes its density a unit mass.
  In eqs. (4.2) and (7.2) the constant multiplies the sum of both exponentials (the brackets on the page).
- The two papers define the same problems: eq. (7.1) is eq. (4.1), with $\lvert x - x_0 \rvert^2$ for $(x - x_0)^2$, and eq. (7.2) is eq. (4.2).

Survey ids: T14 is Section 4.4 and eq. (7.1); T15a is Section 4.5, a Gaussian onto a Gaussian, which the 2026 paper does not have; T15b is Section 4.6 and eq. (7.2) onto the uniform density; T15c is Section 4.7.
The survey's row of the 2026 paper lists "T12 (7.1), T14 (7.2), T15b, T15a" by section, so it files the third case of Section 7.2, eq. (7.2) onto eq. (7.3), as T15a.
That case is not T15a: its source is bimodal, and its target is centred at $(0.5, 0.5)$ with $\sigma_g = 0.2$, where T15a takes a single Gaussian at $(0.25, 0.75)$ onto one at $(0.75, 0.25)$, both with $\sigma = 0.5$.
It has no survey id and is not in the catalogue: new ids wait for the shared specification (#156).
`papers.md` gives this mapping.

In the catalogue (`maesolvers.catalogue`):

- $f$ is the printed density without the indicator, the domain being the square.
- T15a's target density is the Gaussian continued past the square, positive everywhere, as `Transport.density` must be because the iterates of $\nabla u$ leave the target; it keeps its constant, so it has unit mass on the square, and the problem changes only where $\nabla u$ leaves the target (`docs/methods/icnn.md`, Known limits).
- With $m(a, v) = \int_0^1 e^{-(t - a)^2 / (2v)} \, dt = \sqrt{\pi v / 2} \, (\operatorname{erf}((1 - a)/\sqrt{2v}) + \operatorname{erf}(a/\sqrt{2v}))$, the constants are $c_1 = 1 / (m(0.25, 0.25) \, m(0.75, 0.25)) = 8 / (\pi (\operatorname{erf}(3/(2\sqrt 2)) + \operatorname{erf}(1/(2\sqrt 2)))^2) = 1.63154599017$, for T14's source and T15a's source and target alike by the symmetry $t \to 1 - t$, and $c_2 = 1 / (m(0.5, 0.25) \, (m(0.2, 1/64) + m(0.8, 1/64))) = 8 / (\pi \operatorname{erf}(1/\sqrt 2) (\operatorname{erf}(3.2 \sqrt 2) + \operatorname{erf}(0.8 \sqrt 2))) = 1.97316254030$.
  `mpmath.quad` over the square agrees with both to the $30$ digits it computes (the check `constants` of `benchmarks/check_gaussian_references.py`: MLflow runs `diagnostic-constants` in `maesolvers-catalogue-T14`, `-T15a` and `-T15b`, at 1391bd7, with the constants to $25$ digits as params); the tests check the constants by point values, by Gauss-Legendre quadrature and with `check_mass_balance`.
- The exact solutions, which the papers do not print, are separable; the next subsection derives them.
  The ruling on #110 had left the three problems without one; JC's ruling on #160 adds them, so that `evaluate` reports errors on them.

### The exact solutions of T14, T15a and T15b (#160)

The 2025 paper calls the solution of Section 4.6 unknown and says that Section 4.5 has no analytical solution; for Section 4.4 it transports points through "the exact map" (p. $14$, on Figure 11) and measures the network against it (Figure 12), but prints no formula.
Figure 12 (p. $15$) titles its left panels $\nabla u_{ex}$, though its caption says $\nabla u_{NN}$.
Each component there varies along one axis only, but the $x$ component along the plot's $y$ axis and the $y$ component along its $x$ axis, so the plot's axes appear swapped relative to the separable map below, whose first component depends on $x_1$ alone.

Every density here, sources and targets, eq. (7.3) included, is a product $p_1(x_1) p_2(x_2)$ of one-dimensional densities on $[0, 1]$, and so is the uniform density.
Each factor is a sum of Gaussian modes $a$ of one variance $v$; the two modes of eq. (7.2) share their $x_1$ factor, and along $x_2$ their variance $v = 1/64$.
With $s = \sqrt{2v}$ and $D = \sum_a \left[\operatorname{erf}((1 - a)/s) + \operatorname{erf}(a/s)\right]$, a factor as a unit density on $[0, 1]$ and its distribution function from $0$ are

$$p(t) = \frac{2}{\sqrt{\pi} \, s D} \sum_a e^{-(t - a)^2 / s^2}, \qquad F(t) = \frac{1}{D} \sum_a \left[\operatorname{erf}\left(\frac{t - a}{s}\right) + \operatorname{erf}\left(\frac{a}{s}\right)\right],$$

and a factor $q$ of one mode $b$, with distribution function $G$ and constant $D_b$, has the quantile function

$$G^{-1}(r) = b + s \operatorname{erfinv}\left(r D_b - \operatorname{erf}(b/s)\right).$$

The map.
Between product densities the optimal map of the quadratic cost is separable, the monotone rearrangement of each factor of the source onto the target's:

$$\nabla u(x) = (T_1(x_1), T_2(x_2)), \qquad T_i = G_i^{-1} \circ F_i.$$

It is the gradient of $u(x) = \varphi_1(x_1) + \varphi_2(x_2)$ with $\varphi_i' = T_i$, which is convex because each $T_i$ increases.
It pushes $f = p_1 p_2$ forward to $g = q_1 q_2$: differentiating $G_i(T_i(x_i)) = F_i(x_i)$ gives $q_i(T_i) \, T_i' = p_i$, so $\det D^2 u \, g(\nabla u) = f$, and by Brenier's theorem it is the optimal map.
Each $T_i$ takes $0$ to $0$ and $1$ to $1$, so $\nabla u$ maps each side of the square onto itself, and the truncation of the papers' densities to the square changes nothing for the exact solution.

The Hessian.
$D^2 u = \operatorname{diag}(T_1'(x_1), T_2'(x_2))$ with $T_i' = p_i / q_i(T_i)$; onto the uniform density $D^2 u = \operatorname{diag}(p_1(x_1), p_2(x_2))$.

T14 and T15b, onto the uniform density: $G_i$ is the identity, $\nabla u = (F_1(x_1), F_2(x_2))$, and the potential of a factor is in closed form,

$$\varphi(t) = \frac{1}{D} \sum_a \left[(t - a) \operatorname{erf}\left(\frac{t - a}{s}\right) + \frac{s}{\sqrt{\pi}} e^{-(t - a)^2 / s^2} + t \operatorname{erf}\left(\frac{a}{s}\right)\right],$$

since the derivative of the first two terms is $\operatorname{erf}((t - a)/s)$, their other parts cancelling.
T14 takes the mode $a = 0.25$ along $x_1$ and $a = 0.75$ along $x_2$, both with $v = 0.25$; T15b takes $a = 0.5$ with $v = 0.25$ along $x_1$ and $a \in \lbrace 0.2, 0.8 \rbrace$ with $v = 1/64$ along $x_2$.
Both potentials are defined on all of $\mathbb{R}^2$.

T15a: on each axis T14's factor onto the target's, $0.25$ onto $0.75$ along $x_1$ and $0.75$ onto $0.25$ along $x_2$, all with $v = 0.25$.
The four factors have the same $D$ by the symmetry $t \to 1 - t$, so

$$T_1(t) = 0.75 + s \operatorname{erfinv}\left(\operatorname{erf}\left(\frac{t - 0.25}{s}\right) + \operatorname{erf}\left(\frac{0.25}{s}\right) - \operatorname{erf}\left(\frac{0.75}{s}\right)\right), \qquad T_2(t) = 1 - T_1(1 - t).$$

We know no closed form of its potential $\varphi_i(t) = \int_{1/2}^t T_i(r) \, dr$; the catalogue integrates $T_i$ by Gauss-Legendre with $32$ points, which is within $3 \times 10^{-16}$ of the rule with $96$ points and of mpmath from $20$ points on (the check `quadrature` of the same script: MLflow run `diagnostic-quadrature` in `maesolvers-catalogue-T15a`, at 1391bd7, its metrics stepped by the number of points).
The argument of erfinv stays in $(-1, 1)$, and the map and the potential are defined, for $x_1 > -0.100374$ and $x_2 < 1.100374$; beyond, the catalogue's exact solution is NaN.
The map uses the target density continued past the square, as the catalogue's $g$ is; since $\nabla u$ maps the square onto itself, it is also the map onto the truncated density of the paper.

The checks.
The check of the constants (above) also checks $\det D^2 u \, g(\nabla u) = f$ and the ends of each $T_i$ at four points with mpmath at $30$ digits, through the closed forms of $F$, $\varphi$ and $G^{-1}$.
A second, the check `exact` of the same script, computes everything from the definitions alone ($F$ by quadrature of the factor, $G^{-1}$ by root finding, $\varphi$ by quadrature of the map, $D^2 u$ by differentiation of the map) at six points; its residual $\det D^2 u \, g(\nabla u) - f$ is at most $3.1 \times 10^{-31}$ relative (MLflow runs `diagnostic-exact` in `maesolvers-catalogue-<problem>`, at 1391bd7, with the values at each point to $15$ digits in the artifact `reference.txt`).
The three checks first ran as scripts in the data directory on a100server (`w4-catalogue-gaussians-reference`, `w4b-gaussian-exact-reference` and `w4b-gaussian-exact-quadrature`, #110), and the reruns print the same values but for the differences of the catalogue's $u - u(1/2, 1/2)$ from the reference: the first run read the reference from its $15$ printed digits, the rerun takes it at double precision, so from $20$ points on, and for the closed forms of T14 and T15b, they are at most $2.22 \times 10^{-16}$, where they were up to $5.55 \times 10^{-16}$ (log `w5-review-claims-gaussian-references-2.log` in the logs directory of the data directory).
`tests/test_catalogue.py` pins its values of $u - u(1/2, 1/2)$, $\nabla u$ and $D^2 u$, and checks the gradient of the catalogue's $u$ against the map written in the test, its Hessian against $\operatorname{diag}(p_i / q_i(T_i))$ by central differences, the mass of $f$ on $[0, x_1] \times [0, x_2]$ against that of $g$ on the image $[0, T_1(x_1)] \times [0, T_2(x_2)]$, the sides of the square, the equation at random points, and the errors `evaluate` reports.

## What a reproduction must match

For the standard 9-point, 17-point monotone and hybrid schemes, the published error tables for (a) and (b) in the Dirichlet setting are Table 3 of the JCP paper and Table 3 of the SIAM paper; sections 5, 6 and 9 add the tables of other schemes on T1 and T2.
They report the max norm of $u$ minus the exact solution at the grid points, on an $N \times N$ grid with $N \in \lbrace 31, 45, 63, 89, 127, 181, 255, 361\rbrace$ (SIAM uses the subset $31$, $63$, $127$, $255$, $361$).
For the standard 9-point scheme, solved to its fixed point by Gauss-Seidel, Poisson or any other convergent iteration, the targets are:
for (a), from $7.14 \times 10^{-5}$ at $N = 31$ down to $0.05 \times 10^{-5}$ at $N = 361$, order $O(h^2)$;
for (b), from $17.15 \times 10^{-3}$ at $N = 31$ down to $5.41 \times 10^{-3}$ at $N = 361$, order about $O(h^{0.5})$.
For (b), the 17-point monotone scheme should reach about $0.3 \times 10^{-3}$, and the JCP hybrid scheme should reach $0.04 \times 10^{-3}$ at $N = 361$, order about $O(h^{1.5})$.
No paper tabulates Newton on the standard scheme, and the JCP paper reports that it fails on (b), so Newton iteration counts can only be compared for the monotone (SIAM Table 1) and hybrid (JCP Table 1) schemes, where they stay between $3$ and $9$ for (a) and (b).
Iteration counts for Gauss-Seidel and Poisson come only from the 2010 paper at $N = 21$ to $141$ (to $581$ for Poisson on (a)), with a $10^{-14}$ stopping rule on successive iterates.
The CPU times are bound to 2010 MATLAB hardware, so only the scaling exponents (Newton about $M^{1.3}$, Poisson about $M^{1.4}$, Gauss-Seidel about $M^{1.8}$ to $M^2$) are reproducible.
Before matching errors to two digits, fix the grid convention, because none of the papers defines $h$ for its $N$ clearly.
