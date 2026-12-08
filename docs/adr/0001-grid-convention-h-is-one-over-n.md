# Grid convention: N is the number of cells per side, $h = 1/N$

The finite-difference papers say only "an $N \times N$ grid" and never state the spacing.
On P4 (now T1) at $N = 31$, $h = 1/(N - 1)$ gives $7.617 \times 10^{-5}$, $h = 1/N$ gives $7.144 \times 10^{-5}$ and $h = 1/(N + 1)$ gives $6.696 \times 10^{-5}$, against the published $7.14 \times 10^{-5}$; $h = 1/N$ matches to the printed digits at every published $N$ (`benchmarks/standard_fd.md`, Finding 1).
So every grid method in maesolvers takes `n` as the number of cells per side: $h = 1/n$ on the unit box and $(n + 1)^d$ nodes, and tables label a grid by this $N$.
The one known exception is Table 7 of Benamou-Froese-Oberman 2010, which counts nodes, not cells ($h = 2 / (N - 1)$ on $[-1, 1]^2$, so its $N = 21$ is $n = 20$ cells per side); we compare it at $n = N - 1$ (`benchmarks/standard_fd.md`, Finding 3).

## Addendum (December 2026)

Benamou-Collino-Mirebeau 2016, the paper of the MA-LBR scheme (#107, issue #43), is another exception, found by fit, not stated: it writes "grid sizes $n \times n$" (Section 4, p. 2768) and never gives $h$ for its $n$.
Section 1 (p. 2744) discretises a domain $\Omega$ on $\Omega \cap h R (\xi + \mathbb{Z}^2)$, with a rotation $R$ and an offset $\xi$, and its unknowns are the set $X$ of these nodes; on the open square $]0, 1[^2$ of its experiments (Section 4, p. 2767), with $R$ the identity and $\xi = 0$, which Section 4 does not state, $X$ is the set of the grid nodes $h \mathbb{Z}^2$ inside the square, $n \times n$ nodes when $h = 1/(n + 1)$, and its Figures 7 and 8 fit that grid, $n + 1$ cells per side: on T2 ours on that grid is within $2$% of the paper's $L^\infty$ curve at every $n$ from $6$ to $200$, and on $n$ cells $27$% above it at $n = 6$ (`benchmarks/ma_lbr.md`, Finding 1).
`MALBR(n)` keeps this ADR's `n`, cells per side.
`benchmarks/ma_lbr.md` runs T24, T2 and the flat test on both grids, $h = 1/n$ and $h = 1/(n + 1)$, T23 and the Poisson-start rows of T24 on $h = 1/n$ only, and judges its levels on $h = 1/n$, where they hold at every $n$.

## Addendum (December 2026): the known exceptions

"The one known exception is Table 7 of Benamou-Froese-Oberman 2010" is out of date, and so is "never state the spacing" for the finite-difference papers compared since.
Nor did "never state the spacing" hold for Benamou-Froese-Oberman 2010 itself: its Section 3.3 (p. 744) states "$h = L/N$ where $L$ is the length of one side of the square domain", this ADR's convention, while its own Table 7 counts nodes (`benchmarks/standard_fd.md`, Finding 3); the two 2011 papers whose tables decided this ADR do not state it (`benchmarks/sources.md`, Grid convention).
Froese-Oberman 2013 (SIAM J. Numer. Anal.) counts nodes, found by fit, not stated: with $n = N - 1$ cells every value of the standard column of its Table 4.2 is ours to the printed digits, on all four of its problems, and with $n = N$ none is at $N = 31$ and $63$, the two sizes run on that grid, so `benchmarks/filtered.md` compares it at $n = N - 1$ (Finding 1 there).
Benamou-Froese-Oberman 2014 states that its $N$ counts nodes, "the number of grid points $N_X$ along each dimension" (Section 5.2.1, p. 117), so $h = 1/(N - 1)$ on the unit square of its Table 1, where the max column is ours to the printed digits at every $N$ (`benchmarks/bfo2014.md`, Finding 1).
Liu-Froese-Oberman-Xiao 2017 states this ADR's convention, $x_i = i h$ with $h = 1/N$ (Section 2, p. 1853; `benchmarks/sources.md`, section 6).
So the papers whose benchmarks compare them at $n = N - 1$ are Benamou-Froese-Oberman 2010 (Table 7) and Froese-Oberman 2013, found by fit, and Benamou-Froese-Oberman 2014, stated; the monotone and hybrid T21 (cone) columns of the two 2011 papers also run at $n = N - 1$, a choice of ours that puts the cone's vertex on a node, and are a mismatch (`monotone17.md`, T21, on $h = 1/N$ too; `hybrid.md`, T21); Benamou-Collino-Mirebeau 2016 fits $n + 1$ cells per side, found by fit, and `ma_lbr.md` runs both grids and judges its levels on $n$ cells (the addendum above).
Where a column fits $h = 1/(N - 1)$ but its benchmark grades it at $h = 1/N$, the fit is a finding of that benchmark, not an exception here, whether it holds at some of the column's sizes or, as for the T2 column "Hybrid" of Froese-Oberman 2011 (J. Comput. Phys.), at every one, where $h = 1/N$ fits only from $N = 127$ on (`monotone17.md`, Finding 3; `hybrid.md`, Finding 2; `monotone19.md`, Finding 1).
The decision stands: `n` is cells per side in every grid method, and `filtered.md`, `bfo2014.md` and `ma_lbr.md` state the grid at which each of their levels is judged.
