# Grid convention: N is the number of cells per side, $h = 1/N$

The finite-difference papers say only "an $N \times N$ grid" and never state the spacing.
On P4 (now T1) at $N = 31$, $h = 1/(N - 1)$ gives $7.617 \times 10^{-5}$, $h = 1/N$ gives $7.144 \times 10^{-5}$ and $h = 1/(N + 1)$ gives $6.696 \times 10^{-5}$, against the published $7.14 \times 10^{-5}$; $h = 1/N$ matches to the printed digits at every published $N$ (`benchmarks/standard_fd.md`, Finding 1).
So every grid method in maesolvers takes `n` as the number of cells per side: $h = 1/n$ on the unit box and $(n + 1)^d$ nodes, and tables label a grid by this $N$.
The one known exception is Table 7 of Benamou-Froese-Oberman 2010, which counts nodes, not cells ($h = 2 / (N - 1)$ on $[-1, 1]^2$, so its $N = 21$ is $n = 20$ cells per side); we compare it at $n = N - 1$ (`benchmarks/standard_fd.md`, Finding 3).

## Addendum (December 2026)

Benamou-Collino-Mirebeau 2016, the paper of the MA-LBR scheme (#107, issue #43), is another exception, found by fit, not stated: it writes "grid sizes $n \times n$" (Section 4, p. 2768) and never gives $h$ for its $n$.
Section 1 (p. 2744) discretises a domain $\Omega$ on $\Omega \cap h R (\xi + \mathbb{Z}^2)$, with a rotation $R$ and an offset $\xi$, and its unknowns are the set $X$ of these nodes; on the open square $]0, 1[^2$ of its experiments (Section 4, p. 2767), with $R$ the identity and $\xi = 0$, which the paper does not state, $X$ is the set of the grid nodes $h \mathbb{Z}^2$ inside the square, $n \times n$ nodes when $h = 1/(n + 1)$, and its Figures 7 and 8 fit that grid, $n + 1$ cells per side: on T2 ours on that grid is within $2$% of the paper's $L^\infty$ curve at every $n$ from $6$ to $200$, and on $n$ cells $27$% above it at $n = 6$ (`benchmarks/ma_lbr.md`, Finding 1).
`MALBR(n)` keeps this ADR's `n`, cells per side.
`benchmarks/ma_lbr.md` runs T24, T2 and the flat test on both grids, $h = 1/n$ and $h = 1/(n + 1)$, T23 and the Poisson-start rows of T24 on $h = 1/n$ only, and judges its levels on $h = 1/n$, where they hold at every $n$.
