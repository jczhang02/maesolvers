<div align="center">
  <h1>maesolvers</h1>
  <p><b>Solvers for the Monge-Amp&egrave;re equation, classical and neural, behind one interface and measured on one set of test problems.</b></p>
  <a href="https://github.com/jczhang02/maesolvers/actions/workflows/ci.yml"><img src="https://github.com/jczhang02/maesolvers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-lightgrey?style=flat-square" alt="numpy + scipy">
</div>

<p align="center">
  <img src="benchmarks/standard_fd.svg" alt="Max error against grid size for the standard finite-difference scheme: our Poisson iteration and Newton solver next to the values printed in Froese-Oberman 2011" width="900">
</p>

> maesolvers collects published methods for $\det D^2 u = f$, reproduces the numbers their papers report, and runs them on a fixed catalogue of test problems so that methods can be compared on equal terms.
> It is alpha (0.5): `Problem`, `Result` and `evaluate` are frozen (ADR 0007), and the rest of the interface may still change in 0.x, never without a line in the [CHANGELOG](CHANGELOG.md); eleven finite-difference solvers, one of them meshfree, seven finite-element solvers, the Oliker-Prussner solver and six neural solvers are in, and the [comparison table](#comparison) runs each of them on the shared test set.
> The figure above is the first reproduction: the standard-scheme column of Froese-Oberman 2011, Table 3, matched to the printed digits, and a Newton iteration on the same scheme that converges to the wrong root on the singular problem.

## Features

- **One interface**: a `Problem` (domain, right-hand side $f(x)$ or $F(x, u, \nabla u)$, a `Dirichlet` or `Transport` boundary condition with an optional target density, exact solution when known), a `Solver` whose `solve(problem) -> Result` runs one fixed lifecycle, and a `Result` that carries the solution as a callable plus, for grid methods, the nodes, values and discrete Hessian.
- **One catalogue**: `CATALOGUE` holds every test problem under the T id of the research programme's literature survey, the shared test set among them; an id is never reused, so tables from different methods line up.
- **Shared metrics**: `evaluate(result)` reports the max and RMS errors at the method's nodes (or on the shared grid for methods without nodes), the same errors on the shared grid, convexity statistics, cost and the problem's observables, the same way for every method; `summarize` aggregates seeds and counts failed ones; for a problem without an exact solution, `equation_residual` reports the residual of the equation next to convexity and `grid_refinement` the difference of solutions on refined grids and the order it shows (ADR 0010; [guide](docs/guide.md#judge-a-solution-without-the-exact-one)).
- **Reproduction with receipts**: `benchmarks/` holds the published tables, our runs, the comparison and the script that draws it; a mismatch is recorded as a finding, not tuned away.
- **Configs and a command line**: `from_config` and `maesolvers solve` build any solver, nested parts included, from a dict, a YAML file or command-line arguments, read against the constructors' signatures.
- **Light dependencies**: numpy and scipy only; jsonargparse comes with the `cli` extra, torch and lightning with the `neural` extra, which a neural solver needs only to solve, and scikit-fem with the `fem` extra, for the finite-element infrastructure of `maesolvers.fem` and the finite-element solvers.

## Quick Start

maesolvers is not on PyPI yet; install it from GitHub.

```sh
uv add git+https://github.com/jczhang02/maesolvers        # in a uv project
pip install git+https://github.com/jczhang02/maesolvers   # or with pip
```

A method of your own goes from a class to a column in a table like the [comparison table](#comparison) in five steps in the guide's [quick start](docs/guide.md#quick-start-your-method-in-five-minutes).

Solve a catalogue problem and evaluate the result with the shared protocol.

```python
from maesolvers import T1, FDNewton
from maesolvers.metrics import evaluate

result = FDNewton(n=64).solve(T1)
for name, value in evaluate(result).items():
    print(f"{name}: {value:.4g}")
```

```text
max: 1.678e-05               # max error at the method's own nodes (the number papers print)
rms: 9.269e-06               # RMS error at the nodes
max_grid: 1.678e-05          # the same two errors on the shared 201 x 201 grid, a secondary value
rms_grid: 9.366e-06
nonconvex_fraction: 0        # share of interior nodes with a negative Hessian eigenvalue
eigmin: 1                    # smallest eigenvalue of the discrete Hessian there
eigmin_exact: 1              # and of the exact solution's Hessian at the same nodes
time: 0.05124                # seconds, varies from run to run
iterations: 4
unknowns: 3969
```

`evaluate` returns a dict, so `print(evaluate(result))` shows the same values at full precision.

The same solver comes from keyword arguments, from a dict or YAML file, or from the command line (ADR 0005); the last two need the `cli` extra (`pip install "maesolvers[cli] @ git+https://github.com/jczhang02/maesolvers"`).
A solver configuration names the solver by its `class_path` with its `init_args`, nested parts in the same form; it is the form `Result.hparams` records.

```yaml
# newton.yaml
class_path: Newton
init_args:
  scheme:
    class_path: Standard9
    init_args: {n: 64}
```

```python
from maesolvers import T2, from_config

solver = from_config("newton.yaml")  # Newton(scheme=Standard9(n=64))
result = solver.solve(T2)
rerun = from_config(result.hparams).solve(result.problem)  # any result reruns
```

On the command line, a configuration file holds the solver under `solver` and the problem's T id under `problem`.

```yaml
# exp.yaml
solver:
  class_path: Newton
  init_args:
    scheme:
      class_path: Standard9
      init_args: {n: 64}
problem: T2
```

```sh
maesolvers solve --config exp.yaml --solver.scheme.n 128 --problem T1 --output t1.json
maesolvers solve --solver FDNewton --solver.n 64 --problem T1
maesolvers solve --solver.help Newton  # the parameters of a solver
```

A `class_path` is the name of a class maesolvers ships or the dotted import path of any class, a solver of your own included, and a misspelt key is an error.
An argument after `--config` overrides the file, and `--print_config` writes a file that `--config` reads back.
`maesolvers solve` prints `evaluate` as a table, and `--output` writes the metrics, `Result.info` and, under `run`, a `--config` file that reruns the result, as strict JSON (NaN and infinity as `null`).

A new method subclasses `Solver` (or `IterativeSolver`) and writes the hooks `setup`, `run` (or `initial_guess`, `step`, `converged`) and `finalize`, or `finalize` alone if it computes its solution in one shot; the base class times the solve, calls the callbacks, records the hyperparameters and builds the `Result`, so the method is one class away from the comparison table.
The subclass carries its own `@dataclass(frozen=True, kw_only=True)` decorator (an inherited one does not count, and construction fails without it), declares `domains` and `boundaries` (and `measure` for an `IterativeSolver`), and every hook after `setup` takes the problem and the context first.

```python
from dataclasses import dataclass
from typing import ClassVar

from maesolvers import Box, Dirichlet, IterativeSolver, Solution


@dataclass(frozen=True, kw_only=True)
class MySolver(IterativeSolver):
    domains: ClassVar = (Box,)
    boundaries: ClassVar = (Dirichlet,)
    measure: ClassVar = "residual"  # the key of the per-step metrics

    n: int = 64  # a hyperparameter, recorded in Result.hparams
    tol: float = 1e-10

    def setup(self, problem): ...  # grid, operators: the context
    def initial_guess(self, problem, context): ...  # the first iterate
    def step(self, problem, context, iterate): ...  # (next iterate, measure), or None
    def converged(self, problem, context, measure):
        return measure <= self.tol

    def finalize(self, problem, context, state):
        return Solution(u=..., nodes=..., values=...)
```

[`docs/guide.md`](docs/guide.md) walks through solving, the three ways to pass parameters, and a complete solver of your own, with a new iteration and a new scheme as smaller plug-in points; a test runs every block of it.

## Test problems

`maesolvers.catalogue` defines every problem, `CATALOGUE` maps each T id to it, and each is also importable by name (`from maesolvers import T1`).
The ids are those of the research programme's literature survey; the P1 to P5 of 0.0.x are retired (P4 is T1, P5 is T2, P1 is T8 with $g = 0$, P3 is T12).
`SHARED_TEST_SET` lists the rows of the comparison table: T1, T2, T20, T8, T12, T9, T10.
Every Dirichlet problem with an exact solution takes its boundary data from it; $x_0 = (0.5, 0.5)$.

| Id | Domain | $f$ | Boundary | Exact solution | Tests |
|---|---|---|---|---|---|
| T1 | $(0, 1)^2$ | $(1 + \lvert x \rvert^2) \exp(\lvert x \rvert^2)$ | Dirichlet | $\exp(\lvert x \rvert^2 / 2)$ | smooth, the standard finite-difference example |
| T1b | $(0, 1)^2$ | $16 (1 + 4 \lvert x \rvert^2) \exp(4 \lvert x \rvert^2)$ | Dirichlet | $\exp(2 \lvert x \rvert^2)$ | T1 with sharper gradients, the case $\alpha = 4$ of $\exp(\alpha \lvert x \rvert^2 / 2)$ (Caboussat-Leclercq-Peruso 2026, Table 2); row S2 of the shared specification |
| T2 | $(0, 1)^2$ | $2 (2 - \lvert x \rvert^2)^{-2}$ | Dirichlet | $-\sqrt{2 - \lvert x \rvert^2}$ | gradient blow-up at the corner $(1, 1)$ |
| T2b | $(0, 1)^2$ | $R^2 (R^2 - \lvert x \rvert^2)^{-2}$, $R = \sqrt 2 + 0.01$ | Dirichlet | $-\sqrt{R^2 - \lvert x \rvert^2}$ | T2 made smooth, a steep gradient near $(1, 1)$ (Caboussat-Leclercq-Peruso 2026, Section 6.2); not in the shared specification yet |
| T3 | $(0, 1)^2$ | $\lvert x \rvert^{-1}$ | Dirichlet | $(2 \sqrt{2} / 3) \lvert x \rvert^{3/2}$ | $f$ blows up at $(0, 0)$ but is integrable |
| T3b | unit disk | $(700 / 27) \lvert x \rvert^{8/3}$ | Dirichlet | $\lvert x \rvert^{10/3}$ | $f$ and $D^2 u$ vanish at the centre (Hu-Jin-Li 2025, Table 4.3; $f$ derived from $u$, not the printed one); not in the shared specification yet |
| T3c | hexagon $-1 < x_1, x_2 < 1$, $-1 < x_1 + x_2 < 1$ (`ConvexPolygon`) | $(9 / 8) \lvert x \rvert^{-1}$ | Dirichlet | $\lvert x \rvert^{3/2}$ | $f$ blows up at the centre, an interior point (Hu-Jin-Li 2025, Table 4.4; $f$ derived from $u$); not in the shared specification yet |
| T4 | $(0, 1)^2$ | $1$ for $\lvert x - x_0 \rvert > 0.4$, else $0$ | Dirichlet | $0.08$ for $r \le 0.4$, $0.08 + (r s - 0.16 \ln((r + s) / 0.4)) / 2$ beyond, $r = \lvert x - x_0 \rvert$, $s = \sqrt{r^2 - 0.16}$ | discontinuous $f$, $C^1$ Alexandrov solution (not the source paper's $u$, see its note) |
| T5 | $(0, 1.5)^2$ | $4$ for $\lvert x \rvert > 1$, else $0$ | Dirichlet | $0$ for $r \le 1$, $r \sqrt{r^2 - 1} - \ln(r + \sqrt{r^2 - 1})$ beyond | discontinuous $f$, $C^1$ Alexandrov solution |
| T6 | quarter of the unit disk cut by $y > x - 1/2$ (`CutQuarterDisk`) | from $u$ | Dirichlet | $0.7 \exp((x - 1/2)^2 / 2 + y^2) + x^2 - 1/2$ | asymmetric domain |
| T7 | $[-1, 1]^2$ | $1$ | Dirichlet, $g = 1$ | none; observable `u_origin`, $u(0, 0)$ (compare at even $n$) | no classical solution at the corners |
| T8 | unit disk | $1$ | Dirichlet, $g = 0$ | $(\lvert x \rvert^2 - 1) / 2$ | branch selection: the concave $(1 - \lvert x \rvert^2) / 2$ also solves the equation |
| T9 | $(0, 1)^3$ | $(1 + \lvert x \rvert^2) \exp(3 \lvert x \rvert^2 / 2)$ | Dirichlet | $\exp(\lvert x \rvert^2 / 2)$ | T1 in 3D |
| T10 | $(0, 1)^4$ | $(1 + \lvert x \rvert^2) \exp(2 \lvert x \rvert^2)$ | Dirichlet | $\exp(\lvert x \rvert^2 / 2)$ | T1 in 4D |
| T12 | unit disk | $1$ | transport onto the ellipse centred at $(3.5, 0)$ with semi-axes $(2, 0.5)$ | $x_1^2 + 3.5 x_1 + x_2^2 / 4$ | transport boundary condition, linear map |
| T14 | $(0, 1)^2$ | $c_1 \exp(-\lvert x - (0.25, 0.75) \rvert^2 / (2 \sigma^2))$, $\sigma^2 = 0.25$, $c_1$ for unit mass | transport onto $(0, 1)^2$, uniform density | separable: $\nabla u = (F_1(x_1), F_2(x_2))$, $F_i$ the distribution functions of the factors of $f$, $u$ in closed form through erf (`benchmarks/sources.md`, section 20) | a Gaussian source to the uniform density (Caboussat-Peruso 2025, Section 4.4; Caboussat-Leclercq-Peruso 2026, eq. (7.1)), figures only in the papers; not in the shared specification yet |
| T15a | $(0, 1)^2$ | T14's | transport onto $(0, 1)^2$ with the target density $c_1 \exp(-\lvert y - (0.75, 0.25) \rvert^2 / (2 \sigma^2))$, continued past the square | separable: $\nabla u = (G_1^{-1}(F_1(x_1)), G_2^{-1}(F_2(x_2)))$, $F_i$ and $G_i$ the distribution functions of the factors of $f$ and $g$, in closed form through erfinv, $u$ by quadrature (`benchmarks/sources.md`, section 20) | a Gaussian to a Gaussian, the one problem with the equation form `target_density` (Caboussat-Peruso 2025, Section 4.5); not in the shared specification yet |
| T15b | $(0, 1)^2$ | $c_2 \sum_{a \in \lbrace 0.2, 0.8 \rbrace} \exp(-(x_1 - 0.5)^2 / (2 \sigma_{xx}^2) - (x_2 - a)^2 / (2 \sigma_{yy}^2))$, $\sigma_{xx}^2 = 0.25$, $\sigma_{yy}^2 = 1/64$, $c_2$ for unit mass | transport onto $(0, 1)^2$, uniform density | separable, as T14's: $\nabla u = (F_1(x_1), F_2(x_2))$, $u$ in closed form through erf (`benchmarks/sources.md`, section 20) | an anisotropic bimodal source to the uniform density (Caboussat-Peruso 2025, Section 4.6; Caboussat-Leclercq-Peruso 2026, eq. (7.2)), figures only in the papers; not in the shared specification yet |
| T16 | $(-1/2, 1/2)^2$ | from $q(z)$ (Benamou-Froese-Oberman 2014) | transport onto the same square | $\lvert x \rvert^2 / 2 + 4 q(x_1) q(x_2)$ | transport with an oscillating density |
| T20 | $(0, 1)^2$ | $(1 - 0.2 / \lvert x - x_0 \rvert)^+$ | Dirichlet | $((\lvert x - x_0 \rvert - 0.2)^+)^2 / 2$ | $C^1$ solution, $f = 0$ on a disk |
| T20c | $(-0.5, 0.5)^2$ | $(1 - 0.1 / \lvert x \rvert)^+$ | Dirichlet | $((\lvert x \rvert - 0.1)^+)^2 / 2$ | T20 with radius $0.1$ about the origin (Chen-Wan-Lin 2018, Example 3); in the survey, not yet in the shared specification |
| T22 | $(0, 1)^3$ | $3 (3 - \lvert x \rvert^2)^{-5/2}$ | Dirichlet | $-\sqrt{3 - \lvert x \rvert^2}$ | T2 in 3D |
| T23 | $(0, 1)^2$ | $1$ | Dirichlet | $\tfrac12 \langle x, M x \rangle$, $M = e e^T / 10 + 10\, e^\perp (e^\perp)^T$, $e = (\cos \tfrac{\pi}{3}, \sin \tfrac{\pi}{3})$ | anisotropic quadratic, condition number $100$, whose obtuse superbase $(2, 3), (-1, -1), (-1, -2)$ lies outside the 8-point stencil (Benamou-Collino-Mirebeau 2016); not in the shared specification yet |
| T24 | $(0, 1)^2$ | $0.01 / (0.01 + \lvert x - x_0 \rvert^2)^2$ | Dirichlet | $\sqrt{0.01 + \lvert x - x_0 \rvert^2}$ | smoothed cone: Hessian peaked at $x_0$, nearly of rank one at the boundary (Benamou-Collino-Mirebeau 2016); not in the shared specification yet |
| T25 | $(0, 1)^2$ | $24 x_1^2$ | Dirichlet | $x_1^4 + x_2^2$ | degenerate $f$, zero on the side $x_1 = 0$ (Feng-Neilan 2011, Tests 1b and 3a); not in the shared specification yet |
| T26 | $(0, 1)^2$ | $2000 x_1^4 \exp(x_1^6 / 3 + 2 x_2)$ | Dirichlet | $20 \exp(x_1^6 / 6 + x_2)$ | $f = 0$ on the side $x_1 = 0$, Hessian eigenvalues up to about $400$ (Brenner-Gudi-Neilan-Sung 2011, Example 1, whose exponent $x_2$ the survey prints as $x_2^2$); not in the shared specification yet |
| T26b | unit disk | the same | Dirichlet | the same | T26 on a curved domain, $f = 0$ on a diameter (Brenner-Gudi-Neilan-Sung 2011, Example 2); not in the shared specification yet |
| T27 | ellipsoid $x^2 + 4 y^2 + 4 z^2 < 1$ (`Ellipsoid`) | $e^{3 \varphi} (x^{10} + 5 x^4 (1 + y^2 + z^2))$ | Dirichlet | $e^{\varphi}$, $\varphi = x^6 / 6 + (y^2 + z^2) / 2$ | 3D on a curved domain, $f = 0$ on the plane $x = 0$ (Brenner-Neilan 2012, Example 2); not in the shared specification yet |
| T28 | $(0, 1)^3$ | $\lvert x \rvert^{-3/2} / 16$ | Dirichlet | $\lvert x \rvert^{3/2} / 3$ | T3 in 3D (not in the shared specification yet) |
| T32 | $(0, 1)^2$ | $R^2 (R^2 - \lvert x \rvert^2)^{-2}$, $R = 2$ | Dirichlet | $-\sqrt{R^2 - \lvert x \rvert^2}$ | T2 made smooth: a larger radius keeps the sphere's rim away from the corner $(1, 1)$ (Dean-Glowinski 2006, Tables 2 and 6); not in the shared specification yet |
| T33 | $(0, 1)^2$ | $(50 / 27) \lvert x \rvert^{-2/3}$ | Dirichlet | $\lvert x \rvert^{5/3}$ | $f$ blows up at the corner $(0, 0)$, less than T3's (Dean-Glowinski 2006, Table 8); not in the shared specification yet |
| T34 | regular hexagon with corners $(\cos(k \pi / 3), \sin(k \pi / 3))$, $k = 0, \dots, 5$ (`ConvexPolygon`) | $4$ | Dirichlet | $\lvert x \rvert^2$ | the hexagonal meshes of Oliker-Prussner 1988, Examples 1 and 3; not in the shared specification yet |
| T34b | the same | $4 \sec^4 \lvert x \rvert^2 \, (1 + 4 \lvert x \rvert^2 \tan \lvert x \rvert^2)$ | Dirichlet | $\tan \lvert x \rvert^2$ | Oliker-Prussner 1988, Examples 2 and 4, the survey's second solution for T34; not in the shared specification yet |
| T35 | $(0, 1)^3$ | $\tfrac{8}{81} (3 + 2 \lvert x \rvert^2) \exp(\lvert x \rvert^2)$ | Dirichlet | $\exp(\lvert x \rvert^2 / 3)$ | smooth 3D example, Test 3 of Awanou 2015 (not in the shared specification yet) |
| T39 | unit disk united with $(0, 1)^2$ (`DiskUnionSquare`) | $48 \lvert x \rvert^4$ | Dirichlet | $\lvert x \rvert^4$ | convex but not strictly convex domain, $f = 0$ at the origin; not in the shared specification yet |
| T40 | the same | $0$ | Dirichlet | $\lvert x_1 \rvert$ | degenerate $f$, a kink along $x_1 = 0$; not in the shared specification yet |
| T46 | $(0, \pi)^3$ | $(1 + \sin x)(1 + \sin y)(1 + \sin z)$ | Dirichlet | $\lvert x \rvert^2 / 2 - \sin x - \sin y - \sin z$ | smooth 3D example on a larger box (not in the shared specification yet) |
| T59 | half disk $x > 0$, $\lvert x \rvert < 1$ (`HalfDisk`) | $0$ | Dirichlet | $\lvert -x \sin(\pi/10) + y \cos(\pi/10) \rvert$ | Lipschitz, a kink along a line no grid direction follows; prescribed Gaussian curvature $0$ (Froese 2017, Table 1); not in the shared specification yet |
| T60 | the same | $(1 + \lvert \nabla u \rvert^2)^2$, an `RHS` of $\nabla u$ | Dirichlet | $-\sqrt{1 - \lvert x \rvert^2}$ | the unit hemisphere, Gaussian curvature $1$, its gradient unbounded on the arc; the one problem with the equation form `rhs_gradient` (Froese 2017, Table 1); not in the shared specification yet |

Each problem's `note` names its source paper.
T21, the cone $\lvert x - x_0 \rvert$ with $f$ a Dirac mass, is not in the catalogue: `Problem.f` is a function and cannot hold a measure.
The third Gaussian transport of Caboussat-Leclercq-Peruso 2026, eq. (7.3), T15b's source onto a centred Gaussian, is not in the catalogue either: the survey gives it no id, and new ids wait for the shared specification (#156); `benchmarks/sources.md`, section 20, transcribes the papers' definitions.

## Solvers

| Solver | Method | Domains | Boundary | Convexity |
|---|---|---|---|---|
| `FDNewton` | standard $9$-point finite differences, damped Newton from a Poisson start | `Box`; `Disk`, `Ellipse`, `CutQuarterDisk`, `DiskUnionSquare` through Shortley-Weller stencils | Dirichlet | none; on T2 and T40 it converges to a non-convex discrete root, and on T39 to one that is non-convex next to the origin |
| `FDPoisson` | the same discretisation solved by the Poisson iteration (M2) of Benamou-Froese-Oberman 2010 | the same | Dirichlet | selects the convex branch in practice |
| `FDMonotone` | the monotone wide-stencil scheme of Froese-Oberman 2011 ($9$, $17$ or $33$ points in 2D, $19$ in 3D; by default $17$ in 2D and $19$ in 3D), semi-smooth Newton | `Box` with equal sides, in the stencil's dimension | Dirichlet | monotone; a root is convex along every stencil direction, though its centred Hessian is not where `f = 0` (T20) |
| `FDHybrid` | the hybrid scheme of Froese-Oberman 2011: the standard scheme where the data are regular, the monotone one near the boundary and where `f` is near 0 or infinite; Newton from the monotone root | `Box` with equal sides | Dirichlet | monotone near the possible singularities; the start puts Newton on the convex root |
| `FDFiltered` | the filtered scheme of Froese-Oberman 2013: the standard 9-point scheme where it nearly agrees with the monotone one, the monotone scheme where they differ; Newton with the paper's approximate Jacobian | `Box` with equal sides | Dirichlet | nearly monotone; where the filter keeps the standard scheme it shares its non-convex roots (T20); its damped Newton often stalls (`converged` False on T1, T2, T4, T5, T7 and T20 at $n = 64$, on the cone), where on T2 the paper's undamped step converges with $9$ points at every printed $N$ (#56) |
| `FDMixed` | the monotone mixed scheme of Chen-Wan-Lin 2018: the HJB form of the equation, each control with the standard $7$-point stencil where it is monotone and the semi-Lagrangian wide stencil elsewhere; policy iteration | `Box` with equal sides | Dirichlet | convexity is built into the HJB form; monotone with `wide_search="everywhere"`; the default, the rule of the paper's tables, is not monotone everywhere: it can reach a second root (T2) and policy iteration can cycle ([Findings 2, 5 to 7](benchmarks/chen_wan_lin2018.md)), on T4 from $n = 48$ on with residuals of order $1$, where `wide_search="everywhere"` converges |
| `FDMultigrid` | the standard centred scheme ($9$ points in 2D, $19$ in 3D) solved by the full multigrid method of Liu-Froese-Oberman-Xiao 2017: FMG and FAS V-cycles with a nonlinear Gauss-Seidel smoother, lexicographic or red-black | 2D and 3D `Box` with equal sides | Dirichlet | the smoother takes the root with a positive definite discrete Hessian at each node, so its fixed points are convex |
| `FDTransport` | the second boundary value problem by the method of Benamou-Froese-Oberman 2014: the transport condition as an upwind Hamilton-Jacobi equation on the boundary ring, the filtered compact scheme inside; Newton from the monotone root | any 2D domain embedded in a square grid (`box`); target `Box`, `Disk`, `Ellipse` or one with `support_function` | Transport, uniform or with a target density | nearly monotone; Newton stalls on the filtered scheme where the domain is embedded, as `FDFiltered`'s does (#56) |
| `FDSemiLagrangian` | the semi-Lagrangian scheme of Feng-Jensen 2017: the HJB form of the equation, with second differences of stencil size $m h$ along $64$ directions whose ends are interpolated piecewise linearly, on grid nodes instead of the paper's unstructured grid; Howard's algorithm | `Box`, `Disk`, `Ellipse`, `CutQuarterDisk`, `DiskUnionSquare` | Dirichlet | monotone; a root is convex along every stencil direction; first order at best, and the best $m$ grows as the grid is refined |
| `FDMALBR` | the MA-LBR scheme of Benamou-Collino-Mirebeau 2016: Selling's formula for $\det$ over the superbases of the lattice, with the stencil refined at every evaluation by lattice basis reduction (Stern-Brocot tree) from $8$ points inside and $48$ along the boundary; semi-smooth Newton from the monotone root | 2D `Box` with equal sides | Dirichlet | monotone and consistent; exact on quadratics; a root has no negative second difference in a superbase of the minimum |
| `FETwoScale` | the two-scale method of Nochetto-Ntogkas-Zhang 2019: P1 elements on a mesh of size $h$, with second differences at a coarser scale $\delta = h^{1/2}$ along frames $\theta$ apart, their ends interpolated in the mesh, and the min over frames of $a^+ b^+ - a^- - b^-$; semi-smooth Newton from a Poisson start (needs the `fem` extra) | 2D `Box`, `Disk` | Dirichlet | monotone; a root is convex along every stencil direction at the scale $\delta$, not as a P1 function |
| `FEAugmentedLagrangian` | the augmented Lagrangian method of Dean-Glowinski 2006: P1 elements with a discrete Hessian at the vertices (`MixedP1`), an auxiliary field $p$ with $\det p = f$ projected point by point, and a biharmonic linear step, factorised once; stops on $\lVert D^2_h u - p \rVert_h \le 10^{-6}$ (needs the `fem` extra) | 2D `Box`, `Disk` | Dirichlet | the projection takes positive semidefinite $p$; it stops at `max_iter` on T2, whose $u$ is not in $H^2$, and on T20 |
| `FELeastSquares` | the least-squares method of Dean-Glowinski 2006 on the same discretisation: a pseudo-time flow of $\lVert \det p - f \rVert_h^2$ split into a local implicit step at each vertex and the closest discrete Hessian, $\tau = 0.01$ (needs the `fem` extra) | 2D `Box`, `Disk` | Dirichlet | none: from a concave start it settles at a non-convex stationary point, so it starts convex |
| `SplineElement` | the spline element method of Awanou 2015: $C^0$ quintic splines in Bernstein-Bezier form on a triangulation of the box, with the subharmonicity preserving natural iteration $\Delta u^{k+1} = ((\Delta u^k)^n + n^n (f - \det D^2 u^k))^{1/n}$; its parts add $C^1$ splines and Newton's method for the vanishing moment problem (needs the `fem` extra) | 2D and 3D `Box` | Dirichlet | the iteration keeps $\Delta u^k \ge 0$, not convexity; the Galerkin form takes the Hessian cell by cell |
| `FEVanishingMoment` | the vanishing moment method of Feng-Neilan 2011: $-\varepsilon \Delta^2 u + \det D^2 u = f$ with $\Delta u = \varepsilon$ on the boundary, in Galerkin form on Argyris ($C^1$ quintic) elements, solved by Newton's method with continuation in $\varepsilon$ from $0.75$ down to $\varepsilon = h^2$ (needs the `fem` extra) | 2D `Box` | Dirichlet | none in the scheme; the paper assumes that the regularised problem has a unique convex solution, which tends to the convex solution as $\varepsilon \to 0$, and leaves open whether the discrete solutions are convex; on T2 Newton diverges at $\varepsilon = 1.25 \times 10^{-3}$ ([comparison, Finding 14](benchmarks/comparison.md)) |
| `OlikerPrussnerNewton` | the discretisation of Oliker-Prussner 1988: the area of the subdifferential of the convex envelope of the nodal values equals the mass $f(x_i) \lvert V_i \rvert$ on the node's Voronoi cell; Newton with the Jacobian of their Lemma 4.1 from a Poisson start, falling back on their runs of local solves until every node is a strict corner where Newton stops | 2D `Box`, `Disk`, `ConvexPolygon`, on a lattice of nodes or (`layout="rings"`) the paper's hexagonal rings | Dirichlet | convex by construction: the solution is a convex envelope; exact on $c \lvert x \rvert^2$ with any nodes |
| `FEC0IP` | the $C^0$ interior penalty method of Brenner-Gudi-Neilan-Sung 2011 (Brenner-Neilan 2012 in 3D): Lagrange elements of degree $2$ to $4$ in 2D, $2$ in 3D, with Nitsche's boundary terms and the jump of $\{\!\{\operatorname{cof} D^2 u_h\}\!\} \nabla u_h$ across the facets; Newton's method through the vanishing moment continuation, from a Poisson start (needs the `fem` extra) | 2D and 3D `Box`, `Disk` (as an inscribed polygon, or with `curved=True` on cells curved along the circle) | Dirichlet | none; the linearisation is elliptic only where the iterate is convex, and Newton's method does not converge on T2, T26, T26b, T23, T9 from $h = 1/8$, or T20 at $n = 361$ |
| `FDMeshfree` | the meshfree monotone scheme of Froese 2017 on a point cloud, a uniform grid inside and boundary points of order $h^{3/2}$ apart: wide-stencil second differences along $2 \lceil h^{-1/4} \rceil$ directions from one neighbour per quadrant, $\min(\det^h - F(x, \nabla^h u), \lambda_1^h) = 0$ with the upwind eikonal gradient; damped Newton from a Poisson start | 2D `Box`, `Disk`, `HalfDisk` | Dirichlet; $F(x, \nabla u)$ (`rhs_gradient`) | monotone; a root is convex along every stencil direction ($\lambda_1^h \ge 0$) |
| `FETwoScaleFiltered` | the filtered two-scale scheme of Nochetto-Ntogkas 2019: `FETwoScale`'s monotone operator $T_m$ and the accurate operator $T_a$, the min over frames of five-point second differences of the continuous P2 function on the mesh of size $2 h$, combined as $T_m + \tau F((T_a - T_m) / \tau)$ by a filter that is the identity up to $\tau = 6 e^2 h$ and $0$ beyond a band of $\sigma = 10^{-4}$; semi-smooth Newton from a Poisson start (needs the `fem` extra) | 2D `Box`, even `n` | Dirichlet | almost monotone, $\lvert T_f - T_m \rvert \le \tau$; with the nonsymmetric filter, taken where $f$ touches zero, the P1 function is convex along every stencil direction; its solutions need not be unique, and Newton can stall in the filter's band |
| `PenaltyMLP` | the penalty MLP of Nystrom-Vestberg 2023: a sigmoid MLP in the ansatz $G + D N$, trained by L-BFGS on the summed residual (needs the `neural` extra) | 2D `Box`, `Disk`, `CutQuarterDisk`, `DiskUnionSquare`, `ConvexPolygon` | Dirichlet | a penalty on negative $u_{xx}$, $u_{yy}$ at the collocation points |
| `DirichletICNN` | the input convex network of Nystrom-Vestberg 2023: a $5 \times 10$ softplus ICNN trained by dense BFGS (SciPy's) on the summed residual plus a boundary penalty (needs the `neural` extra) | `Box` in any dimension, `Disk`, `Ellipse`, `CutQuarterDisk`, `DiskUnionSquare`, `ConvexPolygon` | Dirichlet | convex by construction (non-negative hidden weights, softplus) |
| `TransportICNN` | the convex PINN of Caboussat-Peruso 2025: a $4 \times 10$ softplus ICNN fitted to $\nabla u = x$, then trained by Adam and L-BFGS on the mean residual plus a Hausdorff-type distance between $\nabla u$ of the boundary and the target's boundary (needs the `neural` extra) | `Box` in any dimension, `Disk`, `Ellipse`, onto a `Box`, `Disk` or `Ellipse` | Transport, uniform or with a target density | convex by construction |
| `DirichletKAN` | the Legendre-KAN of Hu-Jin-Li 2025: a Kolmogorov-Arnold network with degree-$6$ Legendre series of $\tanh$ of its inputs on its edges, $2 \times 8$ units, trained by Adam for $10000$ steps on the weighted mean residual plus the mean boundary misfit at the nodes of a $100 \times 100$ grid (needs the `neural` extra) | 2D `Box`; its parts in any dimension and on any domain that samples its boundary | Dirichlet | none |
| `DeepRitzSplitting` | the adaptive Deep Ritz framework of Caboussat-Leclercq-Peruso 2026: the least-squares splitting of $\det D^2 u = f$ into a projection onto $\det P = f$ at each point and a Deep Ritz training of a $4 \times 10$ softplus ICNN whose Hessian fits $P$, from a Poisson start, with the collocation points redrawn on Voronoi cells where the local loss is large (needs the `neural` extra) | 2D `Box`, `Disk`, `Ellipse`, `CutQuarterDisk`, `DiskUnionSquare`, `ConvexPolygon` | Dirichlet | convex by construction |
| `CPINN` | the C-PINN of Hu-Jin-Li 2026: a $5 \times 64$ SiLU MLP in the ansatz $G + D N$ with a transfinite lift $G$ of the data, trained by Adam on the Cordes-scaled residual of successive Newton linearisations after a Poisson warm-up (needs the `neural` extra) | 2D `Box` | Dirichlet | none; a linearisation is elliptic only where the network is convex |

Each solver is a preset, a scheme under an iteration (ADR 0004): `FDPoisson(n=64)` is `PoissonIteration(scheme=Standard9(n=64))`, `FDNewton(n=64)` is `Newton(scheme=Standard9(n=64))`, `FDMonotone(n=64)` is `Newton(scheme=Monotone17(n=64), max_iter=200)`, `FDHybrid(n=64)` is `Newton(scheme=Hybrid(n=64), start=FDMonotone(n=64), max_iter=200)`, Newton from the root of `FDMonotone`, `FDFiltered(n=64)` is `Newton(scheme=Filtered(accurate=Standard9(n=64), monotone=Monotone17(n=64)), max_iter=200)`, a scheme made of two schemes, `FDMultigrid(n=64)` is `Multigrid(scheme=StandardBox(n=64))`, `FDTransport(n=64)` is `Newton(scheme=SecondBoundary(n=64), start=Newton(scheme=SecondBoundary(n=64, interior="monotone"), max_iter=200), max_iter=200)`, `FDMixed(n=64)` is `PolicyIteration(scheme=MixedHJB(n=64))`, `FDSemiLagrangian(n=64)` is `Howard(scheme=SemiLagrangian(n=64))`, Howard's algorithm (policy iteration through full Newton steps, stopped on the step size) on the semi-Lagrangian scheme, `FDMALBR(n=64)` is `Newton(scheme=MALBR(n=64), start=FDMonotone(n=64), max_iter=200)`, Newton from the monotone root as for `FDHybrid`, `FETwoScale(n=64)` is `Newton(scheme=TwoScale(n=64), max_iter=200)`, a finite-element discretisation under the same iteration, which solves its linear systems by the scheme's own `solve_linear`, `FETwoScaleFiltered(n=64)` is `Newton(scheme=TwoScaleFiltered(monotone=TwoScale(n=64), accurate=TwoScaleAccurate(n=64)), max_iter=200)`, a scheme made of two finite-element schemes, and `FEC0IP(n=32)` is `MomentNewton(scheme=C0IP(n=32))`, the finite-element scheme under Newton's method continued in the vanishing moment parameter.
The Dean-Glowinski presets compose a finite-element discretisation and an iteration the same way: `FEAugmentedLagrangian(n=64)` is `AugmentedLagrangian(mixed=MixedP1(n=64))` and `FELeastSquares(n=64)` is `LeastSquaresSplitting(mixed=MixedP1(n=64))`.
`SplineElement(n=16)` is `SubharmonicIteration(scheme=SplineSpace(n=16, smoothness=0))`, the natural iteration on $C^0$ quintic splines; `VanishingMomentNewton(scheme=SplineSpace(n=16))` is Newton's method on $C^1$ quintics.
`FEVanishingMoment(n=64)` is `MomentContinuation(scheme=ArgyrisMoment(n=64))`, Newton's method on the Argyris elements at each $\varepsilon$ of a decreasing schedule.
`OlikerPrussnerNewton(n=64)` is `SweepNewton(scheme=OlikerPrussner(n=64), max_iter=100, sweeps=500, fallbacks=1)`, Newton that falls back on the runs of local solves of `NodalSweep`, on the unstructured nodes of the Oliker-Prussner discretisation.
`FDMeshfree(n=64)` is `Newton(scheme=Meshfree(n=64), max_iter=200)`, Newton on the meshfree scheme's point cloud.
The MA-LBR paper's own solver has no preset: `PositiveNewton(scheme=MALBR(n=64), start=ConvexExtension(scheme=MALBR(n=64)), max_iter=200)` damps Newton's step so that the operator stays positive, from a strictly convex start built from the boundary data alone.
A new scheme subclasses `Scheme` as a frozen dataclass and runs under every iteration whose extra methods it provides (`Newton.requires`, `PoissonIteration.requires`, `Multigrid.requires`, `PolicyIteration.requires`, `Howard.requires`, `MomentContinuation.requires`, `NodalSweep.requires`, `SweepNewton.requires`, `PositiveNewton.requires`), without a new solver class.
A new iteration subclasses `SchemeIteration` and writes only `initial_guess`, `step` and `converged`.
`maesolvers.SOLVERS` lists the presets by name.
[`docs/methods/standard9.md`](docs/methods/standard9.md) gives the mathematics, the source papers, the parameters and the known limits of the scheme and its two iterations, [`docs/methods/monotone17.md`](docs/methods/monotone17.md) those of the monotone scheme, [`docs/methods/hybrid.md`](docs/methods/hybrid.md) those of the hybrid scheme, [`docs/methods/filtered.md`](docs/methods/filtered.md) those of the filtered scheme, [`docs/methods/multigrid.md`](docs/methods/multigrid.md) those of the standard scheme on a box and the multigrid iteration, [`docs/methods/bfo2014.md`](docs/methods/bfo2014.md) those of the transport scheme, [`docs/methods/chen_wan_lin2018.md`](docs/methods/chen_wan_lin2018.md) those of the mixed scheme and policy iteration, [`docs/methods/feng_jensen2017.md`](docs/methods/feng_jensen2017.md) those of the semi-Lagrangian scheme and Howard's algorithm, [`docs/methods/ma_lbr.md`](docs/methods/ma_lbr.md) those of the MA-LBR scheme, [`docs/methods/two_scale.md`](docs/methods/two_scale.md) those of the two-scale method, its accurate operator and the filtered scheme, [`docs/methods/dean_glowinski.md`](docs/methods/dean_glowinski.md) those of the mixed finite-element discretisation and its two iterations, [`docs/methods/awanou_splines.md`](docs/methods/awanou_splines.md) those of the spline space and its two iterations, [`docs/methods/feng_neilan.md`](docs/methods/feng_neilan.md) those of the vanishing moment method on Argyris elements and its continuation, [`docs/methods/oliker_prussner.md`](docs/methods/oliker_prussner.md) those of the Oliker-Prussner discretisation and its three iterations, [`docs/methods/c0ip.md`](docs/methods/c0ip.md) those of the $C^0$ interior penalty method, [`docs/methods/froese_meshfree.md`](docs/methods/froese_meshfree.md) those of the meshfree monotone scheme.

A neural solver is a network, a loss, a sampler and an optimizer (ADR 0004) on one training loop, a Lightning `Trainer` in float64 (ADR 0008): `PenaltyMLP()` is `NeuralSolver(network=HardDirichlet(network=MLP()), loss=PenaltyLoss(), sampler=UniformSampler(), optimizer=LBFGS(), max_steps=5000)`.
A new part subclasses `Network`, `Loss`, `Sampler` or `Optimizer` from `maesolvers.neural` as a frozen dataclass; `docs/guide.md` writes one of each.
The `seed` fixes the collocation points and the initial network, and `evaluate` measures the trained network on the shared evaluation grid.
`DirichletICNN()` swaps the network for `ICNN()`, convex in its input by construction, the loss for `PenaltyLoss(convexity_weight=0, boundary_weight=100, equation_at_boundary=True)` and the optimizer for `BFGS()`, with `max_steps=10_000`.
`TransportICNN()`, for transport problems, is `NeuralSolver(network=IdentityStart(network=ICNN(depth=4)), loss=HausdorffLoss(), sampler=TransportSampler(), optimizer=Switch(first=Adam(), then=LBFGS(), after=200), max_steps=2000, tol=1e-7)`.
It and `FDTransport` are the presets that solve a transport problem with a target density, `Transport(target, density=g)`: `HausdorffLoss`, and `SecondBoundary` with `Newton`, declare that equation form, and every other preset refuses it (ADR 0009).
`PenaltyMLP`, `DirichletICNN` and `FDNewton` solve a right-hand side in $u$ and $\nabla u$, `Problem(name, domain, RHS(F, depends={"gradient"}), boundary)`: `PenaltyLoss`, `Standard9` and `Newton` declare the forms `rhs_u` and `rhs_gradient`; `FDMeshfree` solves one in $\nabla u$ alone, as `Meshfree` declares `rhs_gradient` only, such as T60; and every other preset refuses them (ADR 0009, `docs/guide.md`); `DirichletICNN`'s default start can fail there where $f(x)$ trains (Findings 3 and 4 of `benchmarks/equation_forms_rhs.md`).
`ICNN(alpha=0.25)` adds $0.25 \lvert x \rvert^2 / 2$ to the input convex network.
`DirichletKAN()` is `NeuralSolver(network=LegendreKAN(), loss=PINNLoss(equation_weight=1e-5), sampler=GridSampler(points_per_side=100), optimizer=Adam(lr=0.01), max_steps=10_000, tol=1e-12)`, a fixed number of Adam steps.
`DeepRitzSplitting()` is a `SplittingSolver`, a `NeuralSolver` that trains in stages, with three more parts: `SplittingSolver(network=ICNN(depth=4), loss=RitzLoss(), sampler=UniformSampler(boundary_points=300), optimizer=LBFGS(history_size=25), projection=MongeAmpereProjection(), start=PoissonRitzLoss(), resampler=VoronoiResampler(), pretrain=Adam(), tol=1e-7)`, $25$ splitting iterations whose trainings fall from $192$ epochs to $110$, $3500$ epochs with the start's, as the paper's figures show.
`CPINN()` is `NeuralSolver(network=TransfiniteDirichlet(network=MLP(width=64, activation="silu", init="xavier")), loss=CordesLoss(), sampler=UniformSampler(interior_points=10_000, boundary_points=0), optimizer=Adam(lr=3e-4), max_steps=40_000, tol=1e-14)`; its loss freezes each Newton linearisation for $1000$ steps through `Loss.prepare`, which the training loop calls at the start of every step.
[`docs/methods/penalty_mlp.md`](docs/methods/penalty_mlp.md), [`docs/methods/icnn.md`](docs/methods/icnn.md) and [`docs/methods/kan.md`](docs/methods/kan.md) describe the methods, the second both input convex networks, [`docs/methods/deep_ritz_splitting.md`](docs/methods/deep_ritz_splitting.md) the splitting, and [`docs/methods/c_pinn.md`](docs/methods/c_pinn.md) the C-PINN.

## Comparison

The comparison table runs every preset of `SOLVERS` with its defaults on the shared test set, measured by `evaluate` (ADR 0007); it carries no published numbers, which belong to the reproduction tables below.
The max error is the one that ranks methods; the non-convex fraction is the share of points with a negative smallest Hessian eigenvalue (the interior nodes for a classical preset, the shared grid for a neural one).
For `FDSemiLagrangian` and `FETwoScale` that Hessian is a least-squares fit to their second differences, which can be indefinite where the solution is convex along every stencil direction, so their non-convex cells measure the fit ([`benchmarks/comparison.md`](benchmarks/comparison.md), Finding 3); JC kept the fit, and the method page records the measured Hessian of the maximising frame as a known limit (#73, [`docs/methods/feng_jensen2017.md`](docs/methods/feng_jensen2017.md)).
`SplineElement` runs T9 at $n = 2$, whose mesh has a single interior vertex, so its max error at the primary points (the mesh vertices), $9.98 \times 10^{-6}$, is the error at that vertex alone; on the shared grid it is $1.72 \times 10^{-4}$ (`max_grid` in `comparison.csv`).
[`benchmarks/comparison.md`](benchmarks/comparison.md) states how the runs were made and what the table shows; `benchmarks/run_comparison.py` writes [`benchmarks/comparison.csv`](benchmarks/comparison.csv) on a100server, one row per run, and `just comparison-table` writes the tables below from it (a test checks that they are current).
Both go through `compare` and `Comparison` (`maesolvers.comparison`), which make the same tables for solvers of your own beside the presets, also as `maesolvers compare` on the command line ([guide](docs/guide.md#compare-your-method-with-the-shipped-ones)).

<!-- comparison table: written by benchmarks/comparison.py, do not edit -->
**Max error at the primary points**

| Problem | `FDNewton` | `FDPoisson` | `FDMonotone` | `FDHybrid` | `FDFiltered` | `FDMixed` | `FDMultigrid` | `FDTransport` | `FDSemiLagrangian` | `FDMALBR` | `FETwoScale` | `FEAugmentedLagrangian` | `FELeastSquares` | `SplineElement` | `FEVanishingMoment` | `OlikerPrussnerNewton` | `FEC0IP` | `FDMeshfree` | `FETwoScaleFiltered` | `PenaltyMLP` | `DirichletICNN` | `TransportICNN` | `DirichletKAN` | `DeepRitzSplitting` | `CPINN` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | $5.28 \times 10^{-7}$ ($361$) | $5.28 \times 10^{-7}$ ($361$) | $4.40 \times 10^{-4}$ ($361$) | $1.57 \times 10^{-6}$ ($361$) | $9.68 \times 10^{-5}$ ($361$) \* | $7.01 \times 10^{-7}$ ($361$) | $6.81 \times 10^{-7}$ ($361$) | Transport only | $3.89 \times 10^{-3}$ ($361$) | $7.01 \times 10^{-7}$ ($361$) | $5.49 \times 10^{-4}$ ($361$) | $3.74 \times 10^{-7}$ ($361$) | $2.70 \times 10^{-6}$ ($361$) | $1.40 \times 10^{-9}$ ($16$) | $2.16 \times 10^{-4}$ ($111$) | $6.94 \times 10^{-7}$ ($361$) | $9.96 \times 10^{-8}$ ($361$) | $5.72 \times 10^{-4}$ ($361$) | $9.74 \times 10^{-5}$ ($360$) \* | $7.06 \times 10^{-3}$ $[4.57 \times 10^{-3}, 1.66 \times 10^{-2}]$, $9/10$ | $5.14 \times 10^{-5}$ $[2.02 \times 10^{-5}, 1.93 \times 10^{-4}]$, $10/10$ | Transport only | $9.31 \times 10^{-3}$ $[5.97 \times 10^{-3}, 4.68 \times 10^{-2}]$, $9/10$ | $4.02 \times 10^{-3}$ $[1.21 \times 10^{-3}, 8.62 \times 10^{-3}]$, $10/10$ | $1.66 \times 10^{-6}$ $[1.02 \times 10^{-6}, 4.85 \times 10^{-5}]$, $10/10$ |
| T2 | $2.22 \times 10^{-2}$ ($361$) | $5.41 \times 10^{-3}$ ($361$) | $3.26 \times 10^{-4}$ ($361$) | $4.18 \times 10^{-5}$ ($361$) | $1.34 \times 10^{-4}$ ($361$) \* | $2.13 \times 10^{-4}$ ($361$) | $5.41 \times 10^{-3}$ ($361$) | Transport only | $2.25 \times 10^{-3}$ ($361$) | $4.01 \times 10^{-6}$ ($361$) | $2.84 \times 10^{-3}$ ($361$) | $8.64 \times 10^{-3}$ ($361$) \* | $7.78 \times 10^{-3}$ ($361$) | $4.22 \times 10^{-2}$ ($16$) | $1.33 \times 10^{2}$ ($111$) \* | $6.33 \times 10^{-3}$ ($361$) \* | $1.08 \times 10^{1}$ ($361$) \* | $1.09 \times 10^{-3}$ ($361$) | $2.84 \times 10^{-3}$ ($360$) | $1.21 \times 10^{-1}$ $[7.46 \times 10^{-2}, 1.88 \times 10^{-1}]$, $0/10$ | $8.31 \times 10^{-1}$ $[5.64 \times 10^{-2}, 1.20 \times 10^{3}]$, $0/10$ | Transport only | $1.04 \times 10^{-1}$ $[3.22 \times 10^{-2}, 1.73 \times 10^{-1}]$, $0/10$ | $9.30 \times 10^{-2}$ $[3.19 \times 10^{-2}, 1.68 \times 10^{-1}]$, $0/10$ | $1.99 \times 10^{-1}$ $[1.11 \times 10^{-1}, 9.05 \times 10^{-1}]$, $0/10$ |
| T20 | $5.48 \times 10^{-5}$ ($361$) | $1.59 \times 10^{-5}$ ($361$) | $6.60 \times 10^{-4}$ ($361$) | $2.97 \times 10^{-5}$ ($361$) | $4.48 \times 10^{-5}$ ($361$) \* | $1.08 \times 10^{-4}$ ($361$) | $1.69 \times 10^{-5}$ ($361$) \* | Transport only | $1.06 \times 10^{-3}$ ($361$) | $4.19 \times 10^{-6}$ ($361$) \* | $3.66 \times 10^{-4}$ ($361$) | $1.09 \times 10^{-2}$ ($361$) \* | $5.78 \times 10^{-3}$ ($361$) \* | $1.11 \times 10^{-4}$ ($16$) | $1.50 \times 10^{-3}$ ($111$) | $1.18 \times 10^{-6}$ ($361$) | $1.22 \times 10^{-2}$ ($361$) \* | $4.37 \times 10^{-4}$ ($361$) | $1.58 \times 10^{-4}$ ($360$) | $4.34 \times 10^{-3}$ $[3.65 \times 10^{-3}, 7.93 \times 10^{-3}]$, $0/10$ | $1.35 \times 10^{-2}$ $[4.25 \times 10^{-3}, 2.45 \times 10^{-2}]$, $0/10$ | Transport only | $4.17 \times 10^{-2}$ $[2.86 \times 10^{-2}, 7.02 \times 10^{-2}]$, $0/10$ | $9.32 \times 10^{-3}$ $[4.45 \times 10^{-3}, 1.79 \times 10^{-2}]$, $0/10$ | $9.33 \times 10^{-5}$ $[6.42 \times 10^{-5}, 3.45 \times 10^{-4}]$, $10/10$ |
| T8 | $3.26 \times 10^{-13}$ ($361$) | $1.55 \times 10^{-12}$ ($361$) | not on a Disk | not on a Disk | not on a Disk | not on a Disk | not on a Disk | Transport only | $9.02 \times 10^{-6}$ ($361$) | not on a Disk | $6.31 \times 10^{-4}$ ($361$) | $3.50 \times 10^{-6}$ ($361$) | $3.01 \times 10^{-6}$ ($361$) | not on a Disk | not on a Disk | $2.22 \times 10^{-16}$ ($361$) | $1.86 \times 10^{-6}$ ($361$) | $1.70 \times 10^{-9}$ ($361$) | not on a Disk | $5.04 \times 10^{-3}$ $[3.90 \times 10^{-3}, 8.96 \times 10^{-3}]$, $5/10$ | $6.61 \times 10^{-6}$ $[2.88 \times 10^{-6}, 1.22 \times 10^{-5}]$, $10/10$ | Transport only | not on a Disk | $5.34 \times 10^{-4}$ $[3.22 \times 10^{-4}, 9.32 \times 10^{-4}]$, $10/10$ | not on a Disk |
| T12 | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | $5.38 \times 10^{-3}$ ($361$) \* | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | $1.72 \times 10^{-3}$ $[1.33 \times 10^{-3}, 4.14 \times 10^{-3}]$, $10/10$ | Dirichlet only | Dirichlet only | Dirichlet only |
| T9 | 2D only | 2D only | $1.25 \times 10^{-2}$ ($31$) | 2D only | 2D only | 2D only | $9.09 \times 10^{-7}$ ($361$) | Transport only | 2D only | 2D only | 2D only | 2D only | 2D only | $9.98 \times 10^{-6}$ ($2$) | 2D only | 2D only | $1.28 \times 10^{1}$ ($16$) \* | 2D only | 2D only | 2D only | $1.22 \times 10^{-2}$ $[4.14 \times 10^{-3}, 1.04 \times 10^{3}]$, $7/10$ | Transport only | 2D only | 2D only | 2D only |
| T10 | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D only | 2D/3D only | Transport only | 2D only | 2D only | 2D only | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D only | $9.09 \times 10^{2}$ $[2.99 \times 10^{0}, 4.46 \times 10^{4}]$, $0/10$ | Transport only | 2D only | 2D only | 2D only |

**Non-convex fraction**

| Problem | `FDNewton` | `FDPoisson` | `FDMonotone` | `FDHybrid` | `FDFiltered` | `FDMixed` | `FDMultigrid` | `FDTransport` | `FDSemiLagrangian` | `FDMALBR` | `FETwoScale` | `FEAugmentedLagrangian` | `FELeastSquares` | `SplineElement` | `FEVanishingMoment` | `OlikerPrussnerNewton` | `FEC0IP` | `FDMeshfree` | `FETwoScaleFiltered` | `PenaltyMLP` | `DirichletICNN` | `TransportICNN` | `DirichletKAN` | `DeepRitzSplitting` | `CPINN` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | $0$ | $0$ | $0$ | $0$ | $0$ \* | $0$ | $0$ | Transport only | $0$ | $0$ | $0$ | $0$ | $0$ | $0$ | $0$ | n/a | $0$ | n/a | $0.0109$% \* | $0.00124$% | $0$ | Transport only | $0.0483$% | $0$ | $0$ |
| T2 | $1.09$% | $0$ | $0.00772$% | $0.00772$% | $0.00772$% \* | $0.0139$% | $0$ | Transport only | $0.0293$% | $0.00772$% | $0.0671$% | $0.00231$% \* | $0.00309$% | $1.33$% | $83.2$% \* | n/a \* | $87.5$% \* | n/a | $1.13$% | $7.39$% | $0$ | Transport only | $11.7$% | $0$ | $63.9$% |
| T20 | $9.79$% | $3.38$% | $4.83$% | $3.5$% | $8.46$% \* | $10.9$% | $5.71$% \* | Transport only | $8.77$% | $9$% \* | $5.08$% | $0$ \* | $0$ \* | $5.33$% | $0.0331$% | n/a | $21.1$% \* | n/a | $9.15$% | $2.52$% | $0$ | Transport only | $39.6$% | $0$ | $8.81$% |
| T8 | $0$ | $0$ | not on a Disk | not on a Disk | not on a Disk | not on a Disk | not on a Disk | Transport only | $0.0205$% | not on a Disk | $0$ | $0$ | $0$ | not on a Disk | not on a Disk | n/a | $0$ | n/a | not on a Disk | $0$ | $0$ | Transport only | not on a Disk | $0$ | not on a Disk |
| T12 | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | $0$ \* | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | $0$ | Dirichlet only | Dirichlet only | Dirichlet only |
| T9 | 2D only | 2D only | $0$ | 2D only | 2D only | 2D only | $0$ | Transport only | 2D only | 2D only | 2D only | 2D only | 2D only | $0$ | 2D only | 2D only | $97.9$% \* | 2D only | 2D only | 2D only | $0$ | Transport only | 2D only | 2D only | 2D only |
| T10 | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D only | 2D/3D only | Transport only | 2D only | 2D only | 2D only | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D only | $0$ | Transport only | 2D only | 2D only | 2D only |

**Time in seconds**

| Problem | `FDNewton` | `FDPoisson` | `FDMonotone` | `FDHybrid` | `FDFiltered` | `FDMixed` | `FDMultigrid` | `FDTransport` | `FDSemiLagrangian` | `FDMALBR` | `FETwoScale` | `FEAugmentedLagrangian` | `FELeastSquares` | `SplineElement` | `FEVanishingMoment` | `OlikerPrussnerNewton` | `FEC0IP` | `FDMeshfree` | `FETwoScaleFiltered` | `PenaltyMLP` | `DirichletICNN` | `TransportICNN` | `DirichletKAN` | `DeepRitzSplitting` | `CPINN` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | $6.96$ | $2.48$ | $52.3$ | $62.3$ | $30.9$ \* | $11.2$ | $0.765$ | Transport only | $20.1$ | $548$ | $175$ | $438$ | $731$ | $0.554$ | $4413$ | $342$ | $14757$ | $2074$ | $787$ \* | $358$ | $881$ | Transport only | $18548$ | $1861$ | $7201$ |
| T2 | $35.2$ | $4.77$ | $122$ | $129$ | $39.9$ \* | $78.6$ | $3.64$ | Transport only | $24.7$ | $1141$ | $280$ | $2838$ \* | $1517$ | $2.03$ | $4796$ \* | $3503$ \* | $22573$ \* | $2645$ | $328$ | $375$ | $490$ | Transport only | $18584$ | $1541$ | $7235$ |
| T20 | $62.9$ | $32.6$ | $110$ | $200$ | $123$ \* | $258$ | $18.8$ \* | Transport only | $31.4$ | $3598$ \* | $183$ | $2652$ \* | $2456$ \* | $4.77$ | $4603$ | $1032$ | $13630$ \* | $3157$ | $172$ | $370$ | $854$ | Transport only | $18869$ | $1321$ | $7168$ |
| T8 | $2.45$ | $3.31$ | not on a Disk | not on a Disk | not on a Disk | not on a Disk | not on a Disk | Transport only | $17$ | not on a Disk | $103$ | $119$ | $598$ | not on a Disk | not on a Disk | $43.7$ | $7975$ | $49.9$ | not on a Disk | $345$ | $750$ | Transport only | not on a Disk | $1154$ | not on a Disk |
| T12 | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | $310$ \* | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | Dirichlet only | $171$ | Dirichlet only | Dirichlet only | Dirichlet only |
| T9 | 2D only | 2D only | $47.3$ | 2D only | 2D only | 2D only | $163$ | Transport only | 2D only | 2D only | 2D only | 2D only | 2D only | $2.13$ | 2D only | 2D only | $8425$ \* | 2D only | 2D only | 2D only | $1186$ | Transport only | 2D only | 2D only | 2D only |
| T10 | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D only | 2D/3D only | Transport only | 2D only | 2D only | 2D only | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D/3D only | 2D only | 2D only | 2D only | $146$ | Transport only | 2D only | 2D only | 2D only |

A classical cell is one run on the grid $n$ in parentheses, the largest $N$ of the papers, with $h = 1/n$ on T1, T2, T20 and T9, $h = 2/n$ on T8 and T12 (ADR 0001), and its error at its own nodes; `\*` marks a run whose iteration stopped before its tolerance.
A neural cell is over seeds $0$ to $9$: the median, the $5$% to $95$% band and the number of seeds whose max error on the shared evaluation grid is below $1$% of the exact solution's oscillation $\max u - \min u$ there; a failed seed counts as an infinite error (ADR 0007).
The non-convex fraction and the time of a neural cell are medians over the seeds that did not fail.
Every run took $1$ CPU thread and ran on the device `cpu`, except those of `CPINN`, which ran on the device `cuda` (NVIDIA A100-SXM4-40GB), $10$ runs at a time on one GPU; CPU: Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz.
The times of `CPINN` are times on a GPU, not comparable with those of the presets on the CPU.
The runs come from $15$ commits: a time is that of the row's own run, at the commit `comparison.csv` records for it, so times compare only roughly across presets.
A cell with a reason marks a solver that does not support the problem: `Transport only` on T1, T2, T20, T8, T9 and T10; `not on a Disk` on T8; `Dirichlet only` on T12; `2D only` on T9 and T10; `2D/3D only` on T10.
<!-- comparison table end -->

## Reproduction

A reproduction is judged against the source paper's own table, on the paper's own test problem, and its verdict is one of the five levels of ADR 0002: exact (the printed digits at every printed $N$), order of magnitude (ours / published in $[1/2, 2]$ at every printed $N$, and convergence orders within $0.2$), statistical (neural methods: the published number lies inside our $5$% to $95$% band over $10$ seeds), figure only (the paper prints only a figure), or mismatch, recorded as a finding (`docs/adr/0002-reproduction-levels.md`).
`benchmarks/sources.md` transcribes the published tables with their conventions; `benchmarks/standard_fd.md` compares them with ours.

| Problem | $N$ | Published | FDPoisson | FDNewton |
|---|---|---|---|---|
| T1 | $31$ | $7.14 \times 10^{-5}$ | $7.144 \times 10^{-5}$ | $7.144 \times 10^{-5}$ |
| T1 | $361$ | $0.05 \times 10^{-5}$ |  | $5.276 \times 10^{-7}$ |
| T2 | $31$ | $17.15 \times 10^{-3}$ | $17.15 \times 10^{-3}$ | $17.45 \times 10^{-3}$ |
| T2 | $361$ | $5.41 \times 10^{-3}$ | $5.409 \times 10^{-3}$ | $22.25 \times 10^{-3}$ |
| T7 | $21$ | $0.2892$ | $0.2892$ | $0.2892$ |
| T7 | $141$ | $0.2621$ | $0.2621$ | $0.3245$ |

For T1 and T2 the values are max errors at the nodes (Froese-Oberman 2011, Table 3), with $N$ cells per side.
For T7 they are `u_min`, the value at the origin (Benamou-Froese-Oberman 2010, Table 7), with $N$ nodes per side, so $n = N - 1$ cells.

Three things came out of this first comparison.
The papers' grid convention is $h = 1/N$, except in the 2010 paper's own Table 7, where $N$ counts nodes; the 2010 paper states it as $h = L/N$ (Section 3.3), and the two 2011 papers do not state it.
Newton on the standard scheme converges in the residual on T2 but to a non-convex discrete solution near the corner, so the literature's "standard scheme" numbers are the fixed point of the Poisson or Gauss-Seidel iteration, not of Newton.
On T7 Newton does the same from $N = 41$ on, while the Poisson iteration matches the 2010 table at every printed `N`.

The monotone wide-stencil scheme (`FDMonotone`) matches the $9$-, $17$- and $33$-point columns of Froese-Oberman 2011 (SIAM J. Numer. Anal.), Table 3, on T2 at every printed $N$ and on T1 from $N = 127$ on; at coarse grids, on T20 and on the cone T21 the published errors differ from ours, and [`benchmarks/monotone17.md`](benchmarks/monotone17.md) records why as findings.
In 3D its $19$-point stencil (`FDMonotone(stencil=19)`) reaches, with $h = 1/N$, the order-of-magnitude level of the same paper's Table 4 on T9 and the $C^1$ example and a mismatch on T22, both non-smooth levels decided by the coarsest grid $N = 7$ alone (without it the $C^1$ example is a mismatch and T22 order of magnitude); T9 matches the printed digits at $N = 21$ and $31$ (and at $N = 11$, $15$ and $21$ with $h = \frac{1}{N - 1}$), and on the $C^1$ example the paper's errors stay below ours ([`benchmarks/monotone19.md`](benchmarks/monotone19.md)).

The hybrid scheme (`FDHybrid`) matches the column "Hybrid" of Froese-Oberman 2011 (J. Comput. Phys.), Table 3, on T2 from $N = 127$ on, and at every printed $N$ with $h = 1/(N - 1)$; it needs a convex start, which `FDHybrid` takes from the monotone scheme, since Newton from the Poisson start reaches a non-convex root on T2.
On T1 and T20 the published errors are above ours, and [`benchmarks/hybrid.md`](benchmarks/hybrid.md) records the findings.

The filtered scheme (`FDFiltered`) matches Froese-Oberman 2013, Table 4.2, on its centred smooth example at every printed $N$, with $N$ nodes per side; on T2 the preset's damped Newton stalls, while the paper's undamped Newton step on the same scheme makes the $9$-point column of its Table 4.1 exact; the $17$- and $33$-point columns and Table 4.2's filtered column are a mismatch, because neither iteration converges there from $N = 127$; on T20 `FDFiltered` reaches a non-convex root of the standard scheme, so T20 and the cone are a mismatch ([`benchmarks/filtered.md`](benchmarks/filtered.md)).

The multigrid method of Liu-Froese-Oberman-Xiao 2017 (`FDMultigrid`) reaches the order-of-magnitude level on its 2D Tables 1 and 2 (T1, T3, T2, $N = 128$ to $8192$, within $8$ percent at every $N$, with the paper's iteration counts on T2) and on its 3D Tables 3, 5 and 6 (T9, T46, T28, $N = 8$ to $128$); Table 7 (T22) is a mismatch: the published value at $N = 32$ is four times ours and four times the paper's own Gauss-Seidel column.
The stand-alone Gauss-Seidel columns of the 3D tables match to the printed digits and to the sweep, so the scheme and the root selection are the paper's; on T9 and T46 one published FMG cycle lands below the discrete solution's error, ours above it, and the FMG interpolation, which the paper leaves open, explains about half of that gap ([`benchmarks/multigrid.md`](benchmarks/multigrid.md)).
These columns stop by the paper's relative residual; `FDMultigrid` stops on a residual bound that does not depend on the grid, which takes $1$ to $14$ cycles there where it converges, and runs its $50$ cycles unconverged on T22 at $N = 128$ (Finding 5 there).

The transport scheme of Benamou-Froese-Oberman 2014 (`FDTransport`) matches the max column of their Table 1 (T16) at every printed $N$ once $N$ counts nodes per side, and its $L^2$ column to within $3$%; on the ellipse and the half-disks of their Tables 2 and 3, embedded in a square with zero density around them, Newton on the filtered scheme stalls from $N = 64$ or $128$ on and the error stops falling, a mismatch that [`benchmarks/bfo2014.md`](benchmarks/bfo2014.md) records with its findings.
With a target density, between the Gaussian densities of their Table 4, the distance between the forward map and the inverse of the inverse map is within $2.5$% of the published one at every $N$ (order of magnitude), from the preset's monotone start; from the paper's Poisson start Newton on the filtered scheme stalls.

The monotone mixed scheme of Chen-Wan-Lin 2018 (`FDMixed`) matches its Table 1 (T1 on $[-1, 1]^2$) to every printed digit at every $N$, with $h = 1/N$ and with the wide stencil searched only where no $7$-point stationary point lies in its region, the rule the tables follow (Finding 2).
Table 2 (T2) is a mismatch: it agrees to every printed digit up to $N = 128$, but from $N = 256$ on policy iteration from the paper's start reaches a second root of the scheme, $10$ to $65$ times less accurate (Finding 5).
T20c is at the order-of-magnitude level; Table 5 is a mismatch, since the default rule gives $u_h(0, 0)$ within $10^{-4}$ at four of the five $N$ but cycles at $N = 256$, where `wide_search="everywhere"` converges to the published value (Finding 6); the cone of Table 4 is a mismatch with the Dirac mass $\pi / h^2$, and comes within $19$% only with a mass fitted to the exact solution ([`benchmarks/chen_wan_lin2018.md`](benchmarks/chen_wan_lin2018.md), Finding 3).

The semi-Lagrangian scheme (`FDSemiLagrangian`) reaches the figure-only level on T39 against Figure 6 of Feng-Jensen 2017, a table under a figure caption, in two of its three norms: over the same stencil factors, its best max error at each of eight levels is $0.62$ to $1.02$ times the paper's (rate $h^{0.92}$ against $h^{1.02}$) and its best $H^1$ error $1.31$ to $1.60$ times ($h^{0.95}$ against $h^{0.98}$); its $L^2$ error is $3.8$ to $6.0$ times the paper's at the same best $m$, a mismatch; it runs on grid nodes, not the paper's unstructured grid.
On T40 it is a mismatch in the better direction: the kink $x_1 = 0$ follows the grid columns, so the interpolant of the exact solution solves the scheme and the error is at the rounding level; turned off the grid, the kink gives errors of the paper's size, and an $H^1$ error that falls like the paper's, $h^{0.32}$ against $h^{0.33}$ ([`benchmarks/feng_jensen2017.md`](benchmarks/feng_jensen2017.md)).

The MA-LBR scheme of Benamou-Collino-Mirebeau 2016 (`FDMALBR`) reaches the figure-only level against the paper's Figures 7 and 8, which print no table: on the quadratic T23 its error is at the rounding level, $4.7 \times 10^{-16}$ to $1.6 \times 10^{-15}$, and on the smoothed cone T24 and on T2, in both norms, it lies within $3$% of the curves from $n = 15$ on when the paper's $n \times n$ grid is read as $n \times n$ interior nodes, $h = 1/(n + 1)$ (Finding 1); the levels are judged on $n$ cells per side, $h = 1/n$, where they hold at every $n$.
The flat test, as printed, is a mismatch, $2.0$ to $3.3$ times the curve on $n$ cells: the printed solution is twice Froese-Oberman's T20, and with T20's $\tfrac12$ the errors are $1.02$ to $1.27$ times the curve from $n = 20$ on (Finding 3).
From `Newton`'s Poisson start the stencil refinement runs deep on non-convex iterates and Newton stalls on T24 at $n = 200$, so `FDMALBR` starts from the monotone root ([`benchmarks/ma_lbr.md`](benchmarks/ma_lbr.md), Finding 2).
The paper's own solver, `PositiveNewton` from `ConvexExtension`, reaches the same roots in more steps than the paper's Figure 8 on T24 ($8$ to $23$ against $7$ to $13$), and runs out of its $200$ steps on $20$ of the $44$ grids of the flat test and on T20 at $n = 361$; from the same convex start `Newton`'s halving converges on T20, where `FDMALBR` stalls (Findings 6 to 8).

The two-scale method of Nochetto-Ntogkas-Zhang 2019 (`FETwoScale`) is at the order-of-magnitude level on the three examples of their Tables 1 and 2: ratios $0.98$ to $1.30$ on the smooth T1, $0.98$ to $1.01$ on T20 with its discontinuous Hessian, and $1.35$ to $1.70$ on the singular T2.
On T20 all four max errors at the vertices round to the printed ones with the coarse scale read off the paper's Figure 2, $\delta = 6.45 h$ at $h = 2^{-7}$, but moving that constant by $0.15$%, well inside the spread of the measurement, moves one of them off the printed digits; so T20 is at the order-of-magnitude level, exact at the $\delta$ read off Figure 2 and a mismatch at the $\delta / h \approx 7$ the paper's text states (Finding 2).
Against the same operator in the tables of Nochetto-Ntogkas 2019 (SIAM J. Sci. Comput.), which add $h = 2^{-9}$, T20 and T2 stay at the order-of-magnitude level, and T1 is a mismatch: the paper's error saturates at $2^{-9}$, ours keeps falling at order $1$ (Finding 6).
The paper's literal scales, $\delta = h^\alpha$ and $\theta = h^\beta$, contradict its own number of points $P$ and Figure 2 (Finding 5), and $P$ counts $4$ fewer points than Figure 2 draws ([`benchmarks/two_scale.md`](benchmarks/two_scale.md), Finding 1).
Against the other columns of the SISC paper, its accurate operator $T_{\varepsilon,a}$ is at the order-of-magnitude level on T20 in Table 1 (bottom), ratios $0.91$ to $1.00$, and on T2 in Table 4, ratios $1.92$ to $1.98$ in $L^\infty$, $1.2$% inside the band at $h = 2^{-8}$ ($1.66$ to $1.74$ at the vertices), and a mismatch on T1, where ours keeps an order near $4/3$ (Table 1, top), and on the first order of Table 3, from T20's $h = 2^{-5}$, a row whose constants the paper does not print (Finding 10).
The filtered scheme, `FETwoScaleFiltered`, is a mismatch on all three: on T1 it is $2.6$ to $6.0$ times the paper's error from every start we tried, with a larger active set in the boundary layer of $T_{\varepsilon,m}$, and its solutions are not unique (Findings 7 and 8); on T20 only its first order, from $h = 2^{-5}$, misses, with ratios $0.92$ to $0.99$ from $2^{-6}$ on (Finding 10); on T2 it is no better than $T_{\varepsilon,m}$ (Finding 11) ([`benchmarks/two_scale.md`](benchmarks/two_scale.md), last section).
The mixed finite elements of Dean-Glowinski 2006 (`FEAugmentedLagrangian`, `FELeastSquares`) reach the exact level on the paper's Tables 1 and 3 and the order-of-magnitude level on Tables 2, 4, 5, 7 and 8: the augmented Lagrangian matches Tables 1 (T1) and 3 (the sphere with $R = \sqrt 2 + 0.1$) to every printed digit at every $h$, Table 2 (T32) to $1$% and Table 4 (T3) but for one last digit, and the least squares matches Tables 5, 7 and 8 (T1, T3, T33) within $0.2$% in most errors; Table 6 (T32) is a mismatch at small $\tau$ ([`benchmarks/dean_glowinski.md`](benchmarks/dean_glowinski.md), Finding 5).
On the fourth test, T7 mapped to the unit square, the norms the text prints are a mismatch, and the value at the centre is at the figure-only level, within $0.6$% of the peaks of the paper's Figs. 11 and 12 after any of $1000$ to $10000$ steps with their unlabelled curves paired with $h$ by order, and within $1.9$% under any pairing (Finding 6).
The paper's least-squares errors are those of non-convex stationary points reached from its start, $-\Delta_h u = \sqrt f$; from the convex start the same splitting is $50$ to $400$ times more accurate, so both presets start convex (Finding 3).

The spline element method of Awanou 2015 (`SplineElement` and its parts) is a mismatch overall against the paper's Tables 1 to 7 ([`benchmarks/awanou_splines.md`](benchmarks/awanou_splines.md)).
On T1 its $C^0$ quintic tables fit the diagonal of positive slope, not the printed negative one (Finding 1): Table 1 at the order-of-magnitude level, $0.78$ to $0.96$ times the printed errors, and Table 2, the preset's configuration, $1.00$ to $1.37$ times, its first $L^2$ order $0.40$ from the printed one.
On T2 the vanishing moment method with $\varepsilon = 10^{-2}$ is within $3$% of the printed $L^2$ errors from $h = 1/4$ on (positive diagonal), while Newton's method fails one grid before the paper's and the BFO iteration converges to $0.11$ to $0.27$ times the printed $L^2$ errors.
The 3D Tables 5 to 7 on T35 agree within $0.59$ to $1.10$ times only when the boundary interpolant is imposed with the $C^1$ conditions in the least-squares sense, as the paper's augmented Lagrangian iteration does (`boundary="interpolant"`, Finding 3).

The vanishing moment method of Feng-Neilan 2011 (`FEVanishingMoment`) matches Test 1a of their Table 1 (T1 at $h = 0.009$) to every printed digit at every $\varepsilon > 0$, in $L^2$, $H^1$ and $H^2$; Test 1b (T25), whose $H^1$ error is $1.03$ to $1.17$ times the paper's, and Table 3, from its second row on, are at the order-of-magnitude level.
Where the discretisation error is all there is, it is a mismatch: on the manufactured Tests 2a and 2b of Table 2 the paper's errors are $150$ to $5900$ times ours, and at $\varepsilon = 0$ Newton does not converge from the paper's last level at $h = 0.009$, while from the projection of the exact solution, or on T1 after three more levels down to $\varepsilon = 10^{-6}$, it reaches $3.05 \times 10^{-13}$ on T1, against the paper's $3.66 \times 10^{-9}$ ([`benchmarks/feng_neilan.md`](benchmarks/feng_neilan.md), Findings 3 and 4).
The Oliker-Prussner discretisation (`OlikerPrussner`, on the paper's hexagonal nodes) reaches the order-of-magnitude level on Table 1 of Oliker-Prussner 1988 (T34 and T34b on $13$ and $25$ nodes): ours are $0.84$ to $1.21$ times every printed value, and the error falls by the paper's factor per run to three digits, once the masses are read as those of the exact nodal values, which the paper does not print (Finding 2).
On Table 2 the runs to convergence agree to the printed digits on Examples 3 and 4 ($82$ and $68$); the runs before Newton, the Newton steps and the errors there are a mismatch under the default neighbours, since they depend on rules the paper does not print, and the change of the last run before Newton on Examples 1 and 2 is $2.6$ times the paper's ([`benchmarks/oliker_prussner.md`](benchmarks/oliker_prussner.md), Findings 3 to 5).
The $C^0$ interior penalty method of Brenner-Gudi-Neilan-Sung 2011 and Brenner-Neilan 2012 (`FEC0IP`) reaches the order-of-magnitude level on the 2D paper's Table 3 (T3) in the $L^2$ and $H^2$ errors; its $H^1$ error is a mismatch, $2.14$ times the paper's at $h = 1/128$, the finest $h$.
On the 2D Tables 1 and 2 (T26, T26b) and on the 3D Table 1 (T9) from $h = 1/8$, Newton's method does not converge from either start at the papers' penalty, a mismatch, on T26b on the inscribed polygon and on curved cells alike; started from the interpolant of the exact solution it converges on T26 at $k = 3$ and $4$, and at $k = 2$ with $\sigma = 1000$ from $h = 1/16$ on, where its $L^2$ errors are $0.61$ to $1.90$ times the paper's but its $L^2$ order over those rows is $2.11$ against the paper's $2.93$.
On the 3D Table 5 (T28) it reaches the order-of-magnitude level in the broken $H^2$ error and is a mismatch in $L^2$ and $H^1$, up to $3.88$ and $2.70$ times the paper's errors, which our meshes explain: at the same $h$ they have fewer cells than the papers' unstructured ones, and the interpolant of the exact solution has the errors of our discrete solution within $15$%.
From the papers' start, the interpolant of $\lvert x \rvert^2$, the first stage converges at most on the coarsest mesh of a table, so `FEC0IP` starts from the Poisson solution ([`benchmarks/c0ip.md`](benchmarks/c0ip.md)).

The meshfree monotone scheme of Froese 2017 (`FDMeshfree`) reaches the order-of-magnitude level on all four columns of the paper's Table 1, on the half disk: T59, T60, and T60's solution under Dirichlet data it does not attain, in $L^\infty$ and $L^1$.
Ours are $0.92$ to $1.07$ times the printed errors at $h = 2^{-3}$ to $2^{-7}$, and the least-squares orders differ by at most $0.04$; at $h = 2^{-3}$, on the point cloud of the paper's Figure 3, three of the four agree to the printed digits.
The printed angular resolution $d\theta \approx 2\pi h^{1/4}$ leaves no direction at all; with $\lceil h^{-1/4} \rceil$ frames of directions the paper's errors on T59 change where the number of frames changes, as ours do ([`benchmarks/froese_meshfree.md`](benchmarks/froese_meshfree.md), Finding 1).

The penalty MLP of Nystrom-Vestberg 2023 reaches the figure-only level of ADR 0002 on T1: over seeds $0$ to $9$ its max error is $7.1 \times 10^{-3}$ ($5$% to $95$%: $4.6 \times 10^{-3}$ to $1.7 \times 10^{-2}$), and Figure 1 of the paper tops at about $5.7 \times 10^{-3}$.
The paper prints no table for it: its Tables 1 to 3 belong to its input convex network (`benchmarks/penalty_mlp.md`, Finding 1).
The input convex network of the same paper (`DirichletICNN`) reaches the figure-only level on T1: its max error is $5.1 \times 10^{-5}$ ($5$% to $95$%: $2.0 \times 10^{-5}$ to $1.9 \times 10^{-4}$), against about $3.0 \times 10^{-5}$ in Figure 2; it needs the dense BFGS of SciPy, which the paper ran, and on T1 a limited-memory L-BFGS leaves it near $10^{-2}$.
On T6 it is a mismatch: $1.1 \times 10^{-4}$ ($5.5 \times 10^{-5}$ to $2.4 \times 10^{-4}$) at $10^6$ random points against $8.58 \times 10^{-6}$ in Table 1.
The equation term, which the paper prints as a sum, explains part of the gap: read as a mean, it gives $3.1 \times 10^{-5}$ ($1.2 \times 10^{-5}$ to $5.0 \times 10^{-5}$) and meets the paper's stopping test, but is still a mismatch; the preset keeps the printed sum, as ruled on #13, and the mean reading stays a benchmark diagnostic (`benchmarks/icnn.md`, Finding 2).
The Deep Ritz splitting of Caboussat-Leclercq-Peruso 2026 (`DeepRitzSplitting`) is a mismatch on their Table 2: on T1 it reaches a relative Hessian error below $5$% in $9$ of $10$ seeds with and without resampling, against $10$ of $10$, and on T1b ($\alpha = 4$) in none, against $6$ to $10$ of $10$, on the schedule of the paper's figures ($25$ iterations, $3500$ epochs).
Without resampling it follows the paper's own no-resampling curve of Figure 4(c); the adaptive sampling, as eq. (2.4) reads, barely changes the iterates and gives no speed-up, while projecting the target from the network being trained, which the paper does not state, gives its adaptive curve on T1 ([`benchmarks/deep_ritz_splitting.md`](benchmarks/deep_ritz_splitting.md)).
On T1b the preset's boundary weight $C = 100$ holds the boundary too loosely: $C = 1000$ gives the paper's $6/10$ without resampling and $C = 10000$ its $10/10$ with $S = 30$, but on T1 both give $7$ or $8$ of $10$, against $9$ at $C = 100$; the preset keeps $C = 100$, though the paper sets $\lambda = 1000$ for the same loss in its Section 6.4 (#186).
The paper's PINN baseline, read as `DirichletICNN` at its defaults, reaches the statistical level on both rows ($10/10$ and $0/10$ against $10/10$ and $2/10$).
The convex PINN of Caboussat-Peruso 2025 (`TransportICNN`) reaches the statistical level on T12 for the errors of Table 2's L-BFGS row: the root mean square error of $\nabla u$ is $2.1 \times 10^{-3}$ ($5$% to $95$%: $1.4 \times 10^{-3}$ to $3.8 \times 10^{-3}$) over seeds $0$ to $9$, against a mean of $2.67 \times 10^{-3}$ over the paper's ten runs, which also lies, just, inside the bootstrap band of our mean ($1.8 \times 10^{-3}$ to $2.8 \times 10^{-3}$).
The agreement is in the errors only: the same row's final loss is a mismatch, and Finding 3 suggests that the error agreement may be in part a coincidence.
Its Adam row and the final losses are a mismatch: the paper's L-BFGS loss lies ten times below both our trained seeds and the level the exact map leaves at independent random points on the two boundaries, and our Adam trains further than the paper's (`benchmarks/icnn.md`, Findings 3 and 4).
The Legendre-KAN of Hu-Jin-Li 2025 (`DirichletKAN`) reaches the statistical level on Table 4.5 (T5 on $(0, 1)^2$) and on the max errors of Tables 4.6 (the paper's max form of T4) and 4.7 (T9), over seeds $0$ to $9$ at the paper's training points; its MLP baseline does on Table 4.2.
On T1, the paper's first example, it is a mismatch: its max error is $9.3 \times 10^{-3}$ ($5$% to $95$%: $6.0 \times 10^{-3}$ to $4.7 \times 10^{-2}$) against $1.64 \times 10^{-3}$ in Table 4.2.
On T3b, T3c and T10 its median errors are $13$ to $943$ times the paper's, a mismatch.
$9$, $7$ and $5$ seeds of $10$ there end non-convex on a fifth or more of the grid, as a concave or partly concave function also solves the equation at points and the loss does not tell it from the convex solution, and they have the largest errors; the nearly convex seeds still miss the paper's max error by $3.3$ to $24$ times ([`benchmarks/kan.md`](benchmarks/kan.md), Finding 3).
The C-PINN of Hu-Jin-Li 2026 (`CPINN`) is a mismatch on T1 against its Table 4.8, in the better direction: over seeds $0$ to $9$ it reaches the table's last target, an $\ell^2$ error of $5 \times 10^{-5}$, after $2125$ epochs ($5$% to $95$%: $2010$ to $2348$) and two Newton linearisations, where the paper needs $28590$ epochs and $28$, and after the preset's $40000$ steps its max error is $1.7 \times 10^{-6}$ ($1.0 \times 10^{-6}$ to $4.8 \times 10^{-5}$).
One or two linearisations do what takes the paper ten to $28$: our transfinite lift of the boundary data is already a convex function within $2 \times 10^{-2}$ of the solution, with or without our Poisson warm-up, and the paper gives neither its warm-up nor how its ansatz meets the boundary data ([`benchmarks/c_pinn.md`](benchmarks/c_pinn.md), Finding 1).

<details>
<summary><strong>Redraw the figure</strong></summary>

```sh
uv run benchmarks/plot_standard_fd.py     # reads the CSVs next to it, writes standard_fd.svg
```

</details>

## Roadmap

A method enters the library when it can be implemented from its paper and fits `Problem -> Result`; methods without an error table are included and marked as such.
The order puts first the methods the literature uses most, those that share infrastructure, and those with tables to reproduce.
The design behind 0.1 is recorded in `docs/adr/`; 0.2 added no ADR, 0.4.0 added ADR 0009, the equation forms beyond $f(x)$, and 0.5.0 added ADR 0010, the residual and grid-refinement checks for problems without an exact solution.

- **0.0.2**, done. The solver lifecycle, composition and configuration of ADR 0003 to 0005, the frozen `Problem`, `Result` and `evaluate` of ADR 0007, and the catalogue under the T ids of the shared test set; the two existing solvers move over with their reproduction intact.
- **0.1**, done (`DirichletICNN` keeps the printed sum of the paper's loss, as ruled on #13). Finite differences: Shortley-Weller boundaries for the standard 9-point scheme (so T8 runs on the disk), the monotone 17-point scheme (Froese-Oberman 2011), the filtered scheme (Froese-Oberman 2013), the hybrid scheme (Froese-Oberman 2011); neural: the shared training loop (ADR 0008) with the penalty MLP (Nystrom 2023) and ICNN; the comparison table generated from the runs.
- **0.2**, done. n-dimensional boxes and the 19-point monotone scheme, transport boundary conditions (Benamou-Froese-Oberman 2014, Caboussat-Peruso 2025), a multigrid option (Liu-Froese-Oberman-Xiao 2017), the monotone mixed scheme (Chen-Wan-Lin 2018), the semi-Lagrangian scheme (Feng-Jensen 2017), QS-PINN (since removed: it is not a published method); the comparison table rerun from one commit with every preset.
  The 3D $C^1$ example waits for a T id until the shared test set registers one (#156).
  Newton on the filtered scheme keeps its stall as a recorded known limit, and a new solve for it is deferred as research (#56).
  Ruled on in December 2026: the Krylov budget of Howard's linear solves and which part owns the linear solve, done in #178 (`KRYLOV_BUDGET = 2000`, and a scheme with `solve_linear` owns its linear solve; #72); the Hessian the semi-Lagrangian scheme reports stays the least-squares fit, with the measured Hessian of the maximising frame recorded as a known limit (#73); boundary sampling and `Standard9` on the domain of T39 and T40, done in #169 (#74).
  `Howard` and `PolicyIteration` stay two classes, each the algorithm and stopping rule of its own paper (#75).
  The cause of the slow Newton iteration of the 19-point scheme on the 3D $C^1$ example stays a recorded finding (`benchmarks/monotone19.md`, #65).
- **0.3**, done in 0.4.0, as no 0.3.0 was tagged. Finite elements through scikit-fem (Feng-Neilan (done, exact on Table 1's Test 1a at $\varepsilon > 0$, a mismatch at $\varepsilon = 0$ and on Table 2: `benchmarks/feng_neilan.md`), Brenner-Neilan C0 interior penalty (done, order of magnitude on T3 and T28 in some norms, mismatch elsewhere: `benchmarks/c0ip.md`), Awanou splines (done, mismatch: `benchmarks/awanou_splines.md`), two-scale (done, order of magnitude on T1, T20 and T2, with T20 exact at the $\delta$ read off Figure 2 and a mismatch at the text's $\delta / h \approx 7$, and a mismatch on T1 at the SISC paper's $h = 2^{-9}$: `benchmarks/two_scale.md`; its accurate operator and filtered scheme, `FETwoScaleFiltered`, done in 0.5.0 (#154): the accurate operator at the order-of-magnitude level on T20 (SISC Table 1) and T2, the filtered scheme a mismatch on T1, T20 and T2), Dean-Glowinski least-squares and augmented Lagrangian (done, `FEAugmentedLagrangian` and `FELeastSquares`: `benchmarks/dean_glowinski.md`)).
  The infrastructure they share is in `maesolvers.fem` (#35): meshes of the catalogue domains, Lagrange elements, the Poisson solve, and the finite-element `Result` with the mesh vertices as its nodes ([`benchmarks/fem_poisson.md`](benchmarks/fem_poisson.md)).
- **0.4**, done in 0.4.0. Oliker-Prussner (done, order of magnitude on Table 1, mismatch on part of Table 2: `benchmarks/oliker_prussner.md`), MA-LBR (done, figure only: `benchmarks/ma_lbr.md`), Froese 2017 point clouds (done, order of magnitude on Table 1: `benchmarks/froese_meshfree.md`), C-PINN (done, mismatch: `benchmarks/c_pinn.md`), KAN (done, the Legendre-KAN of Hu-Jin-Li 2025, `DirichletKAN`: `benchmarks/kan.md`), Deep Ritz splitting (done, mismatch: `benchmarks/deep_ritz_splitting.md`).
  Beside the roadmap, 0.4.0 adds the equation forms of ADR 0009, a target density on transport problems (#98, #99) and a right-hand side $F(x, u, \nabla u)$ (#100); in 0.5.0, #167 recorded why the monotone, filtered, hybrid and multigrid schemes and `PoissonIteration` refuse that right-hand side (#101), and #174 added the residual and grid-refinement checks of ADR 0010 (#102).
  The release keeps each preset's rows of the comparison table from its own run, as the release audit (0.4.0) in [`benchmarks/comparison.md`](benchmarks/comparison.md) finds them current.
- **0.5**, done in 0.5.0, the triage round of December 2026. `compare` and `Comparison` run solvers of one's own beside the presets on the test problems, also as `maesolvers compare`, and README's table goes through them (#80); a one-shot solver overrides `finalize` alone (#79), and the guide opens with a five-minute quick start (#81).
  ADR 0010 adds two checks for a problem without an exact solution, the equation residual next to convexity and the grid-refinement check, beside an unchanged `evaluate` (#102).
  Finite elements: the filtered two-scale scheme `FETwoScaleFiltered` (#130), curved P2 cells on the disk (#112) and `C0IP` on them (#157), conjugate gradients for `poisson` (#113) and GMRES on an unpivoted LU for the Newton steps of `C0IP` (#159); the curved cells and GMRES are opt-in, and `poisson` takes conjugate gradients by default only in 3D above $10^5$ degrees of freedom, where the direct solve had not finished.
  Finite differences: the MA-LBR paper's own solver, `PositiveNewton` from `ConvexExtension` (#116), and `Howard`'s linear solve through the scheme's `solve_linear` with a Krylov budget (#72).
  `DiskUnionSquare` gains boundary sampling, so `PenaltyMLP`, `DirichletICNN` and `DeepRitzSplitting` run on T39 and T40, and so does `Standard9` (#74).
  The catalogue gains the Gaussian transports T14, T15a and T15b with their separable exact solutions (#160), and `SplittingSolver` the target of a resampling (#117).
  Open after 0.5.0: Newton on the filtered scheme (#56), the T ids waiting for the shared specification (#156), and curved and cubic tetrahedra for `FEC0IP` (#158).
  The release keeps each preset's rows of the comparison table from its own run, as the release audit (0.5.0) in [`benchmarks/comparison.md`](benchmarks/comparison.md) finds them current.

Out of scope, because `Problem -> Result` cannot hold them: semi-discrete and sample-based optimal transport, parabolic formulations.

## Layout

- `src/maesolvers/core/`: `Problem`, the domains and boundary conditions, `Result`, the `Solver` lifecycle and `IterativeSolver`, callbacks, the parameter checks `integer`, `positive`, `nonnegative` and `boolean`, the part check `check_part`, in `transport.py` the target geometry and mass balance of transport problems, and in `projections.py` `monge_ampere_projection`, the pointwise projection onto $\det Q = f$ that the neural and finite-element splittings share.
- `src/maesolvers/classical/`: the schemes `Standard9`, `Monotone17` (2D, and 3D with 19 points), `Hybrid`, `Filtered`, `StandardBox`, `SecondBoundary` (transport problems, `second_boundary.py`), `MixedHJB`, `SemiLagrangian`, `MALBR`, `OlikerPrussner` (on unstructured nodes, `oliker_prussner.py`) and `Meshfree` (on a point cloud, `meshfree.py`), the iterations `Newton`, `PoissonIteration`, `Multigrid`, `PolicyIteration`, `Howard`, `NodalSweep`, `SweepNewton` and `PositiveNewton`, and `ConvexExtension`, a start that takes no step, the presets `FDNewton`, `FDPoisson`, `FDMonotone`, `FDHybrid`, `FDFiltered`, `FDMixed`, `FDMultigrid`, `FDTransport`, `FDSemiLagrangian`, `FDMALBR`, `OlikerPrussnerNewton` and `FDMeshfree`, and `BoxGrid`, the grid of `n` cells per side over a box in any dimension, with its stencils and its tensor spline (`grid.py`).
- `src/maesolvers/fem/`: the finite-element infrastructure on scikit-fem (the `fem` extra): `domain_mesh` (`box_mesh`, `disk_mesh`), `lagrange_basis`, `poisson`, and `solution` and `interpolant`, which turn a finite-element function into a solver's `Solution`; the two-scale scheme `TwoScale` with its preset `FETwoScale` (`two_scale.py`); its accurate operator `TwoScaleAccurate` and the filtered scheme `TwoScaleFiltered` with the preset `FETwoScaleFiltered` (`two_scale_filtered.py`); the spline element method (`splines.py`: `SplineSpace`, `SubharmonicIteration`, `VanishingMomentNewton`, the preset `SplineElement`) and its Bernstein-Bezier toolbox (`bernstein.py`); the Argyris elements in scaled local coordinates (`argyris.py`: `argyris_basis`, `argyris_solution`), with the vanishing moment scheme `ArgyrisMoment`, its iteration `MomentContinuation` and the preset `FEVanishingMoment` (`moment.py`); and `penalty`, the $C^0$ interior penalty forms with the elements' exact Hessians, and `c0ip`, the scheme `C0IP`, the iteration `MomentNewton` and the preset `FEC0IP`.
- `src/maesolvers/neural/`: `NeuralSolver` and its parts (networks, losses, samplers, optimizers), `SplittingSolver` with its projections (`projections.py`) and resamplers, the torch kernels in `functional.py`, the Lightning training loop, and the presets `PenaltyMLP`, `DirichletICNN`, `TransportICNN`, `DirichletKAN`, `DeepRitzSplitting` and `CPINN`.
- `src/maesolvers/catalogue.py`: the test problems under their T ids; `metrics.py`: `evaluate`, `summarize`, the gradient-map error of transport problems, and `equation_residual` and `grid_refinement` for problems without an exact solution; `registry.py`: `SOLVERS`; `comparison.py`: `compare` and `Comparison`, the comparison table for any solvers.
- `src/maesolvers/config.py` and `cli.py`: `from_config`, `maesolvers solve` and `maesolvers compare` (the `cli` extra); `tracking.py`: MLflow runs and `MLflowLogger`.
- `benchmarks/`: the published tables, our runs, the comparisons and the scripts that make them, and the comparison table's CSV (`comparison.csv`) with its runner and renderer.
- `docs/guide.md`: the user guide; `docs/methods/`: one page per method, or per scheme with its iterations (`standard9.md`); `docs/adr/`: the design decisions; `GLOSSARY.md`: the terms.
- `tests/`: the tests, among them the reproduction pins (`test_reproduction.py`) and the guide's code blocks (`test_guide.py`).

## Development

```sh
uv sync --group dev
just check   # ruff format and lint, pyright on src/, pytest without extras, the fem tests with the fem extra alone, every test with every extra (torch on CPU), then the guide's test with the neural and fem extras blocked
just fmt     # format and fix
```

CI runs the same checks on Python 3.10 and 3.13, and its job without extras also checks that the package imports with numpy and scipy alone; a third job runs the finite-element tests with the `fem` extra alone.
The guide's test runs once more through `tests/cli_only.py`, which blocks torch, lightning and scikit-fem in `sys.modules` before pytest starts, so that a quick-start block marked as needing the `cli` extra fails if it needs another extra.
The pytest markers `neural` and `fem` mark the tests that need those extras; CI runs the neural tests on CPU, with torch from the PyTorch CPU index (the `neural-cpu` dependency group), so no CUDA wheel is downloaded.
The marker `slow` marks the tests that take minutes, such as a pin at a paper's own fine grid; pytest skips them unless it runs with `--slow`, so CI and `just check` do not run them.
Tests check every catalogue problem against the point values of the shared test-set specification and against its own equation, that the solvers converge at the expected order, and that the published numbers above still match.

## License

MIT; see [LICENSE](LICENSE).
