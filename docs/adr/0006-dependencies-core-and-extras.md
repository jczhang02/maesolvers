# The core depends on numpy and scipy only; each method family is an extra

`import maesolvers` and every classical finite-difference solver need numpy and scipy and nothing else.
Each further family brings its dependencies as an optional extra, imported only inside that family's subpackage and only when it is used: `neural` (torch, lightning >= 2) for `maesolvers.neural`, `fem` (scikit-fem) for the finite-element family from v0.3, and `cli` (jsonargparse) for configs and the command line.
mlflow stays in the `experiments` dependency group, outside the library.
CI runs one job with no extras, which imports the package and runs every classical solver, and one job with the `neural` extra on CPU.
This replaces the rule "numpy and scipy only", which the accepted roadmap (Lightning in v0.1, scikit-fem in v0.3) had already broken.

## Addendum (December 2026)

The `fem` extra exists since #106 (issue #35): scikit-fem, imported only inside `maesolvers.fem`, which holds the finite-element infrastructure and no solver yet.
CI gained a third job, `fem`, on Python $3.10$ and $3.13$ like the other two: it installs the `fem` extra alone, imports `maesolvers.fem` and runs the tests marked `fem`, so the family is shown to work with scikit-fem and without torch, lightning or jsonargparse.
The neural job, `test` in `.github/workflows/ci.yml`, which takes torch on CPU from the `neural-cpu` group rather than the `neural` extra, installs the `fem` extra too, beside `cli` and the `experiments` group, so pyright and ty check `maesolvers.fem` and its full test run includes the `fem` tests; in the job without extras they skip.
`just check` runs the same lint, type and test steps (`justfile`), but not CI's two import checks (`import maesolvers` in the job without extras, `maesolvers.fem` in the `fem` job) or the `test` job's guard against CUDA wheels.

## Addendum (December 2026): the finite-element solvers

The first addendum's "no solver yet" held when #106 merged and no longer does: as of 0.4.0, the `fem` extra carries six presets in `SOLVERS`, `FETwoScale` (#126, issue #39), `FEAugmentedLagrangian` and `FELeastSquares` (#128, issue #40), `SplineElement` (#127, issue #38), `FEVanishingMoment` (#132, issue #36) and `FEC0IP` (#141, issue #37).
Each imports with numpy and scipy alone, so `import maesolvers` and the registry still need no extra, and needs scikit-fem to solve, raising an `ImportError` that names the `fem` extra without it.
Their tests are marked `fem`, so the `fem` job runs them with scikit-fem and without torch, lightning or jsonargparse.
