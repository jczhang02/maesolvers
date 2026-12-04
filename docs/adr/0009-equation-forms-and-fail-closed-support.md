# Equation forms beyond $f(x)$, refused by every solver that does not declare them

The library serves everyone who works on the Monge-Ampere equation: those who compare methods, and those who solve their own problem with a method of their choice.
Many of the latter have a right-hand side that depends on the solution's gradient: optimal transport onto a non-uniform target density $g$, $\det D^2 u = f(x) / g(\nabla u)$; mesh generation by the same equation; prescribed Gaussian curvature, $\det D^2 u = K(x) (1 + \lvert \nabla u \rvert^2)^{(d + 2) / 2}$.
The `Problem` of ADR 0007 cannot hold them: `f` is a function of $x$ alone, and `Transport(target)` fixes the target density at $1$, which also keeps Table 4 of Benamou-Froese-Oberman 2014, the paper of `FDTransport`, out of reach (`docs/methods/bfo2014.md`).
So `Problem` is extended, and nothing in it is removed or renamed:

- `Transport(target, density=g)`: an optional target density, positive on all of $\mathbb{R}^d$ because the iterates of $\nabla u$ leave the target; `None` is the uniform density $1$.
  Mass balance becomes $\int_X f = \int_Y g$.
- `Problem.f` is a `Field` or an `RHS`, a frozen dataclass that holds $F(x, u, p)$ (points of shape `(..., d)`, values of shape `(...)`, gradients of shape `(..., d)`), the dependence it declares (on $u$, on $p$, or both), and optionally its derivatives $F_u$, $F_p$ and a torch version.
  A right-hand side of $x$ alone stays a `Field`.
- A transport problem's `f` is a `Field`, the source density, and its target density is on `Transport`, so that each equation is written one way and its mass balance can be checked.

A problem has a set of forms: `target_density` when `Transport.density` is given, `rhs_u` and `rhs_gradient` for the dependences of an `RHS`.
Every solver and every part declares in `forms` the forms it handles, the empty set by default; a composed solver handles the intersection of its parts' forms (an iteration's own, its scheme's and its start's; a neural solver's loss).
`Solver.__init_subclass__` wraps every `supports` a subclass writes, so `supports` is False for a problem with a form the solver does not declare, whatever the override checks, and `check` raises `UnsupportedProblemError` naming the form.
So every solver written before this ADR, and every solver a user writes, refuses the new forms until it declares them, and `supports` stays the one question a caller asks before `solve` (ADR 0003).

A neural solver evaluates a numpy $F$ in every training step through its linearisation at the detached current values $u_0 = u_\theta(x)$, $p_0 = \nabla u_\theta(x)$, the pattern `functional.signed_distance` already uses:

$$\tilde F = F(x, u_0, p_0) + F_u(x, u_0, p_0) (u - u_0) + F_p(x, u_0, p_0) \cdot (p - p_0).$$

$\tilde F$ has the value of $F$ and the exact first derivative of $F$ in the network's parameters $\theta$, which is all the training loop uses (one backward pass per step, ADR 0008), so a user writes $F$ once, in numpy, for both families.
$F_u$ and $F_p$ come from the `RHS` or, by default, from central differences, whose error they carry.
The second derivative of $\tilde F$ in $\theta$ is not that of $F$, so an optimizer that uses second derivatives in $\theta$ needs the torch version of $F$.

## Considered options

- **Gate in the base `supports` only**, the default that reads the class variables: rejected, because the library overrides `supports` in 24 places, and the guide teaches users to write overrides, that check `isinstance(problem.boundary, Transport)`. They would accept a density and then ignore it, solving with $g = 1$, and the mass-balance check passes whenever $\int_Y g$ equals the target's volume.
- **Gate in `solve` or `check` only**: rejected, because `supports` would then be True for a problem that `solve` refuses, and the comparison scripts skip on `supports` without catching errors.
- **A new boundary type for a weighted target** instead of a field on `Transport`: it fails closed by itself, since no existing `isinstance` check matches it, but it leaves the general $F$ ungated and gives one boundary condition two types.
- **Keep `f: Field` and add a separate field for $F$**: rejected, because code that reads `f` would silently take the wrong right-hand side, where the widened type makes it a type error.
  No code outside maesolvers imports `Problem` yet, so the widening costs nothing now.
- **Tell $f(x)$ from $F(x, u, p)$ by the callable's signature**: rejected, because `functools.partial`, `*args` and default arguments defeat it, and it declares no dependence.
- **Fold the density into $F(x, p) = f(x) / g(p)$**: rejected, because mass balance and the transport start need $f$ and $g$ apart.
- **A separate problem type for the new forms**: rejected, because `solve`, `Result.problem`, `evaluate` and the catalogue would each take two types.
- **A general operator $\mathcal{F}(x, u, \nabla u, D^2 u) = 0$**: rejected, because every scheme, the Poisson start and `evaluate`'s convexity measure rely on the structure of $\det D^2 u$.
- **Require a torch $F$ for neural solvers**: rejected as the default, because the user would write $F$ twice; kept as the optional fast path.

## Consequences

- ADR 0007 still freezes `Result` and `evaluate`.
  Of its `Problem`, `f` widens to `Field | RHS` and `Transport` gains `density`; every existing `Problem(...)` call, catalogue entry and `Result.hparams` stays valid.
  Code that calls `problem.f(x)` narrows `f` first, as the type checkers point out.
- Solvers gain the forms one at a time: `TransportICNN` and `FDTransport` the target density; the neural solvers and `FDNewton`, then the monotone, filtered and multigrid schemes, the general $F$.
  `FDMixed` and `FDSemiLagrangian` refuse the general $F$, because their policy systems are linear in $u$ only for a right-hand side of $x$ alone.
- New test problems need T ids from the shared test-set specification first.
- Not decided here: other boundary conditions (periodic, Neumann), added with the first solver that needs one; a residual and a grid-refinement check for problems without an exact solution, a separate decision on `maesolvers.metrics`; general transport costs and Dirac targets (Tables 5 and 6 of the same paper), out of scope.
