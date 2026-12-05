# Neural methods share a training loop and an evaluation, not hyperparameters

Resolves issue #4.
One fixed protocol (same optimizer, schedule and step budget for all methods) can fail for a particular method: an optimizer that works for the penalty MLP may stall for a convex architecture.
So the neural family shares what makes results comparable, and each method keeps what makes it train:

| Shared by all neural methods | Set per method (defaults from the source paper) |
|---|---|
| the training loop (`NeuralSolver` on a Lightning `Trainer`) | network architecture and size |
| the collocation point set of each sampler and seed, regenerated from them and identified by a fingerprint | loss terms and their weights |
| seeds $0$ to $9$ | optimizer, learning-rate schedule, step budget |
| the evaluation grid and the metrics (ADR 0007) | adaptive resampling, reported as a separate variant |
| float64 (`precision="64-true"`) | |
| the names of logged metrics | |

The collocation set is per sampler and seed: it is regenerated deterministically from the pair (sampler, seed), so two methods that share a sampler and a seed share the points, and it is identified by the SHA-256 fingerprint recorded in `Result.info["collocation"]`.
It is not persisted; a sampler that reads a stored set can be added later without changing a signature (issue #52).

"One shared training loop" in the v0.1 plan means shared code, not shared hyperparameters.
Each method's settings are recorded in its `Result` and in MLflow (ADR 0005), and its documentation states where they come from.
How failed seeds are counted is in ADR 0007 (`summarize`).

## Addendum (December 2026): a loss may prepare each step's batch

For the C-PINN of Hu-Jin-Li 2026 (#45) the shared loop gains one hook, `Loss.prepare(u, batch, step)`.
At the start of every training step, after the resampling of a solver that resamples, the loop calls it with the network and the number of steps that have updated the parameters so far, and every evaluation of that step, an optimizer's line search included, sees the batch it returns.
The default returns the batch unchanged, so a loss that does not override it trains as before.
A loss whose terms depend on an earlier state of the network computes that state there and keeps it in `Batch.frozen`, as `CordesLoss` keeps each Newton linearisation for $1000$ steps.
Such a schedule is the method's own setting, like its optimizer and step budget; the loop, the precision, the seeds, the collocation sets and the evaluation stay shared, and the decision above is unchanged.
