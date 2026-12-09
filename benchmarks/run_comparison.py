"""Regenerate comparison.csv: every preset of SOLVERS on the shared test set.

Runs each preset of ``maesolvers.SOLVERS`` with its defaults on each problem of
``SHARED_TEST_SET`` it supports, through :func:`maesolvers.compare`: a
classical preset once, on the grid ``n = 361``, the largest N of the papers
(test-set specification, Section 2); a neural preset once per seed, seeds 0 to
9 (ADR 0008). A pair the preset does not support gets one row with status
``unsupported`` and the reason. Each row holds the library's columns
(:func:`~maesolvers.metrics.evaluate`, the run's convergence and the preset's
``hparams``) and the receipt's (the machine, and the commit each run started
at); the columns, the grid and the options each preset takes are those of
comparison.py (:class:`comparison.Preset` builds each run's preset), which
turns the CSV into the README table.

Every run is one MLflow run in maesolvers-<preset>-<problem> (the preset's name
in lower case), named ``comparison`` and its grid or seed, tagged
``benchmark=comparison``. The runs take --workers processes (default 16), each
with one CPU thread; every preset trains on its default device, the CPU, but
those of ``ACCELERATORS`` in comparison.py (``CPINN`` on a GPU), and the
longest runs start first. With --solvers or --problems only those pairs run,
and their rows replace the same pairs' rows of the CSV given by --out, so one
cell can be rerun. Run it on a100server from the repository root, writing
outside the checkout so that the runs do not see it dirty, then copy the CSV
back::

    just remote-bg comparison python benchmarks/run_comparison.py \\
        --out /jczhang02/maesolvers-data/data/comparison.csv

Lightning trains every run of one invocation on the first GPU that
``CUDA_VISIBLE_DEVICES`` shows, so the GPU runs of the table take one
invocation per problem, each on its own GPU, with one worker per seed and its
own --out (outside the checkout, as above; the first invocation also writes
the preset's unsupported pairs). ``--merge`` then takes the rows of --solvers
from those CSVs into --out, by default comparison.csv::

    just remote-bg cpinn-comparison-t1 env CUDA_VISIBLE_DEVICES=0 python \\
        benchmarks/run_comparison.py --solvers CPINN --workers 10 \\
        --problems T1 T8 T9 T10 T12 --out /jczhang02/maesolvers-data/data/cpinn-T1.csv
    just remote-bg cpinn-comparison-t2 env CUDA_VISIBLE_DEVICES=1 python \\
        benchmarks/run_comparison.py --solvers CPINN --workers 10 \\
        --problems T2 --out /jczhang02/maesolvers-data/data/cpinn-T2.csv
    just remote-bg cpinn-comparison-t20 env CUDA_VISIBLE_DEVICES=2 python \\
        benchmarks/run_comparison.py --solvers CPINN --workers 10 \\
        --problems T20 --out /jczhang02/maesolvers-data/data/cpinn-T20.csv
    python benchmarks/run_comparison.py --solvers CPINN \\
        --merge cpinn-T1.csv cpinn-T2.csv cpinn-T20.csv  # copied back

A row of a GPU run records the GPU's model (``gpu``) and how many runs of its
invocation shared the GPU (``shared``): its GPU runs, at most --workers at a
time, all of them at once when there are as many workers.

A run with --n, --max-steps or --seeds (a smoke test, say) differs from the
table's and needs --out.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comparison import CSV, SEEDS, N, Preset, merge, preset_options, read, write

from maesolvers import SOLVERS, Problem, compare, tracking
from maesolvers.catalogue import SHARED_TEST_SET

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def commit() -> str:
    """The checkout's commit, with ``+dirty`` if tracked files have changes."""
    tags = tracking.git_tags()
    dirty = "+dirty" if tags["git.dirty"] == "true" else ""
    return tags["mlflow.source.git.commit"] + dirty


def cpu() -> str:
    """The CPU's model name, from /proc/cpuinfo on Linux."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    return platform.processor() or platform.machine()


def gpu_model(device: str) -> str:
    """The model of the GPU a run trained on; empty unless ``device`` is ``cuda``.

    The training takes one device, the first that ``CUDA_VISIBLE_DEVICES``
    shows (Lightning's ``devices=1``), so this is the model of device 0, which
    the runner's process sees as its workers do.
    """
    if device != "cuda":
        return ""
    import torch

    return torch.cuda.get_device_name(0)


def share(rows: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    """``rows`` of one invocation, with ``shared`` set on those that trained on a GPU.

    Every GPU run of an invocation trains on one GPU (:func:`gpu_model`), at
    most ``workers`` of them at a time: ``shared`` is the smaller of the two.
    """
    on_gpu = [row for row in rows if row.get("device") == "cuda"]
    for row in on_gpu:
        row["shared"] = min(workers, len(on_gpu))
    return rows


def machine(row: Mapping[str, Any]) -> dict[str, Any]:
    """A row of :func:`maesolvers.compare` with the receipt's columns of its run.

    A run gets its threads (one) and the GPU's model (for a run on a GPU;
    ``shared`` is set by :func:`share`); it has its CPU and commit from
    :class:`Environment`, stamped in its worker as it started, and only a
    run whose context never started (its factory or its context raised) gets
    them here, after :func:`maesolvers.compare` returns. An unsupported pair
    gets none.
    """
    if row["status"] == "unsupported":
        return dict(row)
    stamps = {"cpu": cpu(), "commit": commit()} if not row.get("commit") else {}
    return {
        **row,
        "gpu": gpu_model(row["device"]),
        "shared": "",
        "threads": 1,
        **stamps,
    }


@dataclass(frozen=True)
class Environment:
    """The context of each run of the table, which :func:`maesolvers.compare` enters.

    In the worker that runs it: the run's CPU and commit, as the run starts,
    given on entering as the columns ``cpu`` and ``commit`` of its row (as the
    MLflow run tags its commit); one torch thread for a neural run (the
    workers inherit one thread for the BLAS libraries from :func:`main`);
    and, with ``log``, the run's MLflow run, in the experiment
    ``maesolvers-<preset in lower case>-<problem>``, named ``comparison`` and
    the preset's options and tagged ``benchmark=comparison``. A module-level
    class, so that a worker unpickles it.
    """

    options: Mapping[str, Any]
    log: bool

    def __call__(self, name: str, problem: Problem, seed: int | None):
        return _environment(name, problem, seed, self.options, self.log)


@contextmanager
def _environment(
    name: str,
    problem: Problem,
    seed: int | None,
    options: Mapping[str, Any],
    log: bool,
) -> Generator[dict[str, str], None, None]:
    stamps = {"cpu": cpu(), "commit": commit()}
    if seed is not None:
        import torch

        torch.set_num_threads(1)
    if not log:
        yield stamps
        return
    kwargs = preset_options(name, {**options, "seed": seed}, problem.name)
    label = " ".join(f"{k}={v}" for k, v in kwargs.items())
    with tracking.run(
        f"maesolvers-{name.lower()}-{problem.name}",
        run_name=f"comparison {label}",
        tags={"benchmark": "comparison"},
    ):
        yield stamps


def gather(paths: list[Path], solvers: list[str]) -> list[dict[str, Any]]:
    """The rows of ``solvers`` in the CSVs ``paths``, for :func:`comparison.merge`.

    Raises
    ------
    ValueError
        If two of the CSVs hold rows of one pair of preset and problem.
    """
    rows: list[dict[str, Any]] = []
    source: dict[tuple[str, str], Path] = {}
    for path in paths:
        mine = [row for row in read(path) if row["solver"] in solvers]
        for pair in {(row["solver"], row["problem"]) for row in mine}:
            if pair in source:
                raise ValueError(f"{' on '.join(pair)} in {source[pair]} and {path}")
            source[pair] = path
        rows += mine
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solvers", nargs="+", choices=list(SOLVERS), default=None)
    parser.add_argument(
        "--problems", nargs="+", choices=SHARED_TEST_SET, default=list(SHARED_TEST_SET)
    )
    parser.add_argument("--n", type=int, default=N, help="classical grid")
    parser.add_argument("--max-steps", type=int, default=None, help="neural budget")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--out", type=Path, default=CSV)
    parser.add_argument(
        "--merge",
        type=Path,
        nargs="+",
        default=None,
        help="run nothing: merge the rows of --solvers from these CSVs into --out",
    )
    args = parser.parse_args(argv)
    solvers = args.solvers or list(SOLVERS)
    if args.merge:
        write(args.out, merge(read(args.out), gather(args.merge, solvers)))
        print(f"merged {', '.join(map(str, args.merge))} into {args.out}")
        return
    options: dict[str, Any] = {"n": args.n, "max_steps": args.max_steps}
    changed = args.n != N or args.max_steps is not None or args.seeds != list(SEEDS)
    if changed and args.out == CSV:
        parser.error("--n, --max-steps or --seeds differ from the table's: give --out")
    log = not args.no_mlflow
    for variable in THREAD_VARIABLES:  # inherited by the spawned workers
        os.environ[variable] = "1"
    start = time.time()
    comparison = compare(
        {name: Preset(name, options) for name in solvers},
        args.problems,
        args.seeds,
        callbacks=[tracking.MLflowLogger()] if log else [],
        context=Environment(options, log),
        workers=args.workers,
        verbose=True,
    )
    rows = share([machine(row) for row in comparison.rows], args.workers)
    old = read(args.out) if args.out.exists() else []
    rows = merge(old, rows)
    write(args.out, rows)
    runs = sum(row["status"] != "unsupported" for row in comparison.rows)
    failed = sum(r["status"] == "failed" for r in rows)
    print(f"{runs} runs, {failed} failed rows in the CSV")
    print(f"wrote {args.out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
