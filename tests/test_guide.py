"""Every code block of docs/guide.md runs as written.

A block whose first line is ``# <file name>`` is written to that file in a
scratch directory, which is the working directory and on the import path; any
other ``python`` block runs, in order, in one namespace; every line of an
``sh`` block runs through :func:`maesolvers.cli.main`. A block in any other
language, or in none, fails the test. Without jsonargparse (the ``cli``
extra) the ``sh`` blocks are skipped and a Python block stops at the line
that needs it, and so does a block without torch or lightning (the
``neural`` extra) or without scikit-fem (the ``fem`` extra). The quick start
promises that its Python blocks need numpy and scipy alone, except those under a
heading marked as needing the ``cli`` extra, which need that extra and no
other, so a block of it that stops on a missing extra fails the test, whichever
extras are missing, unless it stops on the ``cli`` extra under such a heading.
A block under such a heading that needs another extra after its line that needs
the ``cli`` extra fails only where jsonargparse imports and torch, lightning or
scikit-fem does not, so CI and ``just check`` run this file once more through
``tests/cli_only.py``, which blocks the three. An ``sh`` block cannot stop on a
missing extra as a Python block may: it runs whenever jsonargparse imports, so
every ``sh`` block of the guide, in the quick start or not, must run with the
``cli`` extra alone, without torch, lightning or scikit-fem. The quick start's
comparison table is the first table of the ``comparison.markdown()`` that its
block prints, row for row, but for the errors of T8, which are rounding error
(see :func:`_check_the_quick_start_table`).
"""

import importlib.util
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

GUIDE = Path(__file__).parents[1] / "docs" / "guide.md"
README = Path(__file__).parents[1] / "README.md"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.M | re.S)
FILE_NAME = re.compile(r"# ([\w.-]+\.(?:py|yaml|json))\n")
COMMAND = re.compile(r"^(?:python -m )?maesolvers (.*)$")
HEADING = re.compile(r"^(#{2,6}) (.+)$", re.M)
QUICK_START = "Quick start: your method in five minutes"
NEEDS_CLI = "(needs the `cli` extra)"
ROUNDING = (
    "T8"  # the problem whose errors in the quick start's table are rounding error
)
ROUNDING_LEVEL = 1e-10  # an error below it is rounding error
# an error cell as comparison.markdown() writes it: three digits, or 0 if exact
ERROR = re.compile(r"\$(?:(\d\.\d\d) \\times 10\^\{(-?\d+)\}|0)\$")


def _blocks():
    """(language, code, line of the code's first line in the guide) per block."""
    text = GUIDE.read_text()
    for match in FENCE.finditer(text):
        line = text.count("\n", 0, match.start(2)) + 1
        yield match.group(1), match.group(2), line


def _prose():
    """The guide with its code blocks blanked out, line for line."""
    text = GUIDE.read_text(encoding="utf-8")
    return FENCE.sub(lambda block: "\n" * block.group(0).count("\n"), text)


def _headings():
    """(line, level, title) per heading of the guide, outside its code blocks."""
    prose = _prose()
    for match in HEADING.finditer(prose):
        line = prose.count("\n", 0, match.start()) + 1
        yield line, len(match.group(1)), match.group(2)


def _may_stop(line, extra):
    """Whether the block at this line of the guide may stop on this missing extra.

    Any block may, but one in the quick start, the ``##`` section titled
    QUICK_START, only on the ``cli`` extra and only if the nearest heading above
    it is marked NEEDS_CLI.
    """
    above = [(level, title) for start, level, title in _headings() if start < line]
    section = next((title for level, title in reversed(above) if level == 2), None)
    if section != QUICK_START:
        return True
    return extra == "cli" and above[-1][1].endswith(NEEDS_CLI)


def _run_python(code, line, namespace, has_cli, has_neural, has_fem) -> str | None:
    """Run a block; the missing extra it stopped on, or None if it ran to its end."""
    padded = "\n" * (line - 1) + code  # tracebacks point at the guide's lines
    try:
        exec(compile(padded, str(GUIDE), "exec"), namespace)
    except ImportError as error:  # maesolvers names the missing extra
        message = str(error)
        # cli last: a message that also named another extra would not pass as cli
        missing = {
            "neural": not has_neural and re.search(r"torch|neural", message),
            "fem": not has_fem and "fem extra" in message,
            "cli": not has_cli and "jsonargparse" in message,
        }
        extra = next((name for name, absent in missing.items() if absent), None)
        if extra is None:
            raise
        return extra
    return None


def _first_table(lines):
    """(index of its first line, rows) of the first Markdown table in these lines."""
    start = next(i for i, text in enumerate(lines) if text.startswith("|"))
    end = next(
        (i for i in range(start, len(lines)) if not lines[i].startswith("|")),
        len(lines),
    )
    return start, lines[start:end]


def _quick_start_table():
    """(line of its header in the guide, rows) of the quick start's comparison table."""
    headings = list(_headings())
    start = next(
        at for at, level, title in headings if (level, title) == (2, QUICK_START)
    )
    end = next((at for at, level, _ in headings if level == 2 and at > start), None)
    lines = _prose().splitlines()[start - 1 : None if end is None else end - 1]
    first, rows = _first_table(lines)
    return start + first, rows


def _row_id(row):
    """The first cell of a table row: a T id, ``Problem`` for the header."""
    return row.split("|")[1].strip()


def _mask_rounding(row):
    """The row, but for ROUNDING's errors below ROUNDING_LEVEL, written ``<rounding>``."""
    if _row_id(row) != ROUNDING:
        return row

    def mask(error):
        mantissa, exponent = error.groups()
        value = 0.0 if mantissa is None else float(f"{mantissa}e{exponent}")
        return "<rounding>" if value < ROUNDING_LEVEL else error.group(0)

    return ERROR.sub(mask, row)


def _check_the_quick_start_table(comparison, line, table):
    """The table at this line of the guide is the first of ``comparison.markdown()``.

    Row for row, header and separator included, every cell but the errors of
    ROUNDING below ROUNDING_LEVEL, in the guide and in the printed table alike:
    T8's exact solution is a quadratic, so the errors of ``FDPoisson`` and
    ``FDNewton`` there are rounding error (9.11e-13 and 9.44e-16 on a100server),
    which another BLAS, CPU or Python may change. T8's row itself, its reason
    cell and its grids are compared, and so is an error of it that is not
    rounding error.
    """
    _, printed = _first_table(comparison.markdown().splitlines())
    shown, expected = (
        [_mask_rounding(row) for row in rows] for rows in (table, printed)
    )
    assert shown == expected, (
        f"guide line {line}: the quick start's table is not the first table of"
        f" comparison.markdown(), the rounding errors of {ROUNDING} aside"
    )


def _run_commands(code):
    from maesolvers.cli import main

    for command in code.splitlines():
        match = COMMAND.match(command)
        assert match, f"not a maesolvers command: {command}"
        main(shlex.split(match.group(1)))


def test_every_block_of_the_guide_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    has_cli = importlib.util.find_spec("jsonargparse") is not None
    has_neural = all(
        importlib.util.find_spec(name) is not None for name in ("torch", "lightning")
    )
    has_fem = importlib.util.find_spec("skfem") is not None
    table_line, table = _quick_start_table()
    # the comparison that the table shows is the one of the last block above it
    compare_line = max(
        line
        for language, code, line in _blocks()
        if language == "python" and not FILE_NAME.match(code) and line < table_line
    )
    # exec fills it with the guide's names, whose types no checker can see.
    namespace: dict[str, Any] = {"__name__": "guide"}
    try:
        for language, code, line in _blocks():
            file_name = FILE_NAME.match(code)
            if file_name:
                (tmp_path / file_name.group(1)).write_text(code)
                importlib.invalidate_caches()  # a failed import may have listed tmp_path
            elif language == "sh":
                if has_cli:
                    _run_commands(code)
            elif language == "python":
                stopped = _run_python(
                    code, line, namespace, has_cli, has_neural, has_fem
                )
                # checked here, before a later block fails on a name it left unbound
                if stopped and not _may_stop(line, stopped):
                    pytest.fail(
                        f"guide line {line}: a quick-start block stopped on the"
                        f" missing {stopped} extra; only one under a heading"
                        f" marked {NEEDS_CLI} may, and only on that extra"
                    )
                if line == compare_line:  # before a later block rebinds comparison
                    _check_the_quick_start_table(
                        namespace["comparison"], table_line, table
                    )
            else:
                pytest.fail(
                    f"guide line {line}: a {language or 'bare'} block cannot run"
                )
        assert {"MyPoisson", "RelaxedPoisson"} <= set(namespace)
        # The worked solver and iteration check their parameters as the shipped
        # solvers do, with the same messages.
        my_poisson, relaxed = namespace["MyPoisson"], namespace["RelaxedPoisson"]
        assert type(my_poisson(n=np.int64(16)).n) is int
        assert type(my_poisson(tol=np.float32(1e-3)).tol) is float
        with pytest.raises(TypeError, match="n must be an integer"):
            my_poisson(n=1.5)
        with pytest.raises(ValueError, match="n must be at least 2"):
            my_poisson(n=1)
        with pytest.raises(TypeError, match="tol must be a real number"):
            my_poisson(tol="1e-3")
        for tol in (0.0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="tol must be positive and finite"):
                my_poisson(tol=tol)
        scheme = namespace["Standard9"](n=8)
        assert type(relaxed(scheme=scheme, omega=np.float64(0.8)).omega) is float
        with pytest.raises(TypeError, match="omega must be a real number"):
            relaxed(scheme=scheme, omega="0.5")
        with pytest.raises(ValueError, match="omega must be at most 1"):
            relaxed(scheme=scheme, omega=1.5)
        with pytest.raises(ValueError, match="omega must be positive and finite"):
            relaxed(scheme=scheme, omega=0.0)
        if has_neural:  # the worked optimizer part checks its parameters too
            momentum = namespace["Momentum"]
            assert type(momentum(lr=np.float64(0.1)).lr) is float
            with pytest.raises(ValueError, match="momentum must be below 1"):
                momentum(momentum=1.0)
            with pytest.raises(ValueError, match="lr must be positive and finite"):
                momentum(lr=0.0)
    finally:
        # the guide's modules, not another test's
        for module in ("quick_start", "my_methods", "my_parts"):
            sys.modules.pop(module, None)


def test_the_guide_builds_torch_lbfgs_with_one_iteration_per_step():
    # torch.optim.LBFGS makes up to 20 iterations per step() by default, which
    # would break the training loop's count of steps
    text = GUIDE.read_text(encoding="utf-8")
    assert "`max_iter=1`, `tolerance_grad=0` and `tolerance_change=0`" in text


def _anchor(heading):
    """GitHub's anchor of a heading: lower case, punctuation dropped, spaces as hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def test_the_guide_opens_with_the_quick_start_and_the_readme_links_it():
    guide = GUIDE.read_text(encoding="utf-8")
    sections = re.findall(r"^## (.+)$", guide, re.M)
    assert sections[0] == QUICK_START
    anchors = {
        _anchor(heading) for heading in re.findall(r"^#{2,6} (.+)$", guide, re.M)
    }
    links = re.findall(
        r"\(docs/guide\.md#([\w-]+)\)", README.read_text(encoding="utf-8")
    )
    assert _anchor(sections[0]) in links
    assert set(links) <= anchors  # every link from README lands on a heading
