"""The ``--slow`` option: tests marked ``slow`` run only when it is given.

A slow test takes minutes, such as a pin at a paper's own fine grid; CI and
``just check`` do not pass the option, so they skip it. A command-line ``-m``
replaces one in ``addopts``, so the marker cannot be deselected there.
"""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--slow", action="store_true", help="also run the tests marked slow"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow: run with --slow")
    for item in items:
        if item.get_closest_marker("slow") is not None:
            item.add_marker(skip)
