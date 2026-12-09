"""Run pytest as if the ``cli`` extra were installed and the neural and fem extras not.

``python tests/cli_only.py -q tests/test_guide.py`` is a step of CI's ``test``
job and of ``just check`` (#191). ``tests/test_guide.py`` fails a quick-start
block that stops on a missing extra, unless it stops on the ``cli`` extra under a
heading marked as needing it. A block under such a heading that needs torch or
scikit-fem after the line that needs jsonargparse fails the test only where
jsonargparse imports and torch, lightning or scikit-fem does not, and no CI job
installs that set: the ``core`` job has no extra, so the block stops on the
``cli`` extra first, and the ``test`` job has every extra, so no block stops.

This script sets torch, lightning and skfem to None in ``sys.modules``, so that
importing them fails as if they were missing, before pytest or the package is
imported; checks that jsonargparse is still found and the three are not, and
exits with a message otherwise, so a job without the ``cli`` extra cannot pass the
step vacuously; then runs pytest on its arguments. Its name does not match
``test_*.py``, so pytest does not collect it.
"""

import importlib.util
import sys

BLOCKED = ("torch", "lightning", "skfem")  # the neural extra, then the fem extra
# what tests/test_guide.py should find, written apart from BLOCKED, so that a name
# left out of BLOCKED is caught here
EXPECTED = {"jsonargparse": True, "torch": False, "lightning": False, "skfem": False}


def main() -> int:
    for name in BLOCKED:
        sys.modules[name] = None  # ty: ignore[invalid-assignment]  # import fails
    found = {name: importlib.util.find_spec(name) is not None for name in EXPECTED}
    if found != EXPECTED:
        sys.exit(f"tests/cli_only.py: found {found}, expected {EXPECTED}")
    import pytest  # after the block, so neither pytest nor a plugin imports them first

    return pytest.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
