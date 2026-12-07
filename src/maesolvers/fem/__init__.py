"""The finite-element family: meshes, Lagrange spaces and the finite-element result.

The infrastructure the finite-element methods share (ADR 0006), on
scikit-fem: :func:`domain_mesh` meshes a catalogue domain (:func:`box_mesh`
for a 2D or 3D :class:`~maesolvers.core.domains.Box`, :func:`disk_mesh` for
a :class:`~maesolvers.core.domains.Disk`) with ``n`` cells per side of its
bounding box (ADR 0001); :func:`lagrange_basis` puts the Lagrange elements of
degree 1 or 2 on it; :func:`poisson` solves the Poisson equation, the start
of a Monge-Ampere iteration; and :func:`solution` turns a finite-element
function into the :class:`~maesolvers.core.solver.Solution` a solver's
``finalize`` returns, with the mesh vertices as the result's nodes and
:func:`interpolant` as its ``u``. :func:`argyris_basis` puts the Argyris
elements, ``C^1`` and of degree 5, on a mesh of triangles, and
:func:`argyris_solution` turns an Argyris function into a ``Solution``.

The methods built on it: :class:`TwoScale`, the two-scale scheme of Nochetto,
Ntogkas and Zhang (2019) on P1 elements, and :class:`FETwoScale`, its preset
under Newton (:mod:`maesolvers.fem.two_scale`); the accurate two-scale
operator :class:`TwoScaleAccurate` of Nochetto-Ntogkas 2019 on quadratic
elements, the filtered scheme :class:`TwoScaleFiltered` that combines it
with :class:`TwoScale`, and its preset :class:`FETwoScaleFiltered`
(:mod:`maesolvers.fem.two_scale_filtered`);
:mod:`maesolvers.fem.dean_glowinski`, the mixed P1 approximation of
Dean-Glowinski 2006 (:class:`MixedP1`) with its two iterations,
:class:`AugmentedLagrangian` and :class:`LeastSquaresSplitting`, and their
presets :class:`FEAugmentedLagrangian` and :class:`FELeastSquares`;
:class:`FEVanishingMoment`, the vanishing moment method of Feng-Neilan 2011,
the scheme :class:`ArgyrisMoment` under the iteration
:class:`MomentContinuation` (:mod:`maesolvers.fem.moment`); and the C0
interior penalty method of Brenner-Gudi-Neilan-Sung 2011
(:mod:`maesolvers.fem.c0ip`): the scheme :class:`C0IP`, the iteration
:class:`MomentNewton` and the preset :class:`FEC0IP`.

Importing this package needs no scikit-fem: scikit-fem, in the ``fem`` extra,
is imported when one of the infrastructure's names is first used, or when a
method discretises a problem or starts a solve, which raises an ImportError
that names the extra without it.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from maesolvers.fem.c0ip import C0IP, FEC0IP, MomentNewton
from maesolvers.fem.dean_glowinski import (
    AugmentedLagrangian,
    FEAugmentedLagrangian,
    FELeastSquares,
    LeastSquaresSplitting,
    MixedP1,
)
from maesolvers.fem.two_scale import FETwoScale, TwoScale
from maesolvers.fem.two_scale_filtered import (
    FETwoScaleFiltered,
    TwoScaleAccurate,
    TwoScaleFiltered,
)

if TYPE_CHECKING:
    from maesolvers.fem.argyris import argyris_basis, argyris_solution
    from maesolvers.fem.functions import interpolant, solution
    from maesolvers.fem.linear import poisson
    from maesolvers.fem.meshes import box_mesh, disk_mesh, domain_mesh, lagrange_basis

__all__ = [
    "C0IP",
    "FEC0IP",
    "ArgyrisMoment",
    "AugmentedLagrangian",
    "FEAugmentedLagrangian",
    "FELeastSquares",
    "FETwoScale",
    "FETwoScaleFiltered",
    "FEVanishingMoment",
    "LeastSquaresSplitting",
    "MixedP1",
    "MomentContinuation",
    "MomentNewton",
    "TwoScale",
    "TwoScaleAccurate",
    "TwoScaleFiltered",
    "argyris_basis",
    "argyris_solution",
    "box_mesh",
    "disk_mesh",
    "domain_mesh",
    "interpolant",
    "lagrange_basis",
    "poisson",
    "solution",
]

_MODULES = {
    "box_mesh": "meshes",
    "disk_mesh": "meshes",
    "domain_mesh": "meshes",
    "lagrange_basis": "meshes",
    "interpolant": "functions",
    "solution": "functions",
    "poisson": "linear",
    "argyris_basis": "argyris",
    "argyris_solution": "argyris",
}
"""The module of each public name, imported on first use."""

HINT = (
    "the finite-element family needs scikit-fem, in the fem extra: pip install "
    '"maesolvers[fem] @ git+https://github.com/jczhang02/maesolvers"'
)
"""The message of the ImportError raised without the ``fem`` extra."""

# The methods import without scikit-fem; HINT is defined before them, which use it.
from maesolvers.fem.moment import (  # noqa: E402
    ArgyrisMoment,
    FEVanishingMoment,
    MomentContinuation,
)


def __getattr__(name: str) -> Any:
    """Import a public name's module on first use (PEP 562).

    Raises
    ------
    ImportError
        If scikit-fem is not installed; the message names the ``fem`` extra.
    AttributeError
        For a name the package does not define.
    """
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        import skfem  # noqa: F401
    except ImportError as error:
        raise ImportError(HINT) from error
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
