"""The single-wrinkle specification of a multi-wrinkle configuration.

A module of its own so that the configuration and the checks it runs
on itself can both import the type.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WrinkleSpec:
    """Single-wrinkle specification used to assemble multi-wrinkle configs.

    A list of :class:`WrinkleSpec` instances passed to
    :class:`AnalysisConfig` via the ``wrinkles`` field overrides the
    single/dual-wrinkle dispatch in :meth:`WrinkleAnalysis.run`, allowing
    arbitrary N-wrinkle layouts at arbitrary ply interfaces with arbitrary
    phase offsets to be analysed (see Dataset F / Li et al. 2025).

    Parameters
    ----------
    amplitude : float
        Wrinkle half-amplitude *A* [mm], strictly positive.
    wavelength : float
        Wavelength lambda [mm], strictly positive.
    width : float
        Gaussian envelope half-width *w* [mm], strictly positive.
    ply_interface : int
        Ply interface index passed to :class:`WrinklePlacement`. For a
        laminate with *N* plies valid indices are 0 through N-2 inclusive.
        Under ``morphology="uniform"`` the wave has the same amplitude in
        every ply, whatever its interface.
    phase_offset : float, optional
        Phase offset phi [rad] relative to the reference wrinkle.
        Default 0.0.
    """

    amplitude: float
    wavelength: float
    width: float
    ply_interface: int
    phase_offset: float = 0.0
