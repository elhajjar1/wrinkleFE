"""Orthotropic material properties and material library for composite FE analysis.

This module provides:

- OrthotropicMaterial: A dataclass encapsulating the full set of orthotropic
  elastic constants, strength allowables, hygrothermal coefficients, and
  kink-band parameters for a single composite ply material.
- MaterialLibrary: A registry of named materials with JSON serialisation and
  sixteen built-in fibre-reinforced systems plus an isotropic neat-epoxy card.

Compliance and stiffness matrices follow standard Voigt notation
(11, 22, 33, 23, 13, 12) consistent with most composite-mechanics texts.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from wrinklefe.core.micromechanics import FiberProperties, MatrixProperties


@dataclass
class OrthotropicMaterial:
    """Orthotropic composite ply material with elastic, strength, and hygrothermal properties.

    Default values correspond to IM7/8552 carbon/epoxy prepreg.

    Parameters
    ----------
    E1, E2, E3 : float
        Young's moduli in the fibre (1), in-plane transverse (2), and
        through-thickness (3) directions [MPa].
    G12, G13, G23 : float
        Shear moduli [MPa].
    nu12, nu13, nu23 : float
        Poisson's ratios.  The reciprocal ratios (nu21, nu31, nu32) are
        derived from symmetry of the compliance matrix.
    Xt, Xc : float
        Longitudinal tensile and compressive strengths [MPa].
    Yt, Yc : float
        Transverse tensile and compressive strengths [MPa].
    Zt, Zc : float
        Through-thickness tensile and compressive strengths [MPa].
    S12, S13, S23 : float
        Shear strengths [MPa].
    alpha1, alpha2, alpha3 : float
        Coefficients of thermal expansion [1/K].
    beta1, beta2, beta3 : float
        Coefficients of moisture expansion (hygroscopic swelling) [1/%M].
    gamma_Y : float
        Matrix yield shear strain for the Budiansky-Fleck kink-band model.
    name : str
        Human-readable material designation.

    Notes
    -----
    The compliance matrix in Voigt notation (engineering strains for shear)::

        S = [[1/E1,     -nu12/E1, -nu13/E1, 0,      0,      0     ],
             [-nu12/E1,  1/E2,    -nu23/E2, 0,      0,      0     ],
             [-nu13/E1, -nu23/E2,  1/E3,    0,      0,      0     ],
             [0,         0,        0,       1/G23,  0,      0     ],
             [0,         0,        0,       0,      1/G13,  0     ],
             [0,         0,        0,       0,      0,      1/G12 ]]
    """

    # --- Elastic constants (MPa / dimensionless) ---
    E1: float = 171_420.0
    E2: float = 9_080.0
    E3: float = 9_080.0
    G12: float = 5_290.0
    G13: float = 5_290.0
    G23: float = 3_970.0
    nu12: float = 0.32
    nu13: float = 0.32
    nu23: float = 0.43

    # --- Strength allowables (MPa) ---
    Xt: float = 2_326.0
    Xc: float = 1_200.0
    Yt: float = 62.3
    Yc: float = 199.8
    Zt: float = 62.3
    Zc: float = 199.8
    S12: float = 92.3
    S13: float = 92.3
    S23: float = 75.0

    # --- Hygrothermal coefficients ---
    alpha1: float = -0.5e-6
    alpha2: float = 26.0e-6
    alpha3: float = 26.0e-6
    beta1: float = 0.0
    beta2: float = 0.4
    beta3: float = 0.4

    # --- Kink-band parameter ---
    gamma_Y: float = 0.02

    # --- LaRC04/05 parameters ---
    GIc: float | None = None       # Mode I fracture toughness (N/mm)
    GIIc: float | None = None      # Mode II fracture toughness (N/mm)
    beta_shear: float = 3.2e-8        # Ramberg-Osgood nonlinear shear coeff (1/MPa³)
    # Fracture plane angle under pure transverse compression (degrees)
    alpha_0: float = 53.0

    # --- Cohesive-interface defaults (Mode I / Mode II for the
    # bilinear traction-separation law used by the CZM Phase 3 path).
    # ``sigma_max`` is the peak normal traction (Mode I) and ``tau_max``
    # is the peak shear traction (Mode II) on the ply-to-ply interface.
    # Values default to typical CFRP epoxy literature; per-material
    # overrides are supplied by ``MaterialLibrary._load_builtins``.
    sigma_max: float = 50.0           # MPa
    tau_max: float = 75.0             # MPa

    # --- Identifier ---
    name: str = "IM7_8552"

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Run validation checks after initialisation."""
        self.validate()

    def validate(self) -> None:
        """Validate material property consistency.

        Checks
        ------
        0. Every numeric property is finite (no NaN or infinity).
        1. All moduli and strengths are strictly positive.
        2. Optional LaRC04/05 properties are within their physical ranges.
        3. The 6x6 compliance matrix is positive-definite (all eigenvalues > 0).
           This implicitly enforces the orthotropic stability bounds on the
           Poisson ratios (e.g. ``|ν12| < sqrt(E1/E2)``); a user-supplied
           ν that drives the compliance non-physical fails here.

        Notes
        -----
        Poisson symmetry ``nu_ij / E_i == nu_ji / E_j`` is automatic — the
        dataclass only stores the major ratios (``nu12``, ``nu13``, ``nu23``)
        and derives the minor ratios from them via the symmetry relation
        (see :attr:`nu21`, :attr:`nu31`, :attr:`nu32`). A standalone
        symmetry check would compare a value against itself; the constraint
        is structurally guaranteed, not validated.

        Raises
        ------
        ValueError
            If any check fails.
        """
        # 0. Finiteness. The range checks below are comparisons, and
        # ``val <= 0`` is False for NaN, so a NaN strength used to pass and
        # come back as a NaN knockdown with no error; an infinite Poisson
        # ratio passed as well (its compliance eigenvalues are NaN) and
        # failed later in the solve as a singular stiffness matrix.
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == "name" or val is None:
                continue
            if not math.isfinite(val):
                raise ValueError(f"{f.name} must be finite, got {val}")

        # 1. Positivity
        for attr in ("E1", "E2", "E3", "G12", "G13", "G23",
                      "Xt", "Xc", "Yt", "Yc", "Zt", "Zc",
                      "S12", "S13", "S23", "gamma_Y",
                      "sigma_max", "tau_max"):
            val = getattr(self, attr)
            if val <= 0:
                raise ValueError(f"{attr} must be positive, got {val}")

        # 1b. Optional LaRC properties — positive when provided
        for attr in ("GIc", "GIIc"):
            val = getattr(self, attr)
            if val is not None and val <= 0:
                raise ValueError(f"{attr} must be positive when provided, got {val}")
        if self.beta_shear < 0:
            raise ValueError(f"beta_shear must be non-negative, got {self.beta_shear}")
        if not (0 < self.alpha_0 < 90):
            raise ValueError(f"alpha_0 must be in (0, 90) degrees, got {self.alpha_0}")

        # 2. Positive-definite compliance matrix. This catches Poisson values
        # that drive the elastic tensor non-physical (e.g. ν12 ≥ sqrt(E1/E2));
        # the standalone Poisson-symmetry check that used to live here was a
        # tautology — see the docstring above.
        S = self._build_compliance()
        eigvals = np.linalg.eigvalsh(S)
        if np.any(eigvals <= 0):
            raise ValueError(
                f"Compliance matrix is not positive-definite. "
                f"Eigenvalues: {eigvals}"
            )

    # ------------------------------------------------------------------
    # Matrix computations (cached)
    # ------------------------------------------------------------------

    def _build_compliance(self) -> np.ndarray:
        """Build the 6x6 compliance matrix [S] without caching.

        Returns
        -------
        np.ndarray
            Shape (6, 6). Voigt order: 11, 22, 33, 23, 13, 12.
        """
        S = np.zeros((6, 6), dtype=np.float64)

        S[0, 0] = 1.0 / self.E1
        S[1, 1] = 1.0 / self.E2
        S[2, 2] = 1.0 / self.E3
        S[3, 3] = 1.0 / self.G23
        S[4, 4] = 1.0 / self.G13
        S[5, 5] = 1.0 / self.G12

        S[0, 1] = S[1, 0] = -self.nu12 / self.E1
        S[0, 2] = S[2, 0] = -self.nu13 / self.E1
        S[1, 2] = S[2, 1] = -self.nu23 / self.E2

        return S

    @functools.cached_property
    def compliance_matrix(self) -> np.ndarray:
        """6x6 compliance matrix [S] in Voigt notation (11,22,33,23,13,12).

        Returns
        -------
        np.ndarray
            Shape (6, 6).  Units: 1/MPa for normal entries, 1/MPa for shear.
        """
        return self._build_compliance()

    @functools.cached_property
    def stiffness_matrix(self) -> np.ndarray:
        """6x6 stiffness matrix [C] = [S]^{-1}.

        Returns
        -------
        np.ndarray
            Shape (6, 6).  Units: MPa.
        """
        return np.linalg.inv(self.compliance_matrix)

    @functools.cached_property
    def reduced_stiffness(self) -> np.ndarray:
        """3x3 reduced stiffness matrix [Q] for plane-stress analysis.

        Plane-stress assumption: sigma_3 = tau_13 = tau_23 = 0.

        The non-zero components are::

            Q11 = E1 / (1 - nu12 * nu21)
            Q22 = E2 / (1 - nu12 * nu21)
            Q12 = nu12 * E2 / (1 - nu12 * nu21)
            Q66 = G12

        where nu21 = nu12 * E2 / E1.

        Returns
        -------
        np.ndarray
            Shape (3, 3) with ordering [11, 22, 12].
        """
        nu21 = self.nu12 * self.E2 / self.E1
        denom = 1.0 - self.nu12 * nu21

        Q = np.zeros((3, 3), dtype=np.float64)
        Q[0, 0] = self.E1 / denom
        Q[1, 1] = self.E2 / denom
        Q[0, 1] = Q[1, 0] = self.nu12 * self.E2 / denom
        Q[2, 2] = self.G12

        return Q

    # ------------------------------------------------------------------
    # Derived Poisson ratios
    # ------------------------------------------------------------------

    @property
    def nu21(self) -> float:
        """Minor Poisson's ratio nu21 from symmetry."""
        return self.nu12 * self.E2 / self.E1

    @property
    def nu31(self) -> float:
        """Minor Poisson's ratio nu31 from symmetry."""
        return self.nu13 * self.E3 / self.E1

    @property
    def nu32(self) -> float:
        """Minor Poisson's ratio nu32 from symmetry."""
        return self.nu23 * self.E3 / self.E2

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Convert material to a plain dictionary suitable for JSON serialisation."""
        return asdict(self)

    def blend(self, other: OrthotropicMaterial, w: float) -> OrthotropicMaterial:
        """Linear interpolation toward *other* by weight ``w`` in [0, 1].

        Returns a new material whose elastic constants and strength
        allowables are ``(1 - w) * self + w * other``.  Used for the
        graded resin-pocket transition (host fibre material at the lens
        boundary, ``w = 0``, smoothly to the neat resin at the lens
        centre, ``w = 1``), which removes the spurious stress
        concentration a binary fibre/resin jump produces.

        Parameters
        ----------
        other : OrthotropicMaterial
            Target material (reached at ``w = 1``).
        w : float
            Blend weight in [0, 1].

        Returns
        -------
        OrthotropicMaterial
            Interpolated material.  ``w = 0`` returns a copy of ``self``;
            ``w = 1`` a copy of ``other``.
        """
        w = float(min(max(w, 0.0), 1.0))
        if w <= 0.0:
            return replace(self)
        if w >= 1.0:
            return replace(other)
        a, b = self.to_dict(), other.to_dict()
        blended = dict(a)
        for k, av in a.items():
            bv = b.get(k)
            if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                blended[k] = (1.0 - w) * av + w * bv
        blended["name"] = f"{self.name}~{other.name}@{w:.2f}"
        return OrthotropicMaterial.from_dict(blended)

    @classmethod
    def isotropic(
        cls,
        E: float,
        nu: float,
        *,
        name: str = "isotropic",
        St: float = 80.0,
        Sc: float = 120.0,
        Ss: float = 50.0,
        GIc: float | None = 0.25,
        GIIc: float | None = 0.75,
    ) -> OrthotropicMaterial:
        """Build an isotropic material as a degenerate orthotropic card.

        Used for the resin-pocket zone (bulk epoxy filling the lens the
        machined cosine insert leaves at a wrinkle crest, Li et al. 2024):
        a soft, fibre-free inclusion with matrix-level strengths.  All
        three Young's moduli equal ``E``, all Poisson ratios equal ``nu``,
        and the shear moduli follow the isotropic relation
        ``G = E / (2 (1 + nu))``.

        Parameters
        ----------
        E : float
            Young's modulus (MPa).  Must be > 0.
        nu : float
            Poisson's ratio.  Must satisfy ``-1 < nu < 0.5`` for the
            isotropic stiffness to stay positive-definite.
        name : str, optional
            Material identifier.  Default ``"isotropic"``.
        St, Sc, Ss : float, optional
            Tensile, compressive and shear strength allowables (MPa)
            applied uniformly to every direction.  Defaults are typical
            cured-epoxy values (80 / 120 / 50 MPa).
        GIc, GIIc : float or None, optional
            Mode I / II fracture toughnesses (N/mm).  Defaults 0.25 / 0.75.

        Returns
        -------
        OrthotropicMaterial
            Isotropic material card.
        """
        if not (E > 0):
            raise ValueError(f"isotropic E must be > 0, got {E}")
        if not (-1.0 < nu < 0.5):
            raise ValueError(
                f"isotropic nu must be in (-1, 0.5), got {nu}"
            )
        G = E / (2.0 * (1.0 + nu))
        return cls(
            E1=E, E2=E, E3=E,
            G12=G, G13=G, G23=G,
            nu12=nu, nu13=nu, nu23=nu,
            Xt=St, Xc=Sc, Yt=St, Yc=Sc, Zt=St, Zc=Sc,
            S12=Ss, S13=Ss, S23=Ss,
            GIc=GIc, GIIc=GIIc,
            name=name,
        )

    @classmethod
    def from_constituents(
        cls,
        fiber: FiberProperties,
        matrix: MatrixProperties,
        Vf: float,
        *,
        xi_E2: float = 2.0,
        xi_G12: float = 1.0,
        name: str | None = None,
        strengths_from: OrthotropicMaterial | None = None,
    ) -> OrthotropicMaterial:
        """Build a ply card from its constituents and a fibre volume fraction.

        Applies the mixing rules of :mod:`wrinklefe.core.micromechanics`:
        rule of mixtures for ``E1``, ``nu12`` and ``nu23``, Halpin-Tsai for
        ``E2`` and ``G12``, and Schapery for the thermal expansion
        coefficients.  The ply is transversely isotropic about the fibre
        direction (``E3 = E2``, ``G13 = G12``, ``nu13 = nu12``,
        ``G23 = E2 / (2 (1 + nu23))``).

        Parameters
        ----------
        fiber : FiberProperties
            Transversely isotropic fibre constituent, e.g. from
            :data:`~wrinklefe.core.micromechanics.FIBER_PRESETS`.
        matrix : MatrixProperties
            Isotropic matrix constituent, e.g. from
            :data:`~wrinklefe.core.micromechanics.MATRIX_PRESETS` or
            :meth:`MatrixProperties.from_material
            <wrinklefe.core.micromechanics.MatrixProperties.from_material>`.
        Vf : float
            Fibre volume fraction, in [0, 1].
        xi_E2, xi_G12 : float, optional
            Halpin-Tsai reinforcement-geometry factors for ``E2`` and
            ``G12``.  Defaults 2.0 and 1.0 — the standard values for
            circular fibres in a unidirectional ply.
        name : str or None, optional
            Material identifier.  Defaults to
            ``"{fiber}_{matrix}_Vf{Vf:.2f}"``.
        strengths_from : OrthotropicMaterial or None, optional
            Reference ply whose **non-elastic** properties are carried over:
            the strength allowables (``Xt``, ``Xc``, ``Yt``, ``Yc``, ``Zt``,
            ``Zc``, ``S12``, ``S13``, ``S23``), the moisture-expansion
            coefficients, ``gamma_Y``, ``GIc``/``GIIc``, ``beta_shear``,
            ``alpha_0`` and the cohesive tractions.  ``None`` leaves the
            dataclass defaults.

        Returns
        -------
        OrthotropicMaterial
            The predicted ply.  Validation (including compliance
            positive-definiteness) runs as usual in ``__post_init__``.

        Raises
        ------
        ValueError
            If ``Vf`` is outside [0, 1], or the predicted constants fail
            :meth:`validate`.

        Notes
        -----
        ``nu23`` is the weakest of the predictions — the rule of mixtures
        under-predicts it by roughly 40 % against measured unidirectional
        plies (see :func:`~wrinklefe.core.micromechanics.nu23_rule_of_mixtures`).
        Override it on the returned card when a measured value exists.

        **Strengths are not predicted.**  None of these mixing rules maps
        ``Vf`` to a strength allowable — longitudinal strength is governed
        by fibre-strength statistics and misalignment, transverse and shear
        strengths by the matrix and the fibre-matrix interface.  The
        strengths on the returned card are copied from ``strengths_from``
        or left at the defaults; they do **not** track ``Vf``.  See the
        :mod:`~wrinklefe.core.micromechanics` module documentation.

        Examples
        --------
        >>> from wrinklefe.core.micromechanics import FIBER_PRESETS, MATRIX_PRESETS
        >>> ply = OrthotropicMaterial.from_constituents(
        ...     FIBER_PRESETS["IM10"], MATRIX_PRESETS["EPOXY_8552"], 0.60)
        >>> ply.name
        'IM10_EPOXY_8552_Vf0.60'
        >>> round(ply.E1 / 1000.0, 1)
        189.7
        """
        # Imported here rather than at module scope: micromechanics imports
        # this module for its return type, so a top-level import would be
        # circular.
        from wrinklefe.core.micromechanics import (
            alpha1_schapery,
            alpha2_schapery,
            e1_rule_of_mixtures,
            e2_halpin_tsai,
            g12_halpin_tsai,
            g23_transverse_isotropy,
            nu12_rule_of_mixtures,
            nu23_rule_of_mixtures,
        )

        E1 = e1_rule_of_mixtures(Vf, fiber, matrix)
        E2 = e2_halpin_tsai(Vf, fiber, matrix, xi=xi_E2)
        G12 = g12_halpin_tsai(Vf, fiber, matrix, xi=xi_G12)
        nu12 = nu12_rule_of_mixtures(Vf, fiber, matrix)
        nu23 = nu23_rule_of_mixtures(Vf, fiber, matrix)
        G23 = g23_transverse_isotropy(E2, nu23)
        alpha1 = alpha1_schapery(Vf, fiber, matrix)
        alpha2 = alpha2_schapery(Vf, fiber, matrix)

        carried: dict[str, float | None] = {}
        if strengths_from is not None:
            for attr in (
                "Xt", "Xc", "Yt", "Yc", "Zt", "Zc", "S12", "S13", "S23",
                "beta1", "beta2", "beta3", "gamma_Y",
                "GIc", "GIIc", "beta_shear", "alpha_0",
                "sigma_max", "tau_max",
            ):
                carried[attr] = getattr(strengths_from, attr)

        return cls(
            E1=E1, E2=E2, E3=E2,
            G12=G12, G13=G12, G23=G23,
            nu12=nu12, nu13=nu12, nu23=nu23,
            alpha1=alpha1, alpha2=alpha2, alpha3=alpha2,
            name=name if name is not None
            else f"{fiber.name}_{matrix.name}_Vf{Vf:.2f}",
            **carried,  # type: ignore[arg-type]
        )

    @classmethod
    def from_dict(cls, data: dict) -> OrthotropicMaterial:
        """Construct an OrthotropicMaterial from a dictionary.

        Parameters
        ----------
        data : dict
            Keys must match the dataclass field names.

        Returns
        -------
        OrthotropicMaterial
        """
        # Only pass keys that are valid field names to allow extra keys in JSON
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"OrthotropicMaterial(name={self.name!r}, "
            f"E1={self.E1:.0f}, E2={self.E2:.0f}, E3={self.E3:.0f}, "
            f"G12={self.G12:.0f}, nu12={self.nu12:.3f})"
        )


# ======================================================================
# MaterialLibrary
# ======================================================================

class MaterialLibrary:
    """Named collection of :class:`OrthotropicMaterial` instances.

    Provides sixteen built-in fibre-reinforced composite systems (carbon,
    S-glass, and aramid / epoxy) plus an isotropic neat-epoxy card for the
    resin-pocket zone, and supports JSON serialisation for user-defined
    materials.

    Built-in materials
    ------------------
    - ``AS4_3501_6`` : Hercules AS4 / 3501-6 (standard aerospace epoxy)
    - ``IM7_8552`` : Hexcel IM7 / 8552 (toughened epoxy, widely characterised)
    - ``T300_914`` : Toray T300 / Hexcel 914 (legacy European aerospace)
    - ``T700_2510`` : Toray T700SC / Cytec 2510 (OOA VBO system)
    - ``T700GC_2510_AGATE`` : Toray T700GC-12K-31E / #2510 unidirectional
      tape, AGATE allowables (Tomblin et al. 2002) as used by El-Hajjar &
      Petersen (2011) and Elhajjar & Shams (2016) (Dataset M)
    - ``T700_SHI2025`` : T700-class CFRP of Shi et al. (2025), Materials
      18:4503 (wrinkled-laminate compression; Dataset H)
    - ``UD_CFRP_PILATO2022`` : industrial UD carbon / epoxy ply of Pilato
      et al. (2022), Materials & Design 222:111055 (Dataset K)
    - ``YC300_LY5052`` : wet-laid YC300 carbon / LY5052 epoxy of Krishnappa &
      Gururaja (2024), Composites Part B 284:111688 (Dataset L)
    - ``AC318_S6C10`` : AC318 epoxy / S6C10-800 glass fibre, *moulded*
      realization (Li et al. 2026)
    - ``AC318_S6C10_vacbag`` : same prepreg, *vacuum-bag* realization
      (Li 2025; measured ``Xc = 335.5`` MPa, ``E1 = 50.8`` GPa)
    - ``T800S_M21`` : Hexcel T800S / M21 toughened epoxy (A350 / A400M primary)
    - ``T800_WANG2021`` : T800 / epoxy ply of Wang et al. (2021), Polymers
      13:3204 (Dataset D)
    - ``M21E_IMA`` : M21E / IMA-12K (measured ply card of Calvo et al.
      2023, Composite Structures 323:117498; Dataset I)
    - ``IM10_8552`` : Hexcel IM10 / 8552 (high-strain toughened epoxy)
    - ``IM6G_3501_6`` : Hercules IM6G / 3501-6 carbon / epoxy (Hsiao &
      Daniel 1996 wavy-UD compression study; Dataset G)
    - ``S2_GLASS_EPOXY`` : Generic S-2 glass / epoxy (MIL-HDBK-17 / CMH-17)
    - ``KEVLAR49_EPOXY`` : Generic Kevlar 49 / epoxy aramid system
    - ``EPOXY_S6C10`` : Isotropic neat-epoxy card (the fibre-free resin
      lens at a machined wrinkle crest; built via
      :meth:`OrthotropicMaterial.isotropic`)

    Examples
    --------
    >>> lib = MaterialLibrary()
    >>> mat = lib.get("IM7_8552")
    >>> mat.E1
    171420.0
    >>> sorted(lib.list_names())  # doctest: +NORMALIZE_WHITESPACE
    ['AC318_S6C10', 'AC318_S6C10_vacbag', 'AS4_3501_6', 'EPOXY_S6C10',
     'IM10_8552', 'IM6G_3501_6', 'IM7_8552', 'KEVLAR49_EPOXY',
     'M21E_IMA', 'S2_GLASS_EPOXY', 'T300_914', 'T700GC_2510_AGATE',
     'T700_2510', 'T700_SHI2025', 'T800S_M21', 'T800_WANG2021',
     'UD_CFRP_PILATO2022', 'YC300_LY5052']
    """

    def __init__(self) -> None:
        self._materials: dict[str, OrthotropicMaterial] = {}
        self._load_builtins()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, name: str) -> OrthotropicMaterial:
        """Retrieve a material by name.

        Parameters
        ----------
        name : str
            Case-sensitive material name.

        Returns
        -------
        OrthotropicMaterial

        Raises
        ------
        KeyError
            If the name is not in the library.
        """
        if name not in self._materials:
            raise KeyError(
                f"Material '{name}' not found. "
                f"Available: {self.list_names()}"
            )
        return self._materials[name]

    def add(self, material: OrthotropicMaterial) -> None:
        """Add or replace a material in the library.

        Parameters
        ----------
        material : OrthotropicMaterial
            The material to register.  Its ``name`` attribute is used as the
            dictionary key.
        """
        self._materials[material.name] = material

    def list_names(self) -> list[str]:
        """Return a sorted list of all material names in the library.

        Returns
        -------
        list of str
        """
        return sorted(self._materials.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._materials

    def __len__(self) -> int:
        return len(self._materials)

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialise the entire library to a JSON string.

        Parameters
        ----------
        path : str or Path, optional
            If given, the JSON is also written to this file.

        Returns
        -------
        str
            JSON text.
        """
        data = {
            name: mat.to_dict() for name, mat in self._materials.items()
        }
        text = json.dumps(data, indent=2, sort_keys=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> MaterialLibrary:
        """Create a library from a JSON file or string.

        If *source* is a path to an existing file it is read; otherwise
        it is interpreted as a JSON string.  The built-in materials are
        loaded first, then the JSON entries are added (overwriting
        built-ins with the same name).

        Parameters
        ----------
        source : str or Path
            File path or raw JSON text.

        Returns
        -------
        MaterialLibrary
        """
        lib = cls()
        text = str(source)
        # Text is recognised by its brace: asking the file system about it
        # fails when it is longer than a file name may be.
        if isinstance(source, Path) or not text.lstrip().startswith("{"):
            path = Path(source)
            if path.is_file():
                text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        for name, mat_dict in data.items():
            mat_dict.setdefault("name", name)
            lib.add(OrthotropicMaterial.from_dict(mat_dict))
        return lib

    # ------------------------------------------------------------------
    # Built-in materials
    # ------------------------------------------------------------------

    def _load_builtins(self) -> None:
        """Register the built-in material systems (carbon/epoxy, glass/epoxy,
        and aramid/epoxy reference systems)."""

        # 1. AS4 / 3501-6  (Soden et al. 1998; MIL-HDBK-17)
        #    Cohesive defaults: sigma_max=60, tau_max=80 (typical AS4-
        #    epoxy interface values; spec).  GIc/GIIc kept at the legacy
        #    library values to preserve backwards compatibility with
        #    onset-KD regression tests.
        self.add(OrthotropicMaterial(
            name="AS4_3501_6",
            E1=126_000.0, E2=11_000.0, E3=11_000.0,
            G12=6_600.0, G13=6_600.0, G23=3_930.0,
            nu12=0.28, nu13=0.28, nu23=0.40,
            Xt=1_950.0, Xc=1_480.0,
            Yt=48.0, Yc=200.0,
            Zt=48.0, Zc=200.0,
            S12=79.0, S13=79.0, S23=57.0,
            alpha1=-1.0e-6, alpha2=26.0e-6, alpha3=26.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.20, GIIc=0.80, beta_shear=2.5e-8, alpha_0=53.0,
            sigma_max=60.0, tau_max=80.0,
        ))

        # 2. IM7 / 8552  (Camanho et al. 2007; Hexcel data sheets)
        #    Also the default of OrthotropicMaterial.  Cohesive defaults
        #    sigma_max=80, tau_max=90 per Camanho & Davila (NASA/TM-
        #    2002-211737, Table 1).  GIc/GIIc kept at the legacy library
        #    values to preserve backwards compatibility.
        self.add(OrthotropicMaterial(
            GIc=0.28, GIIc=0.79,
            sigma_max=80.0, tau_max=90.0,
        ))

        # 3. T300 / 914  (Soden et al. 1998; WWFE-I benchmark)
        #    Cohesive defaults: sigma_max=50, tau_max=70 (typical T300-
        #    epoxy interface values; spec).  GIc/GIIc kept at the legacy
        #    library values.
        self.add(OrthotropicMaterial(
            name="T300_914",
            E1=138_000.0, E2=11_000.0, E3=11_000.0,
            G12=5_500.0, G13=5_500.0, G23=3_930.0,
            nu12=0.28, nu13=0.28, nu23=0.40,
            Xt=1_500.0, Xc=900.0,
            Yt=27.0, Yc=200.0,
            Zt=27.0, Zc=200.0,
            S12=80.0, S13=80.0, S23=60.0,
            alpha1=-0.7e-6, alpha2=25.0e-6, alpha3=25.0e-6,
            beta1=0.0, beta2=0.35, beta3=0.35,
            gamma_Y=0.02,
            GIc=0.15, GIIc=0.45, alpha_0=53.0,
            sigma_max=50.0, tau_max=70.0,
        ))

        # 4. T700SC / 2510  (Cytec CYCOM 2510 OOA VBO system)
        #    Cohesive defaults: generic CFRP epoxy — no published value
        #    found specifically for T700/2510; fall back to typical CFRP
        #    interface strengths (sigma_max=50, tau_max=75 from spec).
        self.add(OrthotropicMaterial(
            name="T700_2510",
            E1=132_000.0, E2=10_300.0, E3=10_300.0,
            G12=5_700.0, G13=5_700.0, G23=3_770.0,
            nu12=0.30, nu13=0.30, nu23=0.40,
            Xt=2_400.0, Xc=1_300.0,
            Yt=55.0, Yc=230.0,
            Zt=55.0, Zc=230.0,
            S12=89.0, S13=89.0, S23=65.0,
            alpha1=-0.6e-6, alpha2=28.0e-6, alpha3=28.0e-6,
            beta1=0.0, beta2=0.38, beta3=0.38,
            gamma_Y=0.02,
            GIc=0.23, GIIc=0.90, alpha_0=53.0,
            sigma_max=50.0, tau_max=75.0,
        ))

        # 4b. T700-class CFRP of Shi et al. (2025)  (Dataset H).
        #     Vendor UD-lamina properties from Tables 2-3 of Shi, Yang,
        #     Sun, Zheng, Qian, Wang & Song (2025), Materials 18:4503,
        #     DOI 10.3390/ma18194503 (CC BY): the wrinkled-laminate
        #     compression dataset (20 plies x 0.19 mm, one-sided surface
        #     trough).  The paper's own multiscale FE used these values
        #     and matched its experiments within 9 %.  Notes:
        #     - The paper lists G23 = G12 = 4.5 GPa with nu23 = 0.35
        #       (not transversely isotropic); kept as published.
        #     - Measured pristine UD strength is 865.7 MPa (ASTM D6641,
        #       clamped ends) vs the vendor Xc = 1450 — the dataset's
        #       measured knockdowns are ratios to the measured pristine,
        #       recorded as pristine_strength_MPa in the ledger.
        #     - CTEs / cohesive / toughness values are NOT reported in
        #       the paper: CTEs are typical CFRP (no thermal load in the
        #       dataset); GIc/GIIc are typical T700-class/epoxy literature
        #       values (same openly-generic approach as T700_2510), NOT
        #       from the paper — they set LaRC05's in-situ strengths and
        #       CZM capability; cohesive strengths generic.
        self.add(OrthotropicMaterial(
            name="T700_SHI2025",
            E1=145_000.0, E2=8_500.0, E3=8_500.0,
            G12=4_500.0, G13=4_500.0, G23=4_500.0,
            nu12=0.30, nu13=0.30, nu23=0.35,
            Xt=2_700.0, Xc=1_450.0,
            Yt=90.0, Yc=200.0,
            Zt=90.0, Zc=200.0,
            S12=110.0, S13=110.0, S23=110.0,
            alpha1=-0.5e-6, alpha2=28.0e-6, alpha3=28.0e-6,
            beta1=0.0, beta2=0.38, beta3=0.38,
            gamma_Y=0.02,
            GIc=0.25, GIIc=0.90, alpha_0=53.0,
            sigma_max=50.0, tau_max=75.0,
        ))

        # 4c. Industrial UD CFRP of Pilato et al. (2022)  (Dataset K).
        #     Unnamed industrial carbon/epoxy UD ply from Tables 1-3 of
        #     Pilato, Butler, Trevarthen & Lunt (2022), Materials & Design
        #     222:111055, DOI 10.1016/j.matdes.2022.111055 (CC BY): E1 115,
        #     E2 7.5, G12 3.2, G23 2.59 GPa, nu12 0.30, nu23 0.45; Xt 1873,
        #     Xc 754, Yt 42, Yc 213, S12 77 MPa (Table 3); delamination
        #     properties sigma_I 42, sigma_II 73 MPa, GIc 0.26, GIIc 1.002
        #     N/mm (Table 2).  The laminate also has two woven 0/90 plies
        #     (E 63 GPa, Xc 370 MPa); the Dataset K recipe models each as a
        #     0/90 pair of this UD card.  Not reported, so generic: Z = Y,
        #     S13 = S12, S23 estimated, CTEs typical CFRP.
        self.add(OrthotropicMaterial(
            name="UD_CFRP_PILATO2022",
            E1=115_000.0, E2=7_500.0, E3=7_500.0,
            G12=3_200.0, G13=3_200.0, G23=2_590.0,
            nu12=0.30, nu13=0.30, nu23=0.45,
            Xt=1_873.0, Xc=754.0,
            Yt=42.0, Yc=213.0,
            Zt=42.0, Zc=213.0,
            S12=77.0, S13=77.0, S23=60.0,
            alpha1=-0.4e-6, alpha2=28.0e-6, alpha3=28.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.26, GIIc=1.002, alpha_0=53.0,
            sigma_max=42.0, tau_max=73.0,
        ))

        # 4d. YC300 / LY5052 UD carbon of Krishnappa & Gururaja (2024)
        #     (Dataset L).  Wet-laid YC300 12K carbon fabric in LY5052 /
        #     HY5052 epoxy, Vf 0.46, 4.2% porosity: Krishnappa & Gururaja
        #     (2024), Composites Part B 284:111688, DOI
        #     10.1016/j.compositesb.2024.111688.  MEASURED: E1 98 GPa
        #     (laminate compressive modulus, strain gauge), Xc 432.7 MPa
        #     (pristine [0]_8 compression, CLC), and from the [+/-45]_4s
        #     shear test (Appendix C) G12 3.94 GPa, shear strength 40.83 MPa
        #     and shear yield strain 1.08% (gamma_Y).  NOT reported, so
        #     typical values for a low-Vf wet-laid carbon/epoxy and
        #     approximate: E2, nu, Xt, Y, Z, S23, CTEs, toughness, cohesive
        #     strengths.  The dataset is compression-only.
        self.add(OrthotropicMaterial(
            name="YC300_LY5052",
            E1=98_000.0, E2=6_500.0, E3=6_500.0,
            G12=3_940.0, G13=3_940.0, G23=2_500.0,
            nu12=0.30, nu13=0.30, nu23=0.40,
            Xt=1_500.0, Xc=432.7,
            Yt=35.0, Yc=130.0,
            Zt=35.0, Zc=130.0,
            S12=40.83, S13=40.83, S23=30.0,
            alpha1=-0.3e-6, alpha2=30.0e-6, alpha3=30.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.0108,
            GIc=0.25, GIIc=0.80, alpha_0=53.0,
            sigma_max=35.0, tau_max=40.0,
        ))

        # 4e. T700GC-12K-31E / #2510 UD tape, AGATE allowables
        #     (Dataset M).  Tomblin, Sherraden, Seneviratne & Raju (2002),
        #     AGATE report AGATE-WP3.3-033051-132 (NIAR), as tabulated by
        #     El-Hajjar & Petersen (2011), Compos. Struct. 93:2400, Table 1
        #     (E1 124.82, E2 8.405, nu12 0.309, G12 4.22 GPa) and Shams &
        #     Elhajjar (2015), CEAS Aeronaut. J. 6:541, Table 1 (strengths
        #     F1t 314.4, F2t 7.09, F1c 209.1, F2c 28.8, F12 22.4 ksi; GIc
        #     217, GII = GIII 586 J/m^2; cohesive tractions 0.049 GPa).
        #     The press-claved coupons of Dataset M were cut from this
        #     prepreg.  Typical, not reported: E3 = E2, G13 = G12, G23
        #     (from nu23 0.40), S23, Z = Y, CTEs, gamma_Y.  Kept separate
        #     from the generic T700_2510 card so Datasets A/B do not move.
        self.add(OrthotropicMaterial(
            name="T700GC_2510_AGATE",
            E1=124_820.0, E2=8_405.0, E3=8_405.0,
            G12=4_220.0, G13=4_220.0, G23=3_000.0,
            nu12=0.309, nu13=0.309, nu23=0.40,
            Xt=2_168.0, Xc=1_442.0,
            Yt=48.9, Yc=198.6,
            Zt=48.9, Zc=198.6,
            S12=154.4, S13=154.4, S23=65.0,
            alpha1=-0.3e-6, alpha2=30.0e-6, alpha3=30.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.217, GIIc=0.586, alpha_0=53.0,
            sigma_max=49.0, tau_max=49.0,
        ))

        # 5. AC318 / S6C10-800  (epoxy resin / glass-fibre tape, in that
        #    order; Li et al. 2026)
        #    Constituent properties from Table 1 of Li et al. (2026),
        #    Composites Part A 205:109719.  Composite-level properties
        #    computed via micromechanics at Vf ≈ 0.60, validated against
        #    E1 ≈ 58 GPa from Fig. 12b (pristine compression modulus).
        #    The same group gives Vf ≈ 0.56 for this prepreg (Li et al.
        #    2027, Acta Mech. Sin. 43:760364, Sect. 2.1); the card keeps
        #    the 0.60 it was built on.
        #    Shear values (S12 = S13 = 60 MPa, G12 = G13 = 5.5 GPa, tau_max =
        #    90 MPa) are typical or micromechanics values, not measurements.
        #    Measured in-plane values for this prepreg (ASTM D3518, room
        #    temperature, dry; cure route not stated): S12 = 65.8 MPa, G12 =
        #    4.30 GPa (Wang et al. 2022, Polymers 14:3514, DOI
        #    10.3390/polym14173514).  Not adopted: that set also differs in
        #    E2, Yt, Yc, Xt and Xc, and the FE validation is pinned to the
        #    values here.  Do not enter short-beam results (75.8-79.1 MPa,
        #    4.70 GPa; Li et al. 2027): ASTM D2344 gives an apparent,
        #    thickness-dependent strength for quality control, not S12, S13
        #    or tau_max.  The vacuum-bag card below shares these values.
        #    Xc = 830 MPa has no source in the papers.  Dataset E's source
        #    papers give the supplier's 1216 MPa (2 mm coupons; Li et al.
        #    2023, Mater. Des. 231:112079, Table 3, also in Wang et al.
        #    2022), and since December 2026 Dataset E's measured knockdowns
        #    are scored against that value (validation/plot_all_validation.py).
        #    The card is left as it is until it is rebuilt as a whole: its
        #    Xc sets the FE's initial fibre misalignment and every
        #    strength in MPa that an analysis of this material reports.
        #    Cohesive defaults: sigma_max=70, tau_max=90 (typical glass-
        #    fiber/epoxy interface; spec).  GIc/GIIc kept at the legacy
        #    library values.
        self.add(OrthotropicMaterial(
            name="AC318_S6C10",
            E1=58_000.0, E2=12_000.0, E3=12_000.0,
            G12=5_500.0, G13=5_500.0, G23=4_000.0,
            nu12=0.28, nu13=0.28, nu23=0.40,
            Xt=1_200.0, Xc=830.0,
            Yt=40.0, Yc=150.0,
            Zt=40.0, Zc=150.0,
            S12=60.0, S13=60.0, S23=45.0,
            alpha1=5.0e-6, alpha2=25.0e-6, alpha3=25.0e-6,
            beta1=0.0, beta2=0.3, beta3=0.3,
            gamma_Y=0.02,
            GIc=0.25, GIIc=0.75, alpha_0=53.0,
            sigma_max=70.0, tau_max=90.0,
        ))

        # 5b. Neat epoxy of the AC318/S6C10-800 prepreg (resin-pocket zone
        #     for Li 2024/2025 UD glass datasets).  The resin is AC318;
        #     the card is named after the fibre, and the name is kept
        #     because saved configurations use it.  The machined cosine resin insert that
        #     creates the wrinkle is co-cured bulk epoxy, so the lens it
        #     leaves at the crest is fibre-free matrix.  Isotropic:
        #     E ≈ 3.5 GPa, nu ≈ 0.35 (typical cured aerospace epoxy),
        #     matrix-level strengths consistent with the AC318_S6C10
        #     card's transverse allowables (Yt 40 / Yc 150 / S 60 MPa).  Built via the
        #     isotropic constructor so the degenerate-orthotropic card
        #     stays positive-definite.
        self.add(OrthotropicMaterial.isotropic(
            3_500.0, 0.35,
            name="EPOXY_S6C10",
            St=40.0, Sc=150.0, Ss=60.0,
            GIc=0.25, GIIc=0.75,
        ))

        # 5c. AC318 / S6C10-800 — vacuum-bag realization (Li 2025,
        #     Dataset F).  Same prepreg as the moulded AC318_S6C10 card
        #     (Dataset E) but oven-cured under a 1 bar vacuum bag rather
        #     than 2.9 MPa mould, giving lower consolidation: MEASURED
        #     pristine modulus E1 = 50.8 GPa and MEASURED pristine
        #     compressive strength Xc = 335.5 MPa (far below the moulded
        #     laminate's; see the note on Xc above).  E2/G12/Yt/... are
        #     inherited from the AC318_S6C10 card
        #     (no separate vacuum-bag measurements) and are approximate.
        #     The two realizations cannot share a normalization — F's
        #     335.5 plate gives KD > 1 for every E specimen (see
        #     docs/internal/VALIDATION.md, Dataset E).
        self.add(OrthotropicMaterial(
            name="AC318_S6C10_vacbag",
            E1=50_800.0, E2=12_000.0, E3=12_000.0,
            G12=5_500.0, G13=5_500.0, G23=4_000.0,
            nu12=0.28, nu13=0.28, nu23=0.40,
            Xt=1_200.0, Xc=335.5,
            Yt=40.0, Yc=150.0,
            Zt=40.0, Zc=150.0,
            S12=60.0, S13=60.0, S23=45.0,
            alpha1=5.0e-6, alpha2=25.0e-6, alpha3=25.0e-6,
            beta1=0.0, beta2=0.3, beta3=0.3,
            gamma_Y=0.02,
            GIc=0.25, GIIc=0.75, alpha_0=53.0,
            sigma_max=70.0, tau_max=90.0,
        ))

        # 6. T800S / M21  (Hexcel T800S fibre / M21 toughened epoxy).
        #    Properties from Hexcel HexPly M21 product data sheet and the
        #    open characterisation in Catalanotti, Camanho & Marques (2013)
        #    "Three-dimensional failure criteria for fibre-reinforced
        #    laminates", Composite Structures 95:63-79 (Table 1) and
        #    Vogler, Camanho et al. (2013) "Modelling the inelastic
        #    deformation and fracture of polymer composites — Part II",
        #    Mech. Mater. 59:43-58.  Vf ≈ 0.59.
        self.add(OrthotropicMaterial(
            name="T800S_M21",
            E1=157_000.0, E2=8_500.0, E3=8_500.0,
            G12=4_200.0, G13=4_200.0, G23=2_800.0,
            nu12=0.35, nu13=0.35, nu23=0.50,
            Xt=2_950.0, Xc=1_680.0,
            Yt=70.0, Yc=290.0,
            Zt=70.0, Zc=290.0,
            S12=98.0, S13=98.0, S23=80.0,
            alpha1=-0.4e-6, alpha2=30.0e-6, alpha3=30.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.21, GIIc=0.77, alpha_0=53.0,
            sigma_max=80.0, tau_max=90.0,
        ))

        # 6a. T800 / epoxy  (Wang et al. 2021; Dataset D).
        #     Ply properties of the wrinkled compression coupons of Wang,
        #     Zhu, Li, Zhou & Yi (2021), Polymers 13(19):3204: E1 142.5,
        #     E2 8.54, G12 4.34 GPa, nu12 0.32, Xt 2737, Xc 1585, Yt 86.4,
        #     S12 110 MPa. Every other field is inherited from the
        #     T800S_M21 card above (transverse compression, the
        #     through-thickness shear terms, CTEs, toughness, cohesive
        #     strengths) and is approximate; no closed-form knockdown
        #     reads one of them.
        self.add(OrthotropicMaterial(
            name="T800_WANG2021",
            E1=142_500.0, E2=8_540.0, E3=8_540.0,
            G12=4_340.0, G13=4_340.0, G23=2_800.0,
            nu12=0.32, nu13=0.32, nu23=0.50,
            Xt=2_737.0, Xc=1_585.0,
            Yt=86.4, Yc=290.0,
            Zt=86.4, Zc=290.0,
            S12=110.0, S13=110.0, S23=80.0,
            alpha1=-0.4e-6, alpha2=30.0e-6, alpha3=30.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.21, GIIc=0.77, alpha_0=53.0,
            sigma_max=80.0, tau_max=90.0,
        ))

        # 6b. M21E / IMA-12K  (Calvo et al. 2023; Dataset I).
        #     Titania M21E/34%/UD194/IMA-12K prepreg. MEASURED ply
        #     properties from Table 2 of Calvo, Quinonero-Moya, Feito,
        #     Miguelez et al. (2023), Composite Structures 323:117498 (DIC
        #     + extensometer, ASTM D3039/D3518): E1 167, E2 9.5, G12 5.8
        #     GPa, nu12 0.21, Xt 2938, Yt 53, S12 145 MPa. Every field the
        #     paper does not report is inherited from the M21-family card
        #     T800S_M21 above (compression strengths, through-thickness
        #     terms, CTEs, toughness, cohesive strengths) and is
        #     approximate; the dataset is tension, so Xc does not enter it.
        self.add(OrthotropicMaterial(
            name="M21E_IMA",
            E1=167_000.0, E2=9_500.0, E3=9_500.0,
            G12=5_800.0, G13=5_800.0, G23=2_800.0,
            nu12=0.21, nu13=0.21, nu23=0.50,
            Xt=2_938.0, Xc=1_680.0,
            Yt=53.0, Yc=290.0,
            Zt=53.0, Zc=290.0,
            S12=145.0, S13=145.0, S23=80.0,
            alpha1=-0.4e-6, alpha2=30.0e-6, alpha3=30.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.21, GIIc=0.77, alpha_0=53.0,
            sigma_max=80.0, tau_max=90.0,
        ))

        # 7. IM10 / 8552  (Hexcel IM10 fibre / 8552 toughened epoxy).
        #    Hexcel IM10 product data sheet (fibre Ef ≈ 310 GPa, Xt_fibre ≈
        #    6964 MPa) with HexPly 8552 matrix properties.  Lamina-level
        #    values are bracketed by Lopes et al. (2007) "Physically-sound
        #    simulation of low-velocity impact on fiber reinforced laminates"
        #    and Hexcel IM10/8552 prepreg datasheet (Table 1, 60% Vf cured
        #    ply properties).
        self.add(OrthotropicMaterial(
            name="IM10_8552",
            E1=185_000.0, E2=9_400.0, E3=9_400.0,
            G12=5_500.0, G13=5_500.0, G23=3_900.0,
            nu12=0.32, nu13=0.32, nu23=0.43,
            Xt=3_310.0, Xc=1_690.0,
            Yt=63.0, Yc=240.0,
            Zt=63.0, Zc=240.0,
            S12=95.0, S13=95.0, S23=75.0,
            alpha1=-0.4e-6, alpha2=26.0e-6, alpha3=26.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.28, GIIc=0.79, alpha_0=53.0,
            sigma_max=80.0, tau_max=90.0,
        ))

        # 7b. IM6G / 3501-6  (Hercules IM6G carbon / 3501-6 epoxy).
        #     Lamina properties from Hsiao & Daniel (1996) "Effect of fiber
        #     waviness on stiffness and strength reduction of unidirectional
        #     composites under compressive loading", Compos. Sci. Technol.
        #     56(5):581-593, Table 1 (Vf 0.66).  E3/G13/nu13 set by
        #     transverse isotropy; G23 ~= E2 / (2(1+nu23)); Z = transverse
        #     allowables; S23 estimated.  Cohesive defaults: brittle 3501-6
        #     epoxy interface (sigma_max=60, tau_max=90; spec).  This is the
        #     material card for Dataset G of the validation database.
        self.add(OrthotropicMaterial(
            name="IM6G_3501_6",
            E1=169_000.0, E2=9_000.0, E3=9_000.0,
            G12=6_500.0, G13=6_500.0, G23=3_200.0,
            nu12=0.31, nu13=0.31, nu23=0.40,
            Xt=2_236.0, Xc=1_682.0,
            Yt=46.2, Yc=213.0,
            Zt=46.2, Zc=213.0,
            S12=72.8, S13=72.8, S23=50.0,
            alpha1=-0.4e-6, alpha2=26.0e-6, alpha3=26.0e-6,
            beta1=0.0, beta2=0.4, beta3=0.4,
            gamma_Y=0.02,
            GIc=0.10, GIIc=0.45, alpha_0=53.0,
            sigma_max=60.0, tau_max=90.0,
        ))

        # 8. S-2 Glass / Epoxy  (generic).
        #    Reference values from MIL-HDBK-17-3F / CMH-17 Vol 2 (S-2 glass
        #    laminate tables) and Daniel & Ishai (2006) "Engineering
        #    Mechanics of Composite Materials", 2nd ed., Table A.4.
        #    Representative cured-ply values at Vf ≈ 0.60.
        #    Interlaminar fracture toughness: glass/epoxy is markedly tougher
        #    than carbon/epoxy (published GIc ≈ 0.4–1.0 N/mm, GIIc ≈ 2–4×
        #    GIc); GIc = 0.8, GIIc = 2.0 N/mm are representative values in
        #    that range (CMH-17 Vol 2 / Daniel & Ishai 2006), consistent
        #    with the ~2.5× GIIc/GIc ratio of the carbon presets above.
        self.add(OrthotropicMaterial(
            name="S2_GLASS_EPOXY",
            E1=52_000.0, E2=19_000.0, E3=19_000.0,
            G12=6_700.0, G13=6_700.0, G23=6_500.0,
            nu12=0.30, nu13=0.30, nu23=0.46,
            Xt=1_700.0, Xc=970.0,
            Yt=49.0, Yc=158.0,
            Zt=49.0, Zc=158.0,
            S12=83.0, S13=83.0, S23=60.0,
            alpha1=6.6e-6, alpha2=19.7e-6, alpha3=19.7e-6,
            beta1=0.0, beta2=0.3, beta3=0.3,
            gamma_Y=0.02,
            GIc=0.80, GIIc=2.00, alpha_0=53.0,
            sigma_max=70.0, tau_max=90.0,
        ))

        # 9. Kevlar 49 / Epoxy  (generic aramid).
        #    Reference values from Daniel & Ishai (2006) Table A.4 and
        #    Kaw (2005) "Mechanics of Composite Materials", 2nd ed.,
        #    Table 2.2.  Representative cured-ply values at Vf ≈ 0.60.
        #    Note: longitudinal compressive strength of aramid prepregs
        #    is markedly lower than tensile because of fibre kinking.
        #    Interlaminar fracture toughness: aramid/epoxy GIc ≈ 0.3–0.6
        #    N/mm (moderate matrix-dominated Mode I, raised by fibre
        #    bridging); GIc = 0.4, GIIc = 1.0 N/mm are representative values
        #    in that range (Daniel & Ishai 2006), at the ~2.5× GIIc/GIc
        #    ratio of the other presets.
        self.add(OrthotropicMaterial(
            name="KEVLAR49_EPOXY",
            E1=76_000.0, E2=5_500.0, E3=5_500.0,
            G12=2_300.0, G13=2_300.0, G23=1_800.0,
            nu12=0.34, nu13=0.34, nu23=0.50,
            Xt=1_400.0, Xc=235.0,
            Yt=12.0, Yc=53.0,
            Zt=12.0, Zc=53.0,
            S12=34.0, S13=34.0, S23=25.0,
            alpha1=-4.0e-6, alpha2=79.0e-6, alpha3=79.0e-6,
            beta1=0.0, beta2=0.6, beta3=0.6,
            gamma_Y=0.02,
            GIc=0.40, GIIc=1.00, alpha_0=53.0,
            sigma_max=40.0, tau_max=70.0,
        ))



    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"MaterialLibrary({self.list_names()})"
