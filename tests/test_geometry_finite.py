"""Wrinkle and mesh geometry reject NaN and infinite dimensions.

The constructors checked only signs (``if width <= 0: raise``), and every
comparison with NaN is False.  So before this:

* a NaN amplitude, wavelength, width or centre built a wrinkle profile
  whose every displacement and angle was NaN, and an infinite amplitude
  gave a 90-degree maximum angle;
* a NaN or infinite ``WrinkleSurface3D`` width or span was accepted;
* a NaN or infinite ``WrinkleMesh`` length built a mesh of non-finite
  nodes (with only a logged warning), and a non-integer element count
  failed later, in ``generate()``;
* ``phase_from_offset`` and ``predict_from_geometry`` returned NaN.

``AnalysisConfig`` already rejected these, so an analysis was never
affected; this covers the classes used directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from wrinklefe.core._checks import require_count, require_finite
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.mesh import WrinkleMesh
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.penetration_gate import (
    GATE_LI2025_VACBAG,
    predict_from_geometry,
)
from wrinklefe.core.wrinkle import (
    GaussianBump,
    GaussianSinusoidal,
    PureSinusoidal,
    RectangularSinusoidal,
    TriangularSinusoidal,
    WrinkleSurface3D,
)

NON_FINITE = [np.nan, np.inf, -np.inf]
PROFILES = [
    GaussianSinusoidal,
    RectangularSinusoidal,
    TriangularSinusoidal,
    PureSinusoidal,
    GaussianBump,
]
GOOD = {"amplitude": 0.3, "wavelength": 16.0, "width": 12.0, "center": 5.0}


class TestHelpers:
    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({}, "x must be finite, got nan"),
            ({"minimum": 0.0}, "x must be finite and non-negative, got nan"),
            ({"minimum": 0.0, "strict": True},
             "x must be finite and positive, got nan"),
            ({"minimum": 2.0}, "x must be finite and >= 2, got nan"),
            ({"minimum": 2.0, "strict": True},
             "x must be finite and > 2, got nan"),
        ],
    )
    def test_require_finite_messages(self, kwargs, message):
        with pytest.raises(ValueError) as exc:
            require_finite("x", float("nan"), **kwargs)
        assert str(exc.value) == message

    def test_require_finite_bounds(self):
        require_finite("x", 0.0, 0.0)
        require_finite("x", -1e300)
        with pytest.raises(ValueError):
            require_finite("x", 0.0, 0.0, strict=True)
        with pytest.raises(ValueError):
            require_finite("x", -1e-300, 0.0)

    def test_require_count(self):
        require_count("n", np.int64(3), 1)
        with pytest.raises(ValueError, match="n must be >= 1, got 0"):
            require_count("n", 0, 1)
        for bad in (2.0, True, "3", None):
            with pytest.raises(TypeError, match="n must be an integer"):
                require_count("n", bad, 1)


class TestWrinkleProfiles:
    @pytest.mark.parametrize("cls", PROFILES)
    @pytest.mark.parametrize("name", list(GOOD))
    @pytest.mark.parametrize("value", NON_FINITE)
    def test_non_finite_dimension_is_rejected(self, cls, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            cls(**{**GOOD, name: value})

    @pytest.mark.parametrize("cls", PROFILES)
    def test_valid_dimensions_still_accepted(self, cls):
        p = cls(**{**GOOD, "amplitude": 0.0})
        assert p.max_angle() == 0.0
        assert np.isfinite(cls(**GOOD).max_angle())

    @pytest.mark.parametrize(
        "name, value", [("amplitude", -0.1), ("wavelength", 0.0), ("width", -1.0)]
    )
    def test_out_of_range_still_rejected(self, name, value):
        with pytest.raises(ValueError, match=name):
            GaussianSinusoidal(**{**GOOD, name: value})


class TestSurface:
    @pytest.mark.parametrize("name", ["width_y", "span_y"])
    @pytest.mark.parametrize("value", [*NON_FINITE, 0.0])
    def test_bad_transverse_dimension_is_rejected(self, name, value):
        prof = GaussianSinusoidal(**GOOD)
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            WrinkleSurface3D(prof, "gaussian_decay", **{name: value})


class TestMesh:
    @pytest.fixture
    def laminate(self):
        return Laminate.from_angles([0, 90, 90, 0], OrthotropicMaterial(), 0.183)

    @pytest.mark.parametrize("name", ["Lx", "Ly"])
    @pytest.mark.parametrize("value", NON_FINITE)
    def test_non_finite_length_is_rejected(self, laminate, name, value):
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            WrinkleMesh(laminate, **{name: value})

    @pytest.mark.parametrize("name", ["nx", "ny", "nz_per_ply"])
    def test_non_integer_count_is_rejected_at_construction(self, laminate, name):
        with pytest.raises(TypeError, match=f"{name} must be an integer"):
            WrinkleMesh(laminate, **{name: 2.5})

    def test_numpy_integer_counts_are_accepted(self, laminate):
        mesh = WrinkleMesh(
            laminate, Lx=8.0, Ly=2.0, nx=np.int64(4), ny=np.int32(1)
        ).generate()
        assert mesh.n_elements == 4 * 1 * 4


class TestPhaseAndGate:
    @pytest.mark.parametrize("wavelength", [*NON_FINITE, 0.0])
    def test_phase_from_offset_rejects_bad_wavelength(self, wavelength):
        with pytest.raises(ValueError, match="Wavelength must be positive"):
            WrinkleConfiguration.phase_from_offset(4.0, wavelength)

    @pytest.mark.parametrize("dx", NON_FINITE)
    def test_phase_from_offset_rejects_non_finite_offset(self, dx):
        with pytest.raises(ValueError, match="delta_x must be finite"):
            WrinkleConfiguration.phase_from_offset(dx, 16.0)

    @pytest.mark.parametrize(
        "index, name", [(0, "amplitude"), (1, "wavelength"), (2, "n_plies"),
                        (3, "ply_thickness")]
    )
    @pytest.mark.parametrize("value", NON_FINITE)
    def test_gate_rejects_non_finite_geometry(self, index, name, value):
        args = [0.75, 12.9, 14, 0.44]
        args[index] = value
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            predict_from_geometry(*args, GATE_LI2025_VACBAG)

    def test_gate_still_accepts_a_float_ply_count(self):
        assert predict_from_geometry(
            0.75, 12.9, 14.0, 0.44, GATE_LI2025_VACBAG
        ) == predict_from_geometry(0.75, 12.9, 14, 0.44, GATE_LI2025_VACBAG)
