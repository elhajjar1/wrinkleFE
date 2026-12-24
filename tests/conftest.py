"""Shared pytest fixtures for WrinkleFE Phase 1 core module tests."""

import os
import sys

import pytest

# Disable the app's acknowledgment gate for the whole suite. The gate halts
# app.py with st.stop() until a visitor acknowledges, which is True even under
# streamlit.testing AppTest (it starts a Runtime), so without this every
# AppTest-driven test would see an empty page. See usage_tracking.render_gate.
os.environ.setdefault("WRINKLEFE_DISABLE_GATE", "1")

from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import OrthotropicMaterial
from wrinklefe.core.morphology import WrinkleConfiguration
from wrinklefe.core.wrinkle import GaussianSinusoidal

_MAIN_MODULE = sys.modules["__main__"]


@pytest.fixture(autouse=True)
def _restore_main_module():
    """Undo what ``AppTest`` does to ``__main__``.

    Running a script leaves it registered as the main module. Where worker
    processes are spawned (macOS), each one starts by running the main
    module again, so a parallel sweep later in the same pytest process
    crashed on a script written for one app test. Restored before the test
    as well, for apps started by a module- or session-wide fixture.
    """
    sys.modules["__main__"] = _MAIN_MODULE
    yield
    sys.modules["__main__"] = _MAIN_MODULE


@pytest.fixture
def x850_material():
    """IM7/8552 default OrthotropicMaterial."""
    return OrthotropicMaterial()


@pytest.fixture
def quasi_iso_laminate(x850_material):
    """[0/45/-45/90]2s laminate (16 plies) using X850 material, ply_thickness=0.183 mm."""
    half_angles = [0, 45, -45, 90, 0, 45, -45, 90]
    return Laminate.symmetric(half_angles, material=x850_material, ply_thickness=0.183)


@pytest.fixture
def gaussian_wrinkle():
    """GaussianSinusoidal wrinkle with A=0.366, lambda=16, w=12, x0=0."""
    return GaussianSinusoidal(amplitude=0.366, wavelength=16.0, width=12.0, center=0.0)


@pytest.fixture
def dual_wrinkle_config(gaussian_wrinkle):
    """WrinkleConfiguration with stack morphology (phase=0) at interfaces 7-8."""
    return WrinkleConfiguration.dual_wrinkle(
        profile=gaussian_wrinkle,
        interface1=7,
        interface2=8,
        phase=0.0,
    )
