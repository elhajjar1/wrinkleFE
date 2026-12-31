"""The wrinkle shapes that have a closed form only: rod, dent, hump, strip.

Checked from first principles: the section at the crest and the bending
bound against their written-out forms, the through-thickness weights
against values computed by hand, and the limits in which one shape becomes
another. ``tests/test_validation/test_closed_form_cases.py`` holds the
comparison with measured coupons.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from wrinklefe.analysis import (
    AnalysisConfig,
    WrinkleAnalysis,
    WrinkleSpec,
    check_field_in_use,
    replace_config,
)
from wrinklefe.convergence import mesh_convergence_study
from wrinklefe.core.eccentricity import (
    BENDING_BOUND_BELOW_FLAG_CAVEAT,
    BENDING_BOUND_CAVEAT,
    ONE_SIDED_TROUGH_ADVICE,
    bending_caveat,
    bending_knockdown,
    single_bump_section,
)
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    MORPHOLOGY_PHASES,
    SINGLE_BUMP_SHAPES,
    SINGLE_WRINKLE_MODES,
    WrinkleConfiguration,
    closed_form_ply_weights,
)
from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED
from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.goalseek import find_critical_value
from wrinklefe.io._analysis_inputs import describe_inputs
from wrinklefe.io.archive import load_results, save_results
from wrinklefe.io.export import export_results_json as export_legacy_json
from wrinklefe.io.results import results_to_dict
from wrinklefe.stochastic import probabilistic_analysis

_IM7 = MaterialLibrary().get("IM7_8552")
_QI = [0.0, 45.0, -45.0, 90.0] * 2 + [90.0, -45.0, 45.0, 0.0] * 2  # 16 plies
_T = 16 * 0.25  # 4 mm


def _config(shape: str, **overrides) -> AnalysisConfig:
    """A 4 mm quasi-isotropic laminate with one bump 5 mm long."""
    settings: dict = {
        "morphology": shape, "amplitude": 0.4, "wavelength": 10.0,
        "angles": _QI, "ply_thickness": 0.25, "material": _IM7,
        "analytical_only": True,
    }
    if shape == "strip":
        settings.update(loading="tension", strip_plies_above=6)
    settings.update(overrides)
    return AnalysisConfig(**settings)


def _run(shape: str, **overrides):
    return WrinkleAnalysis(_config(shape, **overrides)).run()


# ----------------------------------------------------------------------
# The section at the crest and the bending bound
# ----------------------------------------------------------------------

@pytest.mark.parametrize("shape, kept, t_c, e", [
    ("rod", 0.0, 3.6, 0.2),
    ("rod", 0.5, 3.8, 0.3),
    ("rod", 1.0, 4.0, 0.4),
    ("dent", 0.0, 3.6, 0.2),
    ("hump", 0.0, 4.4, 0.2),
])
def test_the_section_of_a_bump_by_hand(shape, kept, t_c, e):
    """t0 = 4 mm and h = 0.4 mm."""
    section = single_bump_section(shape, 0.4, 4.0, kept=kept)
    assert section.section_thickness_mm == pytest.approx(t_c)
    assert section.e_mm == pytest.approx(e)
    assert section.ratio == pytest.approx(e / 4.0)
    assert section.thickness_mm == 4.0


@pytest.mark.parametrize("d", [0.0, 0.05, 0.1, 0.2, 0.3])
def test_the_bound_in_its_reduced_forms(d):
    """With d = h / t0, (tc/t0) / (1 + 6 e/tc) reduces to a ratio of
    polynomials in d for each shape."""
    def bound(shape, **kw):
        return bending_knockdown(single_bump_section(shape, 4.0 * d, 4.0, **kw))

    assert bound("dent") == pytest.approx((1 - d) ** 2 / (1 + 2 * d))
    assert bound("hump") == pytest.approx((1 + d) ** 2 / (1 + 4 * d))
    assert bound("rod") == pytest.approx(bound("dent"))
    # Every ply moved by h: a whole-thickness wave of amplitude h.
    assert bound("rod", kept=1.0) == pytest.approx(1 / (1 + 6 * d))


@pytest.mark.parametrize("depth, expected", [(0.1, 0.675), (0.2, 0.457143)])
def test_the_bound_of_a_ten_and_a_twenty_percent_dent(depth, expected):
    """0.9 / (1 + 0.3/0.9) = 0.675 and 0.8 / (1 + 0.6/0.8) = 0.457."""
    res = _run("dent", amplitude=depth * _T)
    assert res.bending_knockdown == pytest.approx(expected, abs=5e-7)
    assert res.governing_bound == "bending"
    assert res.analytical_knockdown == res.bending_knockdown
    assert res.analytical_strength_MPa == pytest.approx(
        _IM7.Xc * res.bending_knockdown)


def test_the_bound_of_a_hump_never_rises_with_its_height():
    """(1 + d)^2 / (1 + 4 d) is lowest, 0.75, at half the thickness and
    rises beyond it, past 1 at d = 2. A higher hump is not a better one:
    the bound stays at 0.75."""
    layup = [0.0, *[45.0, -45.0] * 7, 0.0]  # little to lose in the kink band
    heights = np.linspace(0.05, 2.5, 50) * _T
    results = [_run("hump", amplitude=h, angles=layup) for h in heights]
    bounds = np.array([r.bending_knockdown for r in results])
    d = heights / _T
    exact = (1 + d) ** 2 / (1 + 4 * d)
    np.testing.assert_allclose(bounds[d <= 0.5], exact[d <= 0.5])
    np.testing.assert_allclose(bounds[d > 0.5], 0.75)
    knockdowns = np.array([r.analytical_knockdown for r in results])
    assert np.all(np.diff(knockdowns) <= 1e-12)
    # The section that is reported is still that of the hump described.
    assert results[-1].load_path_eccentricity_ratio == pytest.approx(1.25)


def test_the_bound_of_a_whole_thickness_wave():
    res = _run("uniform", amplitude=1.0, width=10.0)
    assert res.bending_knockdown == pytest.approx(1 / (1 + 6 * 1.0 / _T))


def test_the_section_does_not_depend_on_the_face():
    top = single_bump_section("rod", 0.4, 4.0, kept=0.2, wrinkled_face="top")
    bottom = single_bump_section(
        "rod", 0.4, 4.0, kept=0.2, wrinkled_face="bottom")
    assert bending_knockdown(top) == bending_knockdown(bottom)
    assert (top.top_surface_offset_mm, top.bottom_surface_offset_mm) == (
        bottom.bottom_surface_offset_mm, bottom.top_surface_offset_mm)


def test_section_arguments_are_checked():
    with pytest.raises(ValueError, match="one of"):
        single_bump_section("strip", 0.4, 4.0)
    with pytest.raises(ValueError, match="far face of a dent is flat"):
        single_bump_section("dent", 0.4, 4.0, kept=0.5)


@pytest.mark.parametrize("shape", SINGLE_BUMP_SHAPES)
def test_the_lower_bound_governs_at_any_eccentricity(shape):
    """No threshold: from a barely visible bump to a severe one. It sets
    the knockdown of a thinned section well below e/t = 0.10 (0.0125 at
    0.1 mm), and not that of a thickened one."""
    for amplitude in (0.01, 0.1, 0.3, 0.8, 1.4):
        res = _run(shape, amplitude=amplitude)
        assert res.bending_bound_applied
        assert not res.whole_thickness_wave
        assert res.analytical_knockdown == min(
            res.kink_band_knockdown, res.bending_knockdown)
        assert res.governing_bound == (
            "bending" if res.bending_knockdown < res.kink_band_knockdown
            else "kink_band")
        if amplitude >= 0.1:
            assert res.governing_bound == (
                "kink_band" if shape == "hump" else "bending")


@pytest.mark.parametrize("shape", SINGLE_BUMP_SHAPES)
def test_a_vanishing_bump_costs_nothing_and_there_is_no_jump(shape):
    flat = _run(shape, amplitude=0.0)
    assert flat.analytical_knockdown == 1.0
    assert flat.analytical_modulus_knockdown == 1.0
    assert flat.load_path_eccentricity_mm == 0.0
    assert not flat.bending_bound_applied
    values = [
        float(_run(shape, amplitude=a).analytical_knockdown)
        for a in np.linspace(0.0, 0.6, 61)
    ]
    steps = np.diff(values)
    assert np.all(steps < 0.0)
    assert np.max(np.abs(steps)) < 0.02


# ----------------------------------------------------------------------
# The share of the wrinkle each ply has
# ----------------------------------------------------------------------

def _weights(shape, loading, **kw):
    """Four plies of 1 mm, s = max(6 / 2, 1) = 3 mm unless changed."""
    settings: dict = {"wavelength": 6.0, "amplitude": 1.0,
                      "wrinkled_face": "bottom"}
    settings.update(kw)
    return closed_form_ply_weights(shape, loading, 4, 1.0, **settings)


def test_tension_weights_by_hand():
    """Straight fades, read at the ply mid-heights 0.5, 1.5, 2.5, 3.5 mm."""
    third = 1 / 3
    # s = 3 mm is inside the 4 mm laminate: zero from 3 mm on.
    np.testing.assert_allclose(
        _weights("dent", "tension"),
        [1 - 0.5 * third, 1 - 1.5 * third, 1 - 2.5 * third, 0.0])
    np.testing.assert_allclose(
        _weights("rod", "tension"), _weights("dent", "tension"))
    # s = 10 mm is not: the fade ends at the far face, 4 mm away.
    np.testing.assert_allclose(
        _weights("rod", "tension", wavelength=20.0),
        [0.875, 0.625, 0.375, 0.125])
    # A hump reaches half the thickness at most.
    np.testing.assert_allclose(
        _weights("hump", "tension", wavelength=20.0), [0.75, 0.25, 0.0, 0.0])
    # A height above half the wavelength sets the length s.
    np.testing.assert_allclose(
        _weights("dent", "tension", wavelength=2.0, amplitude=2.0),
        [0.75, 0.25, 0.0, 0.0])


def test_compression_weights_by_hand():
    z = np.array([0.5, 1.5, 2.5, 3.5])
    for shape in SINGLE_BUMP_SHAPES:
        np.testing.assert_allclose(
            _weights(shape, "compression"), np.exp(-z ** 2 / (2 * 9.0)))
    np.testing.assert_allclose(
        _weights("rod", "compression", decay_scale=1.0),
        np.exp(-z ** 2 / 2.0))


@pytest.mark.parametrize("loading", ["tension", "compression"])
def test_the_fraction_kept_at_the_far_face(loading):
    bare = _weights("rod", loading)
    np.testing.assert_allclose(
        _weights("rod", loading, decay_floor=0.25), 0.25 + 0.75 * bare)
    np.testing.assert_allclose(
        _weights("rod", loading, decay_floor=1.0), np.ones(4))


def test_strip_weights_by_hand():
    """A strip under three plies, a quarter of the bump left at the face:
    0.25 + 0.75 (k + 0.5) / 3 for the plies above, nothing below."""
    np.testing.assert_allclose(
        _weights("strip", "tension", strip_plies_above=3, decay_floor=0.25),
        [0.375, 0.625, 0.875, 0.0])
    with pytest.raises(ValueError, match="strip_plies_above"):
        _weights("strip", "tension")
    with pytest.raises(ValueError, match="must be one of"):
        _weights("graded", "tension")


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
@pytest.mark.parametrize("loading", ["tension", "compression"])
def test_the_top_face_mirrors_the_bottom_face(shape, loading):
    kw = {"strip_plies_above": 2} if shape == "strip" else {}
    np.testing.assert_array_equal(
        _weights(shape, loading, wrinkled_face="top", **kw),
        _weights(shape, loading, **kw)[::-1])


@pytest.mark.parametrize("shape, loading", [
    *((shape, "compression") for shape in SINGLE_BUMP_SHAPES),
    *((shape, "tension") for shape in CLOSED_FORM_SHAPES),
])
def test_turning_the_laminate_over_changes_nothing(shape, loading):
    """An unsymmetric layup with the bump on top is the same coupon as the
    reversed layup with the bump underneath, and not the same as the
    layup with the bump on its other face."""
    layup = [0.0, 0.0, 0.0, 90.0, 45.0, -45.0, 90.0, 90.0]

    def run(angles, face):
        res = _run(shape, angles=angles, wrinkled_face=face, loading=loading,
                   amplitude=0.05, wavelength=1.5)
        bound = (res.analytical_knockdown if loading == "tension"
                 else res.kink_band_knockdown)
        return float(bound), res.analytical_modulus_knockdown

    top, reversed_ = run(layup, "top"), run(layup[::-1], "bottom")
    assert top == pytest.approx(reversed_, rel=1e-12)
    if loading == "tension":
        assert abs(run(layup, "bottom")[0] - top[0]) > 1e-3


# ----------------------------------------------------------------------
# The knockdowns
# ----------------------------------------------------------------------

def test_a_rod_that_keeps_its_height_is_a_wave_in_tension():
    """decay_floor = 1: every ply has the whole angle and height, which is
    the whole-thickness wave of the same amplitude and wavelength."""
    rod = _run("rod", decay_floor=1.0, loading="tension")
    wave = _run("uniform", loading="tension")
    assert rod.analytical_knockdown == pytest.approx(
        wave.analytical_knockdown, rel=1e-12)


def test_tension_is_the_average_over_the_zero_plies():
    """[0/90/0]: the laminate keeps f0 * mean(KD_0) + (1 - f0), each
    0-degree ply at its own share of the angle and of the height."""
    cfg = _config("rod", angles=[0.0, 90.0, 0.0], loading="tension",
                  amplitude=0.2, wavelength=4.0)
    # z = 0.625, 0.375 and 0.125 mm from the top face; the fade ends at
    # min(2, 0.75) mm.
    shares = [1 - 0.625 / 0.75, 1 - 0.125 / 0.75]
    theta = math.atan(2 * math.pi * 0.2 / 4.0)
    plies = [
        WrinkleAnalysis._tension_knockdown_analytical(
            theta * b, cfg, _return_kd0_only=True, amplitude_scale=b)[0]
        for b in shares
    ]
    f0 = 2 * _IM7.E1 / (2 * _IM7.E1 + _IM7.E2)
    res = WrinkleAnalysis(cfg).run()
    assert res.analytical_knockdown == pytest.approx(
        f0 * sum(plies) / 2 + 1 - f0, rel=1e-12)
    # No bending bound in tension.
    assert res.governing_bound is None and res.bending_knockdown is None
    assert not res.bending_dominated


def test_the_strip_lowers_only_the_plies_above_it():
    """The only 0-degree plies are below the strip: no loss at all."""
    layup = [0.0] * 4 + [90.0] * 4
    above = _run("strip", angles=layup, strip_plies_above=4)
    assert above.analytical_knockdown == 1.0
    below = _run("strip", angles=layup, strip_plies_above=5)
    assert below.analytical_knockdown < 1.0


def test_a_strip_wrinkle_that_reaches_the_face_undiminished_costs_more():
    kept = [
        float(_run("strip", strip_plies_above=12, decay_floor=f)
              .analytical_knockdown) for f in (0.0, 0.5, 1.0)
    ]
    assert kept == sorted(kept, reverse=True) and kept[0] > kept[-1]


@pytest.mark.parametrize("shape", SINGLE_BUMP_SHAPES)
@pytest.mark.parametrize("scale", [0.1, 25.4])
def test_compression_knockdowns_have_no_length_scale(shape, scale):
    """Every length multiplied by the same number is the same coupon, in
    any unit of length."""
    mm = _run(shape)
    other = _run(shape, amplitude=0.4 * scale, wavelength=10.0 * scale,
                 ply_thickness=0.25 * scale)
    for name in ("analytical_knockdown", "kink_band_knockdown",
                 "bending_knockdown", "analytical_modulus_knockdown",
                 "load_path_eccentricity_ratio"):
        assert getattr(other, name) == pytest.approx(
            getattr(mm, name), rel=1e-9), name


def test_the_kink_band_uses_the_layup_budget_for_every_bump():
    """0.032 for a unidirectional laminate, where a whole-thickness wave
    takes S12 / Xc from the material card."""
    ud = [0.0] * 16
    for shape in SINGLE_BUMP_SHAPES:
        assert _run(shape, angles=ud).gamma_Y_eff == 0.032
    assert _run("uniform", angles=ud).gamma_Y_eff == pytest.approx(
        _IM7.S12 / _IM7.Xc)


# ----------------------------------------------------------------------
# The envelope and the modulus
# ----------------------------------------------------------------------

@pytest.mark.parametrize("shape, expected", [
    ("rod", 5.0), ("dent", 5.0), ("hump", 5.0), ("strip", 10.0),
    ("graded", 12.0), ("uniform", 12.0),
])
def test_the_envelope_follows_from_the_length_of_the_bump(shape, expected):
    assert _config(shape).envelope_width == expected


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
def test_width_changes_nothing(shape):
    """The default width of 12 mm would otherwise give a wrong knockdown
    with no message."""
    first, second = _run(shape), _run(shape, width=1.0)
    assert first.analytical_knockdown == second.analytical_knockdown
    assert first.analytical_modulus_knockdown == (
        second.analytical_modulus_knockdown)
    config = _config(shape)
    with pytest.raises(ValueError, match="width is ignored"):
        check_field_in_use(config, "width")
    with pytest.raises(ValueError, match="width is ignored"):
        WrinkleAnalysis.parametric_sweep(
            config, "width", [4.0, 8.0], analytical_only=True)
    with pytest.raises(ValueError, match="width is ignored"):
        find_critical_value(config, parameter="width", target_knockdown=0.9)
    with pytest.raises(ValueError, match="width is ignored"):
        probabilistic_analysis(
            config, {"width": ("uniform", 4.0, 8.0)}, n_samples=4, seed=1)


@pytest.mark.parametrize("angles", [[0.0] * 16, _QI])
def test_the_modulus_of_a_bump(angles):
    """With no fading it is the modulus of a wave through the thickness
    with the same envelope; with fading it is lost less."""
    rod = _run("rod", angles=angles)
    kept = _run("rod", angles=angles, decay_floor=1.0)
    wave = _run("uniform", angles=angles, width=5.0)
    assert kept.analytical_modulus_knockdown == pytest.approx(
        wave.analytical_modulus_knockdown, rel=1e-9)
    assert kept.analytical_modulus_knockdown < (
        rod.analytical_modulus_knockdown) < 1.0
    # A modulus does not depend on the loading.
    assert _run("rod", angles=angles, loading="tension"
                ).analytical_modulus_knockdown == (
        rod.analytical_modulus_knockdown)


# ----------------------------------------------------------------------
# What is refused
# ----------------------------------------------------------------------

@pytest.mark.parametrize("shape, overrides, message", [
    ("dent", {"wrinkled_face": "left"}, "wrinkled_face must be one of"),
    ("graded", {"wrinkled_face": "bottom"}, "wrinkle_z_position"),
    ("uniform", {"wrinkled_face": "bottom"}, "has no effect"),
    ("tool_flat", {"wrinkled_face": "bottom"}, "surface_pocket_side"),
    ("dent", {"strip_plies_above": 3}, "for morphology='strip' only"),
    ("graded", {"strip_plies_above": 3}, "for morphology='strip' only"),
    ("strip", {"strip_plies_above": None}, r"must be an int in \[1, 15\]"),
    ("strip", {"strip_plies_above": 0}, r"must be an int in \[1, 15\]"),
    ("strip", {"strip_plies_above": 16}, r"must be an int in \[1, 15\]"),
    ("strip", {"strip_plies_above": 2.0}, r"must be an int in \[1, 15\]"),
    ("strip", {"strip_plies_above": True}, r"must be an int in \[1, 15\]"),
    ("strip", {"loading": "compression"}, "tension knockdown only"),
    ("dent", {"decay_floor": 0.2}, "decay_floor must be 0"),
    ("hump", {"decay_floor": 0.2}, "decay_floor must be 0"),
    ("dent", {"amplitude": 4.0}, "leaves no section under the dent"),
    ("rod", {"amplitude": 4.0}, "leaves no section under the rod"),
    ("rod", {"amplitude": 8.0, "decay_floor": 0.5}, "leaves no section"),
    ("rod", {"wrinkle_z_position": 0.8}, "wrinkled_face places the wrinkle"),
    ("strip", {"wrinkle_z_position": 0.8}, "place the strip"),
    ("dent", {"penetration_gate": GATE_LI2024_MOULDED},
     "not combinable with penetration_gate"),
    ("dent", {"wrinkles": [WrinkleSpec(0.1, 10.0, 5.0, 3)]},
     "not combinable with a 'wrinkles' list"),
    ("dent", {"enable_czm": True}, "requires the FE path"),
    ("bump", {}, "'dent', 'graded', 'hump', 'rod'"),
])
def test_refused_configurations(shape, overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(shape, **overrides)


def test_the_largest_bumps_that_are_accepted():
    """A rod that lifts every ply takes nothing off the section, and a
    hump adds to it."""
    assert _run("rod", amplitude=8.0, decay_floor=1.0).bending_knockdown < 0.1
    assert _run("hump", amplitude=4.0).analytical_knockdown > 0.0


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
def test_the_finite_element_path_refuses_them(shape):
    message = "has a closed-form knockdown only.*'tool_flat'"
    config = _config(shape, analytical_only=False)
    analysis = WrinkleAnalysis(config)
    with pytest.raises(ValueError, match=message):
        analysis.run()
    with pytest.raises(ValueError, match=message):
        WrinkleAnalysis(_config(shape)).run(analytical_only=False)
    with pytest.raises(ValueError, match=message):
        analysis.mesh_shear_diagnostics()
    with pytest.raises(ValueError, match=message):
        mesh_convergence_study(config, levels=2)
    with pytest.raises(ValueError, match=message):
        find_critical_value(
            config, target_knockdown=0.9, analytical_only=False)
    # The closed form needs no other setting than the run's own.
    result = analysis.run(analytical_only=True)
    assert 0.0 < result.analytical_knockdown < 1.0
    assert result.wrinkle_config is None and result.mesh is None


def test_the_shapes_have_no_mesh_geometry_of_that_name():
    assert not set(CLOSED_FORM_SHAPES) & (
        set(MORPHOLOGY_PHASES) | set(SINGLE_WRINKLE_MODES))
    with pytest.raises(ValueError):
        WrinkleConfiguration.from_morphology_name(
            "dent", GaussianSinusoidal(0.1, 10.0, 5.0), 3, 4)


# ----------------------------------------------------------------------
# Configurations: varying, saving, loading
# ----------------------------------------------------------------------

def test_the_new_fields_are_canonical_and_saved(tmp_path):
    config = _config("strip", wrinkled_face=" Bottom ", decay_floor=0.8)
    assert config.wrinkled_face == "bottom"
    path = tmp_path / "strip.json"
    config.save(path)
    again = AnalysisConfig.load(path)
    assert again == config
    assert (again.wrinkled_face, again.strip_plies_above) == ("bottom", 6)


def test_a_file_from_before_the_fields_loads():
    data = _config("graded").to_dict()
    del data["wrinkled_face"], data["strip_plies_above"]
    config = AnalysisConfig.from_dict(data)
    assert config.wrinkled_face == "top" and config.strip_plies_above is None


def test_replace_config_between_the_shapes():
    strip = _config("strip", wrinkled_face="bottom")
    rod = replace_config(strip, morphology="rod")
    assert rod.strip_plies_above is None and rod.wrinkled_face == "bottom"
    # The other morphologies refuse the face, so it is not carried over.
    assert replace_config(rod, morphology="graded").wrinkled_face == "top"
    with pytest.raises(ValueError, match="has no effect"):
        replace_config(rod, morphology="graded", wrinkled_face="bottom")
    assert replace_config(strip, amplitude=0.1).strip_plies_above == 6
    # The width of the new shape is what counts, not that of the old one.
    wave = replace_config(_config("dent"), morphology="uniform", width=3.0)
    assert wave.width == 3.0
    with pytest.raises(ValueError, match="width is ignored"):
        replace_config(_config("uniform"), morphology="dent", width=3.0)


def test_a_change_of_what_the_sizes_mean_is_logged(caplog):
    """Half the height of a wave is the full height of a bump, so a size
    carried over describes a wrinkle twice, or half, as high."""
    dent, wave = _config("dent"), _config("uniform")
    with caplog.at_level("WARNING", logger="wrinklefe.analysis"):
        replace_config(dent, morphology="hump")
        replace_config(wave, morphology="graded")
        replace_config(dent, morphology="uniform", amplitude=0.2,
                       wavelength=5.0)
        assert not caplog.records
        replace_config(dent, morphology="uniform", amplitude=0.2)
        replace_config(wave, morphology="dent")
    first, second = (r.getMessage() for r in caplog.records)
    assert "wavelength = 10" in first and "amplitude =" not in first
    assert "amplitude = 0.4 and wavelength = 10" in second
    assert "the full height of the bump and twice its length" in second


@pytest.mark.parametrize("base, compared", [
    ("rod", ["stack", "convex"]),
    ("uniform", ["dent", "hump"]),
    ("uniform", ["uniform", "dent"]),
    ("dent", ["dent", "uniform"]),
    ("strip", ["stack", "convex"]),
])
def test_a_comparison_keeps_one_meaning_of_the_sizes(base, compared):
    with pytest.raises(ValueError, match="do not mean the same"):
        WrinkleAnalysis.compare_morphologies(
            _config(base), morphologies=compared, analytical_only=True)


def test_the_bumps_are_compared_with_each_other():
    results = WrinkleAnalysis.compare_morphologies(
        _config("dent"), morphologies=SINGLE_BUMP_SHAPES,
        analytical_only=True)
    for shape, result in results.items():
        assert result.analytical_knockdown == _run(shape).analytical_knockdown


def test_an_archived_result_comes_back(tmp_path):
    result = _run("rod", decay_floor=0.2)
    back = load_results(save_results(result, tmp_path / "rod.wfe"))
    assert back.wrinkle_config is None
    assert back.config == result.config
    assert back.analytical_knockdown == result.analytical_knockdown
    assert back.governing_bound == result.governing_bound


def test_the_largest_acceptable_dent():
    """The depth at which a dent keeps 80 % of the strength, against the
    reduced form of the bound: (1 - d)^2 / (1 + 2 d) = 0.8."""
    found = find_critical_value(_config("dent"), target_knockdown=0.8)
    assert found.status == "converged"
    assert found.bounds_source[1] == "remaining_section"
    assert found.bounds[1] == pytest.approx(0.999 * _T)
    a, b, c = 1.0, -3.6, 0.2
    d = (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
    assert found.critical_value == pytest.approx(d * _T, rel=1e-3)


def test_no_hump_is_declared_acceptable_where_the_bound_says_nothing(caplog):
    """The search ends where the bending bound stops falling. It used to
    call every hump up to the laminate thickness acceptable."""
    layup = [0.0, *[45.0, -45.0] * 7, 0.0]
    config = _config("hump", angles=layup)
    found = find_critical_value(config, target_knockdown=0.74)
    assert found.status != "converged"
    assert found.bounds_source[1] == "hump_bound"
    assert found.bounds[1] == pytest.approx(0.5 * _T)
    assert "a higher hump" in found.message
    with caplog.at_level("WARNING", logger="wrinklefe.goalseek"):
        found = find_critical_value(
            config, target_knockdown=0.74, bracket=(0.1, 4.0))
    assert found.bounds == (0.1, pytest.approx(0.5 * _T))
    assert "clamping" in caplog.text
    # A target the bound does reach is found as before.
    found = find_critical_value(config, target_knockdown=0.8)
    assert found.status == "converged"
    d = found.critical_value / _T
    assert (1 + d) ** 2 / (1 + 4 * d) == pytest.approx(0.8, abs=1e-3)
    # Tension has no bending bound, so nothing stops the search there.
    found = find_critical_value(
        _config("hump", loading="tension"), target_knockdown=0.99)
    assert found.bounds_source[1] == "laminate_thickness"


def test_monte_carlo_on_the_depth_of_a_dent():
    result = probabilistic_analysis(
        _config("dent"), {"amplitude": ("uniform", 0.2, 0.6)},
        n_samples=16, seed=3)
    depths = np.asarray(result.input_samples["amplitude"])
    # The bound sets every sample: (1 - d)^2 / (1 + 2 d).
    d = depths / _T
    np.testing.assert_allclose(
        result.knockdown, (1 - d) ** 2 / (1 + 2 * d), rtol=1e-12)


# ----------------------------------------------------------------------
# What is reported
# ----------------------------------------------------------------------

def test_the_summary_says_what_the_sizes_are():
    text = _run("rod", decay_floor=0.25).summary()
    assert "0.400 mm (full height)" in text
    assert "10.0 mm (twice the length of the bump, 5.00 mm)" in text
    assert "Wrinkled face:   top" in text
    assert "Kept at far face: 0.25" in text
    assert "Governing bound:        bending" in text
    strip = _run("strip", decay_floor=0.8).summary()
    assert "0.400 mm (half the height)" in strip
    assert "6 plies from the top face" in strip
    assert "Governing bound" not in strip


def test_the_eccentricity_of_a_strip_is_reported_as_not_computed(tmp_path):
    """0.000 would read as a measurement. The plies over the strip do move
    the load path; how far is not worked out."""
    result = _run("strip", strip_plies_above=15, decay_floor=1.0)
    assert result.load_path_eccentricity_mm is None
    assert result.load_path_eccentricity_ratio is None
    assert result.whole_thickness_wave is None
    assert not result.bending_dominated
    assert "Load-path eccentricity: not computed for a strip" in (
        result.summary())
    analytical = results_to_dict(result)["analytical"]
    for key in ("load_path_eccentricity_mm", "load_path_eccentricity_ratio",
                "whole_thickness_wave"):
        assert analytical[key] is None
    back = load_results(save_results(result, tmp_path / "strip.wfe"))
    assert back.load_path_eccentricity_ratio is None
    # A flat laminate has none, and a bump has its own.
    assert _run("dent", amplitude=0.0).load_path_eccentricity_ratio == 0.0
    assert _run("dent", loading="tension").load_path_eccentricity_ratio == (
        pytest.approx(0.05))


def test_the_damage_index_reads_a_height_the_same_way_for_every_shape():
    """A bump 0.4 mm high and 5 mm long against a wave of the same height
    and length, whose amplitude is 0.2 mm. The index sets the severity
    band, so the full height in the place of the half would condemn the
    bump one band earlier."""
    wave = _run("uniform", amplitude=0.2, wavelength=5.0)
    for shape in SINGLE_BUMP_SHAPES:
        bump = _run(shape)
        assert bump.max_angle_rad == pytest.approx(wave.max_angle_rad)
        assert bump.damage_index == pytest.approx(wave.damage_index)


def test_the_warnings_of_a_dent():
    shallow, deep = _run("dent"), _run("dent", amplitude=0.8)
    assert not shallow.bending_dominated and deep.bending_dominated

    def warning(res):
        return bending_caveat(res.bending_dominated,
                              res.bending_bound_applied, res.governing_bound)

    assert warning(shallow) == BENDING_BOUND_BELOW_FLAG_CAVEAT
    assert warning(deep) == BENDING_BOUND_CAVEAT
    for shape in SINGLE_BUMP_SHAPES:
        assert f"'{shape}'" in ONE_SIDED_TROUGH_ADVICE


def test_the_structured_export_carries_the_shape():
    result = _run("rod", decay_floor=0.25, wrinkled_face="bottom")
    data = results_to_dict(result)
    assert data["config"]["morphology"] == "rod"
    assert data["config"]["wrinkled_face"] == "bottom"
    assert data["analytical"]["bending_bound_applied"] is True
    assert data["analytical"]["governing_bound"] == "bending"
    json.dumps(data)


@pytest.mark.parametrize("shape, overrides", [
    ("rod", {"decay_floor": 0.25, "wrinkled_face": "bottom"}),
    ("dent", {}),
    ("strip", {"strip_plies_above": 12, "decay_floor": 0.8}),
])
def test_the_legacy_export_can_be_run_again(shape, overrides, tmp_path):
    """It is still the default of the command line. Two strips at different
    depths used to be written with the same configuration."""
    result = _run(shape, **overrides)
    path = tmp_path / "legacy.json"
    export_legacy_json(result, path)
    data = json.loads(path.read_text())
    config = data["configuration"]
    # The envelope the knockdown used, not the unused width.
    assert config["width_mm"] == result.config.envelope_width
    again = _run(
        config["morphology"], amplitude=config["amplitude_mm"],
        wavelength=config["wavelength_mm"], loading=config["loading"],
        decay_floor=config["decay_floor"],
        wrinkled_face=config["wrinkled_face"],
        strip_plies_above=config["strip_plies_above"])
    predictions = data["analytical_predictions"]
    assert again.analytical_knockdown == predictions["analytical_knockdown"]
    assert predictions["governing_bound"] == result.governing_bound


def test_the_legacy_export_of_a_wave_is_unchanged(tmp_path):
    path = tmp_path / "legacy.json"
    export_legacy_json(_run("uniform"), path)
    data = json.loads(path.read_text())
    assert not {"decay_floor", "wrinkled_face", "strip_plies_above"} & set(
        data["configuration"])
    assert "governing_bound" not in data["analytical_predictions"]


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
def test_the_summary_says_what_the_modulus_leaves_out(shape):
    """The same number for a dent and a hump, of a thinner and a thicker
    section."""
    assert "not the changed section" in _run(shape).summary()
    assert "not the changed section" not in _run("uniform").summary()


def test_the_ncr_settings_of_the_shapes():
    def settings(config):
        block = describe_inputs(config, finite_elements=False)
        return {s["name"]: (s["label"], s["value"]) for s in block["settings"]}

    rod = settings(_config("rod", decay_floor=0.25, wrinkled_face="bottom"))
    assert rod["geometry"][1] == (
        "the full height of the bump and twice its length")
    assert rod["decay_floor"] == ("Height kept at the far face", "0.25")
    assert rod["wrinkled_face"][1] == "bottom"
    strip = settings(_config("strip", decay_floor=0.8))
    assert strip["geometry"][1] == "half the height of the bump and its length"
    assert strip["strip_plies_above"][1] == "6"
    assert "geometry" not in settings(_config("graded"))
