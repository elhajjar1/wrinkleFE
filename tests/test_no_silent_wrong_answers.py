"""Inputs that used to give a wrong number without saying so (1.5.1).

Each test failed on 1.5.0. They cover the iterative solver, plies the
closed-form models do not know, multi-wrinkle runs that read the unused
single-wrinkle fields, misspelt material properties, option names in
another case, and configurations varied from a saved one.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wrinklefe.analysis import (
    AnalysisConfig,
    WrinkleAnalysis,
    WrinkleSpec,
    replace_config,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.material import MaterialLibrary
from wrinklefe.goalseek import find_critical_value
from wrinklefe.solver.boundary import BoundaryHandler
from wrinklefe.stochastic import probabilistic_analysis

QI8 = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
BLOCKED = [0.0] * 4 + [45.0, -45.0, 90.0, 90.0, -45.0, 45.0] + [0.0] * 4


@pytest.fixture(scope="module")
def im7():
    return MaterialLibrary().get("IM7_8552")


def _closed_form(**fields):
    return WrinkleAnalysis(AnalysisConfig(analytical_only=True, **fields)).run()


# ----------------------------------------------------------------------
# Iterative solver
# ----------------------------------------------------------------------

@pytest.mark.parametrize("preconditioner", ["ilu", "jacobi"])
def test_the_iterative_solver_agrees_with_the_direct_one(preconditioner):
    """CG used to stop on a residual dominated by the penalty term.

    The default case reported a modulus retention of 2.35 against 0.996.
    """
    case = dict(angles=QI8, amplitude=0.2, nx=8, ny=2, nz_per_ply=1)
    direct = WrinkleAnalysis(AnalysisConfig(**case)).run()
    iterative = WrinkleAnalysis(AnalysisConfig(
        solver="iterative", preconditioner=preconditioner, **case,
    )).run()
    np.testing.assert_allclose(
        iterative.field_results.displacement,
        direct.field_results.displacement,
        atol=1e-6 * float(np.abs(direct.field_results.displacement).max()),
    )
    assert iterative.modulus_retention_global == pytest.approx(
        direct.modulus_retention_global, rel=1e-5)
    assert iterative.retention_factors["larc05"] == pytest.approx(
        direct.retention_factors["larc05"], rel=1e-4)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
def test_the_solution_is_in_equilibrium(im7, solver):
    """The free DOFs carry no net force.

    The direct solver left 0.1 N there on this mesh, and more or less on
    another operating system, because of the penalty.
    """
    from wrinklefe.solver.static import StaticSolver

    case = AnalysisConfig(angles=QI8, amplitude=0.2, wavelength=24.0,
                          nx=8, ny=2, nz_per_ply=1, solver=solver)
    mesh = WrinkleAnalysis(case).run().mesh
    statics = StaticSolver(mesh, Laminate.from_angles(QI8, im7, 0.183))
    field = statics.solve(
        BoundaryHandler.compression_bcs(mesh, applied_strain=-0.01),
        solver=solver, keep_stiffness=True,
    )
    force = statics._K @ field.displacement.ravel()
    free = np.ones(force.size, dtype=bool)
    free[list(statics._constrained_dofs)] = False
    assert np.abs(force[free]).max() < 1e-6 * np.abs(force).max()


def test_elimination_keeps_the_free_dofs_in_order():
    """The reduced system is the free rows and columns of the full one."""
    from scipy import sparse

    dense = np.arange(25.0).reshape(5, 5)
    dense = dense + dense.T
    K_ff, F_free, free, fixed, values = BoundaryHandler.apply_elimination(
        None, sparse.csc_matrix(dense), np.arange(5.0), {3: 2.0, 1: -1.0},
    )
    assert free.tolist() == [0, 2, 4]
    assert fixed.tolist() == [1, 3]
    assert values.tolist() == [-1.0, 2.0]
    np.testing.assert_allclose(K_ff.toarray(), dense[np.ix_(free, free)])
    np.testing.assert_allclose(
        F_free, np.arange(5.0)[free] - dense[np.ix_(free, fixed)] @ values)


# ----------------------------------------------------------------------
# Ply angles the closed-form models do not know
# ----------------------------------------------------------------------

@pytest.mark.parametrize("loading", ["compression", "tension"])
@pytest.mark.parametrize("angles, named", [
    ([5.0, 90.0, 90.0, 5.0], "5"),
    ([10.0, -10.0, 90.0, 90.0, -10.0, 10.0], "-10, 10"),
    ([30.0, -30.0, -30.0, 30.0], "-30, 30"),
    ([0.0, 60.0, -60.0, 0.0], "-60, 60"),
])
def test_an_unknown_ply_angle_is_refused(angles, named, loading):
    """``[5/90/90/5]`` reported no loss where ``[4.9/90/90/4.9]`` lost 18 %."""
    with pytest.raises(ValueError, match=f"plies at {named} degrees"):
        _closed_form(angles=angles, amplitude=0.1, loading=loading)


def test_a_flat_laminate_of_any_layup_loses_nothing():
    result = _closed_form(angles=[30.0, -30.0, -30.0, 30.0], amplitude=0.0)
    assert result.analytical_knockdown == 1.0


# ----------------------------------------------------------------------
# Multi-wrinkle runs
# ----------------------------------------------------------------------

@pytest.mark.parametrize("loading", ["compression", "tension"])
@pytest.mark.parametrize("unused", [{}, {"amplitude": 0.0},
                                    {"amplitude": 0.6, "wavelength": 9.0}])
def test_one_listed_wrinkle_equals_the_same_wrinkle_as_scalars(
    unused, loading,
):
    """The unused scalars moved the tension knockdown from 0.746 to 1.000."""
    geometry = dict(amplitude=0.05, wavelength=8.0, width=6.0)
    common = dict(angles=BLOCKED, morphology="uniform", loading=loading)
    scalar = _closed_form(**geometry, **common)
    listed = _closed_form(
        wrinkles=[WrinkleSpec(ply_interface=6, **geometry)],
        **unused, **common,
    )
    assert listed.analytical_knockdown == pytest.approx(
        scalar.analytical_knockdown, rel=1e-12)
    assert listed.damage_index == pytest.approx(scalar.damage_index, rel=1e-12)


def test_the_worst_of_several_wrinkles_governs():
    common = dict(angles=BLOCKED, morphology="uniform", loading="tension")
    mild = WrinkleSpec(amplitude=0.05, wavelength=30.0, width=6.0,
                       ply_interface=3)
    severe = WrinkleSpec(amplitude=0.3, wavelength=10.0, width=6.0,
                         ply_interface=9)
    alone = [_closed_form(wrinkles=[w], **common) for w in (mild, severe)]
    both = _closed_form(wrinkles=[mild, severe], **common)
    assert both.analytical_knockdown == min(
        r.analytical_knockdown for r in alone)
    assert both.damage_index == max(r.damage_index for r in alone)


def test_the_penetration_gate_reports_a_damage_index():
    """It was left at 0, which reads as a pristine laminate."""
    from wrinklefe.core.penetration_gate import GATE_LI2024_MOULDED

    fields = dict(angles=[0.0] * 12, amplitude=0.3, wavelength=24.0,
                  morphology="uniform")
    plain = _closed_form(**fields)
    gated = _closed_form(penetration_gate=GATE_LI2024_MOULDED, **fields)
    assert plain.damage_index > 0.1
    assert gated.damage_index == plain.damage_index


@pytest.mark.parametrize("name", ["amplitude", "wavelength", "width", "phase"])
def test_a_field_the_wrinkle_list_replaces_cannot_be_varied(name):
    """A sweep of one gave identical rows; a Monte Carlo run, no scatter."""
    base = AnalysisConfig(analytical_only=True, wrinkles=[
        WrinkleSpec(amplitude=0.3, wavelength=16.0, width=12.0,
                    ply_interface=11)])
    match = f"{name} is ignored when 'wrinkles' is set"
    with pytest.raises(ValueError, match=match):
        WrinkleAnalysis.parametric_sweep(base, name, [0.1, 0.2],
                                         analytical_only=True)
    with pytest.raises(ValueError, match=match):
        probabilistic_analysis(base, {name: ("normal", 0.3, 0.01)},
                               n_samples=4, seed=1)
    if name != "phase":  # unset here, which goal seek refuses first
        with pytest.raises(ValueError, match=match):
            find_critical_value(base, parameter=name, target_knockdown=0.8)


def test_morphologies_of_a_wrinkle_list_cannot_be_compared():
    base = AnalysisConfig(analytical_only=True, wrinkles=[
        WrinkleSpec(amplitude=0.3, wavelength=16.0, width=12.0,
                    ply_interface=11)])
    with pytest.raises(ValueError, match="same wrinkles"):
        WrinkleAnalysis.compare_morphologies(base, analytical_only=True)


def test_a_resin_pocket_needs_a_single_wrinkle():
    with pytest.raises(ValueError, match="resin lens is sized"):
        AnalysisConfig(enable_resin_pocket=True, wrinkles=[
            WrinkleSpec(amplitude=0.3, wavelength=16.0, width=12.0,
                        ply_interface=11)])


def test_the_summary_lists_the_wrinkles():
    text = _closed_form(wrinkles=[
        WrinkleSpec(amplitude=0.123, wavelength=17.0, width=9.0,
                    ply_interface=11)]).summary()
    assert "amplitude 0.123 mm, wavelength 17.0 mm" in text
    assert "0.366" not in text


# ----------------------------------------------------------------------
# Custom materials and option names
# ----------------------------------------------------------------------

def _custom_material_config(im7):
    data = AnalysisConfig(
        material=replace(im7, name="mine", Xc=700.0),
        analytical_only=True).to_dict()
    assert data["material"]["custom"]["Xc"] == 700.0
    return data


def test_a_misspelt_material_property_is_refused(im7):
    """``XC`` for ``Xc`` ran with the IM7/8552 value, 1200 MPa."""
    data = _custom_material_config(im7)
    custom = data["material"]["custom"]
    custom["XC"] = custom.pop("Xc")
    with pytest.raises(ValueError, match=r"unknown material property \['XC'\]"):
        AnalysisConfig.from_dict(data)


def test_a_missing_strength_is_refused(im7):
    data = _custom_material_config(im7)
    del data["material"]["custom"]["Xc"]
    with pytest.raises(ValueError, match=r"missing material property \['Xc'\]"):
        AnalysisConfig.from_dict(data)


def test_a_custom_material_may_leave_out_optional_properties(im7):
    data = _custom_material_config(im7)
    for name in ("GIc", "beta_shear"):
        del data["material"]["custom"][name]
    assert AnalysisConfig.from_dict(data).material.Xc == 700.0


@pytest.mark.parametrize("field, spelling, canonical", [
    ("loading", " Tension ", "tension"),
    ("solver", "Iterative", "iterative"),
    ("preconditioner", "ILU", "ilu"),
    ("morphology", "Graded", "graded"),
    ("amplitude_profile", "Gaussian", "gaussian"),
    ("amplitude_profile_axis", "X", "x"),
])
def test_option_names_are_stored_in_their_canonical_form(
    field, spelling, canonical,
):
    """``loading="Tension"`` passed validation and then ran compression."""
    assert getattr(AnalysisConfig(**{field: spelling}), field) == canonical


def test_capitalised_tension_runs_the_tension_model():
    fields = dict(angles=[0.0] * 8, morphology="uniform", amplitude=0.2)
    lower = _closed_form(loading="tension", **fields)
    upper = _closed_form(loading="Tension", **fields)
    assert upper.tension_mechanisms is not None
    assert upper.analytical_knockdown == lower.analytical_knockdown
    assert upper.analytical_strength_MPa == lower.analytical_strength_MPa


# ----------------------------------------------------------------------
# Varying a saved configuration
# ----------------------------------------------------------------------

def test_a_new_wavelength_resizes_a_derived_domain(tmp_path):
    path = tmp_path / "case.json"
    AnalysisConfig(wavelength=16.0).save(path)
    varied = replace_config(AnalysisConfig.load(path), wavelength=30.0)
    assert varied.domain_length == AnalysisConfig(wavelength=30.0).domain_length


def test_a_pinned_domain_is_kept():
    base = AnalysisConfig(wavelength=16.0, domain_length=50.0)
    assert replace_config(base, wavelength=30.0).domain_length == 50.0


def test_a_new_layup_recentres_derived_interfaces():
    varied = replace_config(AnalysisConfig(), angles=QI8)
    assert (varied.interface_1, varied.interface_2) == (3, 4)
    pinned = AnalysisConfig(interface_1=2, interface_2=5)
    varied = replace_config(pinned, angles=QI8)
    assert (varied.interface_1, varied.interface_2) == (2, 5)


def test_another_morphology_can_replace_tool_flat():
    base = AnalysisConfig(morphology="tool_flat", amplitude=0.1)
    assert base.enable_surface_resin_pockets
    varied = replace_config(base, morphology="graded")
    assert not varied.enable_surface_resin_pockets


def test_monte_carlo_samples_match_direct_runs():
    """Sampled wavelengths kept the base case's domain length."""
    base = AnalysisConfig(angles=QI8, amplitude=0.2, analytical_only=True)
    drawn = probabilistic_analysis(
        base, {"wavelength": ("uniform", 25.0, 40.0)}, n_samples=3, seed=3)
    for wavelength, modulus in zip(
        drawn.input_samples["wavelength"], drawn.modulus_knockdown,
        strict=True,
    ):
        direct = _closed_form(
            angles=QI8, amplitude=0.2, wavelength=float(wavelength))
        assert modulus == pytest.approx(
            direct.analytical_modulus_knockdown, rel=1e-12)


def test_the_command_line_gives_the_same_answer_either_way(tmp_path, capsys):
    from wrinklefe.cli import main

    path = tmp_path / "case.json"
    layup = ["--angles", "[0/45/-45/90]s", "--amplitude", "0.2",
             "--analytical-only"]
    main(["analyze", *layup, "--wavelength", "16", "--save-config", str(path)])
    capsys.readouterr()

    def modulus(args):
        main(["analyze", *args])
        out = capsys.readouterr().out
        return next(ln for ln in out.splitlines() if "Modulus knockdown" in ln)

    from_file = modulus(["--config", str(path), "--wavelength", "30"])
    assert from_file == modulus([*layup, "--wavelength", "30"])


def test_an_unconverged_iterative_solve_is_an_error():
    """It must never be reported as a result."""
    with pytest.raises(RuntimeError, match="did not converge"):
        WrinkleAnalysis(AnalysisConfig(
            angles=QI8, amplitude=0.2, nx=8, ny=2, nz_per_ply=1,
            solver="iterative", preconditioner="jacobi", iterative_maxiter=20,
        )).run()


def test_the_laminate_helper_is_unaffected(im7):
    """Laminate theory and FE take any angle; only the closed form refuses."""
    assert Laminate.from_angles([30.0, -30.0], im7, 0.183).Ex > 0


def test_a_listed_whole_thickness_wave_is_one():
    """``uniform`` with a list was meshed and scored as an embedded wrinkle
    under flat surfaces: 0.70 for a wave of 0.55."""
    base = dict(angles=[0, 45, -45, 90, 90, -45, 45, 0], amplitude=0.2,
                morphology="uniform", domain_length=48.0, nx=24, ny=2)
    listed = [WrinkleSpec(amplitude=0.2, wavelength=16.0, width=12.0,
                          ply_interface=3)]
    alone = WrinkleAnalysis(AnalysisConfig(**base)).run()
    in_list = WrinkleAnalysis(AnalysisConfig(**base, wrinkles=listed)).run()
    assert in_list.whole_thickness_wave and alone.whole_thickness_wave
    np.testing.assert_allclose(
        in_list.mesh.nodes, alone.mesh.nodes, rtol=0, atol=1e-12)
    for name in ("analytical_knockdown", "analytical_modulus_knockdown",
                 "modulus_retention"):
        assert getattr(in_list, name) == pytest.approx(
            getattr(alone, name), rel=1e-6), name
    assert in_list.retention_factors["larc05"] == pytest.approx(
        alone.retention_factors["larc05"], rel=1e-9)


def test_several_whole_thickness_waves_along_the_length():
    waves = [WrinkleSpec(amplitude=0.1, wavelength=8.0, width=3.0,
                         ply_interface=3, phase_offset=shift)
             for shift in (-4.0 * np.pi, 4.0 * np.pi)]
    mesh = WrinkleAnalysis(AnalysisConfig(
        angles=[0.0] * 8, morphology="uniform", wrinkles=waves,
        domain_length=64.0, nx=64, ny=2)).run().mesh
    z = mesh.nodes[:, 2].reshape(mesh.nz + 1, mesh.ny + 1, mesh.nx + 1)
    lift = z[:, 0, :] - z[:, 0, :1]
    # Both crests, the same in the bottom and the top surface.
    assert lift[0, [16, 48]] == pytest.approx([0.1, 0.1], abs=1e-6)
    np.testing.assert_allclose(lift[0], lift[-1], atol=1e-12)
