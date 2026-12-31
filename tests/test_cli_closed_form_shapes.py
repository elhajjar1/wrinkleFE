"""The rod, dent, hump and strip shapes on the command line."""

from __future__ import annotations

import json

import pytest

from wrinklefe.analysis import AnalysisConfig, WrinkleAnalysis
from wrinklefe.cli import (
    ALL_MORPHOLOGY_CHOICES,
    MORPHOLOGY_CHOICES,
)
from wrinklefe.cli import main as cli_main
from wrinklefe.core.layup import parse_layup
from wrinklefe.core.morphology import CLOSED_FORM_SHAPES

_LAYUP = "[45/0/-45/90/45/0/-45/0/45/0]s"
_DENT = ["--amplitude", "0.38", "--wavelength", "11", "--angles", _LAYUP,
         "--ply-thickness", "0.19"]


def _exit_code(argv) -> int:
    with pytest.raises(SystemExit) as info:
        cli_main(argv)
    return int(info.value.code)


def _knockdown(argv, tmp_path, capsys) -> tuple[float, dict, str]:
    """The knockdown and the configuration of a run, and its stderr."""
    out = tmp_path / "out.json"
    cli_main([*argv, "--json-schema", "structured", "--output-json", str(out)])
    data = json.loads(out.read_text())
    return (data["analytical"]["analytical_knockdown"], data["config"],
            capsys.readouterr().err)


def test_the_choices_come_from_the_library():
    assert set(ALL_MORPHOLOGY_CHOICES) == (
        set(MORPHOLOGY_CHOICES) | set(CLOSED_FORM_SHAPES))
    assert not set(MORPHOLOGY_CHOICES) & set(CLOSED_FORM_SHAPES)


@pytest.mark.parametrize("shape, extra, settings", [
    ("rod", ["--decay-floor", "0.25"], {"decay_floor": 0.25}),
    ("dent", ["--wrinkled-face", "bottom"], {"wrinkled_face": "bottom"}),
    ("hump", [], {}),
    ("strip", ["--loading", "tension", "--strip-plies-above", "6",
               "--decay-floor", "0.8"],
     {"loading": "tension", "strip_plies_above": 6, "decay_floor": 0.8}),
])
def test_analyze_runs_the_closed_form_and_says_so(
        shape, extra, settings, tmp_path, capsys):
    """No flag asks for it: these shapes have nothing else to run."""
    kd, config, err = _knockdown(
        ["analyze", "--morphology", shape, *_DENT, *extra], tmp_path, capsys)
    assert config["morphology"] == shape
    assert f"note: morphology '{shape}' has a closed-form" in err
    for name, value in settings.items():
        assert config[name] == value
    assert kd == pytest.approx(WrinkleAnalysis(AnalysisConfig(
        morphology=shape, amplitude=0.38, wavelength=11.0,
        angles=parse_layup(_LAYUP), ply_thickness=0.19,
        analytical_only=True, **settings)).run().analytical_knockdown)
    if shape == "dent":
        assert kd == pytest.approx(0.675)


def test_no_note_when_the_closed_form_is_asked_for(tmp_path, capsys):
    kd, _, err = _knockdown(
        ["analyze", "--morphology", "dent", *_DENT, "--analytical-only"],
        tmp_path, capsys)
    assert kd == pytest.approx(0.675)
    assert "note: morphology" not in err


@pytest.mark.parametrize("argv, message", [
    (["analyze", "--morphology", "dent", "--fe"],
     "has a closed-form knockdown only"),
    (["analyze", "--morphology", "rod", "--enable-czm"],
     "has a closed-form knockdown only"),
    (["analyze", "--morphology", "dent", "--width", "5"], "width is ignored"),
    (["critical", "--morphology", "dent", "--width", "5",
      "--target-knockdown", "0.8"], "width is ignored"),
    (["analyze", "--morphology", "strip"], "tension knockdown only"),
    (["analyze", "--morphology", "strip", "--loading", "tension"],
     "strip_plies_above must be an int"),
    (["analyze", "--morphology", "dent", "--decay-floor", "0.5"],
     "decay_floor must be 0"),
    (["analyze", "--morphology", "stack", "--decay-floor", "0.5"],
     "decay_floor is ignored for morphology='stack'"),
    (["analyze", "--morphology", "tool-flat", "--decay-floor", "0.5",
      "--amplitude", "0.2"],
     "decay_floor is ignored for morphology='tool_flat'"),
    (["analyze", "--morphology", "uniform", "--wrinkled-face", "bottom"],
     "has no effect"),
    (["analyze", "--morphology", "tool-flat", "--wrinkled-face", "bottom"],
     "surface_pocket_side"),
    (["sweep", "--morphology", "dent", "--parameter", "amplitude", "--min",
      "0.1", "--max", "0.2", "--steps", "2", "--no-analytical-only"],
     "has a closed-form knockdown only"),
    (["critical", "--morphology", "dent", "--target-knockdown", "0.8",
      "--no-analytical-only"], "has a closed-form knockdown only"),
    (["compare", "--morphologies", "stack,dent"], "unknown morphology 'dent'"),
])
def test_requests_that_cannot_be_met_exit_with_a_message(
        argv, message, capsys):
    assert _exit_code(argv) == 2
    assert message in capsys.readouterr().err


def test_a_mesh_study_does_not_offer_them(capsys):
    assert _exit_code(["converge", "--morphology", "dent"]) == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_saved_strip_is_run_again(tmp_path, capsys):
    """The file carries the shape; a flag on top changes one setting."""
    path = tmp_path / "strip.json"
    first, _, _ = _knockdown(
        ["analyze", "--morphology", "strip", *_DENT, "--loading", "tension",
         "--strip-plies-above", "13", "--save-config", str(path)],
        tmp_path, capsys)
    again, config, err = _knockdown(
        ["analyze", "--config", str(path)], tmp_path, capsys)
    assert again == first and config["strip_plies_above"] == 13
    assert "note: morphology" not in err
    other, config, _ = _knockdown(
        ["analyze", "--config", str(path), "--strip-plies-above", "4"],
        tmp_path, capsys)
    assert config["strip_plies_above"] == 4 and other != first


def test_sweep_and_critical_take_a_dent(capsys):
    cli_main(["sweep", "--morphology", "dent", "--parameter", "amplitude",
              "--min", "0.1", "--max", "0.4", "--steps", "3"])
    assert "Morphology: dent" in capsys.readouterr().out
    # critical exits with 0 on an answer.
    assert _exit_code([
        "critical", "--morphology", "dent", "--angles", _LAYUP,
        "--target-knockdown", "0.8"]) == 0
    assert "amplitude" in capsys.readouterr().out


def test_decay_floor_reaches_a_graded_wrinkle(tmp_path, capsys):
    """The option was not on the command line before."""
    base = ["analyze", "--morphology", "graded", "--analytical-only"]
    none, _, _ = _knockdown(base, tmp_path, capsys)
    half, config, _ = _knockdown(
        [*base, "--decay-floor", "0.5"], tmp_path, capsys)
    assert config["decay_floor"] == 0.5 and half < none


@pytest.mark.parametrize("shape", CLOSED_FORM_SHAPES)
def test_compare_does_not_reuse_the_sizes_of_a_bump(shape, tmp_path, capsys):
    """Its full height would be read as the half height of a wave."""
    settings = ({"loading": "tension", "strip_plies_above": 6}
                if shape == "strip" else {})
    path = tmp_path / "bump.json"
    AnalysisConfig(morphology=shape, amplitude=0.6, wavelength=11.0,
                   **settings).save(path)
    assert _exit_code(["compare", "--config", str(path)]) == 2
    said = capsys.readouterr()
    assert "do not mean the same" in said.err and "Ranking" not in said.out


def test_the_default_of_an_unused_setting_is_accepted(tmp_path, capsys):
    """Written out, 0 and top say nothing that is not true of a stack."""
    kd, config, _ = _knockdown(
        ["analyze", "--analytical-only", "--decay-floor", "0",
         "--wrinkled-face", "top"], tmp_path, capsys)
    assert config["morphology"] == "stack" and 0.0 < kd < 1.0


def test_a_saved_floor_does_not_block_another_morphology(tmp_path, capsys):
    """The floor of the file is not asked for again on the command line."""
    path = tmp_path / "graded.json"
    AnalysisConfig(morphology="graded", decay_floor=0.5).save(path)
    _, config, _ = _knockdown(
        ["analyze", "--config", str(path), "--morphology", "stack",
         "--analytical-only"], tmp_path, capsys)
    assert config["morphology"] == "stack"
