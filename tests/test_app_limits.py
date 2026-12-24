"""What the public app accepts is bounded by what its host can take."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="Streamlit not installed.")

# ``app.py`` lives at the repository root, not under ``src/``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import app  # noqa: E402
from wrinklefe.analysis import AnalysisConfig  # noqa: E402

# --- config files -----------------------------------------------------

def test_a_config_file_is_limited_in_size():
    text = json.dumps(AnalysisConfig(angles=[45.0] * 1000).to_dict(), indent=2)
    assert len(text) < app.MAX_CONFIG_BYTES
    loaded = app._parse_uploaded_config("longest.json", text.encode())
    assert len(loaded.angles) == 1000
    padded = text + " " * app.MAX_CONFIG_BYTES
    for name in ("big.json", "big.yaml"):
        with pytest.raises(ValueError, match="at most 64 KB"):
            app._parse_uploaded_config(name, padded.encode())


def test_a_yaml_config_may_not_repeat_values_by_reference():
    yaml = pytest.importorskip("yaml")
    plain = yaml.safe_dump(AnalysisConfig(amplitude=0.25).to_dict())
    assert app._parse_uploaded_config("a.yaml", plain).amplitude == 0.25
    with pytest.raises(ValueError, match="by reference"):
        app._parse_uploaded_config(
            "a.yaml", plain + "\nextra: [&a 1, *a]\n")


@pytest.mark.parametrize(
    "field", ["material", "penetration_gate", "resin_pocket_material"])
def test_a_rejected_value_is_quoted_in_short(field):
    value: list = [0] * 10
    for _ in range(5):
        value = [value] * 10
    with pytest.raises(ValueError, match=field) as refused:
        AnalysisConfig.from_dict({"config_version": 1, field: value})
    assert len(str(refused.value)) < 600


def test_the_upload_limit_of_the_server_is_set():
    text = (_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert re.search(r"^maxUploadSize = 1$", text, re.MULTILINE)


# --- model size -------------------------------------------------------

def test_the_size_counted_is_the_size_of_the_mesh():
    from wrinklefe.analysis import WrinkleAnalysis

    mesh = WrinkleAnalysis(AnalysisConfig(
        angles=[0.0, 90.0, 90.0, 0.0], amplitude=0.05, nx=6, ny=2,
        nz_per_ply=2)).run().mesh
    message = app._mesh_size_problem(400, 6, 2, 2)
    assert message is not None and "50,463" in message
    assert 3 * mesh.n_nodes == 3 * 7 * 3 * 9


def test_the_default_mesh_and_finer_ones_fit():
    default = AnalysisConfig()
    for nx, ny, nz in ((default.nx, default.ny, 1), (64, 4, 1), (36, 4, 2)):
        assert app._mesh_size_problem(24, nx, ny, nz) is None
    assert app._mesh_size_problem(48, default.nx, default.ny, 1) is None
    assert app._mesh_size_problem(24, 64, 32, 4) is not None


def test_the_limit_can_be_raised_on_your_own_machine(monkeypatch):
    monkeypatch.setenv("WRINKLEFE_APP_MAX_DOF", "1000000")
    assert app._mesh_size_problem(24, 64, 32, 1) is None
    monkeypatch.setenv("WRINKLEFE_APP_MAX_DOF", "plenty")
    assert app._max_fe_dof() == app.MAX_FE_DOF


def _open(**state):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=120)
    at.session_state["expert_mode"] = True
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def _click(at, label):
    next(b for b in at.button if label in b.label).click()
    return at.run()


@pytest.mark.viz
def test_a_model_that_is_too_large_is_refused_before_it_is_solved(monkeypatch):
    def solved(*args, **kwargs):
        raise AssertionError("the model was handed to the solver")

    monkeypatch.setattr("wrinklefe.analysis.WrinkleAnalysis.run", solved)
    at = _open(
        sb_nx=64, sb_ny=32, sb_nz_per_ply=2, sb_amplitude=0.1,
        sb_analytical_only=False)
    assert not at.exception
    assert any("degrees of freedom" in e.value for e in at.error)
    at = _click(at, "Run analysis")
    assert not at.exception
    assert any(
        "Invalid input" in e.value and "degrees of freedom" in e.value
        for e in at.error)


@pytest.mark.viz
def test_the_size_does_not_matter_to_an_analytical_run():
    at = _open(sb_nx=64, sb_ny=32, sb_nz_per_ply=4, sb_analytical_only=True)
    at = _click(at, "Run analysis")
    assert not at.exception and not at.error
    assert "Analytical knockdown" in {m.label for m in at.metric}


@pytest.mark.viz
def test_a_very_thick_laminate_is_not_drawn_ply_by_ply(monkeypatch):
    def drawn(*args, **kwargs):
        raise AssertionError("drew every ply")

    monkeypatch.setattr(app, "_layup_stack_figure", drawn)
    at = _open(sb_layup="[0/90]_500")
    assert not at.exception
    notes = [i.value for i in at.info]
    assert sum("more than 200 plies" in note for note in notes) == 2


# --- workflows --------------------------------------------------------

@pytest.mark.parametrize(
    "path", sorted((_ROOT / ".github" / "workflows").glob("*.yml")),
    ids=lambda path: path.stem)
def test_workflows_limit_their_token_and_pin_other_peoples_actions(path):
    text = path.read_text(encoding="utf-8")
    assert re.search(r"^permissions:\n  contents: read$", text, re.MULTILINE)
    for action, ref in re.findall(r"uses: ([\w.-]+/[\w./-]+)@(\S+)", text):
        if not action.startswith("actions/"):
            assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{action}@{ref}"
