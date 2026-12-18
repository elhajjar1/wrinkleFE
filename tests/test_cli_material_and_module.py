"""An unknown ``--material`` is an error message, an overridden
analytical-only request is announced, and ``python -m wrinklefe`` runs the
CLI.

Every other bad argument printed ``error: ...`` and exited with status 2.
An unknown material name reached the user as a ``KeyError`` traceback from
three commands, because each looked the name up in the library directly.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import wrinklefe
from wrinklefe.cli import main as cli_main
from wrinklefe.core.material import MaterialLibrary

_COMMANDS = {
    "analyze": ["analyze", "--analytical-only"],
    "critical": [
        "critical", "--analytical-only", "--parameter", "amplitude",
        "--target-knockdown", "0.8",
    ],
    "converge": ["converge"],
}


@pytest.mark.parametrize("command", sorted(_COMMANDS))
def test_an_unknown_material_is_a_clean_error(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli_main([*_COMMANDS[command], "--material", "NOPE"])
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert "error: unknown material 'NOPE'" in captured.err
    assert "Traceback" not in captured.err


def test_the_error_lists_every_library_material(capsys):
    with pytest.raises(SystemExit):
        cli_main(["analyze", "--analytical-only", "--material", "im7"])
    message = capsys.readouterr().err
    for name in MaterialLibrary().list_names():
        assert name in message
    assert "wrinklefe materials" in message


def test_nothing_is_printed_to_stdout_before_the_error(capsys):
    """A script that parses stdout must not get half a report."""
    with pytest.raises(SystemExit):
        cli_main(["analyze", "--analytical-only", "--material", "NOPE"])
    assert capsys.readouterr().out == ""


def test_a_library_material_still_runs(capsys):
    """And it is the material that is analysed: a different card gives a
    different predicted strength."""
    def strength(name: str) -> str:
        cli_main(["analyze", "--analytical-only", "--material", name])
        out = capsys.readouterr().out
        assert "WrinkleFE Analysis Results" in out
        (line,) = [ln for ln in out.splitlines() if "Predicted strength" in ln]
        return line

    assert strength("AS4_3501_6") != strength("IM7_8552")


def test_the_helper_passes_none_through():
    from wrinklefe.cli import _material_by_name

    assert _material_by_name(None) is None
    assert _material_by_name("IM7_8552").name == "IM7_8552"


# ----------------------------------------------------------------------
# An analytical-only request that an FE-only feature overrides
# ----------------------------------------------------------------------

def _run_stubbed(argv: list[str]) -> dict:
    """Run the CLI with ``WrinkleAnalysis.run`` stubbed; return what it
    was called with."""
    from unittest.mock import MagicMock, patch

    captured: dict = {}

    def fake_run(self, analytical_only=None):
        captured["analytical_only"] = analytical_only
        result = MagicMock()
        result.summary.return_value = "<stubbed summary>"
        return result

    with patch("wrinklefe.analysis.WrinkleAnalysis.run", new=fake_run):
        cli_main(argv)
    return captured


@pytest.mark.parametrize("request_flag", ["--analytical-only", "--no-fe"])
@pytest.mark.parametrize(
    "feature",
    [["--enable-czm"], ["--transverse-mode", "gaussian_decay"]],
    ids=["czm", "transverse"],
)
def test_the_cli_says_when_it_overrides_an_analytical_request(
    request_flag, feature, capsys
):
    """The FE-only feature wins (issue #346). Without a note the user
    waits on an FE solve they asked not to run."""
    captured = _run_stubbed(["analyze", request_flag, *feature])
    assert captured["analytical_only"] is False
    err = capsys.readouterr().err
    assert "note: the analytical-only request" in err
    assert "running the FE path" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["analyze", "--analytical-only"],
        ["analyze", "--enable-czm"],
        ["analyze"],
        ["analyze", "--no-fe"],
    ],
    ids=["analytical", "czm-alone", "default", "no-fe"],
)
def test_no_note_when_nothing_is_overridden(argv, capsys):
    _run_stubbed(argv)
    assert "note: the analytical-only request" not in capsys.readouterr().err


# ----------------------------------------------------------------------
# python -m wrinklefe
# ----------------------------------------------------------------------

def _run_module(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "wrinklefe", *args],
        capture_output=True, text=True, timeout=120, check=False,
    )


def test_python_m_wrinklefe_reports_the_version():
    result = _run_module("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"wrinklefe {wrinklefe.__version__}"


def test_python_m_wrinklefe_is_the_same_cli():
    result = _run_module("materials")
    assert result.returncode == 0, result.stderr
    assert "IM7_8552" in result.stdout

    result = _run_module("analyze", "--analytical-only", "--material", "NOPE")
    assert result.returncode == 2
    assert "error: unknown material 'NOPE'" in result.stderr
    assert "Traceback" not in result.stderr


def test_importing_the_module_does_not_run_the_cli():
    import importlib

    module = importlib.import_module("wrinklefe.__main__")
    assert module.main is cli_main
