"""Every ``wrinklefe`` command shown in the README and the docs parses.

The commands are read out of the shell blocks and handed to the CLI's own
argument parser, without running an analysis.  A flag that is renamed or
removed then fails here and not in a reader's terminal.
"""

from __future__ import annotations

import contextlib
import io
import re
import shlex
from pathlib import Path

import pytest

from wrinklefe.cli import _build_parser

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FILES = [
    _REPO_ROOT / "README.md",
    _REPO_ROOT / "examples" / "README.md",
    *sorted((_REPO_ROOT / "docs").glob("*.md")),
]


def _commands() -> list[tuple[str, str]]:
    found = []
    for path in _FILES:
        text = path.read_text()
        for block in re.findall(r"```(?:bash|sh|shell|console)\n(.*?)```", text, re.S):
            block = re.sub(r"\\\n\s*", " ", block)  # join continued lines
            for line in block.splitlines():
                line = line.strip().removeprefix("$ ")
                if line.startswith("python -m wrinklefe "):
                    line = "wrinklefe " + line[len("python -m wrinklefe "):]
                if not line.startswith("wrinklefe "):
                    continue
                # drop a trailing comment (two spaces, or space-hash-space)
                line = re.split(r"\s+#\s", line)[0].strip()
                found.append((path.relative_to(_REPO_ROOT).as_posix(), line))
    return found


_COMMANDS = _commands()


def test_the_docs_show_commands():
    assert len(_COMMANDS) >= 30
    files = {name for name, _ in _COMMANDS}
    assert "README.md" in files
    assert "docs/getting_started.md" in files


@pytest.mark.parametrize(
    "source, command", _COMMANDS, ids=[c[:60] for _, c in _COMMANDS]
)
def test_the_command_parses(source, command):
    argv = shlex.split(command)[1:]
    if argv in (["--help"], ["--version"]):
        return
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            _build_parser().parse_args(argv)
    except SystemExit as exc:
        pytest.fail(
            f"{source}: `{command}` does not parse (exit {exc.code}): "
            f"{stderr.getvalue().strip().splitlines()[-1]}"
        )


def test_the_progressive_command_is_the_quick_unidirectional_one():
    """The default laminate is 24-ply quasi-isotropic, on which the load
    stepping takes minutes; the README's command names a UD layup."""
    (command,) = [c for _, c in _COMMANDS if "--progressive" in c]
    assert '--angles "[0]_12"' in command
