"""Tests for the acknowledgment-gate / usage-logging helpers.

``usage_tracking.render_gate()`` runs at the top of ``app.py`` and halts the
page with ``st.stop()`` until a visitor acknowledges. These tests guard the
contract that lets the rest of the suite (and Streamlit's ``AppTest``) drive
the app at all:

1. The gate honours the ``WRINKLEFE_DISABLE_GATE`` off-switch — set globally
   by ``tests/conftest.py`` — so it can never halt the test harness. This is
   the exact regression that earlier runtime-context guards failed to prevent
   (``AppTest`` starts a Runtime, so it looks like a served app).
2. ``log_event`` is fail-soft: with no logging dependency / secret configured
   it is a silent no-op and never raises into a running analysis.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

# ``usage_tracking.py`` lives at the repo root, not under ``src/``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

import usage_tracking  # noqa: E402  - test-time import after path/skip setup.

pytestmark = pytest.mark.viz


def test_gate_disabled_via_env_var(monkeypatch):
    """With the off-switch set, the gate is disabled and render_gate no-ops."""
    monkeypatch.setenv("WRINKLEFE_DISABLE_GATE", "1")
    assert usage_tracking._gate_disabled() is True
    # Would raise streamlit's StopException if the gate fired here.
    usage_tracking.render_gate()


def test_gate_off_switch_is_falsey_aware(monkeypatch):
    """A blank/0 value must NOT count as 'disabled' (avoid the 0-means-on trap)."""
    monkeypatch.setenv("WRINKLEFE_DISABLE_GATE", "0")
    assert usage_tracking._gate_disabled() is False
    monkeypatch.delenv("WRINKLEFE_DISABLE_GATE", raising=False)
    assert usage_tracking._gate_disabled() is False


def test_render_gate_noop_for_bare_import(monkeypatch):
    """Even without the off-switch, the gate must no-op outside a served app."""
    monkeypatch.delenv("WRINKLEFE_DISABLE_GATE", raising=False)
    # No Streamlit server Runtime in the bare pytest thread.
    assert usage_tracking._running_in_served_app() is False
    usage_tracking.render_gate()


def test_log_event_noop_without_configuration():
    """log_event swallows the missing dependency/secret case without raising."""
    usage_tracking.log_event("run", props={"morphology": "stack"})


def test_gate_copy_is_professionally_framed():
    """The gate copy is tool-first: it must not frame WrinkleFE as 'academic'."""
    source = inspect.getsource(usage_tracking.render_gate)
    assert "academic" not in source.lower()


# ----------------------------------------------------------------------
# The app asks for no email and handles none
# ----------------------------------------------------------------------


def test_the_module_has_no_email_handling():
    assert not hasattr(usage_tracking, "log_email")
    assert not hasattr(usage_tracking, "_EMAIL_TAB")
    gate = inspect.getsource(usage_tracking.render_gate)
    assert "text_input" not in gate
    assert "log_email" not in gate


def test_the_entry_screen_asks_for_no_email(monkeypatch):
    """The served gate: a checkbox and a button, and no box to type in."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("WRINKLEFE_DISABLE_GATE", raising=False)
    at = AppTest.from_string(
        "import usage_tracking\n"
        "usage_tracking.render_gate()\n"
        "import streamlit as st\n"
        "st.write('inside the app')\n"
    ).run()
    assert not at.exception
    assert len(at.text_input) == 0
    assert [box.label for box in at.checkbox] == [
        "I'll acknowledge WrinkleFE in work that uses it."]
    assert [button.label for button in at.button] == ["Enter the app →"]
    assert at.button[0].disabled
    # No sheet is connected in the tests, so no usage log is claimed.
    notice = " ".join(caption.value for caption in at.caption)
    assert notice == usage_tracking.NO_IDENTITY_NOTICE
    assert "usage log" not in notice
    assert "does not ask for your name or email" in notice
    shown = " ".join(str(element.value) for element in at.markdown)
    assert "inside the app" not in shown


def test_entering_the_app_logs_a_signup_and_nothing_else(monkeypatch):
    from streamlit.testing.v1 import AppTest

    calls = []
    monkeypatch.delenv("WRINKLEFE_DISABLE_GATE", raising=False)
    monkeypatch.setattr(
        usage_tracking, "log_event",
        lambda *args, **kwargs: calls.append((args, kwargs)))
    at = AppTest.from_string(
        "import usage_tracking\n"
        "usage_tracking.render_gate()\n"
        "import streamlit as st\n"
        "st.write('inside the app')\n"
    ).run()
    assert calls == []
    at.checkbox[0].check().run()
    assert not at.button[0].disabled
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["_wf_acknowledged"] is True
    assert calls == [(("signup",), {"anonymous": True})]
    shown = " ".join(str(element.value) for element in at.markdown)
    assert "inside the app" in shown


def test_the_notice_mentions_the_usage_log_only_when_a_sheet_is_connected():
    """Without a sheet ``log_event`` records nothing, so saying that a log
    is kept would not be true."""
    connected = usage_tracking.gate_notice(True)
    unconnected = usage_tracking.gate_notice(False)
    assert usage_tracking.USAGE_LOG_NOTICE in connected
    assert "anonymous usage log" in connected
    assert "usage log" not in unconnected
    assert "log" not in unconnected.lower()
    for notice in (connected, unconnected):
        assert usage_tracking.NO_IDENTITY_NOTICE in notice
        assert "stored separately" not in notice


@pytest.mark.parametrize("sheet, says_so", [(object(), True), (None, False)])
def test_the_entry_screen_follows_the_connection(monkeypatch, sheet, says_so):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("WRINKLEFE_DISABLE_GATE", raising=False)
    monkeypatch.setattr(usage_tracking, "_worksheet", lambda: sheet)
    at = AppTest.from_string(
        "import usage_tracking\n"
        "usage_tracking.render_gate()\n"
    ).run()
    assert not at.exception
    notice = " ".join(caption.value for caption in at.caption)
    assert ("anonymous usage log" in notice) is says_so
    assert notice == usage_tracking.gate_notice(says_so)


def test_the_notice_and_the_logging_use_the_same_check():
    """``log_event`` writes exactly when the notice says a log is kept."""
    gate = inspect.getsource(usage_tracking.render_gate)
    assert "gate_notice(_worksheet() is not None)" in gate
    log = inspect.getsource(usage_tracking.log_event)
    assert "ws = _worksheet()" in log and "if ws is None:" in log
