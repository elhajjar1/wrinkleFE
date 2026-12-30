"""Soft-gate acknowledgment + optional usage logging for the WrinkleFE app.

The hosted Streamlit app is public and runs on an *ephemeral* filesystem
(see ``docs/internal/DEPLOYMENT_STREAMLIT.md``), so this module does two things:

1. :func:`render_gate` shows a one-time acknowledgment screen (cite + star
   the repo) before the rest of the app renders, capturing an optional
   email so visitors can subscribe to release notes.
2. :func:`log_event` appends anonymous ``signup`` / ``run`` rows to a Google
   Sheet so the maintainer can see how the tool is used.
   :func:`log_email` writes an email, if one is given, to a separate
   ``emails`` tab, on its own. Nothing stored connects an address to the
   analyses run: the email rows carry no date and no session id, and the
   ``signup`` row written on the same click carries no session id either.

Both are deliberately **fail-soft**: if ``gspread`` / ``google-auth`` are
not installed, or no ``gcp_service_account`` secret is configured (e.g. a
local ``streamlit run`` with no secrets), the gate still works and logging
is silently skipped. The app never crashes because tracking is unavailable.

Configure on Streamlit Community Cloud via *Manage app -> Settings ->
Secrets* (see ``.streamlit/secrets.toml.example`` for the full template)::

    [gcp_service_account]
    type = "service_account"
    project_id = "..."
    private_key = "-----BEGIN PRIVATE KEY-----\\n...\\n-----END PRIVATE KEY-----\\n"
    client_email = "wrinklefe-logger@...iam.gserviceaccount.com"
    # ... rest of the downloaded service-account JSON ...

    [usage_log]
    sheet_key = "<google-sheet-id-from-its-url>"   # or: sheet_url = "https://..."

Share the target Google Sheet with the service account's ``client_email``
(give it *Editor*) so it can append rows.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import streamlit as st

# Read-write scopes for Sheets + Drive (Drive is needed to open by URL/key).
_SCOPES = (
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
)

REPO_URL = "https://github.com/elhajjar1/wrinkleFE"


#: Tab of the usage spreadsheet that holds the emails.
_EMAIL_TAB = "emails"

_DISABLE_ENV = "WRINKLEFE_DISABLE_GATE"


def _gate_disabled() -> bool:
    """True when the gate is explicitly switched off via env var.

    Set ``WRINKLEFE_DISABLE_GATE=1`` to suppress the gate entirely — used by
    the test suite (``tests/conftest.py``) so ``AppTest`` can drive the app,
    and available to operators self-hosting the app who don't want the gate.
    """
    return os.environ.get(_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _running_in_served_app() -> bool:
    """True when a Streamlit script-run context is active.

    ``False`` for a bare ``import app`` (pytest importing the module for its
    constants), so :func:`render_gate` can't call ``st.stop()`` at import
    time. NOTE: this is ``True`` under ``streamlit.testing`` ``AppTest`` too
    (it starts a Runtime), so it does not gate out the test harness on its
    own — :func:`_gate_disabled` (set by ``tests/conftest.py``) does that.
    """
    try:
        from streamlit.runtime import exists

        return bool(exists())
    except Exception:
        return False


def _session_id() -> str:
    """Return a stable, anonymous per-session id (not tied to any identity)."""
    sid = st.session_state.get("_wf_session_id")
    if not sid:
        sid = uuid.uuid4().hex[:12]
        st.session_state["_wf_session_id"] = sid
    return str(sid)


@st.cache_resource(show_spinner=False)
def _worksheet() -> Any:
    """Authorize against Google Sheets and return the target worksheet.

    Cached for the lifetime of the server process so we authorise once, not
    on every rerun. Returns ``None`` (and never raises) when the optional
    dependencies or secrets are missing, which is the normal case for a
    local run without configured secrets.
    """
    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError:
        return None

    try:
        sa_info = dict(st.secrets["gcp_service_account"])
        log_cfg = dict(st.secrets.get("usage_log", {}))
    except Exception:
        # No secrets file / section configured.
        return None

    sheet_key = log_cfg.get("sheet_key")
    sheet_url = log_cfg.get("sheet_url")
    if not (sheet_key or sheet_url):
        return None

    try:
        creds = Credentials.from_service_account_info(sa_info, scopes=list(_SCOPES))
        client = gspread.authorize(creds)
        book = client.open_by_key(sheet_key) if sheet_key else client.open_by_url(sheet_url)
        worksheet_name = log_cfg.get("worksheet")
        ws = book.worksheet(worksheet_name) if worksheet_name else book.sheet1
    except Exception:
        # Bad credentials, sheet not shared with the service account, network
        # hiccup, etc. Logging is best-effort; don't take the app down for it.
        return None

    # Best-effort header on a fresh sheet. Failure here is non-fatal.
    try:
        if not ws.row_values(1):
            ws.append_row(
                ["timestamp_utc", "event", "email", "session_id", "props"],
                value_input_option="RAW",
            )
    except Exception:
        pass
    return ws


def log_email(email: str) -> None:
    """Store an email on the ``emails`` tab, unconnected to any usage row.

    Stored alone. With a date beside it, as versions up to 1.7 wrote, an
    address could be matched to a visitor's analyses on a day with few
    sign-ups. Silent no-op without an address or a configured sheet.
    """
    email = email.strip()
    ws = _worksheet() if email else None
    if ws is None:
        return
    try:
        book = ws.spreadsheet
        titles = [sheet.title for sheet in book.worksheets()]
        if _EMAIL_TAB in titles:
            tab = book.worksheet(_EMAIL_TAB)
        else:
            tab = book.add_worksheet(title=_EMAIL_TAB, rows=100, cols=1)
            tab.append_row(["email"], value_input_option="RAW")
        # A tab made by an earlier version has the date in its first column.
        dated = tab.row_values(1)[:1] == ["date_utc"]
        tab.append_row(
            ["", email] if dated else [email], value_input_option="RAW")
    except Exception:
        # Never let a logging failure surface to the visitor.
        pass


def log_event(
    event: str, *, props: dict[str, Any] | None = None, anonymous: bool = False
) -> None:
    """Append one row to the usage sheet. Silent no-op if logging is unconfigured.

    Parameters
    ----------
    event:
        Short event kind, e.g. ``"signup"`` or ``"run"``.
    props:
        JSON-serialisable extra context (material, layup size, morphology…).
    anonymous:
        Leave the session id out, so that the row cannot be joined to the
        others of the same visit.
    """
    ws = _worksheet()
    if ws is None:
        return
    try:
        ws.append_row(
            [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                event,
                "",  # the "email" column of sheets made before 1.5.1
                "" if anonymous else _session_id(),
                json.dumps(props or {}, default=str),
            ],
            value_input_option="RAW",
        )
    except Exception:
        # Never let a logging failure surface to the user mid-analysis.
        pass


def render_gate() -> None:
    """Render the one-time acknowledgment gate; halt the app until accepted.

    Once the visitor agrees, an ``_wf_acknowledged`` flag is set in
    ``session_state`` so the gate is skipped for the rest of the session.
    Calls :func:`streamlit.stop` while the gate is showing so nothing below
    it in ``app.py`` renders. No-op when disabled via ``WRINKLEFE_DISABLE_GATE``
    (how the test suite drives the app) or for a bare ``import app`` outside a
    Streamlit run, so it never halts test collection or the testing API.
    """
    if _gate_disabled():
        return
    if not _running_in_served_app():
        return
    if st.session_state.get("_wf_acknowledged"):
        return

    st.title("WrinkleFE")
    st.subheader(
        "Strength & stiffness knockdown for wrinkled composite laminates "
        "— free, MIT-licensed"
    )
    st.markdown(
        f"""
**WrinkleFE** predicts strength and stiffness knockdown in composite
laminates containing fiber-waviness defects, under in-plane compression or
tension. It is built and maintained by
**Rani Elhajjar (University of Wisconsin–Milwaukee)** and released free
under the MIT license.

If WrinkleFE supports your analysis or reporting, please:

- **Cite it** — use the *Cite this repository* button on
  [GitHub]({REPO_URL}) (driven by `CITATION.cff`).
- **⭐ Star the repository** so other engineers can find it.
"""
    )

    email = st.text_input(
        "Email (optional)",
        placeholder="you@company.com",
        help="Only used to send major release notes. Leave blank to skip.",
    )
    agree = st.checkbox(
        "I'll acknowledge WrinkleFE in work that uses it."
    )
    st.caption(
        "We keep an anonymous usage log (when the tool was used, and settings "
        "such as morphology, loading and number of plies, but not your full "
        "inputs or results) to understand how it is used and improve it. An "
        "email, if you give one, is stored separately, without a date, and is "
        "not linked to your analyses. You can use the tool without entering one."
    )

    if st.button("Enter the app →", type="primary", disabled=not agree):
        st.session_state["_wf_acknowledged"] = True
        # An email is stored on the same click: no session id beside it.
        log_event("signup", anonymous=True)
        log_email(email)
        st.rerun()

    # Block the rest of app.py until the visitor acknowledges.
    st.stop()
