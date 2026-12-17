"""Every public module is in the API reference (issue #508).

``docs/api/failure.rst`` documented 3 of the 12 failure modules, there
was no elements page, and the matplotlib plots were missing.  The
docstrings of everything left out, formulas included, were never
published and never checked by ``sphinx-build -W``.

A module added to the package must be added to a ``docs/api`` page, or
listed in ``UNDOCUMENTED`` with a reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "wrinklefe"
API_DOCS = ROOT / "docs" / "api"

#: Public modules deliberately left out of the reference, with the reason.
UNDOCUMENTED: dict[str, str] = {}


def _public_modules() -> list[str]:
    modules = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE.parent).with_suffix("")
        if any(part.startswith("_") for part in relative.parts):
            continue
        modules.append(".".join(relative.parts))
    return modules


@pytest.fixture(scope="module")
def reference_text() -> str:
    return "\n".join(p.read_text() for p in sorted(API_DOCS.glob("*.rst")))


@pytest.mark.parametrize("module", _public_modules())
def test_public_module_is_in_the_api_reference(module, reference_text):
    if module in UNDOCUMENTED:
        pytest.skip(UNDOCUMENTED[module])
    documented = (
        f"automodule:: {module}\n" in reference_text
        # or its members one by one: autoclass / autofunction / autodata
        or re.search(rf"auto[a-z]+:: {re.escape(module)}\.\w", reference_text)
    )
    assert documented, (
        f"{module} is not in docs/api: add an automodule entry to the "
        "relevant page, or list it in UNDOCUMENTED with a reason."
    )


def test_every_page_is_in_the_index():
    index = (API_DOCS / "index.rst").read_text()
    for page in sorted(API_DOCS.glob("*.rst")):
        if page.stem != "index":
            assert f"   {page.stem}\n" in index, page.name


def test_allowlist_names_only_real_modules():
    assert set(UNDOCUMENTED) <= set(_public_modules())
