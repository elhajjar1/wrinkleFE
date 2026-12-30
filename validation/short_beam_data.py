"""Loader for ``short_beam_shear.json``: short-beam-shear tests on
laminates with a wrinkle.

The dataset is **unscored**. It is not part of
``tests/test_validation/ledger.json`` and enters no pooled validation
count: WrinkleFE predicts in-plane strength, and a short-beam coupon
measures something else. Its one use in the package is the experimental
screening estimate of :mod:`wrinklefe.core.short_beam`.

The file holds one entry per study. :func:`load_studies` checks each one
(required fields, units, plausible values) and raises ``ValueError``
naming the study and case that is wrong. ``docs/short_beam_shear.md``
says how to add a study.

The retention is always derived from the two strengths, never stored:
the first source prints one deviation with the wrong sign.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parent / "short_beam_shear.json"

#: The one unit system of the file. A source in other units is converted
#: before it is entered.
UNITS = {
    "length": "mm",
    "strength": "MPa",
    "modulus": "GPa",
    "angle": "deg",
    "coefficient_of_variation": "percent",
}

#: Above this a wrinkled coupon would beat the pristine one by more than
#: scatter explains, so the entry (or its pristine value) is suspect.
MAX_RETENTION = 1.1

GEOMETRY_BASES = ("designed", "measured")
ANGLE_CONVENTIONS = ("chord", "maximum_slope")
PRISTINE_BASES = ("borrowed", "same_plate", "same_study")

#: Block -> fields every study must have. ``None`` is allowed only where
#: a source may not report the value (see ``_MAY_BE_NULL``).
_STUDY_BLOCKS: dict[str, tuple[str, ...]] = {
    "material": ("name", "card"),
    "laminate": ("layup", "ply_thickness_mm", "thickness_basis", "source"),
    "process": ("route", "source"),
    "quality": ("porosity", "fibre_volume_fraction", "source"),
    "test": ("standard", "departures", "span_to_thickness", "source"),
    "geometry": ("basis", "height_convention", "length_convention",
                 "angle_convention", "source"),
    "pristine": ("basis", "modulus_GPa", "source"),
}
_STUDY_TEXT = ("name", "short_name", "reference", "doi")
_STUDY_LISTS = ("source_errors", "caveats")
_MAY_BE_NULL = {"card", "route", "fibre_volume_fraction", "modulus_GPa",
                "ply_thickness_mm"}


@dataclass(frozen=True)
class ShortBeamCase:
    """One tested configuration: lengths in mm, scatter in percent."""

    case: str
    thickness_mm: float
    span_mm: float
    plies_above: int
    plies_below: int
    insert_height_mm: float
    insert_length_mm: float
    stated_angle_deg: float
    strength_MPa: float
    strength_cov_pct: float | None
    repeats: int
    pristine_strength_MPa: float
    modulus_GPa: float | None
    modulus_cov_pct: float | None

    @property
    def retention(self) -> float:
        """Strength over the pristine strength at the same thickness."""
        return self.strength_MPa / self.pristine_strength_MPa


@dataclass(frozen=True)
class ShortBeamStudy:
    """One source. ``info`` is its entry in the file without the cases."""

    name: str
    info: Mapping[str, Any]
    cases: tuple[ShortBeamCase, ...]


_CASE_FIELDS = tuple(f.name for f in fields(ShortBeamCase))
_INTEGER_FIELDS = ("plies_above", "plies_below", "repeats")
_OPTIONAL_CASE_FIELDS = ("strength_cov_pct", "modulus_GPa", "modulus_cov_pct")


def _require_fields(where: str, entry: Any, expected: tuple[str, ...]) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected an object, got {type(entry).__name__}")
    missing = [name for name in expected if name not in entry]
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")


def _check_choice(where: str, value: Any, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{where}: {value!r} is not one of {', '.join(choices)}")


def _parse_case(where: str, entry: Any) -> ShortBeamCase:
    _require_fields(where, entry, _CASE_FIELDS)
    unknown = sorted(set(entry) - set(_CASE_FIELDS))
    if unknown:
        # Catches a stored percentage as well as a misspelt field.
        raise ValueError(f"{where}: unknown field {', '.join(unknown)}")
    if not isinstance(entry["case"], str) or not entry["case"]:
        raise ValueError(f"{where}: case must be a non-empty string")
    for name in _CASE_FIELDS[1:]:
        value = entry[name]
        if value is None and name in _OPTIONAL_CASE_FIELDS:
            continue
        kinds = int if name in _INTEGER_FIELDS else (int, float)
        if (isinstance(value, bool) or not isinstance(value, kinds)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{where}: {name} must be a positive number, got {value!r}")
    case = ShortBeamCase(**entry)
    if case.insert_height_mm >= case.thickness_mm:
        raise ValueError(f"{where}: the insert is as high as the laminate is thick")
    if case.stated_angle_deg >= 90.0:
        raise ValueError(f"{where}: stated_angle_deg must be below 90")
    if case.retention > MAX_RETENTION:
        raise ValueError(
            f"{where}: retention {case.retention:.3f} is above {MAX_RETENTION}; "
            "check the strengths and their units"
        )
    return case


def _parse_study(entry: Any) -> ShortBeamStudy:
    name = entry.get("name", "?") if isinstance(entry, dict) else "?"
    where = f"study {name}"
    _require_fields(where, entry, (*_STUDY_TEXT, *_STUDY_BLOCKS, *_STUDY_LISTS, "cases"))
    for text in _STUDY_TEXT:
        if not isinstance(entry[text], str) or not entry[text].strip():
            raise ValueError(f"{where}: {text} must be a non-empty string")
    for listed in (*_STUDY_LISTS, "cases"):
        if not isinstance(entry[listed], list):
            raise ValueError(f"{where}: {listed} must be a list")
    for block, names in _STUDY_BLOCKS.items():
        _require_fields(f"{where}, {block}", entry[block], names)
        for key in names:
            if entry[block][key] is None and key not in _MAY_BE_NULL:
                raise ValueError(f"{where}, {block}: {key} must not be null")
    _require_fields(f"{where}, porosity", entry["quality"]["porosity"],
                    ("value_pct", "upper_bound_pct"))
    _check_choice(f"{where}, geometry basis", entry["geometry"]["basis"], GEOMETRY_BASES)
    _check_choice(f"{where}, angle convention", entry["geometry"]["angle_convention"],
                  ANGLE_CONVENTIONS)
    _check_choice(f"{where}, pristine basis", entry["pristine"]["basis"], PRISTINE_BASES)

    cases = tuple(
        _parse_case(f"{where}, case {c.get('case', i) if isinstance(c, dict) else i}", c)
        for i, c in enumerate(entry["cases"])
    )
    if not cases:
        raise ValueError(f"{where}: no cases")
    if len({c.case for c in cases}) != len(cases):
        raise ValueError(f"{where}: two cases share a name")
    info = {key: value for key, value in entry.items() if key != "cases"}
    return ShortBeamStudy(name=entry["name"], info=info, cases=cases)


def parse_studies(document: Any) -> tuple[ShortBeamStudy, ...]:
    """Check a decoded document and return its studies.

    Raises ``ValueError`` on the first problem, naming where it is.
    """
    _require_fields("short-beam dataset", document, ("units", "studies"))
    if document["units"] != UNITS:
        raise ValueError(f"short-beam dataset: units must be {UNITS}, got {document['units']}")
    studies = tuple(_parse_study(entry) for entry in document["studies"])
    if len({s.name for s in studies}) != len(studies):
        raise ValueError("short-beam dataset: two studies share a name")
    return studies


def load_studies(path: Path = DATA_FILE) -> tuple[ShortBeamStudy, ...]:
    """Read and check the dataset file."""
    return parse_studies(json.loads(path.read_text(encoding="utf-8")))


def load_study(name: str, path: Path = DATA_FILE) -> ShortBeamStudy:
    """The study called *name*; ``KeyError`` if there is none."""
    for study in load_studies(path):
        if study.name == name:
            return study
    raise KeyError(name)
