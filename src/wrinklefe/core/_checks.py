"""Shared argument checks for constructors and public functions.

A sign check such as ``if x <= 0: raise`` lets NaN through, because every
comparison with NaN is False.  These helpers check finiteness first, so a
NaN or infinite argument is rejected where it is passed rather than
surfacing later as a NaN result or a crash deep in a solve.
"""

from __future__ import annotations

import math
import numbers


def require_finite(
    name: str,
    value: float,
    minimum: float | None = None,
    *,
    strict: bool = False,
) -> None:
    """Raise ``ValueError`` unless *value* is finite and at least *minimum*.

    With *strict*, *value* must exceed *minimum*.  With no *minimum*, any
    finite value passes.
    """
    ok = math.isfinite(value) and (
        minimum is None
        or (value > minimum if strict else value >= minimum)
    )
    if ok:
        return
    if minimum is None:
        bound = ""
    elif minimum == 0:
        bound = " and positive" if strict else " and non-negative"
    else:
        bound = f" and {'>' if strict else '>='} {minimum:g}"
    raise ValueError(f"{name} must be finite{bound}, got {value}")


def require_count(name: str, value: int, minimum: int) -> None:
    """Raise unless *value* is an integer no smaller than *minimum*.

    ``TypeError`` for a non-integer (``bool`` included), ``ValueError``
    for one below *minimum*.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__} {value!r}"
        )
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
