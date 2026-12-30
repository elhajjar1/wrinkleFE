"""Would a short-beam-shear coupon test notice this wrinkle?

**Experimental.** Short-beam shear (ASTM D2344) is a quick quality test of
a laminate. This module estimates how much of the pristine short-beam
strength a coupon keeps when it holds one wrinkle, and whether that loss
would stand out from the test's own scatter. It is a statement about the
**coupon test**, not about a part: no analysis path uses it, and it feeds
no knockdown, severity, disposition, acceptance limit or validation
margin.

The form is one threshold and one fitted constant::

    K = 1                              for h / T <= h0
    K = 1 - c * min(1, L / span)       otherwise

with ``h`` the full wrinkle height, ``L`` its full length, ``T`` the
laminate thickness and ``span`` the support span (4 T unless given). The
threshold ``h0 = 0.125`` is the source's; it is the lowest ratio the
source tested, so where the loss really starts is not known, and "no loss"
rests on a pristine strength borrowed from another paper. The constant
``c`` is a least-squares fit to twelve coupon configurations of one study.
Other forms with one constant fit those twelve nearly as well, so the
fit does not identify a mechanism.

Three points on the inputs:

* Heights are **designed** heights. The source gives the size of the resin
  insert that made each wrinkle, not the size of the wrinkle after cure.
  In a sister study the crests measured on the same inserts were about
  **two-thirds** of the designed height. A height measured on a real
  part is therefore not the same quantity as ``wrinkle_height`` here:
  entered as it is, it can fall below the threshold when the source's
  own basis would put it above. The module does not convert it.
* ``wrinkle_height`` is the **full** height, not the half-amplitude that
  :class:`~wrinklefe.analysis.AnalysisConfig` takes: ``h = 2 A``.
* ``wrinkle_length`` is one full period, the ``wavelength`` of the rest of
  the package.

The data, and how to add a study to them, are described in
``docs/short_beam_shear.md``.

References
----------
- Li, X. et al. (2027). Acta Mech. Sin. 43, 760364.
  DOI 10.1007/s10409-026-60364-x (the twelve configurations).
- Li, X. et al. (2024). Compos. Sci. Technol. 256:110762 (crest heights
  measured on the same inserts; Dataset E).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from wrinklefe.core._checks import require_count, require_finite
from wrinklefe.core.process import ManufacturingProcess, parse_process

__all__ = [
    "SHORT_BEAM_CAVEAT",
    "SHORT_BEAM_LI2027",
    "ShortBeamParameters",
    "ShortBeamScreening",
    "calibrate_short_beam",
    "screen_short_beam",
    "short_beam_retention",
    "smallest_noticeable_loss",
]

#: What the estimate is not. Every :class:`ShortBeamScreening` carries it.
SHORT_BEAM_CAVEAT = (
    "Experimental: fitted to the twelve coupon configurations of one study "
    "and not validated against any other. It estimates the result of a "
    "short-beam coupon test, not a part's interlaminar strength. The test "
    "does not separate a wrinkle from porosity or any other cause of a low "
    "result. A wrinkle the test does not notice can still lose compression "
    "strength, so a passing short-beam result does not clear a wrinkle."
)

#: Allows for rounding in ratios such as 0.3 / 2.4 against 0.125.
_RATIO_TOL = 1e-9


@dataclass(frozen=True)
class ShortBeamParameters:
    """Fitted constants of the short-beam estimate, and what they rest on.

    Parameters
    ----------
    loss_coefficient : float
        ``c``: the fraction of strength lost by a wrinkle as long as the
        span or longer. In ``(0, 1]``.
    height_threshold : float
        ``h0``: wrinkle height over laminate thickness up to which no loss
        is predicted. Must be > 0.
    name : str
        Identifier.
    study : str
        The source the constants were fitted to.
    fitted_materials : tuple of str
        Material-card names of the fitted material system.
    fitted_process : ManufacturingProcess, optional
        The manufacturing route of the fitted laminates.
    n_cases : int
        Number of configurations in the fit, those below the threshold
        included.
    largest_fit_error, largest_loo_error : float
        Largest absolute error of the predicted retention over those
        cases: in the fit, and when each case in turn is predicted from a
        fit to the others.
    thickness_range, height_ratio_range, length_ratio_range : tuple
        Smallest and largest laminate thickness (mm), height / thickness
        and length / thickness in the fit.
    span_to_thickness : float
        The span-to-thickness ratio of the fitted tests.
    typical_cov : float
        Typical coefficient of variation of the fitted strengths, as a
        fraction.
    typical_repeats : int
        Coupons tested per configuration.
    """

    loss_coefficient: float
    height_threshold: float
    name: str
    study: str
    n_cases: int
    largest_fit_error: float
    largest_loo_error: float
    thickness_range: tuple[float, float]
    height_ratio_range: tuple[float, float]
    length_ratio_range: tuple[float, float]
    span_to_thickness: float = 4.0
    typical_cov: float = 0.05
    typical_repeats: int = 5
    fitted_materials: tuple[str, ...] = ()
    fitted_process: ManufacturingProcess | None = None

    def __post_init__(self) -> None:
        for attr in ("loss_coefficient", "height_threshold", "span_to_thickness",
                     "typical_cov"):
            require_finite(attr, getattr(self, attr), 0.0, strict=True)
        if self.loss_coefficient > 1.0:
            raise ValueError(
                "loss_coefficient must not exceed 1 (a coupon cannot lose "
                f"more than its strength), got {self.loss_coefficient}"
            )
        require_count("typical_repeats", self.typical_repeats, 2)
        object.__setattr__(
            self, "fitted_materials", tuple(self.fitted_materials)
        )
        if self.fitted_process is not None:
            object.__setattr__(
                self, "fitted_process", parse_process(self.fitted_process)
            )


#: Fitted to ``validation/short_beam_shear.json`` (Li 2027), rounded;
#: ``tests/test_short_beam.py`` re-fits it with :func:`calibrate_short_beam`.
#: The predictions miss by 0.021 of the pristine strength on average.
SHORT_BEAM_LI2027 = ShortBeamParameters(
    loss_coefficient=0.657,
    height_threshold=0.125,
    name="AC318_S6C10_molded_short_beam",
    study="Li et al. (2027), Acta Mech. Sin. 43, 760364",
    n_cases=12,
    largest_fit_error=0.085,
    largest_loo_error=0.088,
    thickness_range=(4.0, 8.0),
    height_ratio_range=(0.125, 0.375),
    length_ratio_range=(0.9, 5.5),
    span_to_thickness=4.0,
    typical_cov=0.05,
    typical_repeats=5,
    fitted_materials=("AC318_S6C10",),
    fitted_process=ManufacturingProcess.PREPREG_PRESS,
)


def _retention(height, length, thickness, span, coefficient, threshold):
    """The model on plain arrays."""
    above = height / thickness > threshold * (1.0 + _RATIO_TOL)
    return 1.0 - np.where(above, coefficient * np.minimum(1.0, length / span), 0.0)


def short_beam_retention(
    wrinkle_height: float,
    wrinkle_length: float,
    thickness: float,
    span: float | None = None,
    params: ShortBeamParameters = SHORT_BEAM_LI2027,
) -> float:
    """Estimated short-beam strength of the coupon over the pristine one.

    Parameters
    ----------
    wrinkle_height : float
        Full wrinkle height (mm), on the **designed** basis of the source
        (see the module notes): not a half-amplitude, and not a height
        measured after cure.
    wrinkle_length : float
        Full wrinkle length (mm).
    thickness : float
        Laminate thickness (mm).
    span : float, optional
        Support span (mm). Default: the fitted tests' span ratio times the
        thickness, i.e. 4 T.
    params : ShortBeamParameters
        Fitted constants.

    Returns
    -------
    float
        Retention in ``[0, 1]``; 1 means no loss.
    """
    require_finite("wrinkle_height", wrinkle_height, 0.0)
    require_finite("wrinkle_length", wrinkle_length, 0.0, strict=True)
    require_finite("thickness", thickness, 0.0, strict=True)
    if wrinkle_height >= thickness:
        raise ValueError(
            f"wrinkle_height ({wrinkle_height}) must be smaller than the "
            f"laminate thickness ({thickness})"
        )
    if span is None:
        span = params.span_to_thickness * thickness
    require_finite("span", span, 0.0, strict=True)
    return float(_retention(
        wrinkle_height, wrinkle_length, thickness, span,
        params.loss_coefficient, params.height_threshold,
    ))


def smallest_noticeable_loss(cov: float, repeats: int) -> float:
    """Smallest strength loss a comparison of two coupon sets can show.

    The rule is a two-sided 95 % comparison of two means (Student's t):
    ``repeats`` wrinkled coupons against ``repeats`` pristine ones, both
    with a standard deviation of ``cov`` times the pristine strength::

        t(0.975, 2 n - 2) * cov * sqrt(2 / n)

    A true loss of exactly this size would be noticed only about half the
    time, so a loss just above it is not a safe catch.

    Parameters
    ----------
    cov : float
        Coefficient of variation of the coupon strength, as a fraction
        (0.05 for 5 %).
    repeats : int
        Coupons per set, at least 2.
    """
    require_finite("cov", cov, 0.0, strict=True)
    if cov >= 1.0:
        raise ValueError(
            f"cov is a fraction (0.05 for 5 %) and must be below 1, got {cov}"
        )
    require_count("repeats", repeats, 2)
    t = float(stats.t.ppf(0.975, 2 * repeats - 2))
    return t * cov * math.sqrt(2.0 / repeats)


@dataclass(frozen=True)
class ShortBeamScreening:
    """The answer of :func:`screen_short_beam`.

    Attributes
    ----------
    retention : float
        Estimated short-beam strength over the pristine one.
    noticeable : bool
        Whether the estimated loss exceeds :attr:`smallest_noticeable_loss`.
        A comparison of two estimates, not a detection guarantee.
    smallest_noticeable_loss : float
        See :func:`smallest_noticeable_loss`.
    cov, repeats : float, int
        The coupon scatter and set size that were assumed.
    in_fitted_range : bool
        Whether every input lies inside the range of the fitted tests.
    outside_range : tuple of str
        The inputs that do not, in words. Empty when all do.
    params : ShortBeamParameters
        The constants used, with the study behind them and their errors.
    caveat : str
        :data:`SHORT_BEAM_CAVEAT`.
    """

    retention: float
    noticeable: bool
    smallest_noticeable_loss: float
    cov: float
    repeats: int
    in_fitted_range: bool
    outside_range: tuple[str, ...]
    params: ShortBeamParameters
    caveat: str = SHORT_BEAM_CAVEAT

    @property
    def loss(self) -> float:
        """Estimated fraction of the pristine short-beam strength lost."""
        return 1.0 - self.retention

    @property
    def largest_fit_error(self) -> float:
        """Largest retention error over the fitted cases."""
        return self.params.largest_fit_error

    @property
    def largest_loo_error(self) -> float:
        """Largest retention error when each case is left out in turn."""
        return self.params.largest_loo_error

    def summary(self) -> str:
        """The result in a few plain sentences, caveat included."""
        verdict = (
            "The test would probably notice this wrinkle"
            if self.noticeable
            else "The test would probably not notice this wrinkle"
        )
        scope = (
            "The inputs are inside the fitted range."
            if self.in_fitted_range
            else "Outside the fitted range: " + "; ".join(self.outside_range) + "."
        )
        return "\n".join((
            f"Estimated short-beam strength retention: {self.retention:.2f} "
            f"(largest error {self.largest_fit_error:.3f} in the fit, "
            f"{self.largest_loo_error:.3f} with the case left out).",
            f"{verdict}: estimated loss {100 * self.loss:.0f}%, smallest "
            f"noticeable loss {100 * self.smallest_noticeable_loss:.0f}% for "
            f"{self.repeats} coupons a set at {100 * self.cov:g}% scatter.",
            scope,
            f"Fitted to: {self.params.study}. The material and cure route "
            "are not checked.",
            self.caveat,
        ))


def _outside_range(
    height: float, length: float, thickness: float, span: float,
    unidirectional: bool, mid_thickness: bool, params: ShortBeamParameters,
) -> tuple[str, ...]:
    """What puts the inputs outside the fitted tests, in words."""
    checks = (
        ("laminate thickness (mm)", thickness, params.thickness_range),
        ("height / thickness", height / thickness, params.height_ratio_range),
        ("length / thickness", length / thickness, params.length_ratio_range),
        ("span / thickness", span / thickness,
         (params.span_to_thickness, params.span_to_thickness)),
    )
    notes = [
        f"{label} {value:.3g} is not within {low:g} to {high:g}"
        if low < high else f"{label} {value:.3g} is not {low:g}"
        for label, value, (low, high) in checks
        if not low * (1.0 - _RATIO_TOL) <= value <= high * (1.0 + _RATIO_TOL)
    ]
    if not unidirectional:
        notes.append("the laminate is not unidirectional")
    if not mid_thickness:
        notes.append("the wrinkle is not at mid-thickness")
    return tuple(notes)


def screen_short_beam(
    wrinkle_height: float,
    wrinkle_length: float,
    thickness: float,
    span: float | None = None,
    *,
    unidirectional: bool = True,
    mid_thickness: bool = True,
    cov: float | None = None,
    repeats: int | None = None,
    params: ShortBeamParameters = SHORT_BEAM_LI2027,
) -> ShortBeamScreening:
    """Estimate whether a short-beam coupon test would notice a wrinkle.

    Parameters
    ----------
    wrinkle_height, wrinkle_length, thickness, span
        As for :func:`short_beam_retention`: the full, **designed** height
        and full length of the wrinkle, the laminate thickness and the
        support span, in mm.
    unidirectional, mid_thickness : bool
        Whether the laminate is unidirectional and the wrinkle sits at
        mid-thickness, as in every fitted test. The estimate does not
        change; ``False`` puts the result outside the fitted range.
    cov : float, optional
        Coefficient of variation of the coupon strength as a fraction.
        Default: the fitted study's typical value.
    repeats : int, optional
        Coupons per set. Default: the fitted study's.
    params : ShortBeamParameters
        Fitted constants.

    Returns
    -------
    ShortBeamScreening
        The estimate, its range check, its errors and its caveat. It is
        returned outside the fitted range too, marked as such.
    """
    retention = short_beam_retention(
        wrinkle_height, wrinkle_length, thickness, span, params
    )
    if span is None:
        span = params.span_to_thickness * thickness
    if cov is None:
        cov = params.typical_cov
    if repeats is None:
        repeats = params.typical_repeats
    noticeable_loss = smallest_noticeable_loss(cov, repeats)
    outside = _outside_range(
        wrinkle_height, wrinkle_length, thickness, span,
        unidirectional, mid_thickness, params,
    )
    return ShortBeamScreening(
        retention=retention,
        noticeable=1.0 - retention > noticeable_loss,
        smallest_noticeable_loss=noticeable_loss,
        cov=cov,
        repeats=repeats,
        in_fitted_range=not outside,
        outside_range=outside,
        params=params,
    )


def calibrate_short_beam(
    wrinkle_height,
    wrinkle_length,
    thickness,
    span,
    retention,
    *,
    height_threshold: float = 0.125,
    typical_cov: float = 0.05,
    typical_repeats: int = 5,
    name: str = "short_beam",
    study: str = "",
    fitted_materials: tuple[str, ...] = (),
    fitted_process: ManufacturingProcess | None = None,
) -> ShortBeamParameters:
    """Least-squares fit of the loss coefficient to measured retentions.

    The threshold is given, not fitted: the source's lowest tested height
    ratio is the threshold itself. Cases at or below it do not enter the
    fit but count in the errors and the range.

    Parameters
    ----------
    wrinkle_height, wrinkle_length, thickness, span, retention : array-like
        One value per tested configuration (lengths in mm). All tests must
        share one span-to-thickness ratio.
    height_threshold : float
        ``h0`` of the module notes.
    typical_cov, typical_repeats, name, study, fitted_materials, fitted_process
        Recorded on the result.

    Raises
    ------
    ValueError
        If the arrays differ in length or hold a value that is not finite
        and positive, the span ratios differ, or fewer than two cases lie
        above the threshold.
    """
    data = [np.atleast_1d(np.asarray(a, dtype=float)) for a in
            (wrinkle_height, wrinkle_length, thickness, span, retention)]
    if len({a.shape for a in data}) != 1 or data[0].ndim != 1:
        raise ValueError("all inputs must be one-dimensional and equally long")
    if not all(np.all(np.isfinite(a) & (a > 0)) for a in data):
        raise ValueError("all inputs must be finite and positive")
    h, length, t, s, k = data
    span_ratio = s / t
    if not np.allclose(span_ratio, span_ratio[0]):
        raise ValueError("all tests must share one span-to-thickness ratio")

    # K is linear in c, so the fit is the loss a unit coefficient gives
    # projected on the measured loss. Zero below the threshold.
    unit_loss = 1.0 - _retention(h, length, t, s, 1.0, height_threshold)
    if np.count_nonzero(unit_loss) < 2:
        raise ValueError("at least two cases must lie above the height threshold")
    cross, square = unit_loss * (1.0 - k), unit_loss**2
    c = cross.sum() / square.sum()
    c_without = (cross.sum() - cross) / (square.sum() - square)

    def span_of(values) -> tuple[float, float]:
        return float(values.min()), float(values.max())

    return ShortBeamParameters(
        loss_coefficient=float(c),
        height_threshold=height_threshold,
        name=name,
        study=study,
        n_cases=len(k),
        largest_fit_error=float(np.max(np.abs(1.0 - c * unit_loss - k))),
        largest_loo_error=float(np.max(np.abs(1.0 - c_without * unit_loss - k))),
        thickness_range=span_of(t),
        height_ratio_range=span_of(h / t),
        length_ratio_range=span_of(length / t),
        span_to_thickness=float(span_ratio[0]),
        typical_cov=typical_cov,
        typical_repeats=typical_repeats,
        fitted_materials=fitted_materials,
        fitted_process=fitted_process,
    )
