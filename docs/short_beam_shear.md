# Short-beam shear: data and a screening estimate (experimental)

Short-beam shear (ASTM D2344) is a quick quality test: a small, thick
coupon is bent over a short span until it shears apart between plies. The
result is governed by the matrix and the bond between plies. It is a
check on laminate quality, not the strength of a part.

WrinkleFE does **not** predict interlaminar shear strength. This page
covers a small dataset, and an experimental estimate for one question:
*would a short-beam test notice this wrinkle?* Porosity, the usual reason
to run the test, is outside this tool.

## The dataset

`validation/short_beam_shear.json` holds short-beam tests on wrinkled
laminates. It is **unscored**: not in the validation ledger, and in no
published count or margin.

There is one study so far, Li et al. (2027),
[DOI 10.1007/s10409-026-60364-x](https://doi.org/10.1007/s10409-026-60364-x):
twelve configurations, five coupons each, of unidirectional S-glass/epoxy.
A cured resin insert at mid-thickness makes the wrinkle. Three things to
know before using it:

- Wrinkle sizes are the **designed** insert sizes. A sister study measured
  crests of about two-thirds of the designed height on the same inserts.
- The pristine strengths are borrowed from an earlier paper, not tested
  alongside.
- Porosity is reported only as below 2 %.

Against those pristine strengths, inserts up to 0.125 of the laminate
thickness, the smallest ratio tested, cost no strength that stands out from
scatter. Above that, wrinkles that are longer for the thickness cost more,
up to 69 %.

**"No loss" depends on the borrowed strength.** Tests on a pristine
laminate of the same glass fibre
([Wang et al., 2024](https://doi.org/10.11868/j.issn.1005-5053.2023.000021);
6 to 20 mm, resin not named) follow a trend that gives 85.5 MPa at 4 mm,
where the source uses 79.1 MPa. By that trend the three smallest wrinkles
in the 4 mm laminate lost 7 to 8 %.

## The same wrinkles in compression

Six of the wrinkles were also tested in compression, by the same group
(Dataset E in the [validation record](validation.md)):

| Coupon | Thickness (mm) | Insert (mm) | Loss in short-beam shear | Loss in compression |
|---|---|---|---|---|
| 4-4 | 4 | 1.0 × 7.4 | 29 % | 63 % |
| 4-5 | 4 | 1.5 × 11 | 45 % | 66 % |
| 6-4 | 6 | 1.0 × 7.4 | 12 % | 58 % |
| 6-5 | 6 | 1.5 × 11 | 34 % | 64 % |
| 8-4 | 8 | 1.0 × 7.4 | 3 % | 55 % |
| 8-5 | 8 | 1.5 × 11 | 19 % | 62 % |

The compression losses are against 1216 MPa, the pristine strength in the
source papers' material table. It is the prepreg supplier's value,
measured on 2 mm coupons. No pristine laminate of the tested thicknesses
(4.2, 6.3 and 8.4 mm) was tested in compression, and the compression
study itself shows a thickness effect, so part of each compression loss
may be the thickness and not the wrinkle. (Until December 2026 this
column was against 830 MPa, a value in neither paper, and read 34 % to
49 %.)

Both tests rank the six in the same order, but the sizes of the losses
differ. Coupon 8-4 is the warning: about 3 % in shear, within scatter,
and about 55 % in compression. **A passing short-beam test does not clear
a wrinkle.** Six pairs with borrowed pristine strengths do not support a
rule for converting one loss into the other.

`python validation/short_beam_vs_compression.py` prints the table.

## The screening estimate

```python
from wrinklefe.core.short_beam import screen_short_beam

# Full height, full length and laminate thickness, in mm.
result = screen_short_beam(1.0, 7.4, 8.0, cov=0.05, repeats=5)
print(result.noticeable)       # False
print(result.in_fitted_range)  # True
print(result.summary())
```

The estimate is no loss up to a height of 0.125 of the thickness. Above
it, the loss is 0.657 times the wrinkle's share of the span. It then
compares that loss with the smallest difference two sets of coupons can
show at 95 % confidence, given their scatter and number: about 7 % for
five coupons a set at 5 % scatter.

Its limits:

- One constant, fitted to the twelve configurations above. No other study
  has checked it. Its largest error is about 9 points of retention.
- Unidirectional laminates of 4 to 8 mm with the wrinkle at mid-thickness.
  Other inputs still return a number, marked as outside the fitted range.
- The formula steps sharply at 0.125. No smaller ratio was tested, so near
  that value treat the answer as unknown.
- Heights are full and designed. A measured height entered as it is makes
  a wrinkle look milder than the source's data would.
- It feeds no knockdown, severity, disposition or acceptance limit.

## Adding a study

1. Add an entry to `studies` in the JSON file, copying the first one's
   fields. Convert to the units at the top of the file.
2. State whether sizes are `designed` or `measured`, and whether the
   pristine strength is `borrowed`, from the `same_plate` or from the
   `same_study`. Use `null` for what the source does not report.
3. List errors found in the source. Do not store retentions: they are
   derived from the strengths.
4. Run `pytest tests/test_short_beam.py`. The loader names any field that
   is missing or implausible.

A new study does not change the estimate. Refit it deliberately with
`calibrate_short_beam`, and say so in the changelog.
