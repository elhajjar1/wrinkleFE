# Contributing to WrinkleFE

Thank you for your interest in contributing to WrinkleFE! This document provides guidelines for contributing to the project.

## Reporting Issues

Open a new issue and pick the form that fits — the
[**New issue**](https://github.com/elhajjar1/wrinkleFE/issues/new/choose)
chooser offers five:

- **Bug report** — for incorrect behavior or crashes (asks for version
  and a reproduction).
- **Enhancement** — pre-seeded with the project's
  Where / What / Suggested approach / Acceptance criteria skeleton.
- **Validation / physics discrepancy** — when a predicted knockdown or
  strength disagrees with experiment or another model (material, layup,
  wrinkle geometry, measured vs. predicted, data source).
- **Contribute a validation dataset** — to share published measured
  strengths of wrinkled laminates; see the next section.
- **Usage question** — for "how do I…" questions about the science,
  the models or the API; it is labelled `question` automatically.

Blank issues stay enabled for anything that doesn't fit a form. A
results JSON's `provenance` block carries the version and environment
fields a bug report needs.

## Contributing a validation dataset

Measured strengths of wrinkled laminates are the most valuable
contribution to this project: every model is judged against them, and
the guidance on which model to trust comes from them. To share a
dataset, open a
[**Contribute a validation dataset**](https://github.com/elhajjar1/wrinkleFE/issues/new?template=validation_dataset.yml)
issue; the form asks for what an entry needs.

What happens next:

- The values are transcribed into the validation ledger
  (`tests/test_validation/ledger.json`) with their source, manufacturing
  route and laminate quality, and the current prediction is pinned, so
  any later model change that moves it shows up in the tests.
- Every applicable model is scored against the new cases in the
  head-to-head comparison and the parity figure, and the dataset is
  cited by name in the validation record.
- A dataset of doubtful quality, such as an undamaged baseline outside
  its test standard, is quarantined: kept as a regression guard and
  reported on its own, but left out of the pooled statistics.
- A manufacturing route outside today's validated scope (RTM, infusion,
  wet lay-up) comes into scope once at least two datasets from at least
  two labs, each with a stated route and an in-standard pristine
  baseline, are in the ledger.

Only published data is accepted: the values must come from a paper,
thesis or report that can be cited. Measured values are facts and are
transcribed with a citation, as for every dataset already in the ledger;
the paper itself, its text and its figures never enter the repository.

## Development Setup

```bash
# Clone the repository
git clone https://github.com/elhajjar1/wrinkleFE.git
cd wrinkleFE

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux

# Install in development mode with all dependencies
pip install -e ".[all,dev]"

# Run tests
pytest
```

## Python support policy

WrinkleFE supports **every CPython release still in bugfix or security
status**, and `requires-python` tracks the oldest of those. The CI
matrix in `.github/workflows/ci.yml` is the definition of "supported":
each supported version gets a required cell on Ubuntu and macOS, and the
trove classifiers in `pyproject.toml` list exactly those versions.

The one exception is the **newest** CPython. A version released within
the last year typically arrives before the scientific stack's binary
wheels do (VTK, pulled in by the `vtk` extra, is reliably the last to
land). Rather than leave that interpreter untested, it runs as a
non-blocking `test-experimental` job: Ubuntu only, `continue-on-error`,
installed without the `vtk` extra. It reports; it does not gate a pull
request.

Promotion is a single deliberate step, done all at once: move the
version into the required matrix with the full `[all,dev]` install,
delete the experimental job, and add the trove classifier. **A version
does not get a classifier while its cell is allowed to fail** — the
classifier is a support claim, and CI has to be able to back it.

Review this once a year, in October, when CPython cuts its next release:
add the new version as experimental, promote last year's if its wheels
have landed, and drop any version that has reached end-of-life.

### Dependency floors

The floors in `[project].dependencies` (`numpy`, `scipy`, `matplotlib`)
are a support claim too, and CI backs them: the `test-min-deps` job
installs exactly those versions on the oldest supported Python and runs
the fast lane. `scripts/min_constraints.py` derives the pins from
`pyproject.toml`, so there is one list to edit.

- If you use an API that needs a newer version, raise the floor in
  `pyproject.toml` in the same pull request. The job fails otherwise.
- `requirements.txt` (the deployed app) may ask for newer versions than
  the package, never older (`tests/test_requirements_consistency.py`).
- The optional extras' floors are not exercised: the app tests use a
  newer Streamlit testing API than the `streamlit` extra's floor has.

## Code Contributions

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes
4. Run the checks CI enforces and make sure they pass: `pytest`,
   `ruff check .` and `python -m mypy src/wrinklefe app.py streamlit_viz.py`
   (plus `sphinx-build -W docs docs/_build` for documentation changes)
5. For user-visible changes, add an entry to the `[Unreleased]` section
   of [`CHANGELOG.md`](https://github.com/elhajjar1/wrinkleFE/blob/main/CHANGELOG.md)
   — and call out anything that shifts predictions under its
   **Numerical results** category
6. Submit a pull request with a clear description

## Pre-commit hooks

`.pre-commit-config.yaml` mirrors the `lint` CI job so you catch lint and
type errors before pushing rather than after:

```bash
pip install -e ".[all,dev]" -c requirements-lint.txt   # CI's exact ruff/mypy/streamlit
pip install pre-commit
pre-commit install                        # ruff on every commit
pre-commit install --hook-type pre-push   # + mypy before a push
```

| Hook   | Stage      | What runs                                              |
|--------|------------|--------------------------------------------------------|
| `ruff` | commit     | `python -m ruff check` — the full `pyproject.toml` ruleset |
| `mypy` | pre-push   | `python -m mypy src/wrinklefe app.py streamlit_viz.py`  |

Both hooks are `language: system`: they invoke the ruff and mypy already
in your environment rather than installing their own copies in an isolated
venv. Installed through `-c requirements-lint.txt`, those are the exact
versions the CI lint job pins, so the hooks give CI's answer. Without the
constraints file you get whatever ruff and mypy are current, and a release
newer than CI's pin can disagree with it; mypy 2.4.0 rejected code 2.3.1
accepted. Upgrades to the pins arrive as Dependabot PRs. The mypy hook also
needs the full development install, because it type-checks `app.py` / `streamlit_viz.py`
against the real streamlit and plotly packages, exactly as the lint job
does. The constraints file pins streamlit too (1.65.0): 1.66.0 imports
`Never` from `typing`, which Python 3.10, the mypy target, lacks, and
mypy then reports 15 false errors in `app.py`. mypy is whole-tree and
runs on the **pre-push** stage only; it is too slow to sit on every
commit.

Run everything against the whole tree at once with `pre-commit run
--all-files` (add `--hook-stage pre-push` to include mypy). There is
deliberately no formatter hook — this repo does not use `ruff format` —
and no commit-stage pytest hook.

## Test coverage floor

`pyproject.toml`'s `[tool.coverage.report]` sets a `fail_under` floor, so
a drop in coverage fails the build instead of quietly uploading a worse
number to Codecov.

The floor gates the `test-full` job — the complete suite, which is what
the floor was measured against. The OS/Python matrix job also passes
`--cov`, but it deselects the slow integration solves, so its coverage is
structurally lower; it opts out with an explicit `--cov-fail-under=0`
rather than being held to a number its lane cannot reach.

The floor sits a couple of points below the measured total so ordinary
run-to-run variation does not flake the build. It is a **ratchet**: when
coverage rises durably, raise the floor in the same PR. Never lower it to
make a build pass — add the missing tests instead.

## Code Style

- Follow PEP 8 conventions
- Use type hints for function signatures
- Add docstrings to public functions and classes
- Keep functions focused and modular

## Testing

- Add tests for new functionality
- Maintain or improve test coverage
- Tests are in the `tests/` directory, organized by module

### Test markers and the fast path

The suite carries four registered pytest markers (declared in
`pyproject.toml`; `--strict-markers` is on, so a typo'd or undeclared
marker is a hard collection error rather than a silent no-op):

- `slow` — FE/CZM solves taking more than ~5 s per test.
- `integration` — end-to-end pipeline tests (`tests/integration/` and
  `tests/test_integration/`).
- `viz` — needs the streamlit/plotly extras.
- `benchmark` — the pytest-benchmark performance suite, excluded from a
  bare `pytest` run by the default `-m 'not benchmark'` in `addopts`.

For the inner development loop, skip the slow integration solves:

```bash
pytest -m "not slow"
```

This deselects every `tests/integration/` file and the handful of
individually-slow tests elsewhere, running in a small fraction of the
full-suite time while still exercising the unit and fast-integration
layers. CI mirrors this: the OS/Python matrix job runs `-m "not slow"`,
and a dedicated `test-full` job runs the complete suite (`-m "not
benchmark"`) once and owns the coverage upload. Run the full suite
locally (`pytest`) before opening a PR when your change touches the FE,
CZM, or analysis paths.

Both lanes run in parallel with
[`pytest-xdist`](https://pytest-xdist.readthedocs.io/) (in the `dev`
extra), in CI and locally:

```bash
pytest -m "not slow" -n auto
```

On four cores the fast lane takes about two minutes instead of six to
eight. Tests must therefore not depend on each other's side effects or on
running in a fixed order: use `tmp_path` for files, and fixtures for
shared results. Do not pass `-n` to the benchmark suite, which disables
itself under xdist.

### Doctests

The `>>>` examples in the source docstrings are executed as tests so a
drift between the documented output and real behaviour is caught. They
run via a dedicated invocation (and a matching `doctests` CI job), kept
**out** of the default `addopts` so a doc example can never block the
core suite:

```bash
pytest --doctest-modules src/wrinklefe -q
```

`doctest_optionflags = "NORMALIZE_WHITESPACE ELLIPSIS"` (in
`pyproject.toml`) is applied, so `...` may stand in for volatile float
digits and array/line-wrap whitespace is tolerated.

When you add or edit a docstring example, triage it into one of:

- **Make it exact** — include the setup lines and the *real* expected
  output (run the snippet and paste the actual repr; never guess). This
  is preferred for scalar/short-array/pure-function examples, which then
  act as regression guards. Wrap NumPy scalar results in `bool(...)` /
  `float(...)` so the repr is stable across NumPy versions.
- **Mark `# doctest: +SKIP`** when a faithful example would need a heavy
  object (a generated mesh, a full FE solve, a fitted result) or be
  slow. An illustrative snippet is fine, but it **must** be explicitly
  `+SKIP` — non-runnable examples are marked, never silently unrun.
- **Convert to a plain code block** (strip the `>>>`) only if it was
  never meant as an executable transcript.

Keep the doctests fast (target < ~1 min); never let a "make exact"
example trigger a real FE solve.

### Benchmarks

Performance micro-benchmarks for the hot kernels live in
`tests/test_benchmarks/` and use
[`pytest-benchmark`](https://pytest-benchmark.readthedocs.io/) (in the
`dev` extra). Each is marked `benchmark` and `slow`, so it is excluded
from both a bare `pytest` run and the `-m "not slow"` fast lane. Run and
save timings explicitly:

```bash
# run the suite
pytest tests/test_benchmarks -m benchmark

# capture before/after numbers around a change
pytest tests/test_benchmarks -m benchmark --benchmark-autosave
```

CI runs these in a dedicated `benchmarks` job that autosaves the timings
as a downloadable artifact and compares them against the committed
baseline in `tests/test_benchmarks/baseline/`, flagging a median
regression worse than 2x (`--benchmark-compare-fail=median:100%`). The 2x
threshold is deliberate: shared CI runners have large run-to-run CPU
variance and a tighter bound would flake.

**The compare step is currently non-blocking** (`continue-on-error:
true`). The committed baseline was generated inside a development
container rather than captured from a GitHub runner — on Python 3.12, so
its pytest-benchmark machine id (`Linux-CPython-3.12-64bit`) matches the
job's storage key, but on different hardware. Absolute timings are
therefore not comparable to a runner's, and a hard failure would be noise.
The step still runs and reports on every build, so the gate is armed and
visible rather than silently skipped.

**To promote it to a blocking gate:**

1. Download the `benchmark-timings` artifact from a green `main` run of
   the `benchmarks` job.
2. Replace the `*.json` run under
   `tests/test_benchmarks/baseline/<machine-id>/` with the downloaded
   one, keeping the machine-id directory that matches the `benchmarks`
   job's interpreter.
3. In the same PR, drop `continue-on-error: true` from the "Compare
   against committed baseline" step in `.github/workflows/ci.yml`.

**Refreshing the baseline** is a deliberate, reviewed act — never
automatic. When an intentional performance change (or a runner upgrade)
shifts the numbers, capture a fresh artifact from a green `main` run and
replace the file under `tests/test_benchmarks/baseline/` in its own PR,
so the reviewer can see exactly which kernels moved and why.

## Adding Materials

To add a new material to the built-in library, add an entry in `src/wrinklefe/core/material.py` in the `_load_builtins()` method. Include all elastic constants, strength allowables, and a literature reference.

For one-off or ad-hoc materials you do not need to modify source — turn on
**Expert mode** in the Streamlit app and pick **Custom…** from the
**Material** selectbox. The inline editor exposes E1/E2/E3, G12/G13/G23,
ν12/ν13/ν23 and the Xt/Xc/Yt/Yc/Zt/Zc/S12/S13/S23 allowables, seeded from
IM7/8552. Custom materials are scoped to the current Streamlit session and
do not persist; use the source-level workflow above for anything you want
to keep. See [`DEPLOYMENT_STREAMLIT.md`](docs/internal/DEPLOYMENT_STREAMLIT.md) for a
full feature tour.

## Release procedure

Releases are cut by pushing a tag. `.github/workflows/release.yml` does
the rest — building, verifying and publishing — so nobody handles PyPI
credentials and nothing is uploaded from a laptop.

### Cutting a release

1. **Bump the version everywhere it is written, in one commit.**
   - `pyproject.toml` → `[project].version`
   - `CITATION.cff` → `version:` **and** `date-released:` (the date of
     *this* release, ISO `YYYY-MM-DD`)
   - `src/wrinklefe/__init__.py` → the fallback `__version__`
   - `README.md` → the plain-text citation and the BibTeX entry (no test
     checks these two)
   - `tests/test_version.py` → `test_version_is_the_current_release`

   `tests/test_version.py` fails CI if these disagree with each other or
   with `wrinklefe.__version__`, so a forgotten file is caught before it
   can reach a release.

2. **Close out the changelog.** In `CHANGELOG.md`, move everything under
   `## [Unreleased]` beneath a new `## [X.Y.Z]` heading, leave
   `[Unreleased]` empty, and add the two link-reference definitions at
   the bottom (`[Unreleased]` compare link, `[X.Y.Z]` tag link).
   `tests/test_changelog.py` checks the skeleton and that every heading
   resolves to a link reference.

3. **Merge that to `main` and let CI go green.** The `build` job in
   `ci.yml` already builds the sdist and wheel, runs `twine check` and
   enforces the sdist-content guard, so packaging breakage surfaces here
   rather than mid-release.

4. **Tag and push.**

   ```bash
   git checkout main && git pull
   git tag -a v1.2.3 -m "WrinkleFE 1.2.3"
   git push origin v1.2.3
   ```

   The tag must be `v` + the exact version from step 1. It does not have
   to be right by luck: the release workflow installs the wheel it just
   built and compares the tag against the wheel's own
   `importlib.metadata` version, failing before anything is published if
   they differ. To recover, delete the tag locally and on the remote,
   fix the version, and re-tag.

5. **Watch the release run.** In order: `build` → `version-check`,
   `ci-green` (waits for CI and Lint to pass on the tagged commit, so it
   can take half an hour) and `wheel-test` (the wheel installed into a
   clean venv on Python 3.10–3.13) → `publish` (PyPI) → `github-release`. If the `pypi`
   environment has required reviewers, `publish` waits for an approval.

6. **Nothing to do for the DOI.** Zenodo archives the GitHub Release and
   mints a version DOI under the existing concept DOI
   (`10.5281/zenodo.23105908`), which `CITATION.cff` and the README already cite and
   which never changes. Check that the new version appears on the
   [Zenodo record](https://doi.org/10.5281/zenodo.23105908).

### One-time setup (maintainer)

Two things the workflow cannot do for itself; both are done once, by a
maintainer, on an external site.

**PyPI trusted publisher.** Publishing uses OIDC — no API token exists in
repository secrets — which requires registering this workflow as a
trusted publisher first. On <https://pypi.org>, go to the `wrinklefe`
project → *Manage* → *Publishing* → *Add a new publisher* → *GitHub*, and
enter exactly:

| Field                   | Value          |
| ----------------------- | -------------- |
| Owner                   | `elhajjar1`    |
| Repository name         | `wrinkleFE`    |
| Workflow name           | `release.yml`  |
| Environment name        | `pypi`         |

All four must match `.github/workflows/release.yml`; PyPI refuses the
token request otherwise. If the project does not exist on PyPI yet, add a
*pending* publisher with the same fields from the account-level
*Publishing* page instead — the project is created on first upload.

Then, in the GitHub repository settings, create the `pypi` environment
(*Settings* → *Environments* → *New environment* → `pypi`). Adding
required reviewers there makes every publish a two-person action, which
is the recommended setting.

**Zenodo archiving (for the software DOI, issue #284).** Sign in to
<https://zenodo.org> with GitHub, authorising the `admin:repo_hook` and
`read:org` scopes; open *GitHub* from the account menu, find
`elhajjar1/wrinkleFE` in the repository list, and flip its toggle **On**.
Zenodo installs a webhook and archives every GitHub Release created from
then on — so the toggle must be flipped *before* the release you want
archived. Zenodo reads `CITATION.cff` for authors, title and license.

Each release then gets a version DOI, and Zenodo also mints a **concept
DOI** that always resolves to the latest version. This is done: archiving
was enabled and 1.2.0 minted the concept DOI `10.5281/zenodo.23105908`, which
`CITATION.cff` (`doi:` and `identifiers:`) and the README (badge, plain-text
citation, BibTeX) cite. It never changes, so later releases need no DOI
edits. Version DOIs are deliberately not committed: the file is written
before a release is archived, so it could only ever name the previous one.
`tests/test_citation_doi.py` keeps the README and `CITATION.cff` in step.

### Rehearsing an upload

The release workflow only ever targets PyPI proper. To rehearse the
upload itself against TestPyPI, do it by hand from a clean checkout:

```bash
python -m build
twine check dist/*
scripts/check_sdist_contents.sh dist
twine upload -r testpypi dist/*
```

Note that TestPyPI needs its own account and its own trusted publisher or
token, and that a version number can only be uploaded once there too — so
rehearse with a `.devN` suffix rather than burning the real version.

## Questions

For questions about the science or implementation, open a
[**Usage question**](https://github.com/elhajjar1/wrinkleFE/issues/new?template=question.yml)
issue; the form applies the `question` label for you.
