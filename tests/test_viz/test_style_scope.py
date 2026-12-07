"""The plotting functions must not change the user's matplotlib settings.

Every ``wrinklefe.viz`` plotting function used to call
``set_publication_style()``, which rewrote the global
``matplotlib.rcParams`` (serif fonts, constrained layout, 300-dpi tight
saves) for the rest of the session: a user's own figures, and the
Streamlit app's, changed style once any WrinkleFE plot had been drawn, and
their ``tight_layout()`` calls then warned that the layout engine had
changed. The style is now applied only while a plotting function draws
(``publication_style``); ``set_publication_style()`` stays as the explicit,
global opt-in.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")  # headless; no display required

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from wrinklefe.core.wrinkle import GaussianSinusoidal
from wrinklefe.viz import publication_style, set_publication_style
from wrinklefe.viz.plots_2d import plot_morphology_factor, plot_wrinkle_profile


@pytest.fixture(autouse=True)
def _clean():
    """No open figures, and the session's rcParams restored afterwards."""
    plt.close("all")
    with mpl.rc_context():
        yield
    plt.close("all")


def _rc() -> dict:
    return dict(mpl.rcParams)


def test_a_plot_leaves_the_global_settings_untouched():
    before = _rc()
    plot_wrinkle_profile(GaussianSinusoidal(0.3, 16.0, 12.0, center=24.0))
    plot_morphology_factor()
    assert _rc() == before


def test_the_plot_itself_still_gets_the_publication_style():
    ax = plot_wrinkle_profile(GaussianSinusoidal(0.3, 16.0, 12.0,
                                                 center=24.0))
    fig = ax.figure
    engine = fig.get_layout_engine()
    assert engine is not None and type(engine).__name__ == (
        "ConstrainedLayoutEngine")
    assert ax.xaxis.label.get_family() == ["serif"]


def test_a_users_own_figure_is_unaffected_afterwards():
    plot_wrinkle_profile(GaussianSinusoidal(0.3, 16.0, 12.0, center=24.0))
    fig, ax = plt.subplots()
    assert fig.get_layout_engine() is None
    ax.set_xlabel("mine")
    assert ax.xaxis.label.get_family() == list(mpl.rcParams["font.family"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "layout has changed" warning
        fig.tight_layout()


def test_the_context_manager_scopes_the_style():
    before = _rc()
    with publication_style():
        assert mpl.rcParams["font.family"] == ["serif"]
        assert mpl.rcParams["figure.constrained_layout.use"] is True
    assert _rc() == before


def test_set_publication_style_is_still_the_global_opt_in():
    set_publication_style()
    assert mpl.rcParams["font.family"] == ["serif"]
    assert mpl.rcParams["savefig.dpi"] == 300
