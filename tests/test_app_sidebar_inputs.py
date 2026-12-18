"""The sidebar's inputs as a value (issue #510).

The sidebar was 1,200 lines of page script that left about a hundred
module-level names behind, and the function that turns those inputs into
an analysis payload read thirty of them as globals.  Nothing in that chain
could be called from a test: the payload is the run cache key and the
staleness fingerprint, and the only way to see one was a full app run.

``_render_sidebar`` now returns a ``SidebarInputs``, and the payload
builders take it as an argument.  This module covers:

1. ``SidebarInputs`` itself: the defaults a bare import yields, and the
   rule that an FE-only feature overrides *Analytical only*.
2. ``_assemble_cfg_payload`` as a plain function: which keys a payload
   carries and when.
3. The helpers built on it: the live payload, the current config, and the
   per-morphology comparison payloads.
4. That the page script stays a list of calls.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import symtable
import sys
from pathlib import Path

import pytest

# ``app.py`` lives at the repo root, not under ``src/``.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("streamlit", reason="Streamlit not installed.")

pytestmark = pytest.mark.viz

_LAYUP = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]

# What every payload carries, whatever the inputs.
_BASE_KEYS = {
    "amplitude",
    "wavelength",
    "width",
    "morphology",
    "decay_floor",
    "amplitude_profile",
    "amplitude_profile_decay_length",
    "amplitude_profile_axis",
    "loading",
    "ply_thickness",
    "angles_tuple",
    "applied_strain",
    "delta_T",
    "material_tuple",
    "analytical_only",
}
_MESH_KEYS = {"nx", "ny", "nz_per_ply"}
_CZM_KEYS = {
    "enable_czm",
    "czm_interfaces",
    "czm_GIc",
    "czm_GIIc",
    "czm_sigma_max",
    "czm_tau_max",
    "czm_n_load_increments",
    "czm_newton_tol",
}


def _app_path() -> Path:
    return _REPO_ROOT / "app.py"


@pytest.fixture(scope="module")
def app_module():
    import app as app_module  # noqa: WPS433 — test-time import.

    return app_module


@pytest.fixture(scope="module")
def defaults(app_module):
    """The inputs of an untouched sidebar: what a bare import renders."""
    return app_module._sidebar


def _payload(app_module, inputs, *, analytical_only=True, layup=None, **kwargs):
    return dict(
        app_module._assemble_cfg_payload(
            inputs, _LAYUP if layup is None else layup, analytical_only, **kwargs
        )
    )


# ----------------------------------------------------------------------
# 1. SidebarInputs
# ----------------------------------------------------------------------

class TestSidebarInputs:
    def test_a_bare_import_yields_the_default_inputs(self, app_module, defaults):
        assert isinstance(defaults, app_module.SidebarInputs)
        d = app_module.DEFAULTS
        assert defaults.expert_mode == d["expert_mode"]
        assert defaults.layup_str == d["sb_layup"]
        assert defaults.amplitude == d["sb_amplitude"]
        assert defaults.wavelength == d["sb_wavelength"]
        assert defaults.loading == d["sb_loading"]
        assert defaults.manufacturing_process == d["sb_manufacturing_process"]
        assert defaults.compare_morphologies_selected == d["sb_compare_morphologies"]

    def test_the_default_strain_is_signed_by_the_loading(self, app_module, defaults):
        magnitude = app_module.DEFAULTS["sb_strain_mag_pct"]
        assert defaults.loading == "compression"
        assert defaults.applied_strain_pct == -magnitude

    def test_no_button_is_pressed_on_a_plain_rerun(self, defaults):
        assert not defaults.run_clicked
        assert not defaults.goalseek_clicked
        assert not defaults.compare_clicked

    def test_the_inputs_cannot_be_changed_in_place(self, defaults):
        with pytest.raises(dataclasses.FrozenInstanceError):
            defaults.amplitude = 1.0  # type: ignore[misc]

    def test_the_material_is_one_the_library_accepts(self, defaults):
        from wrinklefe.core.material import OrthotropicMaterial

        material = OrthotropicMaterial.from_dict(defaults.material_dict)
        assert material.E1 > material.E2 > 0.0

    @pytest.mark.parametrize(
        "ticked, czm, pockets, transverse",
        list(itertools.product([False, True], repeat=4)),
    )
    def test_an_fe_only_feature_overrides_analytical_only(
        self, defaults, ticked, czm, pockets, transverse
    ):
        inputs = dataclasses.replace(
            defaults,
            analytical_only=ticked,
            enable_czm=czm,
            surface_pockets_active=pockets,
            transverse_threaded=transverse,
        )
        expected = ticked and not (czm or pockets or transverse)
        assert inputs.effective_analytical_only is expected


# ----------------------------------------------------------------------
# 2. The payload
# ----------------------------------------------------------------------

class TestPayload:
    def test_an_analytical_payload_carries_the_base_keys_only(
        self, app_module, defaults
    ):
        assert set(_payload(app_module, defaults)) == _BASE_KEYS

    def test_an_fe_payload_adds_the_mesh(self, app_module, defaults):
        payload = _payload(app_module, defaults, analytical_only=False)
        assert set(payload) == _BASE_KEYS | _MESH_KEYS
        assert payload["nx"] == defaults.nx
        assert payload["ny"] == defaults.ny
        assert payload["nz_per_ply"] == defaults.nz_per_ply
        assert all(type(payload[k]) is int for k in _MESH_KEYS)

    def test_the_mesh_does_not_churn_an_analytical_cache_key(
        self, app_module, defaults
    ):
        finer = dataclasses.replace(defaults, nx=defaults.nx * 2, nz_per_ply=3)
        assert _payload(app_module, finer) == _payload(app_module, defaults)
        assert _payload(app_module, finer, analytical_only=False) != _payload(
            app_module, defaults, analytical_only=False
        )

    def test_values_come_straight_from_the_inputs(self, app_module, defaults):
        inputs = dataclasses.replace(
            defaults,
            amplitude=0.31,
            wavelength=14.5,
            width=9.0,
            ply_thickness=0.2,
            morphology="convex",
            delta_T=-155,
        )
        payload = _payload(app_module, inputs)
        assert payload["amplitude"] == 0.31
        assert payload["wavelength"] == 14.5
        assert payload["width"] == 9.0
        assert payload["ply_thickness"] == 0.2
        assert payload["morphology"] == "convex"
        assert payload["delta_T"] == -155.0
        assert type(payload["delta_T"]) is float
        assert payload["angles_tuple"] == tuple(_LAYUP)
        assert payload["analytical_only"] is True

    @pytest.mark.parametrize("pct", [-1.0, -0.35, 0.6])
    def test_the_strain_is_the_percentage_over_a_hundred(
        self, app_module, defaults, pct
    ):
        inputs = dataclasses.replace(defaults, applied_strain_pct=pct)
        assert _payload(app_module, inputs)["applied_strain"] == pct / 100.0

    def test_the_material_is_a_sorted_hashable_tuple(self, app_module, defaults):
        material = _payload(app_module, defaults)["material_tuple"]
        assert material == tuple(sorted(defaults.material_dict.items()))
        hash(material)

    def test_the_payload_is_hashable_and_sorted(self, app_module, defaults):
        payload = app_module._assemble_cfg_payload(defaults, _LAYUP, False)
        hash(payload)
        keys = [k for k, _ in payload]
        assert keys == sorted(keys)

    def test_the_process_is_added_only_when_specified(self, app_module, defaults):
        assert "manufacturing_process" not in _payload(app_module, defaults)
        from wrinklefe.core.process import ManufacturingProcess

        other = next(
            p.value for p in ManufacturingProcess
            if p.value != app_module.DEFAULT_MANUFACTURING_PROCESS
        )
        inputs = dataclasses.replace(defaults, manufacturing_process=other)
        assert _payload(app_module, inputs)["manufacturing_process"] == other

    def test_czm_adds_its_eight_keys(self, app_module, defaults):
        inputs = dataclasses.replace(
            defaults,
            enable_czm=True,
            czm_GIc=0.3,
            czm_GIIc=0.9,
            czm_sigma_max=55,
            czm_tau_max=80,
            czm_interfaces_choice="all",
            czm_load_increments=25.0,
            czm_newton_tol=1e-5,
        )
        payload = _payload(app_module, inputs, analytical_only=False)
        assert set(payload) == _BASE_KEYS | _MESH_KEYS | _CZM_KEYS
        assert payload["enable_czm"] is True
        assert payload["czm_interfaces"] == "all"
        assert payload["czm_GIc"] == 0.3
        assert payload["czm_GIIc"] == 0.9
        assert payload["czm_sigma_max"] == 55.0
        assert payload["czm_tau_max"] == 80.0
        assert payload["czm_n_load_increments"] == 25
        assert type(payload["czm_n_load_increments"]) is int
        assert payload["czm_newton_tol"] == 1e-5

    def test_czm_settings_do_not_churn_the_key_while_it_is_off(
        self, app_module, defaults
    ):
        inputs = dataclasses.replace(defaults, enable_czm=False, czm_GIc=9.9)
        assert _payload(app_module, inputs, analytical_only=False) == _payload(
            app_module,
            dataclasses.replace(defaults, enable_czm=False),
            analytical_only=False,
        )

    def test_tool_flat_carries_its_side_and_transition_width(
        self, app_module, defaults
    ):
        inputs = dataclasses.replace(
            defaults,
            morphology="tool_flat",
            surface_pocket_side="bottom",
            surface_transition_plies=3.0,
            enable_surface_pockets=True,
        )
        payload = _payload(app_module, inputs, analytical_only=False)
        assert payload["surface_pocket_side"] == "bottom"
        assert payload["surface_transition_plies"] == 3
        assert type(payload["surface_transition_plies"]) is int
        # tool_flat enables its own pockets; the legacy opt-in is not sent.
        assert "enable_surface_resin_pockets" not in payload

    @pytest.mark.parametrize(
        "morphology, decay_floor, carried",
        [
            ("stack", 0.0, True),
            ("convex", 0.0, True),
            ("concave", 0.0, True),
            ("graded", 0.0, True),
            ("graded", 0.2, False),
            ("uniform", 0.0, False),
        ],
    )
    def test_the_legacy_pocket_opt_in_needs_a_flat_surface(
        self, app_module, defaults, morphology, decay_floor, carried
    ):
        inputs = dataclasses.replace(
            defaults,
            morphology=morphology,
            decay_floor=decay_floor,
            enable_surface_pockets=True,
            surface_pocket_side="top",
        )
        payload = _payload(app_module, inputs, analytical_only=False)
        assert ("enable_surface_resin_pockets" in payload) is carried
        assert ("surface_pocket_side" in payload) is carried
        assert "surface_transition_plies" not in payload

    def test_no_pocket_key_without_the_opt_in(self, app_module, defaults):
        inputs = dataclasses.replace(
            defaults, morphology="stack", enable_surface_pockets=False
        )
        payload = _payload(app_module, inputs, analytical_only=False)
        assert not {k for k in payload if "pocket" in k or "transition" in k}

    def test_a_morphology_override_re_derives_the_pocket_keys(
        self, app_module, defaults
    ):
        """Overriding the name alone would build a config the app never
        builds for that morphology."""
        stack = dataclasses.replace(
            defaults,
            morphology="stack",
            enable_surface_pockets=True,
            surface_pocket_side="top",
            surface_transition_plies=2,
        )
        as_tool_flat = _payload(
            app_module, stack, analytical_only=False,
            morphology_override="tool_flat",
        )
        assert as_tool_flat["morphology"] == "tool_flat"
        assert as_tool_flat["surface_transition_plies"] == 2
        assert "enable_surface_resin_pockets" not in as_tool_flat

        as_uniform = _payload(
            app_module, stack, analytical_only=False,
            morphology_override="uniform",
        )
        assert as_uniform["morphology"] == "uniform"
        assert not {k for k in as_uniform if "pocket" in k}

    def test_an_override_to_the_selected_morphology_changes_nothing(
        self, app_module, defaults
    ):
        assert _payload(
            app_module, defaults, morphology_override=defaults.morphology
        ) == _payload(app_module, defaults)

    def test_the_transverse_envelope_travels_only_when_threaded(
        self, app_module, defaults
    ):
        chosen = dataclasses.replace(
            defaults,
            transverse_mode="gaussian_decay",
            transverse_span=6.0,
            transverse_width=3.0,
            transverse_threaded=False,
        )
        payload = _payload(app_module, chosen, analytical_only=False)
        assert not {k for k in payload if k.startswith("transverse")}

        threaded = dataclasses.replace(chosen, transverse_threaded=True)
        payload = _payload(app_module, threaded, analytical_only=False)
        assert payload["transverse_mode"] == "gaussian_decay"
        assert payload["transverse_span"] == 6.0
        assert payload["transverse_width"] == 3.0

    def test_an_unpinned_span_and_width_stay_out(self, app_module, defaults):
        inputs = dataclasses.replace(
            defaults,
            transverse_mode="gaussian_decay",
            transverse_span=None,
            transverse_width=None,
            transverse_threaded=True,
        )
        payload = _payload(app_module, inputs, analytical_only=False)
        assert payload["transverse_mode"] == "gaussian_decay"
        assert "transverse_span" not in payload
        assert "transverse_width" not in payload

    def test_buttons_and_search_settings_are_not_part_of_the_case(
        self, app_module, defaults
    ):
        """A click, the goal-seek settings and the comparison selection do
        not describe the laminate, so they must not make a run stale."""
        inputs = dataclasses.replace(
            defaults,
            run_clicked=True,
            goalseek_clicked=True,
            compare_clicked=True,
            gs_parameter="wavelength",
            gs_target=0.5,
            gs_target_strength=900.0,
            gs_strength_mode=True,
            gs_bracket_lo=0.1,
            gs_bracket_hi=2.0,
            gs_scan_points=9,
            gs_rtol=1e-2,
            compare_morphologies_selected=["stack", "uniform"],
            expert_mode=not defaults.expert_mode,
        )
        assert _payload(app_module, inputs) == _payload(app_module, defaults)

    def test_the_payload_builds_the_config_it_describes(
        self, app_module, defaults
    ):
        inputs = dataclasses.replace(
            defaults,
            amplitude=0.3,
            wavelength=15.0,
            morphology="concave",
            loading="tension",
            applied_strain_pct=0.4,
        )
        config = app_module._config_from_payload(
            app_module._assemble_cfg_payload(inputs, _LAYUP, True)
        )
        assert config.amplitude == 0.3
        assert config.wavelength == 15.0
        assert config.morphology == "concave"
        assert config.loading == "tension"
        assert config.applied_strain == pytest.approx(0.004)
        assert list(config.angles) == _LAYUP


# ----------------------------------------------------------------------
# 3. The helpers built on the payload
# ----------------------------------------------------------------------

class TestLivePayload:
    def test_it_is_the_payload_a_run_would_use(self, app_module, defaults):
        from wrinklefe.core.layup import parse_layup

        assert app_module._live_cfg_payload(defaults) == (
            app_module._assemble_cfg_payload(
                defaults,
                parse_layup(defaults.layup_str),
                defaults.effective_analytical_only,
            )
        )

    def test_an_fe_only_feature_puts_the_live_payload_on_the_fe_path(
        self, app_module, defaults
    ):
        ticked = dataclasses.replace(defaults, analytical_only=True)
        assert dict(app_module._live_cfg_payload(ticked))["analytical_only"] is True
        with_czm = dataclasses.replace(ticked, enable_czm=True)
        payload = dict(app_module._live_cfg_payload(with_czm))
        assert payload["analytical_only"] is False
        assert _MESH_KEYS <= set(payload)

    @pytest.mark.parametrize("layup", ["", "[0/45", "abc"])
    def test_a_half_typed_layup_gives_none(self, app_module, defaults, layup):
        inputs = dataclasses.replace(defaults, layup_str=layup)
        assert app_module._live_cfg_payload(inputs) is None
        assert app_module._current_config(inputs) is None
        assert app_module._current_config_json(inputs) is None

    def test_the_current_config_matches_the_inputs(self, app_module, defaults):
        inputs = dataclasses.replace(defaults, amplitude=0.27, wavelength=13.0)
        config = app_module._current_config(inputs)
        assert config is not None
        assert config.amplitude == 0.27
        assert config.wavelength == 13.0

    def test_the_config_json_round_trips(self, app_module, defaults):
        from wrinklefe.analysis import AnalysisConfig

        text = app_module._current_config_json(defaults)
        assert text is not None
        assert json.loads(text)["amplitude"] == defaults.amplitude
        loaded = AnalysisConfig.from_dict(json.loads(text))
        assert loaded.to_dict() == app_module._current_config(defaults).to_dict()

    def test_inputs_the_config_rejects_give_none_not_an_error(
        self, app_module, defaults
    ):
        inputs = dataclasses.replace(defaults, wavelength=-1.0)
        assert app_module._live_cfg_payload(inputs) is not None
        assert app_module._current_config(inputs) is None


class TestComparisonPayloads:
    def test_one_payload_per_morphology_in_order(self, app_module, defaults):
        morphs = ["stack", "convex", "graded"]
        jobs = app_module._comparison_payloads(defaults, _LAYUP, morphs)
        assert [m for m, _ in jobs] == morphs
        assert [dict(p)["morphology"] for _, p in jobs] == morphs

    def test_the_selected_morphology_shares_the_run_cache(
        self, app_module, defaults
    ):
        """Compare, then run one of them (or the reverse): the second is
        free only if the two payloads are equal."""
        ((_, payload),) = app_module._comparison_payloads(
            defaults, _LAYUP, [defaults.morphology]
        )
        assert payload == app_module._assemble_cfg_payload(
            defaults, _LAYUP, defaults.effective_analytical_only
        )

    def test_only_the_morphology_differs_between_them(self, app_module, defaults):
        jobs = app_module._comparison_payloads(
            defaults, _LAYUP, ["stack", "convex"]
        )
        first, second = (dict(p) for _, p in jobs)
        assert {k for k in first if first[k] != second.get(k)} == {"morphology"}

    def test_the_pocket_opt_in_forces_fe_only_where_it_applies(
        self, app_module, defaults
    ):
        """Otherwise one morphology would be solved by FE and another
        analytically, and the two shown in the same column."""
        inputs = dataclasses.replace(
            defaults,
            analytical_only=True,
            enable_czm=False,
            transverse_threaded=False,
            enable_surface_pockets=True,
            decay_floor=0.3,
        )
        assert app_module._comparison_analytical_only(inputs, "stack") is False
        assert app_module._comparison_analytical_only(inputs, "graded") is True
        assert app_module._comparison_analytical_only(inputs, "uniform") is True
        # tool_flat enables its own pockets in the config; the opt-in is
        # not what decides its path.
        assert app_module._comparison_analytical_only(inputs, "tool_flat") is True

    @pytest.mark.parametrize("field", ["enable_czm", "transverse_threaded"])
    def test_czm_and_the_envelope_force_fe_for_every_morphology(
        self, app_module, defaults, field
    ):
        inputs = dataclasses.replace(
            defaults, analytical_only=True, enable_surface_pockets=False,
            enable_czm=False, transverse_threaded=False,
        )
        assert app_module._comparison_analytical_only(inputs, "stack") is True
        forced = dataclasses.replace(inputs, **{field: True})
        for morph in ("stack", "convex", "graded", "uniform"):
            assert app_module._comparison_analytical_only(forced, morph) is False

    def test_unticked_is_never_analytical(self, app_module, defaults):
        inputs = dataclasses.replace(defaults, analytical_only=False)
        assert app_module._comparison_analytical_only(inputs, "stack") is False


# ----------------------------------------------------------------------
# 4. The page script only calls
# ----------------------------------------------------------------------

def _page_statements() -> list[ast.stmt]:
    """The module-level statements that are not definitions or imports."""
    tree = ast.parse(_app_path().read_text())
    return [
        node for node in tree.body
        if not isinstance(
            node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)
        )
    ]


def _calls_only(statements: list[ast.stmt], name: str) -> bool:
    if len(statements) != 1 or not isinstance(statements[0], ast.Expr):
        return False
    call = statements[0].value
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
    )


def test_no_sidebar_block_is_left_in_the_page_script():
    for node in _page_statements():
        if isinstance(node, ast.With):
            contexts = [ast.unparse(item.context_expr) for item in node.items]
            assert "st.sidebar" not in contexts


def test_the_sidebar_is_rendered_once_into_one_value():
    assigned = [
        node for node in _page_statements()
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "_render_sidebar"
    ]
    assert len(assigned) == 1
    assert ast.unparse(assigned[0].targets[0]) == "_sidebar"


@pytest.mark.parametrize(
    "flag, handler",
    [
        ("run_clicked", "_handle_run"),
        ("goalseek_clicked", "_handle_goal_seek"),
        ("compare_clicked", "_handle_comparison"),
    ],
)
def test_each_button_hands_off_to_one_handler(flag, handler):
    branches = [
        node for node in _page_statements()
        if isinstance(node, ast.If) and f"_sidebar.{flag}" in ast.unparse(node.test)
    ]
    assert len(branches) == 1
    assert _calls_only(branches[0].body, handler)
    assert not branches[0].orelse


def test_the_help_tab_is_one_call():
    (tab,) = [
        node for node in _page_statements()
        if isinstance(node, ast.With)
        and ast.unparse(node.items[0].context_expr) == "tab_help"
    ]
    assert _calls_only(tab.body, "_render_help_tab")


def test_no_function_reads_the_page_scripts_sidebar_value():
    """A function that reached for the module-level ``_sidebar`` would be
    back to reading the page's state as a global.  The inputs are passed."""
    source = _app_path().read_text()
    offenders: list[str] = []

    def visit(table: symtable.SymbolTable) -> None:
        for child in table.get_children():
            if child.get_type() == "function":
                for symbol in child.get_symbols():
                    if symbol.get_name() == "_sidebar" and symbol.is_referenced():
                        offenders.append(child.get_name())
            visit(child)

    visit(symtable.symtable(source, "app.py", "exec"))
    assert offenders == []


def test_the_page_script_is_short():
    """Constants, defaults and the page's calls.  It was about 2,400 lines
    before the sidebar and the handlers became functions."""
    lines = sum(
        node.end_lineno - node.lineno + 1
        for node in _page_statements()
        if node.end_lineno is not None
    )
    assert lines < 500
