"""The closed-form part of a run.

The analytical strength and modulus knockdowns in compression and
tension, the load-path eccentricity, and the statement of which
manufacturing processes the prediction covers.  The models
themselves are in :mod:`wrinklefe.analysis._analytical`; this is
where a run assembles their inputs and packages their results.

Import from :mod:`wrinklefe.analysis`, not from this module.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from wrinklefe.analysis._analytical import (
    _A_REF,
    _BETA_ANGLE,
    _D0,
    _N_PROFILE_PTS,
    _THETA_CRIT,
    NO_ZERO_PLY_BASIS,
    NO_ZERO_PLY_CAVEAT,
    ONSET_ESTIMATE_CAVEAT,
    _check_closed_form_angles,
    _effective_gamma_Y,
    _is_ud_dominated,
    _is_unidirectional,
    _laminate_modulus_knockdown,
    _max_consecutive_zero_plies,
    _peak_angle_gamma_Y,
    _profile_modulus_knockdown,
    _profile_proportional_kd,
    _zero_ply_stiffness_share,
    strength_basis,
)
from wrinklefe.analysis._common import (
    _AnalysisPart,
)
from wrinklefe.analysis._config import (
    AnalysisConfig,
)
from wrinklefe.analysis._results import (
    AnalysisResults,
)
from wrinklefe.core.laminate import Laminate
from wrinklefe.core.morphology import (
    CLOSED_FORM_SHAPES,
    SINGLE_BUMP_SHAPES,
    WrinkleConfiguration,
    closed_form_ply_weights,
    graded_floor_warning,
)
from wrinklefe.core.penetration_gate import (
    penetration_gate_kd,
)
from wrinklefe.core.wrinkle import CLOSED_FORM_WINDOW_WAVELENGTHS

# One logger for the whole package: the name predates the split, and
# log filters and tests address it.
logger = logging.getLogger("wrinklefe.analysis")

#: Reference mode II fracture toughness (N/mm) in the in-situ shear
#: strength of the tension model, ``S12_is = sqrt(8 G12 G / (pi t))``
#: (Camanho et al. 2006). The value is assumed. It is one for every
#: material, because measured values scatter widely, and is not read from
#: the material card. Listed with the other model parameters in
#: ``docs/model_parameters.md``.
_GIIC_REF = 1.0

#: Upper limit of the interlaminar tension over the transverse strength,
#: ``sigma_33 / Yt``, in the out-of-plane mechanism of the tension model.
#: Assumed: a delaminated ply can still carry load in its plane.
_SIGMA33_RATIO_LIMIT = 1.0


class _AnalyticalPathMixin(_AnalysisPart):
    """Computes the closed-form results of a run."""

    def _shape_ply_weights(self, loading: str) -> np.ndarray:
        """:func:`~wrinklefe.core.morphology.closed_form_ply_weights` of the
        configuration, for a shape that has a closed form only."""
        cfg = self.config
        assert cfg.angles is not None  # set by AnalysisConfig.__post_init__
        return closed_form_ply_weights(
            cfg.morphology, loading, len(cfg.angles), cfg.ply_thickness,
            wavelength=cfg.wavelength, amplitude=cfg.amplitude,
            decay_floor=float(cfg.decay_floor),
            wrinkled_face=cfg.wrinkled_face,
            strip_plies_above=cfg.strip_plies_above,
            decay_scale=cfg.through_thickness_decay_scale,
        )

    def _analytical_modulus_knockdown(
        self, angles: list[float], morphology_factor: float
    ) -> float:
        """Closed-form axial-modulus knockdown for a wavy laminate.

        Populated for arbitrary layups and multi-wrinkle layouts. The
        unidirectional single-wrinkle case is served by the scalar fast path
        :func:`_profile_modulus_knockdown` (so the pinned UD baselines stay
        bit-identical); every other case is routed through the CLT membrane
        series-average :func:`_laminate_modulus_knockdown`, which reduces
        exactly to the UD result for ``[0]_n``. Returns ``1.0`` only for a
        degenerate (zero-amplitude / zero-wavelength) wrinkle.

        The shapes with a closed form only (rod, dent, hump, strip) take
        that path for every layup, with their own through-thickness fading
        and envelope. The change of the section's thickness is not
        modelled, and no test has measured the modulus of one.
        """
        cfg = self.config
        mat = cfg.material
        assert mat is not None  # filled in __post_init__
        graded = cfg.morphology.lower().strip() == "graded"
        # A modulus does not depend on the loading: one set of weights.
        shape_weights = (
            self._shape_ply_weights("compression")
            if cfg.morphology in CLOSED_FORM_SHAPES else None
        )

        # --- Single-wrinkle UD fast path (unchanged, pins F/G baselines) ---
        if (
            cfg.wrinkles is None and shape_weights is None
            and _is_unidirectional(angles)
        ):
            if cfg.wavelength <= 1e-12 or cfg.amplitude <= 0.0:
                return 1.0
            if cfg.through_thickness_decay_scale is not None:
                decay_scale = float(cfg.through_thickness_decay_scale)
            else:
                decay_scale = max(cfg.wavelength / 2.0, cfg.amplitude)
            return _profile_modulus_knockdown(
                amplitude=cfg.amplitude,
                wavelength=cfg.wavelength,
                width=cfg.width,
                domain_length=cfg.domain_length,
                ply_thickness=cfg.ply_thickness,
                n_plies=len(angles),
                E1=mat.E1, E2=mat.E2, G12=mat.G12, nu12=mat.nu12,
                morphology_factor=morphology_factor,
                through_thickness_decay=graded,
                z_position_fraction=float(cfg.wrinkle_z_position),
                decay_scale=decay_scale,
                decay_floor=float(cfg.decay_floor),
            )

        # --- Generalized laminate / multi-wrinkle path -------------------
        # Build the longitudinal slope field(s) and the per-ply
        # through-thickness decay, then hand to the CLT membrane
        # series-average. The composition mirrors the FE's
        # "compose then differentiate" multi-wrinkle field.
        n_plies = len(angles)
        if n_plies == 0:
            return 1.0
        ply_thickness = cfg.ply_thickness
        total_thickness = n_plies * ply_thickness
        decay_floor = float(cfg.decay_floor)
        x = np.linspace(
            -cfg.domain_length / 2.0, cfg.domain_length / 2.0, _N_PROFILE_PTS
        )

        # Collect (amplitude, wavelength, width, z_center, decay_scale,
        # phase_shift_x) for every wrinkle. The single (non-UD) wrinkle and
        # the multi-wrinkle list are normalized to the same representation.
        specs: list[tuple[float, float, float, float, float, float]] = []
        if cfg.wrinkles is not None:
            for spec in cfg.wrinkles:
                if spec.wavelength <= 1e-12 or spec.amplitude <= 0.0:
                    continue
                # Through-thickness decay centred on this wrinkle's interface.
                z_center = (spec.ply_interface + 1.0) * ply_thickness
                z_center = min(max(z_center, 0.0), total_thickness)
                ds = (
                    float(cfg.through_thickness_decay_scale)
                    if cfg.through_thickness_decay_scale is not None
                    else max(spec.wavelength / 2.0, spec.amplitude)
                )
                dx_shift = spec.phase_offset * spec.wavelength / (2.0 * np.pi)
                specs.append(
                    (spec.amplitude, spec.wavelength, spec.width,
                     z_center, ds, dx_shift)
                )
        else:
            if cfg.wavelength <= 1e-12 or cfg.amplitude <= 0.0:
                return 1.0
            z_center = float(cfg.wrinkle_z_position) * total_thickness
            ds = (
                float(cfg.through_thickness_decay_scale)
                if cfg.through_thickness_decay_scale is not None
                else max(cfg.wavelength / 2.0, cfg.amplitude)
            )
            specs.append(
                (cfg.amplitude, cfg.wavelength, cfg.envelope_width, z_center,
                 ds, 0.0)
            )

        if not specs:
            return 1.0

        n_w = len(specs)
        # Per-wrinkle slope along x and per-(ply, wrinkle) decay.
        slope_field = np.empty((n_w, _N_PROFILE_PTS), dtype=float)
        ply_decays = np.empty((n_plies, n_w, _N_PROFILE_PTS), dtype=float)
        use_decay = graded or (
            cfg.wrinkles is not None
            and cfg.morphology.lower().strip() != "uniform"
        )
        for w, (amp, lam, wid, z_center, ds, dx_shift) in enumerate(specs):
            dxw = x - dx_shift
            gauss_env = np.exp(-(dxw ** 2) / (wid ** 2))
            k = 2.0 * np.pi / lam
            slope = amp * gauss_env * (
                (-2.0 * dxw / (wid ** 2)) * np.cos(k * dxw)
                - k * np.sin(k * dxw)
            )
            slope_field[w] = slope * morphology_factor
            sigma_sq2 = 2.0 * ds * ds
            for p in range(n_plies):
                z_p = (p + 0.5) * ply_thickness
                if shape_weights is not None:
                    ply_decays[p, w, :] = shape_weights[p]
                elif use_decay:
                    raw = math.exp(-((z_p - z_center) ** 2) / sigma_sq2)
                    ply_decays[p, w, :] = decay_floor + (1.0 - decay_floor) * raw
                else:
                    ply_decays[p, w, :] = 1.0

        laminate = Laminate.from_angles(list(angles), mat, ply_thickness)
        return _laminate_modulus_knockdown(
            slope_field=slope_field,
            ply_decays=ply_decays,
            angles=angles,
            stiffness_3d=mat.stiffness_matrix,
            ply_thickness=ply_thickness,
            E_x0=laminate.Ex,
        )

    def _compute_analytical(
        self,
        results: AnalysisResults,
        wrinkle_config: WrinkleConfiguration | None,
    ) -> None:
        """Fill analytical prediction fields in results.

        Uses the unattenuated sinusoidal angle theta = arctan(2*pi*A/lambda)
        rather than the Gaussian-envelope max angle, because D/T-based
        experimental data references the full wrinkle amplitude A.

        *wrinkle_config* is ``None`` for a shape that has a closed form
        only, which is a single wrinkle.
        """
        cfg = self.config

        mf = (
            1.0 if wrinkle_config is None
            else wrinkle_config.aggregate_morphology_factor(cfg.loading)
        )

        # Unattenuated sinusoidal angle: theta = arctan(2*pi*A/lambda)
        # This is the correct angle for D/T-based knockdown comparison,
        # since D/T uses the full amplitude A without Gaussian attenuation.
        if cfg.wrinkles is not None:
            # Multi-wrinkle analytical model: peak-angle over all wrinkles (initial implementation).
            # Each wrinkle gets its own theta_max,i = arctan(2*pi*A_i/lambda_i)
            # and we take the maximum, then scale by the aggregate morphology
            # factor. This is intentionally coarse; calibration against the
            # Li et al. (2025) Dataset F multi-wrinkle specimens is a
            # follow-up activity (D-AB-2, D-A-2, D-M-2, T-M-2).
            theta_max = 0.0
            for spec in cfg.wrinkles:
                if spec.wavelength > 1e-12:
                    theta_i = float(
                        np.arctan(2.0 * np.pi * spec.amplitude / spec.wavelength)
                    )
                    if theta_i > theta_max:
                        theta_max = theta_i
        elif cfg.wavelength > 1e-12:
            theta_max = float(np.arctan(2.0 * np.pi * cfg.amplitude / cfg.wavelength))
        else:
            theta_max = 0.0
        theta_eff = theta_max * mf

        # Analytical stiffness (axial-modulus) knockdown — generalized to
        # arbitrary layups and multi-wrinkle layouts, loading-independent,
        # set on both the gate and Budiansky-Fleck paths below. Resolve the
        # layup the same way each path does.
        if cfg.penetration_gate is not None:
            _mod_angles = cfg.angles if cfg.angles else [0.0]
        else:
            _mod_angles = (
                cfg.angles if cfg.angles else [0.0, 45.0, -45.0, 90.0] * 6
            )
        # Issue #571: geometry alone. The morphology factor is a strength
        # (kink-band / stress-concentration) factor that depends on the
        # loading; a linear-elastic modulus does not, so it is not applied.
        results.analytical_modulus_knockdown = (
            self._analytical_modulus_knockdown(_mod_angles, 1.0)
        )

        # Penetration-gate path (item D.3): when a calibrated gate is
        # configured, the analytical knockdown is the two-parameter
        # (theta, D/T) gate value instead of Budiansky-Fleck.  Uses the
        # peak angle and the penetration D/T = A / (t_ply * n_plies), both
        # on the section-2.7 conventions (config amplitude is the
        # half-amplitude).  Returns early — the BF / tension blocks below
        # are bypassed.
        if cfg.penetration_gate is not None:
            angles_g = cfg.angles if cfg.angles else [0]
            T = cfg.ply_thickness * len(angles_g)
            if cfg.wrinkles is not None:
                # Multi-wrinkle gate (issue #342): evaluate the gate per
                # spec — each wrinkle carries its own angle
                # theta_i = arctan(2*pi*A_i/lambda_i), penetration
                # D_i/T = A_i/T, and through-thickness position
                # z_i = (ply_interface + 1) / n_plies (the boundary the
                # spec nominates; ``cfg.wrinkle_z_position`` is a
                # scalar-path parameter and is ignored here) — and take
                # the weakest-link (minimum) knockdown.  Previously
                # ``dt`` silently read the leftover scalar
                # ``cfg.amplitude`` while theta came from the specs,
                # producing a plausible-looking wrong answer (e.g. kd
                # 0.98 instead of 0.64 on the issue's repro).
                n_plies_g = len(angles_g)
                kd_gate = 1.0
                for spec in cfg.wrinkles:
                    if spec.wavelength > 1e-12:
                        theta_i = float(np.arctan(
                            2.0 * np.pi * spec.amplitude / spec.wavelength
                        ))
                    else:
                        theta_i = 0.0
                    dt_i = (spec.amplitude / T) if T > 0 else 0.0
                    z_i = (spec.ply_interface + 1) / n_plies_g
                    kd_i = penetration_gate_kd(
                        math.degrees(theta_i), dt_i, cfg.penetration_gate,
                        z_position=float(z_i),
                    )
                    kd_gate = min(kd_gate, float(kd_i))
            else:
                dt = (cfg.amplitude / T) if T > 0 else 0.0
                kd_gate = penetration_gate_kd(
                    math.degrees(theta_max), dt, cfg.penetration_gate,
                    z_position=float(cfg.wrinkle_z_position),
                )
            results.morphology_factor = mf
            results.max_angle_rad = theta_max
            results.effective_angle_rad = theta_eff
            results.damage_index = self._damage_index(theta_max, mf)
            results.gamma_Y_eff = cfg.penetration_gate.gamma_Y
            results.analytical_knockdown = float(kd_gate)
            material = cfg.material
            assert material is not None  # set by AnalysisConfig.__post_init__
            ref = (material.Xt if cfg.loading == "tension"
                   else material.Xc)
            results.analytical_strength_MPa = float(ref) * float(kd_gate)
            return

        # Compute layup-dependent effective gamma_Y from confinement.
        # A flat laminate loses nothing whatever its layup, so only a
        # wrinkled one needs angles the models know.
        angles: list[float] = (
            cfg.angles if cfg.angles else [0.0, 45.0, -45.0, 90.0] * 6
        )
        if theta_max > 0.0:
            _check_closed_form_angles(angles)
        gamma_Y_eff = _effective_gamma_Y(angles)

        # Compression KD (CLT-weighted Budiansky-Fleck) for compression;
        # the two-mechanism model for tension. The compression value
        # used to floor the tension KD ("tension cannot be worse than
        # compression"); issue #454 removed that floor. It had no
        # tension mechanism behind it: it was propping up a tension model
        # that collapsed on steep wrinkles, and on Dataset M it set the
        # answer on all 13 coupons and was unsafe on 10 (up to +39 %). It
        # also tied the tension prediction to the compression strain
        # budget, so a kink-band recalibration moved tension results.
        # With the collapse fixed at its source (per-ply curvature,
        # strength-bounded interlaminar tractions, the in-situ shear
        # bound) the tension model stands on its own.
        mat = cfg.material
        assert mat is not None  # filled in __post_init__
        n_0 = sum(1 for a in angles if abs(a) < 5)
        f_0 = _zero_ply_stiffness_share(angles, mat)

        # For graded morphology (embedded wrinkle), use profile-proportional
        # knockdown: the BF knockdown is averaged over the wrinkle profile
        # in both x (local angle varies with dz/dx) and z (Gaussian decay).
        # For other morphologies (stack/convex/concave/uniform), the wrinkle
        # extends through the full thickness and fills the coupon, so failure
        # is governed by the peak-angle cross-section.
        #
        # KD_lam = (1/N) sum_p [ (1/L_s) int 1/(1 + theta(x)*Phi(z_p)/gY) dx ]
        #
        # The shapes with a closed form only (rod, dent, hump, strip) are
        # local wrinkles too and take the same averages, with their own
        # fading (``closed_form_ply_weights``) and envelope.
        #
        # Force the non-graded peak-angle path when a multi-wrinkle
        # override is active: the graded profile-proportional helper
        # below uses cfg.amplitude / cfg.wavelength / cfg.width directly
        # and would silently ignore the per-spec geometry.
        is_graded = (
            cfg.morphology.lower().strip() == "graded"
            and cfg.wrinkles is None
        )
        is_shape = cfg.morphology in CLOSED_FORM_SHAPES
        n_plies = len(angles)

        # Resolve through-thickness Gaussian decay scale (mm).  The user
        # can override the auto formula via
        # ``cfg.through_thickness_decay_scale``; default is
        # ``max(wavelength / 2, amplitude)``.  Used for both the
        # compression profile-proportional KD and the tension graded-
        # averaging block.
        if cfg.through_thickness_decay_scale is not None:
            decay_scale_eff = float(cfg.through_thickness_decay_scale)
        else:
            decay_scale_eff = max(cfg.wavelength / 2.0, cfg.amplitude)
        c_AF = float(cfg.kink_band_quadratic_coeff)

        if n_0 > 0 and (is_shape or (is_graded and n_plies > 1)):
            # ``wrinkle_z_position`` shifts the through-thickness decay
            # centre off the midplane to model wrinkles closer to the
            # surface (Li et al. 2025 Dataset F: Above/Below positions).
            # A rod, a dent and a hump are centred on their face.
            z_pos = float(cfg.wrinkle_z_position)
            if is_shape:
                z_pos = 1.0 if cfg.wrinkled_face == "top" else 0.0

            if cfg.loading == "tension":
                # Average tension knockdown over 0-deg plies at local angles
                # (profile-proportional, using stretched linear grading
                # on the new ``decay_scale_eff`` so the support tracks
                # the wrinkle's longitudinal extent rather than the
                # full half-thickness).  The grading centre ``p_mid`` is
                # shifted by ``wrinkle_z_position`` so the per-ply taper
                # peaks at the user-set through-thickness position
                # rather than the midplane (legacy: midplane).
                p_mid = z_pos * (n_plies - 1)
                zero_positions = [i for i, a in enumerate(angles) if abs(a) < 5]
                decay_floor = cfg.decay_floor
                # Stretched linear support: width = decay_scale / t_ply
                # plies.  Falls back to the legacy half-thickness norm if
                # the decay scale would exceed it (keeps backwards-
                # compatible behaviour for cases where the auto formula
                # is at least the legacy support).
                t_ply = cfg.ply_thickness
                p_support_decay = decay_scale_eff / max(t_ply, 1e-12)
                # Issue #567: the half-thickness support is n / 2 plies,
                # so a mid-plane taper reaches zero at the laminate
                # surfaces and an outer ply, evaluated at its centre
                # half a ply inside, keeps 1/n of the angle and
                # amplitude. It was (n - 1) / 2, zero at those centres:
                # a laminate whose only 0-deg plies are the outer ones
                # reported no strength loss at any amplitude. The 1/n is
                # geometric, not fitted, and no test isolates a surface
                # ply.
                p_support_legacy = n_plies / 2.0
                p_norm = max(min(p_support_decay, p_support_legacy), 1e-12)
                shape_weights = (
                    self._shape_ply_weights("tension") if is_shape else None
                )
                kd_0_sum = 0.0
                for p in zero_positions:
                    if shape_weights is not None:
                        B_p = float(shape_weights[p])
                    else:
                        raw = max(0.0, 1.0 - abs(p - p_mid) / p_norm)
                        B_p = decay_floor + (1.0 - decay_floor) * raw
                    theta_p = theta_max * B_p
                    # The ply's amplitude decays with the same B_p as its
                    # angle, so its curvature-driven interlaminar stress
                    # does too (issue #454).
                    kd_p, _ = self._tension_knockdown_analytical(
                        theta_p, cfg, _return_kd0_only=True,
                        amplitude_scale=B_p,
                    )
                    kd_0_sum += kd_p
                kd_0_avg = kd_0_sum / len(zero_positions)
                kd = f_0 * kd_0_avg + (1.0 - f_0)
                # Get mechanisms at peak angle for reporting
                _, mechanisms = self._tension_knockdown_analytical(theta_max, cfg)
                mechanisms["mode"] = mechanisms["mode"] + (
                    " (ply avg)" if is_shape else " (graded avg)"
                )
                ref_strength = mat.Xt
                results.tension_mechanisms = mechanisms
            else:
                # Profile-proportional compression knockdown
                # (graded/embedded).
                floor_warning = graded_floor_warning(
                    cfg.morphology, cfg.decay_floor, cfg.loading)
                if floor_warning and cfg.amplitude > 0.0:
                    logger.warning("%s", floor_warning)
                kd_profile = _profile_proportional_kd(
                    amplitude=cfg.amplitude,
                    wavelength=cfg.wavelength,
                    width=cfg.envelope_width,
                    # A fixed window about the wrinkle, not
                    # cfg.domain_length: the strength of one local wrinkle
                    # does not depend on the length of the model around it
                    # (issue #564). The window is not shortened to a model
                    # shorter than it.
                    domain_length=(
                        CLOSED_FORM_WINDOW_WAVELENGTHS * cfg.wavelength
                    ),
                    ply_thickness=cfg.ply_thickness,
                    n_plies=n_plies,
                    gamma_Y=gamma_Y_eff,
                    theta_max=theta_max,
                    morphology_factor=1.0,
                    through_thickness_decay=True,
                    z_position_fraction=z_pos,
                    decay_scale=decay_scale_eff,
                    decay_floor=cfg.decay_floor,
                    kink_band_quadratic_coeff=c_AF,
                )
                kd = f_0 * kd_profile + (1.0 - f_0)
                ref_strength = mat.Xc
                results.tension_mechanisms = None
        elif cfg.loading == "tension":
            # Non-graded: the two mechanisms at the peak angle.
            kd, mechanisms = self._tension_knockdown_peak(theta_max)
            ref_strength = mat.Xt
            results.tension_mechanisms = mechanisms
        else:
            # Non-graded: peak-angle BF at the critical cross-section,
            # with the Argon-Fleck quadratic extension.
            #
            # Issue #451: a UD-dominated laminate takes the strain budget
            # from its material card, g = S12 / Xc (Budiansky-Fleck with
            # an intrinsic misalignment, normalised by the pristine Xc),
            # not from the layup confinement model, which was set
            # on multidirectional laminates and left UD carbon 58-78 %
            # conservative on this path (Thor 2021, Pilato 2022). With
            # the default c_AF = 0 this is KD_BF = g / (g + theta_eff);
            # a user-set c_AF still applies on top. The averaged branch
            # above keeps gamma_Y_eff: the average already raises the
            # knockdown, and with g there the kink-band value of Shi's
            # shallowest dent (+1 % now) would be 19 % unsafe. The other
            # UD carbon cases on it are conservative: Krishnappa WM -7 %
            # to -34 %, and Hsiao-Daniel -46 % (-37 % with g), a wave
            # that repeats along the specimen, so that no part of the
            # average is straight.
            #
            # Issue #569: g used to switch on at 75 % 0-deg plies, which
            # tripled the retention from 14 to 15 of 20 plies. It is now
            # blended in linearly from 40 % to 87.5 %. The two ends are
            # set by the gap in the validation layups (none lies between
            # 40 % and 88.9 %), not by data, and every validation case
            # keeps its budget.
            gamma_Y_eff = _peak_angle_gamma_Y(angles, mat)
            r_bf = theta_eff / gamma_Y_eff
            kd_bf = 1.0 / (1.0 + r_bf + c_AF * r_bf * r_bf)
            kd = f_0 * kd_bf + (1.0 - f_0)
            ref_strength = mat.Xc
            results.tension_mechanisms = None
        results.gamma_Y_eff = gamma_Y_eff

        results.morphology_factor = mf
        results.max_angle_rad = theta_max
        results.effective_angle_rad = theta_eff
        results.damage_index = self._damage_index(theta_max, mf)
        results.analytical_knockdown = kd

        # Populate the delamination-onset KD from the tension mechanisms
        # dict (None for compression and for materials lacking GIc/GIIc).
        if (
            cfg.loading == "tension"
            and results.tension_mechanisms is not None
            and mat.GIc is not None
            and mat.GIIc is not None
        ):
            onset_val = results.tension_mechanisms.get("kd_onset")
            results.analytical_onset_knockdown = (
                float(onset_val) if onset_val is not None else None
            )
        else:
            results.analytical_onset_knockdown = None
        results.analytical_onset_caveat = (
            ONSET_ESTIMATE_CAVEAT
            if results.analytical_onset_knockdown is not None
            else None
        )

        results.analytical_strength_MPa = ref_strength * kd

    def _damage_index(self, theta_max: float, mf: float) -> float:
        """Damage index ``D`` (reporting only; feeds the severity band).

        A multi-wrinkle run takes the worst of its wrinkles, each at its
        own amplitude and angle. It used to read the unused scalar
        ``cfg.amplitude``, so the band followed a field that described no
        wrinkle, and the penetration-gate path left ``D`` at 0
        ("pristine").

        The formula takes the half height of a wave. The amplitude of a
        rod, a dent and a hump is their full height, so half of it is
        used: the same height and slope give the same index.
        """
        cfg = self.config
        if cfg.wrinkles is not None:
            wrinkles = [
                (
                    spec.amplitude,
                    math.atan(2.0 * math.pi * spec.amplitude / spec.wavelength)
                    if spec.wavelength > 1e-12 else 0.0,
                )
                for spec in cfg.wrinkles
            ]
        elif cfg.morphology in SINGLE_BUMP_SHAPES:
            wrinkles = [(cfg.amplitude / 2.0, theta_max)]
        else:
            wrinkles = [(cfg.amplitude, theta_max)]
        worst = max(
            _D0
            * (amplitude / _A_REF) ** 1.5
            * (1.0 + _BETA_ANGLE * max(theta - _THETA_CRIT, 0.0))
            * mf
            for amplitude, theta in wrinkles
        )
        return float(min(worst, 0.999))

    def _tension_knockdown_peak(self, theta_max: float) -> tuple[float, dict]:
        """Tension knockdown of the peak-angle section.

        For a multi-wrinkle run each wrinkle is evaluated with its own
        angle, amplitude and wavelength and the lowest knockdown governs,
        as on the penetration-gate path (issue #342). The curvature term
        used to come from the unused scalar ``cfg.amplitude`` and
        ``cfg.wavelength``: the same wrinkle gave 0.746 or 1.000 depending
        on them.
        """
        cfg = self.config
        if cfg.wrinkles is None:
            return self._tension_knockdown_analytical(theta_max, cfg)
        per_wrinkle = [
            self._tension_knockdown_analytical(
                math.atan(2.0 * math.pi * spec.amplitude / spec.wavelength)
                if spec.wavelength > 1e-12 else 0.0,
                cfg,
                amplitude=spec.amplitude,
                wavelength=spec.wavelength,
            )
            for spec in cfg.wrinkles
        ]
        kd, mechanisms = min(per_wrinkle, key=lambda item: item[0])
        onsets = [
            m["kd_onset"] for _, m in per_wrinkle if m["kd_onset"] is not None
        ]
        if onsets:
            mechanisms = {**mechanisms, "kd_onset": min(onsets)}
        return kd, mechanisms

    # ------------------------------------------------------------------
    # Tension analytical model — two-mechanism knockdown
    # ------------------------------------------------------------------

    @staticmethod
    def _tension_knockdown_analytical(
        theta: float, cfg: AnalysisConfig,
        _return_kd0_only: bool = False,
        amplitude_scale: float = 1.0,
        *,
        amplitude: float | None = None,
        wavelength: float | None = None,
    ) -> tuple[float, dict]:
        """Two-mechanism tension knockdown (LaRC04 + curved-beam OOP).

        Computes the laminate-level retention factor for tension loading
        by combining two competing failure mechanisms for the 0-degree
        plies, weighted by CLT axial stiffness fractions:

        1. **Matrix tension** (LaRC04 #1, Pinho Eq. 40): Hashin σ₂₂/τ₁₂
           interaction with in-situ strengths (Yt_is, S12_is)
        2. **Out-of-plane delamination** (Timoshenko curved-beam):
           the interlaminar tension σ₃₃ at the crest, bounded by the
           interface strength it is compared with (issue #454, below)

        The 0-degree ply knockdown is min(KD_matrix, KD_oop). A third,
        fibre load-rotation term (KD = cos²θ) was dropped in issue #546:
        it never governed a validation case, and where it could govern
        (wrinkles with a knockdown above 0.997) it changed the result by
        at most 0.0016.
        Off-axis plies (±45, 90) are assumed unaffected by the waviness
        for tension loading. The laminate knockdown is the CLT-weighted
        average: KD_lam = f_0 × KD_0 + (1 − f_0) × 1.0.

        Parameters
        ----------
        theta : float
            Local fibre misalignment angle of the 0-degree ply (rad).
        cfg : AnalysisConfig
            The analysis configuration (material, layup, wrinkle shape).
        _return_kd0_only : bool
            Return only the 0-degree ply knockdown (no CLT weighting, no
            mechanisms dict); used by the graded per-ply average.
        amplitude_scale : float
            Fraction of ``cfg.amplitude`` the ply actually carries. The
            graded per-ply average attenuates each ply's angle by its
            through-thickness factor ``B_p`` and passes the same ``B_p``
            here, so the ply's curvature (and the interlaminar stresses
            it drives) is attenuated consistently with its angle (issue
            #454). ``1.0`` (the peak ply, every non-graded path) leaves
            the result unchanged.
        amplitude, wavelength : float or None
            The wrinkle's own dimensions (mm), for a multi-wrinkle run.
            ``None`` takes ``cfg.amplitude`` and ``cfg.wavelength``.

        References
        ----------
        - Pinho et al. (2005) NASA-TM-2005-213530, Eq. 40, 47, 57, 82
        - Camanho et al. (2006) Compos. Part A 37:165 (in-situ strengths)
        - Timoshenko & Gere (1961), Theory of Elastic Stability (curved beam)
        - Elhajjar (2025) Scientific Reports 15:25977 (experimental data)
        - Elhajjar & Shams (2016) Compos. Sci. Technol. 122:140 (Dataset
          M: delamination onset at 11-30 % of the pristine ultimate,
          ultimate at 40-78 %)
        """
        # Filled in __post_init__.  (The previous ``if mat is None:
        # return 1.0`` guard returned a bare float from a function whose
        # callers always unpack a (kd, mechanisms) tuple, so it could
        # never have worked anyway.)
        mat = cfg.material
        assert mat is not None
        angles: list[float] = (
            cfg.angles if cfg.angles else [0.0, 45.0, -45.0, 90.0] * 6
        )
        if theta > 0.0:
            _check_closed_form_angles(angles)

        Xt = mat.Xt
        Yt = mat.Yt if mat.Yt else 49.0
        S12 = mat.S12 if mat.S12 else 85.0

        # --- Mechanism 1: Matrix tension (Hashin with in-situ strengths) ---
        # In-situ transverse: Yt_is = 1.12·√2·Yt (Pinho Eq. 47, thin ply)
        # In-situ shear: thin embedded ply with linear shear (Camanho
        # et al. 2006), a slit crack of the block's thickness that opens
        # in mode II, whose compliance is the in-plane shear one, 1/G12:
        #   S12_is = sqrt(8·G12·GII / (pi·t_eff))
        #   with the reference toughness _GIIC_REF for GII and t_eff the
        #   thickness of the longest block of adjacent 0-deg plies.
        #   For IM7/8552 and one 0.125 mm ply this is 328 MPa (S12 =
        #   92.3 MPa), and 232 MPa for a block of two.
        #   Bounded below by the lamina strength S12 (issue #454): the
        #   thin-ply formula falls as 1/sqrt(t_eff) and, past the
        #   thin/thick transition, drops below the strength measured on
        #   thick UD coupons, which an in-situ strength cannot do (the
        #   constraint of neighbouring plies only raises it; Camanho et
        #   al. 2006 hold thick plies at a constant in-situ value). Only
        #   very thick 0-blocks reach the bound (a [0]16 block of
        #   T700GC/2510: 66.5 MPa against S12 = 154.4 MPa).
        n_adj = _max_consecutive_zero_plies(angles)
        t_eff = n_adj * cfg.ply_thickness
        Yt_is = 1.12 * np.sqrt(2.0) * Yt
        S12_is = float(S12)
        if t_eff > 0:
            S12_is = max(
                float(np.sqrt(8.0 * mat.G12 * _GIIC_REF / (np.pi * t_eff))),
                S12_is,
            )

        if theta > 1e-10:
            sin_t = np.sin(theta)
            cos_t = np.cos(theta)
            term1 = (sin_t ** 2 / Yt_is) ** 2
            term2 = (sin_t * cos_t / S12_is) ** 2
            sigma_fail = 1.0 / np.sqrt(term1 + term2)
            kd_matrix = min(sigma_fail / Xt, 1.0)
        else:
            kd_matrix = 1.0

        # --- Mechanism 2: Out-of-plane delamination (curved-beam) ---
        # The ply's own amplitude: the graded per-ply average passes the
        # through-thickness factor that already attenuates its angle, so
        # a ply near a flat face is not charged the crest curvature
        # (issue #454; before, every ply carried the peak σ₃₃ and a flat
        # surface ply of Dataset M kept KD_oop = 0.01-0.24).
        if amplitude is None:
            amplitude = cfg.amplitude
        amplitude = amplitude * amplitude_scale
        if wavelength is None:
            wavelength = cfg.wavelength

        # Effective thickness: max consecutive 0-degree plies. With no
        # continuous 0-degree block (n_adj == 0) the curved-beam model
        # has no fibrous load path to develop the interlaminar σ₃₃, so
        # the OOP mechanism is inactive (kd_oop = 1.0).
        n_adj_oop = _max_consecutive_zero_plies(angles)

        # Interlaminar tension at the 0-block interface (held for both
        # the stress-based OOP mechanism above AND the energy-based
        # onset criterion below).  At ``λ = 1`` (applied stress = Xt)
        # this is the σ₃₃ at the crest.
        #
        # An interlaminar shear term, τ₁₃ = Xt·h·(2π/λ)³·A at the
        # inflection, was dropped: it is not dimensionally consistent
        # (MPa/mm against a strength in MPa), and it governed no
        # prediction in the validation ledger.
        sigma33 = 0.0
        h_eff_oop = 0.0
        if n_adj_oop == 0 or amplitude <= 1e-12 or wavelength <= 1e-12:
            kd_oop = 1.0
        else:
            # Peak curvature at crest: κ = (2π/λ)² A
            kappa_max = (2.0 * np.pi / wavelength) ** 2 * amplitude

            h_eff_oop = n_adj_oop * cfg.ply_thickness

            # σ₃₃ at crest (mode I)
            sigma33 = Xt * h_eff_oop * kappa_max

            # Failure index.
            #
            # The interlaminar traction is bounded by the interface
            # strength it is compared with (issue #454). The quadratic
            # interaction 1/sqrt(1 + FI) reads the interlaminar stress as
            # a load the bonded interface keeps carrying, which holds only
            # up to its strength: past it the interface delaminates and
            # softens (the cohesive-zone picture), shedding σ₃₃
            # rather than transmitting more. Read unbounded, the curved-
            # beam stress drove KD_oop to 0.01-0.24 on the steep wrinkles
            # of Dataset M, as if the delamination ended the ply's load
            # path; those coupons delaminated at 11-30 % of the pristine
            # ultimate (the DIC limit point) and went on to fail, by fibre
            # fracture, at 40-78 %. Bounded, KD_oop >= 1/sqrt(2): once the
            # interface has failed the misaligned ply's own fibre / matrix
            # mechanisms set its ultimate. Below the interface strength
            # (FI <= 1) nothing
            # changes. The unbounded σ₃₃ still drives the onset
            # criterion below.
            FI_s33 = min(sigma33 / Yt, _SIGMA33_RATIO_LIMIT) ** 2

            kd_oop = 1.0 / np.sqrt(1.0 + FI_s33)

        # 0-degree ply knockdown: the lower of the two mechanisms
        kd_0 = min(kd_matrix, kd_oop)

        # ----------------------------------------------------------------
        # Delamination-onset KD (Mukhopadhyay et al. 2015 first-load-drop)
        # ----------------------------------------------------------------
        # The two-mechanism kd_0 above is the *ultimate* fibre-failure
        # KD.  Embedded wrinkles can also show an earlier
        # *first-load-drop* (the two severer of Mukhopadhyay's three
        # tension levels did), corresponding to delamination
        # initiation at the curved 0-block interface.  We estimate that
        # initiation knockdown with a mode I energy criterion driven by
        # the σ₃₃ already computed for the OOP mechanism, compared with
        # GIc rather than with the strength allowable Yt.
        #
        # Derivation (notation: λ = applied stress / Xt):
        #   σ₃₃(λ) = λ · σ₃₃   (above, evaluated at λ = 1)
        # Energy release rate at a notional interfacial flaw of size a:
        #   G_I  = σ₃₃² · π · a / (2 · E_3),  which scales as λ².
        # Initiation at G_I = GIc:
        #   λ²·(G_I/GIc) = 1   →   λ_onset = 1 / sqrt(G_I/GIc), capped at 1.
        # If the criterion is met at λ < 1, the onset KD is below the
        # ultimate KD.  (A mode II term driven by the interlaminar shear
        # τ₁₃ was dropped together with that stress; see above.)
        #
        # Flaw size: a = t_eff (the 0-block thickness ``n_adj * t_ply``).
        # An embedded delamination at the 0-block interface naturally
        # spans the block thickness.  With a single-ply flaw, a = t_ply,
        # the criterion gives λ_onset > 1, no onset before fibre fracture,
        # for Mukhopadhyay's middle level (C-TENS-2 of the ledger), whose
        # coupons delaminated at 0.71 of the pristine strength.  With
        # a = t_eff it gives λ_onset = 0.59 and 0.42 for the two levels
        # that delaminated and more than 1 for the mildest, which did
        # not.  At the laminate level these are 0.75 and 0.65; the cap
        # below is lower (0.67 and 0.59) and is what is reported.
        #
        # The gate still asks for both GIc and GIIc, so an onset is
        # reported for exactly the materials it was reported for before.
        kd_onset = None
        if (
            mat.GIc is not None
            and mat.GIIc is not None
            and n_adj_oop > 0
            and amplitude > 1e-12
            and wavelength > 1e-12
        ):
            a_flaw = h_eff_oop  # = t_eff = n_adj_oop * ply_thickness
            R_I = (sigma33 ** 2) * np.pi * a_flaw / (2.0 * mat.E3) / mat.GIc

            if R_I <= 1.0:
                # Energy criterion not met even at λ = 1.  No separate
                # initiation event before fibre fracture; report onset
                # equal to the ultimate.
                lam_onset = 1.0
            else:
                # Floor at 1e-4, as the bisection this replaces did, so a
                # vanishing onset load never reads as exactly zero.
                lam_onset = max(1.0 / float(np.sqrt(R_I)), 1.0e-4)

            kd_onset = float(lam_onset)

        # For graded averaging: return just the 0-deg ply KD without CLT
        if _return_kd0_only:
            return float(kd_0), {}

        # CLT-weighted laminate knockdown
        f_0 = _zero_ply_stiffness_share(angles, mat)

        kd_lam = f_0 * kd_0 + (1.0 - f_0) * 1.0

        # CLT-weight the 0-ply onset KD to the laminate level, matching
        # the kd_0 \u2192 kd_lam pattern.  Then ensure the onset KD is
        # strictly less than the ultimate KD: any local interfacial
        # delamination event must precede (or coincide with) the
        # laminate ultimate, so we cap onset at ``kd_lam * 0.999``
        # whenever the raw energy-based onset is not already below it.
        # This guarantees the spec's requirement that onset KD < KD_oop
        # and onset KD < analytical_knockdown.
        kd_onset_lam: float | None = None
        if kd_onset is not None:
            kd_onset_lam_raw = f_0 * kd_onset + (1.0 - f_0) * 1.0
            kd_onset_lam = min(kd_onset_lam_raw, float(kd_lam) * 0.999)

        # Determine controlling mode
        if kd_oop <= kd_matrix:
            mode = "OOP \u03c3\u2083\u2083"
        else:
            mode = "matrix"

        mechanisms = {
            "kd_matrix": kd_matrix,
            "kd_oop": kd_oop,
            "kd_0": kd_0,
            "kd_lam": float(kd_lam),
            "kd_onset": kd_onset_lam,
            "f_0": f_0,
            "mode": mode,
        }

        return float(kd_lam), mechanisms

    def _compute_eccentricity(
        self,
        results: AnalysisResults,
        laminate: Laminate,
        wrinkle_config: WrinkleConfiguration | None,
    ) -> None:
        """Populate the load-path eccentricity and the bending flag (#439),
        and apply the eccentric-column bending bound (#452).

        Runs after :meth:`_compute_analytical`. On a compression analysis
        of a whole-thickness wave (both outer surfaces follow the load
        path), a rod, a dent or a hump, the analytical knockdown becomes
        the lower of the kink-band (or gate) value and
        :func:`~wrinklefe.core.eccentricity.bending_knockdown`, at any
        eccentricity, so that it is continuous in the amplitude (issue
        #565). The threshold on ``e / t`` only sets ``bending_dominated``.
        On a ``tool_flat`` trough and in tension nothing changes.
        """
        from wrinklefe.core.eccentricity import (
            ECCENTRICITY_REGIME_THRESHOLD,
            bending_knockdown,
            load_path_eccentricity,
            single_bump_bending_knockdown,
            single_bump_section,
        )

        cfg = self.config
        if cfg.morphology == "strip":
            # Not computed, which is not the same as zero: the plies over
            # the strip rise and those below it stay, and the strip is
            # section that no input describes. A strip is loaded in
            # tension only, so no bound needs the offset.
            results.load_path_eccentricity_mm = None
            results.load_path_eccentricity_ratio = None
            results.whole_thickness_wave = None
            return
        # Issue #564: a single wrinkle is searched on a fixed window about
        # its centre, the one the graded strength average uses, whatever
        # the length of the model. A multi-wrinkle layout
        # (``cfg.wrinkles``) has no one wavelength or centre to hang a
        # window on, so the whole domain is searched.
        window = (
            CLOSED_FORM_WINDOW_WAVELENGTHS * cfg.wavelength
            if cfg.wrinkles is None and cfg.wavelength > 0.0 else None
        )
        single_bump = cfg.morphology in SINGLE_BUMP_SHAPES
        if single_bump:
            ecc = single_bump_section(
                cfg.morphology, cfg.amplitude, laminate.total_thickness,
                kept=cfg.decay_floor, wrinkled_face=cfg.wrinkled_face,
            )
        else:
            ecc = load_path_eccentricity(
                laminate, wrinkle_config, cfg.domain_length,
                cfg.domain_width, window_length=window,
            )
        moves_load_path = ecc.whole_thickness or (
            single_bump and ecc.e_mm > 0.0
        )
        results.load_path_eccentricity_mm = ecc.e_mm
        results.load_path_eccentricity_ratio = ecc.ratio
        results.whole_thickness_wave = ecc.whole_thickness
        compression = str(cfg.loading).lower().strip() != "tension"
        # The margin of 1e-9 keeps the rounding of the summed ply
        # thicknesses from deciding a ratio of exactly 0.10.
        results.bending_dominated = bool(
            compression and ecc.ratio >= ECCENTRICITY_REGIME_THRESHOLD - 1e-9
        )
        if not compression:
            # Tension is left alone: an axial pull straightens the wave
            # (the P-delta moment reduces the offset rather than growing
            # it), and the #439 evidence is compression only.
            return
        kd_kink = float(results.analytical_knockdown)
        results.kink_band_knockdown = kd_kink
        results.governing_bound = "kink_band"
        # INFO, not WARNING, from here on: the flag and the bound already
        # reach the summary, the exports and the app, and a stochastic or
        # sweep run would otherwise log them once per sample.
        if not moves_load_path:
            if not results.bending_dominated:
                return
            logger.info(
                "Load-path eccentricity e/t = %.3f is at or above %.2f: "
                "bending-dominated, outside the regime where the kink-band "
                "knockdown was validated (issue #439). Not a whole-thickness "
                "wave (top/bottom surface offsets %.3f / %.3f mm against "
                "e = %.3f mm), so the bending bound does not apply (issue "
                "#452). Prefer FE on the measured wrinkle profile.",
                ecc.ratio, ECCENTRICITY_REGIME_THRESHOLD,
                ecc.top_surface_offset_mm, ecc.bottom_surface_offset_mm,
                ecc.e_mm,
            )
            return
        # Issue #565: the bound is taken on every wrinkle it covers, not
        # only at and above the threshold, so the knockdown is
        # continuous in the amplitude. The threshold only sets the
        # ``bending_dominated`` flag.
        kd_bend = (
            single_bump_bending_knockdown(
                cfg.morphology, cfg.amplitude, laminate.total_thickness,
                kept=cfg.decay_floor,
            )
            if single_bump else bending_knockdown(ecc)
        )
        results.bending_bound_applied = True
        results.bending_knockdown = kd_bend
        if kd_bend < kd_kink:
            results.governing_bound = "bending"
            results.analytical_knockdown = kd_bend
            material = cfg.material
            assert material is not None  # set by AnalysisConfig.__post_init__
            results.analytical_strength_MPa = float(material.Xc) * kd_bend
        logger.info(
            "Load-path eccentricity e/t = %.3f (flag threshold %.2f): "
            "eccentric-column bending bound %.4f against kink-band %.4f, "
            "%s governs (issues #452, #565).",
            ecc.ratio, ECCENTRICITY_REGIME_THRESHOLD, kd_bend, kd_kink,
            results.governing_bound,
        )

    def _compute_process_scope(self, results: AnalysisResults) -> None:
        """Populate the process, gate (#445) and layup (#573) scope flags."""
        from wrinklefe.core.process import (
            gate_scope_caveat,
            process_scope_caveat,
        )

        cfg = self.config
        results.manufacturing_process = cfg.manufacturing_process
        results.process_scope_caveat = process_scope_caveat(
            cfg.manufacturing_process
        )
        results.process_out_of_scope = results.process_scope_caveat is not None
        material_name = getattr(cfg.material, "name", None)
        results.gate_scope_caveat = gate_scope_caveat(
            cfg.penetration_gate, material_name, cfg.manufacturing_process,
            loading=cfg.loading,
            unidirectional=_is_ud_dominated(cfg.angles or []),
        )
        results.gate_out_of_scope = results.gate_scope_caveat is not None
        results.layup_out_of_scope = (
            cfg.penetration_gate is None and results.max_angle_rad > 0.0
            and strength_basis(cfg.angles) == NO_ZERO_PLY_BASIS
        )
        if results.layup_out_of_scope:
            # WARNING, like the graded floor: the knockdown is no prediction.
            results.layup_scope_caveat = NO_ZERO_PLY_CAVEAT
            logger.warning("%s", NO_ZERO_PLY_CAVEAT)
        # INFO, not WARNING, for the reason _compute_eccentricity gives.
        if results.process_out_of_scope:
            logger.info(
                "Manufacturing process %r is outside the validated scope "
                "(issue #445); the knockdowns are unvalidated for it.",
                cfg.manufacturing_process,
            )
        if results.gate_out_of_scope:
            logger.info(
                "Penetration gate %r is applied outside its scope: %s",
                cfg.penetration_gate.name if cfg.penetration_gate else None,
                results.gate_scope_caveat,
            )
