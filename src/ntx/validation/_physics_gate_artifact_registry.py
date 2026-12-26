"""Which artifacts each physics gate is backed by, at zero and finite beta.

Declares ARTIFACT_GATES. Sits below the gate registry so the registry can
aggregate it with the analytical gates without a cycle.
"""

from __future__ import annotations

from ._physics_gate_types import PhysicsGate

__all__ = [
    "ARTIFACT_GATES",
    "FINITE_BETA_ARTIFACT_GATES",
]


# --- _physics_gate_artifact_registry_finite_beta ---
# Artifact registry entries for the finite-beta gates.

FINITE_BETA_ARTIFACT_GATES: tuple[PhysicsGate, ...] = (
    PhysicsGate(
        name="owned_finite_beta_same_grid_coefficient_stress",
        category="independent",
        metric="max same-grid finite-beta SFINCS-JAX vs NTX coefficient difference",
        relation="<=",
        threshold=1.0e-1,
        source="docs/_static/owned_finite_beta_closure_localization.json",
        rationale=(
            "The finite-beta bootstrap-current stress audit should not be "
            "interpreted until the same-radius, same-collisionality "
            "transport-matrix coefficients are normalized consistently against "
            "the independently generated finite-beta runs."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_profile_current_observable_stress",
        category="stress",
        metric="stress-radius finite-beta profile-current relative difference",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_profile_current_observable_audit.json",
        rationale=(
            "The finite-beta profile-current observable is deliberately kept as "
            "a monitored reduced-closure stress diagnostic until production "
            "same-grid profile-current diagnostics pass; it is not a parity "
            "gate."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_species_cancellation_stress",
        category="stress",
        metric="stress-radius residual divided by species-correction L1 scale",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_profile_current_observable_audit.json",
        rationale=(
            "The finite-beta net current is cancellation-dominated at the "
            "stress radius, so species-current imbalance must be tracked "
            "separately from the net-current relative error before any broader "
            "closure change is promoted."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_current_conditioning_stress",
        category="stress",
        metric="max coefficient precision gap for the 1e-1 current gate",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_current_conditioning_audit.json",
        rationale=(
            "The finite-beta net-current observable can amplify small species-flow "
            "or coefficient errors.  This monitor reports how much tighter the "
            "same-grid coefficient ladder must be before the remaining current "
            "gap can be assigned to the reduced profile-current closure rather "
            "than coefficient uncertainty."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_resolution_floor_stress",
        category="stress",
        metric="production same-grid coefficient precision gap for the 1e-1 current gate",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_sfincs_jax_resolution_audit.json",
        rationale=(
            "The finite-beta stress-radius coefficient floor must be separated "
            "from angular/pitch resolution and VMEC harmonic truncation before "
            "the remaining net-current gap is assigned to the profile-current "
            "closure."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_production_ladder_stress",
        category="stress",
        metric="max production-ladder coefficient precision gap for the 1e-1 current gate",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_sfincs_jax_production_ladder_audit.json",
        rationale=(
            "The finite-beta QA production radial/collisionality ladder should "
            "show whether the coefficient floor is localized or a whole-profile "
            "resolution failure before the remaining current residual is assigned "
            "to the profile-current closure."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_sfincs_jax_profile_current_stress",
        category="stress",
        metric="max RHSMode=1 SFINCS-JAX finite-beta profile-current difference",
        relation="monitor",
        threshold=None,
        source=("docs/_static/owned_finite_beta_sfincs_jax_profile_current_audit.json"),
        rationale=(
            "The owned finite-beta SFINCS-JAX profile-current diagnostic runs "
            "RHSMode=1 on the same VMEC/profile contract as Redl and "
            "NTX+NEOPAX. It remains a monitored stress lane, not a parity gate, "
            "until pitch, velocity, radial, and collisionality-normalization "
            "ladders are complete."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_sfincs_jax_profile_current_pitch_resolution_stress",
        category="stress",
        metric="RHSMode=1 profile-current high-Nxi even/odd accepted stress gap",
        relation="<=",
        threshold=1.5e-1,
        source=("docs/_static/owned_finite_beta_sfincs_jax_profile_current_resolution_audit.json"),
        rationale=(
            "The RHSMode=1 current observable is sensitive to the terminal "
            "Legendre pitch moment. The current finite-beta benchmark accepts "
            "the adjacent high-Nxi even/odd gap below 1.5e-1 as a closed "
            "reduced-closure stress diagnostic, not as a broader full-collision "
            "profile-current parity claim."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_closure_quadrature_stress",
        category="stress",
        metric="under-integrated finite-beta closure gate-pass count",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_closure_quadrature_audit.json",
        rationale=(
            "Higher Sonine order in the finite-beta profile-current closure "
            "must transfer to higher velocity quadrature before any apparent "
            "current-gate pass is interpreted as physical convergence."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_source_channel_reconstruction",
        category="stress",
        metric="max source-channel superposition relative residual",
        relation="<=",
        threshold=1.0e-8,
        source="docs/_static/owned_finite_beta_source_channel_audit.json",
        rationale=(
            "The finite-beta source-channel diagnostic must reconstruct the "
            "same momentum-restoring linear solve from one-channel RHS solves "
            "before its density/electric, temperature-gradient, and "
            "parallel-electric decomposition is interpreted physically."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_temperature_source_response_stress",
        category="stress",
        metric="high-order Redl/NTX effective-temperature source response multiplier",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_source_channel_audit.json",
        rationale=(
            "The finite-beta profile-current closure gap is localized to the "
            "effective temperature-gradient source channel. The Redl target "
            "response ratio is tracked as a physics diagnostic, not as a "
            "runtime fit or acceptance gate."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_profile_source_response_stress",
        category="stress",
        metric="high-order profile span of Redl/NTX temperature-source response",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_source_response_profile_audit.json",
        rationale=(
            "The finite-beta source-response mismatch should be mapped across "
            "the profile and compared with physical drivers before any "
            "reduced-closure change is promoted. The radial response span is a "
            "diagnostic, not a fitted correction."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_closure_target_driver_stress",
        category="stress",
        metric="best single-driver correlation with finite-beta temperature-source response",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_closure_target_audit.json",
        rationale=(
            "Before any finite-beta profile-current closure change is promoted, "
            "the measured source-response target should be compared with local "
            "neoclassical drivers such as trapped fraction, geometry factor, "
            "and collisionality. This gate tracks model identifiability only; "
            "it is not a runtime fit."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_radial_interpolation_stress",
        category="stress",
        metric="field-radius-matched finite-beta current-profile relative difference",
        relation="monitor",
        threshold=None,
        source="docs/_static/owned_finite_beta_radial_interpolation_audit.json",
        rationale=(
            "Finite-beta bootstrap-current closure diagnostics must separate "
            "radial database interpolation from the reduced momentum/profile "
            "closure.  This monitor tracks the same profile-current observable "
            "after rebuilding the database on the exact field radii; it is not "
            "a promoted runtime interpolation policy."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_field_radius_matched_quadrature_stress",
        category="stress",
        metric="field-radius-matched quadrature-stable closure gate-pass count",
        relation="monitor",
        threshold=None,
        source=(
            "docs/_static/owned_finite_beta_field_radius_matched_closure_quadrature_audit.json"
        ),
        rationale=(
            "After removing the sparse-radius interpolation layer, finite-beta "
            "closure improvements must still transfer to velocity quadrature "
            "at least as large as the Sonine truncation. This monitor separates "
            "field-radius interpolation sensitivity from under-integrated "
            "closure aliasing."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_field_radius_matched_source_reconstruction",
        category="stress",
        metric="field-radius-matched source-channel superposition relative residual",
        relation="<=",
        threshold=1.0e-8,
        source=("docs/_static/owned_finite_beta_field_radius_matched_source_channel_audit.json"),
        rationale=(
            "After removing the sparse-radius interpolation layer, the "
            "field-radius-matched source-channel diagnostic must still "
            "reconstruct the same momentum-restoring solve from one-channel "
            "RHS solves before its physical channel split is interpreted."
        ),
    ),
    PhysicsGate(
        name="owned_finite_beta_field_radius_matched_temperature_response_stress",
        category="stress",
        metric="field-radius-matched Redl/NTX effective-temperature source response multiplier",
        relation="monitor",
        threshold=None,
        source=("docs/_static/owned_finite_beta_field_radius_matched_source_channel_audit.json"),
        rationale=(
            "The matched-radius finite-beta profile-current gap should be "
            "localized to physical source-channel response after interpolation "
            "is removed. The temperature response ratio is tracked as a "
            "diagnostic, not as a fitted runtime correction."
        ),
    ),
)


# --- _physics_gate_artifact_registry ---
# Maps each artifact-backed gate to the record that decides it.

_GENERAL_ARTIFACT_GATES: tuple[PhysicsGate, ...] = (
    PhysicsGate(
        name="monoenergetic_validation_summary",
        category="analytical",
        metric="max finest plotted Legendre-convergence error",
        relation="<=",
        threshold=2.5e-1,
        source="docs/_static/validation_summary.json",
        rationale=(
            "The repository-owned DKES-style and VMEC validation surfaces must "
            "show bounded Legendre convergence for the promoted monoenergetic "
            "coefficient benchmark before broader literature comparisons are "
            "interpreted."
        ),
    ),
    PhysicsGate(
        name="w7x_integrated_rebuild_raw",
        category="transfer",
        metric="W7-X finest-grid current error over the peak of the reference",
        relation="<=",
        threshold=1.0e-2,
        source="docs/_static/bootstrap_current_reference_audit_w7x.json",
        rationale=(
            "The rebuilt raw-branch integrated workflow must stay aligned with "
            "the frozen W7-X reference profile. Dividing by the peak keeps the "
            "measure finite where the reference current changes sign."
        ),
    ),
    PhysicsGate(
        name="w7x_integrated_rebuild_raw_relative",
        category="transfer",
        metric="W7-X finest-grid relative current error where the reference is >= 10% of its peak",
        relation="<=",
        threshold=2.0e-2,
        source="docs/_static/bootstrap_current_reference_audit_w7x.json",
        rationale=(
            "Away from its sign changes the rebuilt current must also agree "
            "with the frozen reference point by point."
        ),
    ),
    PhysicsGate(
        name="prepared_derivative_path_consistency",
        category="analytical",
        metric="max relative prepared-vs-direct derivative mismatch",
        relation="<=",
        threshold=1.0e-4,
        source="docs/_static/derivative_path_benchmark.json",
        rationale=(
            "The prepared custom-VJP derivative path supports sensitivity, "
            "inverse-design, and uncertainty workflows, so it must agree with "
            "direct JAX differentiation on the committed scalar benchmark."
        ),
    ),
    PhysicsGate(
        name="geometry_control_derivative_stress",
        category="stress",
        metric="max relative direct-AD vs finite-difference mismatch",
        relation="<=",
        threshold=2.0e-4,
        source="docs/_static/geometry_control_derivative_benchmark.json",
        rationale=(
            "Owned analytic geometry-control derivatives should agree with "
            "centered finite differences before the same workflow is used for "
            "sensitivity, inverse-design, or uncertainty studies."
        ),
    ),
    PhysicsGate(
        name="file_backed_geometry_control_derivative_stress",
        category="stress",
        metric="max relative direct-AD vs finite-difference mismatch",
        relation="<=",
        threshold=5.0e-4,
        source="docs/_static/file_backed_geometry_control_derivative_benchmark.json",
        rationale=(
            "The geometry-control derivative audit must transfer from the "
            "owned analytic surface to repository-owned file-backed Boozer and "
            "VMEC sample surfaces."
        ),
    ),
    PhysicsGate(
        name="boundary_forward_mode_current_derivative_stress",
        category="stress",
        metric="max relative forward-mode vs finite-difference mismatch",
        relation="<=",
        threshold=1.0e-5,
        source="docs/_static/boundary_forward_mode_current_derivative_benchmark.json",
        rationale=(
            "The boundary-projected geometry path through optional JAX "
            "geometry backends, NTX, and the integrated-current objective must "
            "stay differentiable on the committed sample case."
        ),
    ),
    PhysicsGate(
        name="explicit_relaxed_boundary_current_derivative_stress",
        category="stress",
        metric="max relative forward-mode vs finite-difference mismatch",
        relation="<=",
        threshold=1.0e-4,
        source=("docs/_static/explicit_relaxed_boundary_current_derivative_benchmark.json"),
        rationale=(
            "The explicit-relaxed boundary-to-current family should preserve "
            "forward-mode agreement with centered finite differences on the "
            "committed QA/QH cases."
        ),
    ),
    PhysicsGate(
        name="implicit_equilibrium_derivative_nonshipping_diagnostic",
        category="stress",
        metric="max relative forward-mode vs finite-difference mismatch",
        relation="monitor",
        threshold=None,
        source=("docs/_static/implicit_equilibrium_forward_mode_derivative_benchmark.json"),
        rationale=(
            "The implicit-equilibrium derivative diagnostic is kept visible but "
            "closed as a non-shipping lane: residual contraction and Boozer/NTX "
            "transport tangent parity do not yet pass."
        ),
    ),
    PhysicsGate(
        name="geometry_family_transport_convergence_stress",
        category="stress",
        metric="max last-step relative D11/D31/D33 change across solved VMEC families",
        relation="<=",
        threshold=5.0e-1,
        source="docs/_static/geometry_family_transport_convergence.json",
        rationale=(
            "Broad VMEC example families should produce finite transport "
            "coefficients with resolved production-grid convergence behavior "
            "before they are promoted to independent-code parity claims."
        ),
    ),
    PhysicsGate(
        name="angular_oversampling_convergence_stress",
        category="stress",
        metric="max D11/D31/D33 error at recommended angular oversampling",
        relation="<=",
        threshold=1.0e-2,
        source="docs/_static/angular_oversampling_audit.json",
        rationale=(
            "The warning-level angular grid recommendation should keep the "
            "measured variable-coefficient coefficient error below one percent "
            "on the committed finite-beta QA, NCSX, and HSX stress family. "
            "Research promotion still requires two successive refinements."
        ),
    ),
    PhysicsGate(
        name="boozmn_same_coordinate_roundtrip",
        category="analytical",
        metric="max same-coordinate boozmn round-trip transport mismatch",
        relation="<=",
        threshold=1.0e-6,
        source="docs/_static/boozmn_same_coordinate_roundtrip_audit.json",
        rationale=(
            "Boozer spectra and Boozer radial profiles are defined on VMEC "
            "half-grid surfaces. A same-coordinate VMEC-to-Boozer-file "
            "round trip must preserve selected surfaces and transport "
            "coefficients before the direct boozmn backend is used for "
            "benchmark claims."
        ),
    ),
    PhysicsGate(
        name="boozmn_finite_beta_wout_roundtrip",
        category="transfer",
        metric="max finite-beta finalized-wout Boozer transport mismatch",
        relation="<=",
        threshold=1.0e-6,
        source="docs/_static/boozmn_finite_beta_wout_roundtrip_audit.json",
        rationale=(
            "Optimized finite-beta inputs can use VMEC profile representations "
            "that the differentiable VMEC-state path cannot yet re-evaluate. "
            "For those cases the physically controlled file-backed route is "
            "to transform the finalized VMEC wout magnetic channels, then "
            "reload the generated Boozer spectra on the same half-grid "
            "surfaces. The round trip must preserve D11/D31/D13/D33 before "
            "finite-beta Boozer-file artifacts are used as validation inputs."
        ),
    ),
    PhysicsGate(
        name="bootstrap_current_optimization_gain",
        category="stress",
        metric="weighted optimized-current gain",
        relation=">=",
        threshold=1.0,
        source="docs/_static/bootstrap_current_optimization.json",
        rationale=(
            "The differentiable bootstrap-current optimization figure should "
            "remain an actual improvement over the committed baseline before "
            "the manuscript cites the weighted-gain number."
        ),
    ),
    PhysicsGate(
        name="precise_qs_redl_vs_sfincs",
        category="independent",
        metric="interior max relative error of Redl vs archived SFINCS",
        relation="<=",
        threshold=1.0e-1,
        source="docs/_static/bootstrap_current_fixed_field_validation.json",
        rationale=(
            "The precise-QS benchmark should reproduce the established Redl "
            "agreement with archived SFINCS on the interior window."
        ),
    ),
    PhysicsGate(
        name="precise_qs_ntx_neopax_closure_stress",
        category="stress",
        metric="interior max relative error of NTX+NEOPAX vs archived SFINCS",
        relation="<=",
        threshold=1.0e-1,
        source="docs/_static/bootstrap_current_fixed_field_validation.json",
        rationale=(
            "The reduced fixed-field closure must reproduce the archived "
            "precise-QS total bootstrap-current profile within the documented "
            "interior-window stress tolerance without fitted constants."
        ),
    ),
    PhysicsGate(
        name="pmax_convergence_precise_qs",
        category="stress",
        metric="max relative change between successive Pmax levels",
        relation="monitor",
        threshold=None,
        source="docs/_static/closure_pmax_convergence.json",
        rationale=(
            "Higher-order closure work must show controlled convergence in "
            "Pmax on the precise-QS QA/QH stress family."
        ),
    ),
    PhysicsGate(
        name="w7x_pmax_transfer_regression",
        category="transfer",
        metric="integrated W7-X max relative error under higher-order closure",
        relation="monitor",
        threshold=None,
        source="docs/_static/closure_pmax_convergence.json",
        rationale=(
            "Any higher-order closure extension must transfer to the "
            "integrated W7-X workflow without regressing the imported path."
        ),
    ),
)


ARTIFACT_GATES: tuple[PhysicsGate, ...] = _GENERAL_ARTIFACT_GATES + FINITE_BETA_ARTIFACT_GATES
