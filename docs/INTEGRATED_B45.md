# B4.5c.3b — Signed projection controls and campaign integration

## Scope

The user reports the B4.5c.3a regression passed (845 expected; exact count not supplied). This checkpoint completes the planned B4.5 implementation, pending the complete cluster regression and actual artifact qualification. It does not redefine the positive restriction or the existing SGS/flux kernels. No inferred paired conditions for unconditional M49.

The signed inverse is motivated by the pinned dnstoles commit 834ac70469671bb78e962f0ac66f0cbc819b68d7, analysis/sr_residual_targets.py blob d634d613225634b28149c9dd4578ad270d49e284 and docs/FILTER_GRID_PROJECTION_CONTROL.md blob 6db1111a40ac5af398ebe0c4191739086dbadb56. Those controls use a minimum-norm right inverse or pseudoinverse for explicit coarse constraints. The present implementation selects a full-row-rank minimum-norm lift, not the upstream interpolated baseline, Gaussian-plus-sampling operator, truncated pseudoinverse, or four-way oracle high-pass experiment. See also docs/GALERKIN_PROJECTION.md blob bdf5c76594d47ebda0e731f6616e7860f6cc38a1 for the distinct Galerkin coarse-space convention. No upstream dependency, change or runtime parity claim.

## Signed constraint projection

    from cfdbenchmark.operators import PeriodicConstraintProjector

    projector = PeriodicConstraintProjector(Q)
    baseline = projector.right_inverse(condition)
    projected = projector.project(draw, condition)
    intrinsic = projector.nullspace(draw)

With uniform fine dual weights and full-row-rank Q, B=Q^T(Q Q^T)^(-1) is the minimum physical-volume L2 right inverse. The unique minimizer of ||v-u||_Vf subject to Qv=c is v=u+B(c-Q u); b=Bc is the minimum-norm feasible state; r=(I-BQ)u is the orthogonal nullspace part. Hence v-b=r and Qr=0. The adjustment v-u and r are orthogonal. These identities apply separately to scalar conservative channels, not to nonlinear kinetic energy or thermodynamics.

For nested block Q use the existing exact parent-constant P, without an SVD. For direct positive overlap use its actual sparse axis stencils, assemble each small dense axis matrix W separately, compute the thin SVD W=U diag(s) V^T, and form B_axis=V diag(1/s) U^T. Apply the three axis inverses separably; no full 3D restriction/Gram matrix is assembled. Numerical rank deficiency is rejected when s_min <= eps*max(W.shape)*s_max. No discarded singular modes or regularization. Check each axis right-inverse and constant reproduction absolute error <=1e-10. The full tensor condition number is the product of the axis condition numbers, capped at 1e5 (stricter optional limits permitted by the standalone projector, not arbitrary increases); this is a conservative numerical convention motivated by the upstream 1e10 Gram condition limit, not a CFD acceptance threshold. Return axis condition numbers, qualification residuals and minimum signed inverse coefficients. The bound is on the full product, not just individual axes. Raw numerical closure on actual data is reported separately. A same-size even-grid half-cell shift can be rank deficient while remaining a valid positive averaging operator. Do not select a signed projector for Favre covariance or automatically repair inadmissible states.

For complete finite conservative states, compare original draw, minimum-norm baseline and projected draw in a separate snapshot diagnostic:

    from cfdbenchmark.metrics import snapshot_sr_projection_control

    result = snapshot_sr_projection_control(
        fine_snapshot, actual_condition, fine_grid,
        policy="periodic_quotient", condition_policy="periodic_quotient",
        factors=(2,2,2),
    )

Alternatively prescribe target_grid as in snapshot_sr_consistency. Synthetic controls exist on the unique fine support; the original endpoint audit remains separate, and no duplicate observations are manufactured for controls. Reuse original SR mismatch and independent B2 EOS audits on each variant, including invalid density and thermodynamic fractions. Only create controls for complete finite five-channel states. If unavailable, retain the original independent-channel report; no partially projected state is passed to the EOS. Do not infer that status ok means admissibility or that a successful coarse constraint is physical. The original arrays are never modified. The standalone snapshot returns local canonical fields separately from its JSON report (signed_sr_projection_control_si_v1).

Optional paired population evaluation:

    from cfdbenchmark.b45_sr import evaluate_sr_consistency

    report = evaluate_sr_consistency(
        draws, conditions, fine_grid,
        condition_ids=explicit_mapping,
        policy="periodic_quotient", condition_policy="periodic_quotient",
        factors=(2,2,2), projection_controls=True,
    )

The default remains False. When enabled, qualify one projector before loading any population, reuse it for all mapped draws, and add signed_projection_controls with separate per-draw reports, availability, per-condition/weighted summaries for baseline and projected states. Raw reports and reductions are unchanged. Each draw and each used condition are loaded once, although each synthetic state is independently audited. No full control arrays are retained across draws. A rank-deficient or ill-conditioned geometry raises when controls are explicitly requested; run ordinary evaluate_sr_consistency without the flag to evaluate raw consistency on such a geometry. This is not a conditional distribution-fidelity comparison or a paired reference SGS flux reconstruction experiment. Caller-provided conditions and mappings are required. The JSON-safe paired report can be saved by the caller; the unpaired HIT CLI below does not fabricate conditions.

## Named unpaired B4.5 campaigns

    from cfdbenchmark.b45_campaign import evaluate_b45_campaign

    report = evaluate_b45_campaign(
        reference, generated, fine_grid,
        reference_policy="periodic_quotient",
        generated_policy="periodic_quotient",
        restrictions={"r2": {"factors": (2,2,2)}},
        hierarchies={"h2x2": {"factors": ((2,2,2),(2,2,2))}},
        histogram_bins=200, histogram_sigma=10., spatial_w1_points=256,
    )

Use explicit unique job IDs across both families. Each restriction is either factors or target_grid; each hierarchy is either two factor triplets or both qualified middle_grid and target_grid. Reject incomplete or mixed specs and qualify all job geometries before starting B4.5 population traversals. Reuse existing B4.5c.1 and c.2b evaluators, including independent reference-only calibration, explicit availability and dimensional physical statistics. Each job traverses the populations independently; no new shared-pass resource optimization. The report protocol is b45_unpaired_campaign_si_v1; the named job reports retain full operator, calibration, case and availability metadata. No assumed cross-job normalization or pooled score.

The existing GraphAttention HIT CLI accepts optional top-level b45_campaign with nested integer factors only, requiring options.enable_b2=true. Direct geometry uses the Python API with qualified target grid objects, rather than inventing a native mesh from a JSON filename. The new configs/m49_periodic_e1000_b45.json retains the frozen M49 B4 preset and adds two nested restriction jobs r2 and r4 (32^3 to 16^3 and 8^3 unique representatives) and h2x2 (32^3 to 16^3 to 8^3). Its calibration options are independent of B1-B4.4; 256 spatial representatives is a memory-oriented setting, not a qualified approximation tolerance. These are aggregate dual-volume states, not native AVBP LES grids. Existing source/mesh/config provenance requirements remain in force. The optional CLI path runs B1-B4.4 first and then the named B4.5 jobs; input file checks and source hash encompass the complete run.

    cd /scratch/coop/theret/CFDGenerativeBenchmark
    git pull --ff-only
    python -m pytest -q

After the regression, in the existing qualified compute environment:

    python -m cfdbenchmark --config configs/m49_periodic_e1000_b45.json --output reports/m49_periodic_e1000_b45

Choose a new output directory; existing report writer refuses overwrite. The integrated summary.json contains b45, and the writer additionally emits b45_scalar_comparisons.csv and b45_spatial_comparisons.csv with explicit family/job IDs, units, availability and distances. Existing report replay preserves the additive b45 section through refine_report and exports these tables without reloading fields. Existing reports/configs without b45 are unchanged. No new plots for these jobs; use the CSV tables or complete JSON. No actual M49 run occurred here.

## Verification and release gate

Executed 21 analytical/dense-oracle projection cases plus 12 nested campaign configuration cases (33 passed, 2 deselected in 0.09 s in the combined command). Python 3.13.5, NumPy 2.3.5, pytest 9.0.2; isolated package exports, exact pinned nested and direct-overlap modules, exact new projector/campaign code and tests. The 7 additional signed snapshot/paired population cases and 2 actual campaign/CSV integration cases are added but not executed locally; direct GitHub checkout is blocked by DNS. New snapshot module and new tests were syntax checked. Modified existing CLI/reporting/paired modules and original EOS/loader/statistical paths are not exercised by these local tests. Full supported Python 3.11/3.12 regression expected 887 (845 prior + 42 added) with optional dependencies.

Tests cover an independent full dense SVD oracle from physical overlap intervals, nested parent-constant parity, constant reproduction, affine idempotence, nullspace, orthogonality, rank deficiency, full tensor conditioning, input rejection, signed density lift and config validation. Additional unexecuted tests cover actual qualified snapshot ordering/EOS and independent inadmissible controls, missing channels, separate population reductions, actual four-job campaign/export and prequalification before loading.

Manufactured positive coarse density [10,1,1,1] kg/m^3 on a same-size four-node periodic axis shifted by a quarter cell has signed minimum-norm lift [13.15,0.55,2.35,-3.05] kg/m^3 (absolute maximum restriction mismatch 1.7763568394002505e-15 kg/m^3). The geometry is still a valid positive restriction. Half-cell shift on the same axis is rank deficient.

A further 50 randomized direct-overlap cases (seed 42, each fine dimension 3–6, target dimension 2 through corresponding fine dimension, unit spacings, zero origins, shifts uniform in [-.45,.45] cell widths, independent standard normal three-component fields) were compared with an independently assembled dense physical interval-overlap matrix and its NumPy pseudoinverse. Maximum normalized errors: projected field vs dense oracle 1.1314212895773498e-14; coarse mismatch 2.5727500102708458e-15; restricted nullspace 1.0084921246431749e-15; mean product orthogonality 4.753142324176451e-17. Normalize fields by max(1,max abs fine input,condition,projected and oracle); normalize the product by its square. These are numerical manufactured checks, not physically admissible CFD fields or production measurements.

B4.5 implementation gate: confirm full regression and subsequently run the frozen real-artifact campaign with native/provenance checks. B5 follows for controlled physical discrimination and reference uncertainty; B6 remains the unstructured backend milestone. No production resource, native solver accuracy, real-artifact result, or upstream runtime parity claimed.
