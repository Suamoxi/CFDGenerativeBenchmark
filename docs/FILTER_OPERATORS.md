# B4.1 — Explicit periodic filters and dnstoles audit

## 1. Scope and audited source

The B3.4 cluster suite is reported passing (473 tests expected). B4 begins with a read-only audit of dnstoles at commit 834ac70469671bb78e962f0ac66f0cbc819b68d7. The benchmark remains independent of dnstoles, GraphAttention and AVBP. The numerical filter implementation is an independent NumPy implementation of the audited same-grid kernel convention, not a dependency on the upstream preprocessing runner. The existing B1–B3 runner and operator definitions remain unchanged.

| Audited dnstoles path | Relevant operator/lesson | B4 decision |
| --- | --- | --- |
| src/dnstoles/operators/periodic.py | Positive normalized PeriodicFilter, periodic interpolation and dual-volume overlap projection | Same-grid top-hat/Gaussian first; separate target geometry/restriction later |
| src/dnstoles/operators/periodic_agglomeration.py | Exact nested block average, shifted aggregate centers and parent-constant right inverse | Separate nested-volume consistency benchmark |
| src/dnstoles/operators/spectral.py | Strict tensor-product Fourier cutoff, aligned downsampling and strict band-limited prolongation | Separate signed/oscillatory spectral control; not positive filtering |
| src/dnstoles/operators/galerkin.py | Mass-weighted coarse FE projection, possibly signed weights | Separate signed projection control, no guaranteed PSD SGS stress |
| src/dnstoles/operators/mesh_agnostic.py (documented in docs/MESH_AGNOSTIC_OPERATORS.md) | Explicit sparse geometry-dependent restriction and reconstruction | Future B6 geometry qualification; do not identify a ball kernel with a Cartesian cubic top-hat |
| src/dnstoles/io/avbp_coarsen.py | Saves second moments, filtered primitive velocity and pressure commutator; streams component/plane operations | Reuse moment definitions and memory-management principles, not the legacy EOS fallback |
| src/dnstoles/analysis/sgs_transfer.py | Favre stress recovery, deformation and baropycnal work; default FD4 gradient | Retain sign/index conventions; do not infer pressure correction through a constant-gamma identity for the tabulated EOS |
| src/dnstoles/analysis/hit_sgs_ensemble.py | Direct conservative, second-moment, primitive-velocity and AIR pressure filtering; common operator and explicit flux correction | Main scientific precedent for B4.2–B4.3; B4 uses the already qualified EOS and centered FD2 derivative |
| docs/HIT_SGS_PRESSURE_BUDGET.md | Separates thermodynamic pressure commutator, isotropic stress and pressure-work flux | Keep pressure variables and mechanisms separate |
| docs/HIERARCHICAL_SGS_AUDIT.md | Nested SGS covariance and flux telescoping | Use only with qualified nested restrictions, not arbitrary Gaussian smoothing |

The audited filter source blob is e5a015fa2cfd5c7f8775a2bce93e44c3525f12a9. The source and docs were inspected through the repository connector. No upstream repository changes were made.

The first B4 experiment applies an explicit physical filter G_Delta without changing the fine field's grid. The separate operator Q=R_h G_Delta will later describe filtering followed by grid transfer; a direct dual-volume restriction or agglomeration is a different definition of Q. In particular, the transfer contribution to an inviscid flux residual is not necessarily the physical subfilter contribution. Changing Q changes the resolved state and its SGS target. Do not rank different filters by treating their different SGS targets as errors relative to a single unspecified truth.

When a supplied snapshot is a generated or reference LES field, B4 describes interactions among the scales represented in that field after an additional explicit filter. These are resolved-field subfilter statistics, not the true missing DNS subgrid fields of the original AVBP LES. Fine DNS inputs and a qualified matched restriction are needed for that closure/SR task.

## 2. Numerical filter

The standalone class PeriodicSpatialFilter requires an already qualified unique periodic Cartesian shape (nx,ny,nz), physical spacing (hx,hy,hz) in metres, and explicit isotropic physical width Delta in (0,min(Lx,Ly,Lz)]. The same scalar operation acts on the first three spatial axes, with arbitrary trailing component axes. There is no mesh construction, endpoint selection, downsampling or interpolation. Use B1.1 qualification first and do not reshape raw endpoint-inclusive AVBP arrays directly.

Top-hat: in each direction the samples represent values constant on nodal dual intervals of width h. The coefficient at offset m is the sum of periodic intersection lengths of that dual interval with a centered interval of width Delta, divided by Delta. The 3D weights are separable products. Even-grid seam images are both included. On a cubic grid and for Delta=h, the resulting discrete filter is the identity; at Delta=2h, the weights in each direction are (1/4,1/2,1/4) at offsets (-1,0,+1). At Delta=L on a cube it becomes the uniform mean. No extra interpolation occurs.

Gaussian: use minimum-image physical distance d and sampled raw weights exp(-d^2/(2 sigma^2)), with nominal sigma=Delta/sqrt(12). This nominal width equates the continuous Gaussian variance and continuous top-hat variance before sampling/truncation; the actual discrete transfer functions and variances differ. It is not the infinite-image wrapped Gaussian. The same-grid translation-invariant weights are constructed from grid offsets, avoiding the dense target/source matrix. As in the audited source, drop raw weights <=1e-15 and normalize.

Both filters are positive, normalized, linear, symmetric, separable and translation-invariant on the qualified periodic grid. Thus constants and uniform volume means are preserved up to floating-point rounding; positive scalar inputs retain their bounds. They need not be idempotent. Centered periodic derivative operators commute with the convolution (up to roundoff) on the same lattice. Neither a different grid nor the native AVBP derivative is qualified by this fact. The discrete derivative does not obey the exact continuum product rule.

The filter is applied with sequential axis shifts and weighted sums. Geometry storage scales as O(nx+ny+nz), rather than dense 1D matrices or a full 3D operator. For N spatial samples and m_j nonzero offsets in each direction, work scales as O(N*(m_x+m_y+m_z)) per scalar channel. Temporary full fields are required; broad filters may be expensive on 256^3 meshes. Use component/plane streaming or independently qualified acceleration as needed later. No production-scale timing or peak memory has been measured.

~~~python
from cfdbenchmark.operators import PeriodicSpatialFilter

# x is already in unique Cartesian order, and grid is qualified.
f = PeriodicSpatialFilter(grid.shape, grid.spacing, width_m=delta, kind="top_hat")
rho_bar = f(rho)
mom_bar = f(momentum)
~~~

Validate finite positive spacings, allowed dimensions/width/kind, finite real arrays and exact leading spatial shape; invalid/nonrepresentable results are rejected, not clipped or masked. The read-only-by-convention axis coefficient vectors can be inspected with axis_weights. The filter returns independent float64 arrays. Uniform quadrature is justified by the already qualified geometry, not inferred from a generic mesh. No filter width is automatically selected. For an exploratory M49 scale sweep, widths of 2h, 4h and 8h would be a reasonable candidate on the 32^3 unique grid, but those are not prescribed LES filter widths. Record physical Delta and Delta/h separately and match physical scales for cross-mesh comparisons.

## 3. Subsequent physics and milestones

B4.2: directly filter the conservative fields, rho*u_i*u_j, primitive u_j, pressure p from the case-declared EOS and kinetic energy. Form

    u_tilde = G(rho*u)/G(rho)
    tau_ij = G(rho*u_i*u_j)-G(rho)*u_tilde_i*u_tilde_j
    K_sgs = tr(tau)/2.

Positive G and positive density imply tau is a density-weighted covariance, positive semidefinite in exact arithmetic. Retain numerical negative eigenvalues and energy-closure residuals rather than clipping. Verify the partition G(K) = K_res + K_sgs with consistent SI units, including constant and Galilean-shift tests. Explicitly keep p_bar=G(p(U)) distinct from p_res=p(G(U)). For a calorically perfect gas only, the pressure commutator p_bar-p_res=-(gamma-1)*K_sgs follows from the linear caloric relation; do not apply that identity to the general B2 tabulated EOS or infer stress from the trace of the total momentum-flux correction. Check the actual EOS admissibility of the filtered conservative state, including finite table bounds. Positive density preservation alone does not establish admissibility for a bounded table.

B4.3: retain the B3.1 centered FD2 convention for all derivatives unless another backend is explicitly qualified as a separate sensitivity control. dnstoles often uses FD4 or spectral gradients; these numerical definitions are not interchangeable. The deformation work is Pi=-tau_ij*D_j(u_tilde_i). Retain deviatoric and dilatational contributions, forward transfer and backscatter. The baropycnal term Lambda=D_j(p_bar)*[G(rho*u_j)-G(rho)*G(u_j)]/G(rho) uses the explicitly filtered primitive velocity and explicitly filtered pressure. It cannot be recovered by replacing G(u) by u_tilde. Positive Pi+Lambda means forward interscale kinetic-energy transfer. Resolved pressure-dilatation is p_bar*D_j(G(u_j)); distinguish it from G(p*D_j u_j), their difference, and pressure work formed with Favre velocity. Positive pressure-dilatation is kinetic-energy production, not forward interscale transfer. Do not claim a closed discrete energy budget without product-rule, transport, viscous, forcing and time-derivative checks. The inviscid work diagnostics do not require a qualified viscosity law; the native molecular transport gate remains separate.

B4.4: evaluate selected explicit widths for both populations on common support with reference-only histogram calibration, shared derivative and EOS conventions, signed contributions, availability counts, population mixture statistics and no aggregate score. Retain only descriptors across realizations; qualify resource use. Joint Q-R analysis and pressure-dilatation cospectra remain separate potential extensions.

B4.5: qualify explicit fine-to-coarse restriction, full physical Euler flux correction Q(F(U))-F(Q(U)), matched DNS/LES geometry and SR consistency. For momentum, the correction is tau plus the pressure commutator on the diagonal, not simply tau. For nested true volume agglomeration, test composition and the nested Favre stress partition. Signed projection controls must remain separate from positive covariances. No native solver residual, a posteriori LES stability, or exact implicit LES filter is inferred.

## 4. Verification

The 37 new focused tests in tests/test_filtering.py passed in an isolated source tree (Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). They cover the independently evaluated dense periodic overlap and Gaussian reference on a rectangular odd/even grid, constants and uniform volume conservation, positivity and bounds, exact identity/whole-domain limits, analytic discrete Fourier response, linearity, translation and centered derivative commutation, Favre covariance PSD and invalid inputs. An additional deterministic regression on 50 random grids and both kernels gave maximum absolute discrepancies of 5.6968318951078345e-15 (top-hat), 2.220446049250313e-15 (Gaussian) against the independent dense reference, 2.7755575615628914e-16 for component mean conservation and 8.881784197001252e-15 for centered derivative commutation. These dimensionless manufactured numerical tests are not solver validation.

The optional cross-repository parity gate imports the actual pinned upstream filter module and validates its Git blob hash before comparing 100 manufactured cases against it. The script was added, but has not been run locally because direct GitHub checkout was blocked by DNS. To run it in the supported cluster environment with the pinned upstream file on the import path:

~~~bash
cd /scratch/coop/theret/CFDGenerativeBenchmark
git pull --ff-only
python -m pytest -q
PYTHONPATH="$PWD/src:/scratch/coop/theret/dnstoles/src" \
    python examples/verify_dnstoles_filters.py
~~~

If the upstream blob differs, the script deliberately refuses the comparison. Use the audited source in a separate checkout if necessary; do not modify an active dnstoles development tree. The full suite is expected to contain 510 tests with optional dependencies. No B4 field/campaign integration, native qualification or new real-artifact evaluation has been performed. Next implement B4.2 filtered conservative moments and stress. Earlier report integrity, native molecular transport and production-scale qualification remain open.

## Subsequent Favre-filtered moments

The user reports the full B4.1 cluster regression passed. The separate pinned-source parity-script output has not been supplied. B4.2 now consumes these positive same-grid filters to form centered Favre covariance, conservative filtered state, explicit Reynolds/Favre velocities, kinetic-energy partitions and separate filtered fine pressure and filtered-state EOS pressure. The exact identity-filter case returns zero covariance. See [filtered Favre moments](FILTERED_FAVRE_MOMENTS.md). No new filter families or changes to B4.1.

## Subsequent transfer diagnostics

B4.3 uses the same positive filter and centered FD2 derivatives on the same unique periodic lattice, retaining separate deformation, baropycnal and pressure-conversion families. See [interscale transfer](SGS_TRANSFER.md). This is not a coarse-grid restriction or an inferred native LES filter. The pinned upstream parity script remains a separate qualification check.

## Subsequent nested restriction

B4.5a adds a separate exact parent-volume restriction and parent-constant prolongation, using the audited dnstoles nested geometry rather than identifying a same-grid B4.1 filter with a grid projection. The coarse centers shift by (r_j-1)*h_j/2; a supplied nonmatching LES grid is rejected. See [nested restriction and Euler flux](NESTED_EULER_FLUX.md). Nonnested target-matched dual-volume projection is the following milestone.
