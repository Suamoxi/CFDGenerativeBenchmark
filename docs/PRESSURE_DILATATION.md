# B3.2 — Signed pressure–dilatation

## Physical meaning

With theta=div(u), define P=p*theta in W/m^3. The compressible kinetic-energy equation contains +P (after expressing pressure work as a divergence plus conversion), while the internal-energy equation contains -P. Positive pressure and positive divergence correspond to expansion, transferring internal energy to kinetic energy; negative divergence corresponds to compression. This is a conversion between energy reservoirs, not an interscale transfer and not necessarily irreversible. No complete kinetic/internal-energy balance is claimed: pressure transport, viscosity, forcing, heat conduction and temporal derivatives are not evaluated here.

## Local and global observables

Given co-located absolute pressure p>0 in Pa and theta in s^-1, compute the signed product without recentering pressure or taking an absolute value. With explicit positive volume weights w_i in m^3, use the spatial average <q>=sum_i(w_i*q_i)/sum_i(w_i). Report

    net = <P>
    expansion = <max(P,0)>
    compression = <min(P,0)>   # signed negative contribution
    mean_absolute = expansion-compression
    sign_split_closure_error = net-(expansion+compression).

All rates are W/m^3; multiplication by total physical volume gives W. The integrated quantities are instantaneous power, not accumulated energy. Retain the population moments of P (mean, variance, standard deviation, standardized skewness, non-excess kurtosis, extrema), RMS, volume fractions by product sign, and signed net_over_absolute=net/mean_absolute when mean_absolute>0 (otherwise None). The net/absolute ratio lies in [-1,1] mathematically; near zero can indicate cancellation, not small local conversion. The sign fractions use the represented product. Undefined correlations and standardized moments of constant variables remain None.

Compute weighted mean pressure and divergence, their covariance and Pearson correlation using the existing B1.3 weighted_covariance kernel. Record the product of means and numerical residual

    <P> - <p><theta> - Cov(p,theta).

This decomposition is valid on arbitrary explicitly weighted co-located samples. On the full uniform periodic grid, the discrete centered divergence has zero mean in exact arithmetic, so net pressure–dilatation equals the pressure–divergence covariance. Adding a spatially constant pressure offset (while preserving positive pressure) leaves the net invariant on that support, but not the local products, RMS, sign-separated or absolute contributions. Do not remove the pressure mean for the local diagnostics.

For the centered periodic derivatives D_j, discrete summation by parts gives

    <p D_j u_j> = -<u_j D_j p>.

This is verified with independent pressure-gradient calculations in the tests. It is not a pointwise identity, nor does it hold for arbitrary weights or trimmed domains. The production snapshot diagnostic does not allocate an extra pressure-gradient field to evaluate it. It reports the direct pressure–divergence product and its mean/covariance closure. Centered derivatives attenuate high-wavenumber gradients and are blind to an alternating mode in its differentiation direction; the operator is not claimed to reproduce the AVBP native derivative.

## API

~~~python
from cfdbenchmark.metrics import (
    pressure_dilatation, pressure_dilatation_statistics, snapshot_pressure_dilatation,
)
from cfdbenchmark.operators import periodic_divcurl

# Qualified unique uniform periodic array, SI fields.
theta, _ = periodic_divcurl(velocity, spacing)
local = pressure_dilatation(pressure, theta)
report = pressure_dilatation_statistics(
    pressure, theta, volume_weights=volume_weights
)

# Or use an existing canonical conservative snapshot and qualified grid.
result = snapshot_pressure_dilatation(snapshot, grid, policy="periodic_quotient")
if result["status"] == "ok":
    print(result["mean_conversion_W_m3"])
~~~

The array-level functions accept nonempty co-located real arrays of the same shape. Statistics require explicit positive finite physical volume weights of exactly that shape; no implicit equal weights or unit-thickness assumption. Use float64, reject nonfinite/invalid pressure, divergence or weights and nonfinite statistical results, and never clip or repair inputs.

The snapshot adapter qualifies order, physical weights, periodic lengths and endpoint policy through the B1.4 mesh helper. It reconstructs velocity from density and three momentum densities, uses the unchanged lightweight B1.5 periodic_divcurl operator, and reconstructs pressure in Pa with B2.1 using all five co-located conservative fields and the case's declared EOS. It does not substitute auxiliary stored pressure (including pressure_eos) or velocity. The native keep policy computes EOS pressure on stored support then selects the retained representative for each unique periodic node; the pointwise EOS does not use neighboring duplicate values. The physical integration weights are the qualified uniform cell volume on the unique grid. Preserve raw duplicate audits for all five present scalar nodal dependencies. A bad duplicate is not silently repaired or treated as valid stored data; the unique diagnostic can still be available. Reduced policies do not provide independent duplicate observations. Wrong mesh or policy raises ValueError; missing EOS, fields, mixed support, invalid unique pressure or velocity and numerical failures produce status=unavailable with reason. The actual EOS model, parameters, table/source/provenance where supplied are retained.

Protocol pressure_dilatation_si_v1. The array statistics report contains scalar descriptors and no full local fields; the pointwise function returns the local array separately. Snapshot reports add identity, derivative convention, shape, spacing, endpoint audit and EOS metadata. The B1/B2 integrated runner and existing configuration presets are unchanged. B3.4 will reuse already reconstructed pressure and divergence/gradient fields when integrating population diagnostics, avoiding unnecessary reconstruction or retained full fields. This milestone does not add a pressure–dilatation cospectrum, spectral transfer, filtered SGS closure or native energy budget.

## Verification

The 28 new array-level tests pass in an isolated numerical source tree: analytic nonuniform volume weighting, positive/negative conversion and cancellation, periodic waves with analytic discrete covariance and net conversion, Galilean shifts, pressure-offset invariance of the full periodic mean, summation by parts on odd/even rectangular grids, explicit weights, invalid/nonrepresentable quantities and strict JSON output. An independent regression across 100 random periodic fields compares the net to extended-precision summation, independently evaluated pressure work, sign-split and covariance closures. Maximum residuals normalized by mean absolute conversion were 3.13e-17, 3.94e-17, 1.77e-16 and 4.38e-17 respectively. Normalizing by the gross conversion avoids a singular relative error at vanishing net conversion.

The 14 additional snapshot-level regression cases cover both EOS backends, all three endpoint policies, storage permutation, exclusion of auxiliary fields, raw duplicate defects, absent EOS/energy, invalid density/pressure, mixed support, out-of-table states and structural mesh/policy rejection. These tests are added but not yet executed: direct GitHub checkout in the local container failed DNS. Run the complete supported-environment regression (379 expected with all optional dependencies). See TRACEABILITY.md for the precise test environment and source matching. No new native solver comparison, M49 run or model assessment has been performed. B3.3 explicit transport law and viscous dissipation is next.

## Subsequent viscous dissipation

The user reports the full B3.2 cluster suite passed. B3.3 adds separately signed/nonnegative molecular viscous dissipation with explicit shear and bulk viscosities; it is a kinetic-energy sink, unlike the signed pressure conversion. See [viscous dissipation](VISCOUS_DISSIPATION.md). The existing pressure–dilatation operator and B1/B2 runners are unchanged.

## Population integration

B3.4 computes the same signed conversion on the qualified unique support using B2-reconstructed pressure and the trace of the B3 gradient tensor. It reuses the local product for the existing reduction and common-reference marginal distribution comparisons. See [integrated B3](INTEGRATED_B3.md).
