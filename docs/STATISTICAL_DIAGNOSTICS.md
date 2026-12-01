# B1.3 — Weighted statistics and unpaired populations

## Scientific scope

The initial protocol weighted_statistics_si_v1 evaluates named scalar fields on the supplied qualified mesh support. All quantities are dimensional SI. Named u, v, w are computed from the corresponding momentum density divided by rho and require finite strictly positive density everywhere and co-located support. Finite raw conservative channels remain analyzable independently of inadmissible density or energy. Other supplied fields (including native pressure or temperature) are evaluated directly if scalar. No EOS is inferred; EOS-derived thermodynamic statistics belong to B2.

For spatial weights V_i use the normalized weights w_i=V_i/sum(V_i). No uniform-node weighting is assumed by a snapshot or population function. Lower-level empirical functions accept omitted weights only as an explicit equal-observation convention (e.g. one scalar per realization). All weights provided must be finite and positive.

## Per-realization observables

- Mean, population variance (ddof=0), standard deviation, min, max, standardized third moment and standardized fourth moment (non-excess kurtosis). A constant field has zero variance and undefined standardized moments.
- Quantiles are the inverse weighted empirical CDF: select the first sorted observation whose cumulative weight reaches the probability (with 0 and 1 returning min/max). This is not NumPy's default linearly interpolated quantile used in M50. The default reported probabilities are .05, .5, .95, and can be overridden.
- Histogram bin masses use explicit, common SI bin edges. Left-closed/right-open bins, with the last bin including its upper edge. Density is bin mass divided by width, and separate below/above probabilities retain tails. Their total with bin masses is one to rounding precision. No clipping or renormalizing in-range mass.
- Covariance uses all requested scalar variables on one common support, with normalized physical weights. It is not a pairwise-deleted estimator. The correlation coefficient is undefined for zero-variance components.

## Population statistics

First normalize each realization's physical measure, then assign each realization equal probability. Never pool nodes without weights. With mean mu_s and variance v_s for realization s, pooled mean is average(mu_s), within variance is average(v_s), between variance is variance(mu_s), and pooled variance is their sum. The same within/between decomposition holds for complete-vector covariance. The mixture PDF averages the per-realization bin probabilities and tail masses. Per-realization moment distributions are summarized separately.

If a complete field is missing, contains nonfinite values, lacks quadrature, or cannot be reconstructed, that field's snapshot statistic is unavailable with a reason; invalid points are not selectively dropped. Other valid fields are unaffected. Summaries contain total/available/unavailable realization counts. Where any are unavailable, the mixture describes only the explicitly available subset. The covariance subset may differ from each marginal's subset. Do not equate missing observables with zero. Constant-field skewness/kurtosis similarly carry separate descriptor availability. Consult B1.2 admissibility reports alongside these statistics. Nonfinite numeric inputs to low-level empirical kernels are rejected; an unavailable scalar descriptor is represented by None, not NaN.

## Comparison

For scalar observables, exact weighted empirical W1 integrates the absolute CDF difference over the union of sorted support points. It permits unequal counts and unequal weights. It is exact for the supplied empirical measures up to FP64 rounding, not the unknown underlying physical distribution. Compare independent populations without samplewise pairing. Scalar comparison reports mean bias, W1, and W1 divided by the reference scalar standard deviation if nonzero. All ratios and comparisons are unavailable when their required inputs/denominators are unavailable.

The population comparator compares distributions of per-realization moments (mean, std, skewness, kurtosis, min, max), discrete histogram total variation including the two tail bins, and pooled covariance bias on the complete-vector subset. Cases, splits, units, support and histogram edges must agree. Available-subset comparisons are explicitly labeled. Case identity must have been established by the input adapters; matching IDs alone do not prove physical equivalence.

For a large ensemble, an exact pooled spatial W1 over all raw nodes would require retaining/sorting all observations. Instead, spatial_w1_points=m (opt-in, default 0) retains m midpoint inverse-CDF values per realization at probabilities (j+1/2)/m, j=0,...,m-1. Equal numbers of representatives enforce equal realization weighting; W1 on these representatives is reported as an approximation to the full spatial mixture W1, along with m and the reference pooled standard-deviation normalization. This can underresolve rare events and does not replace exact tail masses/quantiles. Check convergence in m against a manageable exact weighted reference before using the approximation in a scientific conclusion. Per-field sort cost is O(N log N); working field arrays are one snapshot at a time, with O(S*m) retained representatives per field plus O(S*bins) histogram descriptors. Production performance has not been measured.

To reproduce the legacy M49 uniform-grid marginal convention, explicitly select the qualified unique periodic view of the snapshot and retain B1.2's stored report and endpoint audit. The statistics functions never crop or repair a snapshot automatically. Native physical weighting and the retained view coincide for periodic fields with matching duplicates. The caller must not mix native and unique conventions accidentally. Reference-normalized bins can be constructed from a reference-only mean and positive standard deviation and converted to common SI bin edges; never refit them separately to generated data.

## API

~~~python
import numpy as np
from cfdbenchmark.metrics import (
    population_statistics, compare_population_statistics,
    conservative_report, compare_global_integrals,
)

# reference and generated are independent Population objects with qualified
# physical quadrature. Supply the actual saved-artifact endpoint view.
fields = ("rho", "rhou", "rhov", "rhow", "rhoE", "u", "v", "w")

# First reference-only pass to obtain common physical histogram ranges.
baseline = population_statistics(reference, fields, covariance=False)
bins = {}
for name, entry in baseline["variables"].items():
    mixture = entry["mixture"]
    if mixture is not None and mixture["pooled_std"] > 0:
        bins[name] = mixture["mean"] + mixture["pooled_std"] * np.linspace(-10, 10, 201)

options = dict(bins=bins, spatial_w1_points=2048, covariance=True)
r = population_statistics(reference, fields, **options)
g = population_statistics(generated, fields, **options)
comparison = compare_population_statistics(r, g)

# Global integrals on one explicitly chosen stored or unique view.
integrals = compare_global_integrals(
    (conservative_report(s) for s in reference),
    (conservative_report(s) for s in generated),
)
~~~

The example's bin range and representative count are illustrative initial choices, not validated universal parameters. For constant reference quantities choose a physically justified common bin range or omit that histogram. Global-integral comparisons accept B1.2 conservative reports, not the outer periodic wrapper. When using that wrapper select the same explicit view for both populations. They compare total quantities, not intensive averages; the physical domain and case must be comparable.

## Verification and limitations

Run python -m pytest -q. Manufactured tests and independent comparisons are recorded in [traceability](TRACEABILITY.md). The first milestone covers marginal PDFs and second-order joint statistics, not full joint PDFs, conditional calibration, reference uncertainty, temporal autocorrelation, or Favre TKE. Legacy M50 centered and per-realization-standardized PDFs and linearly interpolated quantiles are not silently substituted for the new protocol. Real artifact and supported Python installation qualification remain open.
