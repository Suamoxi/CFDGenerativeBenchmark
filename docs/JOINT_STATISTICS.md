# B2.2c — Joint thermodynamic statistics

## Scope and input contract

The joint-statistics module evaluates pairs of co-located scalar SI fields on explicitly weighted node or cell support. Default pairs are (rho, pressure_eos), (rho, temperature_eos), (pressure_eos, temperature_eos). Arbitrary distinct ordered pairs of supplied fields are configurable; derived velocity u/v/w is resolved from the conservative fields via the existing B1.3 helper. Use augment_snapshot_thermodynamics with a qualified explicit EOS to supply pressure_eos, temperature_eos and other thermodynamic fields before this diagnostic. This module deliberately does not choose an EOS, reconstruct thermodynamics automatically, or validate the provenance of independently supplied named fields. The B2.2d integration will construct those fields once per realization.

For a spatial weight w_i, two measures are available:

    volume probability_i = w_i / sum(w_i)
    mass probability_i = w_i*rho_i / sum(w_i*rho_i).

The identifier volume also represents area measure for a 2D mesh; the spatial dimension is recorded. Mass weighting requires co-located finite strictly positive scalar density and positive finite representable weights. The volume-weighted diagnostic can expose finite signed invalid values; neither probability measure silently drops nonfinite field values or repairs inputs. Missing fields, mixed support, absent quadrature and invalid/nonrepresentable states make the affected pair/measure unavailable with a reason. Thermodynamic admissibility remains a separate B2.1 report.

## 1. Common histogram partitions

For each requested pair, supply a mapping of field name to common SI bin edges. Explicit common edges may be prescribed, or reference_joint_bins can derive them from an already computed B1.3 reference population statistics report. The helper uses

    edges_j = mu_j + sigma_j * linspace(-alpha, alpha, num_bins+1),

where mu_j and sigma_j are the equal-realization reference volume-mixture mean and pooled standard deviation. Defaults num_bins=64 and alpha=10 (the argument sigma denotes alpha) are configurable conventions, not physical tolerances. The helper requires a reference-role report, not a generated-role report. Preserve the reference calibration report and skipped-axis reasons with the experiment's configuration. The same edges are used for both measures and both populations. A constant, unavailable or nonrepresentable reference axis has no automatic histogram edges; covariance may still be defined. No arbitrary range is inferred. The snapshot and population kernels do not calibrate bins automatically; they accept the supplied mapping.

For n_x and n_y finite bins, store a (n_x+2) by (n_y+2) probability matrix with axis order x then y. Index 0 on each axis is underflow, the last index is overflow. Finite bins are left-inclusive and right-exclusive except the final finite bin, which includes the last edge. Thus corner and strip categories retain simultaneous and single-axis tail events. Given the normalized physical or mass measure, the probability of bin (i,j) is the sum of weights of points falling in the corresponding pair of categories. Finite interior PDF density is mass/(dx*dy), in reciprocal product units of the two axes. Tail bins are categorical masses, not finite densities. Interior plus outside probability sums to one up to arithmetic roundoff; the finite interior density integrates to the interior probability, not necessarily one. No tail deletion or interior renormalization is applied.

The array-level weighted_joint_histogram accepts explicit positive weights; if weights=None it uses equal empirical sample weights as in B1.3. The snapshot API always obtains physical quadrature from Mesh; it never substitutes equal nodal weights when they are missing.

## 2. Population statistics

Compute each pair's mean, full 2x2 covariance and Pearson correlation under the requested normalized measure using B1.3 weighted_covariance. Undefined correlations (for constant variables) remain None. This covariance is based on the full co-located samples, not histogram bin centers.

For each pair and measure, average the available normalized realization distributions with equal weight. Do not pool all raw nodes or all realization masses. Report within-snapshot and between-snapshot covariance separately:

    C_within = mean_s(C_s)
    C_between = Cov_s(mu_s)
    C_pooled = C_within + C_between.

A snapshot-level report retains the full histogram and covariance. Population accumulation reads one realization at a time, retaining only an aggregate histogram matrix per pair/measure and compact per-realization means, covariance, correlation, interior/outside probabilities and reasons for unavailable diagnostics. Histograms are not retained per realization in the population report. Covariance and histogram availability are counted separately; a missing bin range or a nonrepresentable density need not invalidate covariance. Case, EOS parameters/table, reference/regime metadata, units, spatial dimension and support are checked for consistency. Population-level report comparison requires matching case, split, ordered pair and measure selections, and bin edges.

## 3. Unpaired comparisons

For each measure, compute

    TV_joint = 0.5*sum_ij |P_gen(i,j)-P_ref(i,j)|.

The sum includes all tail categories. Also report two marginal TV values, obtained by summing the corresponding joint probability matrices along the other axis, pooled covariance bias (generated minus reference), and exact B1.3 scalar population comparisons of per-realization Pearson correlation and outside probability. Correlation availability can differ from covariance availability. Both populations' total and available counts and explicit complete/available_subset/unavailable scopes are reported. Do not treat unavailable diagnostics as zero error.

The TV value compares a specified discrete partition, not the underlying continuous joint distributions: distinctions inside a bin or tail category may be invisible, and numerical values depend on bin choices. A joint TV of zero does not establish full joint-law equality. Even complete marginal agreement does not imply joint agreement. No multivariate optimal transport, statistical significance, reference uncertainty, or calibrated acceptance score is implied. Higher-order or more-than-two-variable dependencies are not evaluated by these pairwise distributions. The default pairs are thermodynamically coupled by the declared EOS; their comparisons assess the generated spatial distributions, not an independent EOS-consistency residual.

## 4. API

Snapshot:

~~~python
from cfdbenchmark.metrics import (
    augment_snapshot_thermodynamics, snapshot_joint_statistics,
)

# snapshot.case already contains the qualified EOS declaration.
augmented = augment_snapshot_thermodynamics(snapshot)
result = snapshot_joint_statistics(
    augmented, bins=common_edges, measures=("volume", "mass")
)
entry = result["pairs"]["rho|temperature_eos"]["volume"]
~~~

Population:

~~~python
from cfdbenchmark.metrics import (
    DEFAULT_THERMODYNAMIC_PAIRS, population_statistics, reference_joint_bins,
    population_joint_statistics, compare_joint_statistics,
)

# Both lazy Population loaders return explicitly EOS-augmented SI snapshots
# on the desired physical support.
names = tuple(dict.fromkeys(n for pair in DEFAULT_THERMODYNAMIC_PAIRS for n in pair))
baseline = population_statistics(reference_population, names, covariance=False)
edges, skipped = reference_joint_bins(baseline, num_bins=64, sigma=10.)
ref = population_joint_statistics(reference_population, bins=edges)
gen = population_joint_statistics(generated_population, bins=edges)
comparison = compare_joint_statistics(ref, gen)
~~~

The baseline requires a reference-only pass if those statistics are not already available. Preserve the common edges and skipped reasons; neither function inspects generated samples to choose edges. For periodic data, the caller uses the desired already qualified common unique view; the joint kernel does not crop nodes or qualify periodic topology. The report protocol is joint_statistics_si_v1. Existing B1 and B2.1/B2.2a–b kernels and the integrated benchmark runner remain unchanged.

## 5. Verification

The 32 new tests cover explicit tail bins, edge inclusion, nonuniform bin widths, agreement with independent histogram2d and existing B1 marginals, unequal physical/mass weighting, identical marginals with disjoint joint laws, constant reference axes, equal-realization mixtures with unequal masses/node counts, single-pass loading, covariance decomposition, unavailable/invalid fields and weights, node/cell support, mismatch rejection and JSON safety. An independent deterministic 100-sample-set numerical regression verifies complete probability matrices and integrals. See TRACEABILITY.md for scope and measured errors. These tests are on manufactured fields including analytically supplied ideal-gas fields, not independent native solver or end-to-end EOS/integrated benchmark qualification. Run the full suite on the supported environment (267 tests expected with optional dependencies). B2.2d is next.

## Population integration

B2.2d calibrates common joint edges from the same reference-only pass used for marginal histograms, then streams one temporary joint histogram report per realization through the existing population aggregator. The B2 extension retains aggregate tail-inclusive matrices and compact per-realization descriptors, not per-sample matrices. Joint comparison CSVs and shared-scale interior density plots are provided; tails remain in the full matrix and CSV even though only finite interior density is plotted. See [integrated B2](INTEGRATED_B2.md).
