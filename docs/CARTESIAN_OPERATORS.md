# B1.1 — Uniform periodic Cartesian numerical operators

## Qualification domain

The initial backend is for complete three-dimensional, uniformly spaced, axis-aligned rectangular periodic boxes with homogeneous elementary hexahedra, stored with duplicated maximum-coordinate planes. The caller supplies the original lattice shape (at least three stored points per axis), all three physical periodic lengths in metres, native coordinates and connectivity. Periodicity and shape are not inferred from counts or case names. The default lattice tolerance is 1e-4 grid spacings; use an explicitly justified tolerance if the source coordinate precision requires it. This backend does not implement unstructured or curvilinear operators.

For each axis the unique size is n = N_stored - 1 and spacing is L/n. Coordinates must map bijectively to the declared full lattice. Each native hex must contain exactly the eight corners of one elementary cell, and every cell anchor must occur once. Cells are validated in bounded batches. This qualifies incidence quadrature, not a particular solver's vertex ordering or element Jacobian.

## Storage, topology and measures

| Policy | Node ordering | Cells | Nodal weights | Cell weights |
| --- | --- | --- | --- | --- |
| keep | Original native | All native hexes | Native volume/8 incidence | Physical uniform cell volume |
| drop_max | Retained native order | Induced open mesh | Full periodic nodal measure | Unavailable by design |
| periodic_quotient | Retained native order | Every native hex with periodic representatives | Full periodic nodal measure | Physical uniform cell volume |

The cell volume is dv = dx dy dz. A native cell contributes dv/8 to each vertex. Since the tiling has been verified, native nodal weights equal tensor-product trapezoidal weights: dv, dv/2, dv/4, dv/8 at interior, face, edge and corner points. Pushforward via full_to_unique yields uniform dv on every retained node. The total measure is Lx Ly Lz. Native and unique integrals agree for matching endpoint values, not for arbitrary independently generated endpoint values.

The drop_max topology omits wrap cells. Its periodic nodal weights are not weights for the induced smaller open domain. Cell-based integration of that topology is deliberately disabled. Do not apply a naive Euclidean cell-volume or gradient operator to wrapped quotient connectivity.

## API

~~~python
from cfdbenchmark.io import read_avbp_mesh
from cfdbenchmark.operators import qualify_periodic_cartesian

native = read_avbp_mesh(
    mesh_file, mesh_id="native",
    periodic_lengths=(Lx, Ly, Lz),  # audited physical box metadata
)
grid = qualify_periodic_cartesian(native, (33, 33, 33))
weighted_native = grid.mesh_for("keep")
reduced = grid.mesh_for("periodic_quotient")  # choose actual saved-artifact policy
audit = grid.endpoint_audit(q_native)  # q_native: [N, ...] in native node order
q_unique = grid.unique_values(q_native)  # exact finite duplicate match required
q_lifted = grid.lift(q_unique)
q_cartesian = grid.to_grid(q_unique, support="unique")
~~~

Unique arrays remain in native retained order until explicitly scattered into Cartesian C order. The original arrays are never modified. The endpoint audit counts duplicate nodes, nonfinite pairs and mismatched finite pairs, and reports maximum finite-pair absolute discrepancy. Nonfinite interior values remain representable. By default, restriction rejects inconsistent or nonfinite duplicate pairs; explicit require_matching_endpoints=False selects retained values for a separately identified analysis view and must be accompanied by the endpoint audit. Lifting recreates duplicate values and is not a correction of the original field. Future diagnostics must not hide endpoint defects by silently evaluating only a cropped FFT field.

The backend accepts rectangular boxes and smaller qualified grids for mathematical tests; GraphAttention's additional cubic-size/model-topology restrictions are not assumed. No attention graph is built. Work arrays scale with one mesh (not ensemble size); production-scale peak memory has not been measured.

## Real artifact qualification

Use examples/verify_adapters.py with explicit source shape, periodic lengths in metres and the saved endpoint policy as documented in [input adapters](INPUT_ADAPTERS.md). The pointwise reference comparison verifies ordering and dimensionalization; it is not a model-quality metric. Perform multiple reference checks. Direct regression against the pinned GraphAttention reduction and the frozen M49 populations remains a separate verification step.
