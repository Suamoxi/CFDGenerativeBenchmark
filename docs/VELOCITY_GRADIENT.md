# B3.1 — Velocity-gradient tensor on a periodic Cartesian grid

## Scope and input contract

The standalone array operators are independent of EOS, density, total energy, model architecture and the AVBP file format. They operate on an already reconstructed SI velocity array of shape [Nx,Ny,Nz,3], on a qualified unique uniform periodic Cartesian grid with at least three nodes in each direction and spacing (hx,hy,hz) in metres. The three velocity components are ordered (u,v,w). The caller must qualify the physical geometry and storage order (B1.1), reconstruct velocity from the co-located conservative fields using the existing conventions, and select the unique periodic view. These array-level functions do not infer a mesh, crop endpoints, repair invalid states or interpolate onto an alternative grid. The existing B1/B2 snapshot runners remain unchanged.

## 1. Derivative convention

    A[...,i,j] = D_j u_i
    D_j f(x) = (f(x+h_j e_j)-f(x-h_j e_j))/(2 h_j)

The first tensor axis is the velocity component, the second is the spatial derivative direction. The result has shape [Nx,Ny,Nz,3,3] and units s^-1. All numerical reductions use float64. The existing B1.5 centered difference kernel is reused without altering periodic_divcurl or its lightweight allocation strategy. Physical rectangular grids with unequal spacings and odd/even sizes are supported by the array operator; nonuniform and unstructured stencils are not.

The periodic stencil wraps at domain boundaries. A nonperiodic input can therefore exhibit a large wrap derivative; the operator does not hide this by trimming or correcting the field. For a discrete Fourier mode with physical wavenumber k_j, the centered derivative uses the modified wavenumber sin(k_j*h_j)/h_j. The derivative is second-order accurate for smooth resolved fields, attenuates high-wavenumber modes, and is exactly blind to an alternating even-grid mode along its differentiation direction. This is the same B1 limitation; do not equate centered-gradient statistics with a continuum-k spectral derivative or the AVBP discretization.

## 2. Local tensor algebra

    theta = tr(A)
    omega_i = A_kj - A_jk  (cyclic i,j,k)
    S = (A+A^T)/2
    S_star = S-theta*I/3
    Omega = (A-A^T)/2
    A = theta*I/3+S_star+Omega

The gradient_divcurl function reconstructs divergence and vorticity with the same index and addition convention as periodic_divcurl. The strain_rate function returns S (or S_star with deviatoric=True). These two pointwise functions accept finite real arrays with trailing dimensions [3,3], including one tensor or arbitrary leading spatial support, and return new arrays. For rotation use the stated antisymmetric part, or obtain vorticity without allocating a separate rotation tensor. The trace of S_star vanishes up to roundoff. No eigenvalue/invariant PDF, transport model or dissipation is implied by these kinematic quantities.

The symmetric/deviatoric strain and volumetric dilation will be needed by B3.3. For a Newtonian fluid with shear viscosity mu and bulk viscosity zeta, the constitutive dissipation is 2*mu*(S_star:S_star)+zeta*theta^2; both transport coefficients and any Stokes hypothesis must be specified and qualified in that later milestone. B3.2 will use pressure times theta, with a sign convention tied to kinetic/internal-energy conversion.

## 3. Global periodic identities

For the uniform full-domain mean on the unique periodic grid, centered differences commute and obey discrete summation by parts:

    <D_j f, g> = -<f, D_j g>.

Consequently <A_ij A_ji>=<theta^2>. With the above tensor convention this gives

    <A:A> = <theta^2> + <|omega|^2>
    2<S_star:S_star> = <|omega|^2> + (4/3)<theta^2>.

These are global, equally spatially weighted periodic identities, not pointwise identities. They are valid for the retained centered derivative even though that derivative is Nyquist-blind. Do not apply the global second identity with varying viscosity or arbitrary mass weighting, or to a trimmed nonperiodic subset. They are numerical operator tests, not evidence that the underlying generated fields are physically accurate.

## 4. API and resource implications

~~~python
from cfdbenchmark.operators import (
    periodic_velocity_gradient, gradient_divcurl, strain_rate,
)

# velocity already has unique Cartesian order, in m/s.
# spacing is the tuple of physical grid steps in metres.
A = periodic_velocity_gradient(velocity, spacing)
theta, omega = gradient_divcurl(A)
S_star = strain_rate(A, deviatoric=True)
~~~

The input and result are real, finite float64 arrays; invalid input, nonrepresentable stencil denominator/derivative or nonfinite derived quantities raise ValueError. There is no clipping or in-place modification of input arrays. The derivative routine allocates the full gradient tensor but forms one scalar derivative at a time. Its output alone requires 72 bytes per node: 2.25 MiB for 32^3 and 1.125 GiB for 256^3 nodes, not including velocity, working arrays or additional strain tensors. Complexity is linear in node count. Keep the existing periodic_divcurl path when only trace and vorticity are required. No population storage of the full tensor is introduced.

## 5. Numerical verification and limits

The 29 new focused tests in tests/test_velocity_gradient.py cover all nine components of superposed oblique waves (cubic and rectangular grids), bitwise parity of gradient-derived divergence/curl with the existing periodic_divcurl, second-order convergence of the full tensor, constant velocity and Galilean shifts, Nyquist blindness, affine-field interior and periodic wrap, strain/rotation/dilation and simple-shear algebra, global periodic identities, nonfinite/invalid inputs and overflow rejection.

The exact pinned existing differential.py (Git blob 13642e37f62cb0ef3fdf63fdf3d21296939579f2) was used as the prefix of the locally tested implementation. The 29 tests passed in an isolated numerical tree (Python 3.13.5, NumPy 2.3.5, pytest 9.0.2); this was not a full package checkout or supported-version suite. For a smooth manufactured wave on a unit cube the full tensor RMS errors at n=16,32,64 were 0.2402865395203738, 0.060420113735519185 and 0.0151268834676792 s^-1; observed orders 1.99165503 and 1.99791411. An independent regression over 100 random periodic arrays with varying shape and spacing yielded maximum relative residuals 2.8274252539052226e-16 and 4.2736826485388225e-16 for the two global identities. These are numerical verification results only.

The full updated package and supported Python 3.11/3.12 tests must be run on the cluster (337 expected with optional dependencies). Direct GitHub checkout was blocked by DNS in the execution environment. No new artifact evaluation, model assessment or native solver derivative comparison was performed. B3.2 pressure–dilatation is next; B3.3 explicit transport/dissipation and B3.4 gradient statistics/population integration remain open. Previously reported B2 summary integrity and maximum individual Favre closure also remain separate qualification items.

## Subsequent pressure–dilatation diagnostic

B3.2 uses the unchanged lightweight `periodic_divcurl` rather than allocating a full gradient tensor solely for pressure–dilatation. The signed local conversion and independent EOS-based snapshot adapter are described in [pressure–dilatation](PRESSURE_DILATATION.md). The user reports the complete B3.1 regression passed on the cluster. B3.3 transport/dissipation will use the full strain tensor.

## Subsequent viscous-dissipation diagnostic

B3.3 reuses the full gradient and deviatoric strain rather than assuming a divergence/curl-only pointwise identity. The uniform full-periodic norm identities give an integrated constant-viscosity dissipation check, but cannot be used with spatially variable viscosity. The standalone array and snapshot transport/dissipation APIs are documented in [viscous dissipation](VISCOUS_DISSIPATION.md).

## Population integration

B3.4 adds standalone `velocity_gradient_fields` and `periodic_gradient_budget`, followed by opt-in B3 population evaluation. The full compressible characteristic-polynomial invariants, gradient/strain norms and component statistics are distinct from the existing B1 divergence/curl summaries. See [integrated B3](INTEGRATED_B3.md).
