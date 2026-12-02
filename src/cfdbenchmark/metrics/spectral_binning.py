"""Resolution-dependent radial spectral bin counts without changing FFT support."""

from numbers import Integral

import numpy as np


def validate_spectral_bin_count(requested):
    if type(requested) is str and requested == "auto":
        return
    if type(requested) is not int or requested < 1:
        raise ValueError("num_k_bins must be 'auto' or a positive integer")


def resolve_spectral_binning(shape, spacing, requested="auto"):
    """Resolve one common shell layout for a unique uniform periodic 3D grid.

    Automatic binning is defined only for cubic grids with equal spacing. For
    odd n, floor(n/2) bins retain the existing cutoff with width slightly above
    the fundamental wavenumber. Fixed counts also allow rectangular grids.
    Geometry qualification remains the caller's responsibility.
    """
    validate_spectral_bin_count(requested)
    shape, spacing = tuple(shape), tuple(float(h) for h in spacing)
    if (len(shape) != 3 or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 2 for n in shape)
            or len(spacing) != 3 or any(not np.isfinite(h) or h <= 0 for h in spacing)):
        raise ValueError("expected a three-dimensional uniform grid with positive spacing")
    automatic = requested == "auto"
    if automatic and (len(set(shape)) != 1 or not np.allclose(spacing, spacing[0], rtol=1e-6, atol=0)):
        raise ValueError("automatic spectral binning requires a cubic unique grid with equal spacing; supply an explicit count")
    count = int(shape[0]//2) if automatic else requested
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        lengths = np.asarray(shape, dtype=np.float64)*spacing
        fundamental = 2*np.pi/lengths
        cutoff = min(np.pi/h for h in spacing)
        width = cutoff/count
    if not np.isfinite([*fundamental, cutoff, width]).all() or min(*fundamental, cutoff, width) <= 0:
        raise ValueError("invalid physical wavenumber grid")
    return dict(policy="fundamental_wavenumber" if automatic else "fixed_count",
                requested_num_k_bins=requested, resolved_num_k_bins=count,
                fundamental_wavenumbers_rad_m=fundamental.tolist(),
                k_cutoff_rad_m=float(cutoff), nominal_shell_width_rad_m=float(width),
                shell_support="nyquist_sphere_nonzero", zero_mode_in_shells=False)
