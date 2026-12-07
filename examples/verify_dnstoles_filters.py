"""Optional cross-repository parity gate; dnstoles is not a core dependency."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cfdbenchmark.operators.filtering import PeriodicSpatialFilter


def main():
    from dnstoles.operators import periodic

    # Verify the actual imported source, not a possibly unrelated checkout HEAD.
    raw = Path(periodic.__file__).read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if blob != "e5a015fa2cfd5c7f8775a2bce93e44c3525f12a9":
        raise ValueError(f"dnstoles periodic.py does not match the audited source: {blob}")
    rng = np.random.default_rng(42)
    maxima = {kind: 0. for kind in ("top_hat", "gaussian")}
    for _ in range(50):
        shape = tuple(rng.integers(3, 14, size=3).tolist())
        spacing = tuple(rng.uniform(.08, .4, size=3).tolist())
        lengths = tuple(n*h for n,h in zip(shape,spacing))
        width = rng.uniform(.2*min(spacing), min(lengths))
        x = rng.normal(size=(*shape, 3))
        for kind in maxima:
            op = PeriodicSpatialFilter(shape,spacing,width_m=width,kind=kind)
            reference = periodic.PeriodicFilter(periodic.UniformPeriodicGrid(shape,lengths),width,kind)(x)
            actual = op(x)
            np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=2e-13)
            maxima[kind] = max(maxima[kind], float(np.max(np.abs(actual-reference))))
    print(json.dumps(dict(status="ok", upstream_blob=blob, comparisons=100,
                          maximum_absolute_error=maxima), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
