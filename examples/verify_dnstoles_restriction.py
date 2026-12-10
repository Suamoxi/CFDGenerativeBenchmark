"""Optional direct target projection parity against the pinned dnstoles source."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cfdbenchmark.operators import PeriodicDualVolumeRestriction


def main():
    from dnstoles.operators import periodic

    raw=Path(periodic.__file__).read_bytes()
    blob=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if blob!="e5a015fa2cfd5c7f8775a2bce93e44c3525f12a9":
        raise ValueError(f"dnstoles periodic.py does not match the audited source: {blob}")
    rng=np.random.default_rng(42)
    maximum=0.
    for _ in range(100):
        shape=tuple(rng.integers(3,14,size=3).tolist())
        target=tuple(int(rng.integers(2,n+1)) for n in shape)
        spacing=rng.uniform(.08,.4,size=3)
        lengths=tuple(np.asarray(shape)*spacing)
        origin=rng.uniform(-1.,1.,size=3)
        target_origin=origin+rng.uniform(-2.,2.,size=3)*lengths
        q=PeriodicDualVolumeRestriction(shape,spacing,origin=origin,target_shape=target,
            target_spacing=np.asarray(lengths)/target,target_origin=target_origin)
        fine=periodic.UniformPeriodicGrid(shape,lengths,tuple(origin))
        coarse=periodic.UniformPeriodicGrid(target,lengths,tuple(target_origin))
        x=rng.normal(size=(*shape,3))
        reference=periodic.PeriodicDualVolumeProjection(fine,coarse)(x)
        actual=q(x)
        np.testing.assert_allclose(actual,reference,rtol=2e-12,atol=2e-13)
        maximum=max(maximum,float(np.max(np.abs(actual-reference))))
    print(json.dumps(dict(status="ok",upstream_blob=blob,comparisons=100,
                          maximum_absolute_error=maximum),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
