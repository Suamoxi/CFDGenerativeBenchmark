"""Signed minimum-L2 controls for qualified positive periodic restrictions."""

from math import prod
from numbers import Real

import numpy as np

from .dual_volume import PeriodicDualVolumeRestriction
from .restriction import PeriodicBlockRestriction


class PeriodicConstraintProjector:
    """Right inverse and affine projection, not a positive filtering operator.

    Uniform fine dual volumes make the physical L2 minimizer equivalent to
    the Euclidean one. For full-row-rank Q, B=Q.T (Q Q.T)^(-1). Only the
    small axis matrices are factorized; no three-dimensional Gram is formed.
    Rank-deficient/ill-conditioned maps are rejected, not truncated.
    """

    def __init__(self, restriction, *, max_condition=1e5):
        if not isinstance(restriction, (PeriodicBlockRestriction, PeriodicDualVolumeRestriction)):
            raise ValueError("qualified positive periodic restriction required")
        if (isinstance(max_condition, (bool, np.bool_)) or not isinstance(max_condition, Real)
                or not np.isfinite(max_condition) or not 1. <= max_condition <= 1e5):
            raise ValueError("max_condition must be finite and in [1, 1e5]")
        self.restriction = restriction
        self.max_condition = float(max_condition)
        self._inverses = []
        self._axes = []
        if isinstance(restriction, PeriodicBlockRestriction):
            self._axes = [dict(condition_number=1., right_inverse_max_abs_error=0.,
                               constant_max_abs_error=0., minimum_inverse_weight=0. if r>1 or m>1 else 1.)
                          for r,m in zip(restriction.factors, restriction.coarse_shape, strict=True)]
        else:
            for n,m,rows in zip(restriction.shape, restriction.coarse_shape, restriction.stencils, strict=True):
                w = np.zeros((m,n), dtype=np.float64)
                for j,(indices,weights) in enumerate(rows):
                    np.add.at(w[j], indices, weights)
                try:
                    u,s,vh = np.linalg.svd(w, full_matrices=False)
                except np.linalg.LinAlgError as exc:
                    raise ValueError("restriction axis SVD failed") from exc
                # Reject numerical rank deficiency before taking reciprocals.
                if s[-1] <= np.finfo(float).eps*max(w.shape)*s[0]:
                    raise ValueError("restriction is numerically rank deficient; no arbitrary-condition right inverse")
                cond = float(s[0]/s[-1])
                if cond > self.max_condition:
                    raise ValueError("restriction exceeds the condition-number limit")
                inverse = (vh.T/s)@u.T
                qp = float(np.max(np.abs(w@inverse-np.eye(m))))
                const = float(np.max(np.abs(inverse@np.ones(m)-1.)))
                if not np.isfinite(inverse).all() or max(qp,const)>1e-10:
                    raise ValueError("right inverse fails identity or constant qualification")
                inverse.setflags(write=False)
                self._inverses.append(inverse)
                self._axes.append(dict(condition_number=cond, right_inverse_max_abs_error=qp,
                                       constant_max_abs_error=const, minimum_inverse_weight=float(inverse.min())))
        self.condition_number = prod(a["condition_number"] for a in self._axes)
        if self.condition_number > self.max_condition:
            raise ValueError("full tensor-product restriction exceeds the condition-number limit")

    def _values(self, field, shape):
        raw = np.asarray(field)
        if raw.dtype.kind not in "fiu" or raw.ndim < 3 or raw.shape[:3]!=shape or not raw.size:
            raise ValueError("expected a real field on the declared Cartesian support")
        x = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("projection requires finite values on the entire support")
        return x

    def right_inverse(self, coarse):
        """Minimum-norm fine lift of coarse data, possibly signed."""
        q = self.restriction
        x = self._values(coarse,q.coarse_shape)
        if isinstance(q,PeriodicBlockRestriction):
            return q.prolong(x)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for axis,inverse in enumerate(self._inverses):
                x = np.moveaxis(np.tensordot(inverse,x,axes=(1,axis)),0,axis)
                if not np.isfinite(x).all():
                    raise ValueError("nonrepresentable signed right-inverse field")
        return x

    def project(self, fine, coarse):
        """Return the closest fine field satisfying Q(v)=coarse (to roundoff)."""
        q = self.restriction
        x = self._values(fine,q.shape)
        c = self._values(coarse,q.coarse_shape)
        if x.shape[3:] != c.shape[3:]:
            raise ValueError("fine and coarse trailing component shapes must match")
        with np.errstate(over="ignore", invalid="ignore"):
            y = x+self.right_inverse(c-q(x))
        return self._values(y,q.shape)

    def nullspace(self, fine):
        """Orthogonal nullspace component of a fine field; no physical clipping."""
        q = self.restriction
        x = self._values(fine,q.shape)
        with np.errstate(over="ignore", invalid="ignore"):
            y = x-self.right_inverse(q(x))
        return self._values(y,q.shape)

    def metadata(self):
        return dict(kind="signed_minimum_l2_constraint_control", restriction=self.restriction.metadata(),
                    inner_product="uniform_fine_dual_volume_l2", condition_number=self.condition_number,
                    maximum_condition_number=self.max_condition, axis_qualification=[a.copy() for a in self._axes],
                    inverse_identity_tolerance=1e-10, positive_filter=False, physical_admissibility_guaranteed=False)
