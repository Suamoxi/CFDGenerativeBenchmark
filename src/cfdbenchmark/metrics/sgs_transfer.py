"""B4.3: signed scale transfer and pressure conversion on the periodic lattice."""

import numpy as np

from ..operators.differential import _difference, _gradient_tensor, periodic_velocity_gradient
from ..operators.filtering import PeriodicSpatialFilter
from .filtered_favre import _array
from .pressure_dilatation import pressure_dilatation
from .statistics import _finite, _sample, weighted_moments


_PROTOCOL = "sgs_transfer_si_v1"
FAMILIES = {
    "deformation": ("pi", "pi_deviatoric", "pi_dilatational", "pi_closure_error"),
    "baropycnal": ("lambda",),
    "total_transfer": ("pi_plus_lambda",),
    "resolved_pressure_conversion": ("pressure_dilatation_resolved",),
    "favre_pressure_conversion": ("pressure_dilatation_favre",),
    "filtered_fine_pressure_conversion": ("pressure_dilatation_filtered_fine",),
    "subfilter_pressure_conversion": ("pressure_dilatation_subfilter",),
}
TRANSFER_UNITS = {name: "W/m^3" for names in FAMILIES.values() for name in names}


def deformation_work(stress, gradient):
    """Pi=-tau_ij*A_ij, with independent deviatoric and trace contributions.

    Stress in Pa, A_ij=d_j u_i in s^-1, results in W/m^3. Stress must be
    symmetric; do not project its eigenvalues or clip signed transfer.
    """
    a = _gradient_tensor(gradient)
    tau = _array(stress, a.shape, "SGS stress")
    if not np.array_equal(tau, np.swapaxes(tau, -1, -2)):
        raise ValueError("SGS stress must be symmetric")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        theta = np.trace(a, axis1=-2, axis2=-1)
        isotropic = np.trace(tau, axis1=-2, axis2=-1)/3.
        pi = -np.einsum("...ij,...ij->...", tau, a)
        dil = -isotropic*theta
        # tau*:S*, without allocating either full deviatoric tensor.
        dev = np.zeros(a.shape[:-2], dtype=np.float64)
        for i in range(3):
            dev -= (tau[..., i, i]-isotropic)*(a[..., i, i]-theta/3.)
            for j in range(i+1, 3):
                dev -= tau[..., i, j]*(a[..., i, j]+a[..., j, i])
        error = pi-(dev+dil)
    fields = dict(pi=pi, pi_deviatoric=dev, pi_dilatational=dil, pi_closure_error=error)
    for value in fields.values():
        _finite(value)
    return fields


def baropycnal_work(density_bar, density_velocity_covariance, pressure_gradient):
    """Lambda=grad(p_bar) dot b/rho_bar in W/m^3, with b=G(rho*u)-rho_bar*G(u)."""
    shape = np.shape(density_bar)
    rho = _array(density_bar, shape, "filtered density")
    b = _array(density_velocity_covariance, (*shape, 3), "density-velocity covariance")
    dp = _array(pressure_gradient, b.shape, "filtered pressure gradient")
    if not rho.size or np.any(rho <= 0):
        raise ValueError("baropycnal work requires positive filtered density")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        return _finite(np.einsum("...i,...i->...", dp, b/rho[..., None]))


def _divergence(velocity, g):
    u = _array(velocity, (*g.shape, 3), "velocity")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        div = _difference(u[..., 0], 0, g.spacing)
        for j in (1, 2):
            div += _difference(u[..., j], j, g.spacing)
    return _finite(div)


def filtered_transfer_fields(moments, filter_op, *, fine_velocity=None):
    """Reuse B4.2 Cartesian moments and the same filter; do not use p(U_bar).

    Missing/invalid prerequisites make each dependent family unavailable.
    For G(p*div(u)), supply the fine conservative velocity on that lattice.
    All returned arrays are local signed rates, separate from availability.
    """
    g = filter_op
    if not isinstance(g, PeriodicSpatialFilter):
        raise ValueError("qualified positive PeriodicSpatialFilter required")
    if min(g.shape) < 3 or any(not np.isfinite(2*h) for h in g.spacing):
        raise ValueError("centered transfer derivative requires three points per direction and representable spacing")
    fields, availability = {}, {}
    favre_divergence = None

    def get(name, shape):
        if name not in moments:
            raise ValueError(f"missing filtered moment {name}")
        return _array(moments[name], shape, name)

    def pressure(name):
        p = get(name, g.shape)
        if np.any(p <= 0):
            raise ValueError(f"{name} must be positive on the complete support")
        return p

    def compute(family, evaluate):
        try:
            result = evaluate()
            for value in result.values():
                _finite(value)
        except ValueError as exc:
            availability[family] = dict(status="unavailable", reason=str(exc))
        else:
            fields.update(result)
            availability[family] = dict(status="ok")

    def deformation():
        nonlocal favre_divergence
        a = periodic_velocity_gradient(get("velocity_favre", (*g.shape, 3)), g.spacing)
        with np.errstate(over="ignore", invalid="ignore"):
            favre_divergence = _finite(np.trace(a, axis1=-2, axis2=-1))
        return deformation_work(get("tau", a.shape), a)

    def baropycnal():
        p = pressure("pressure_bar")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dp = np.stack([_difference(p, j, g.spacing) for j in range(3)], axis=-1)
        return {"lambda": baropycnal_work(get("rho_bar", g.shape),
                    get("density_velocity_covariance", (*g.shape, 3)), dp)}

    def add_rates(name, left, right, *, subtract=False):
        if left not in fields or right not in fields:
            raise ValueError(f"both {left} and {right} required")
        with np.errstate(over="ignore", invalid="ignore"):
            return {name: fields[left]-fields[right] if subtract else fields[left]+fields[right]}

    def resolved_conversion():
        theta = _divergence(get("velocity_bar", (*g.shape, 3)), g)
        return dict(pressure_dilatation_resolved=pressure_dilatation(pressure("pressure_bar"), theta))

    def favre_conversion():
        theta = favre_divergence if favre_divergence is not None else _divergence(
            get("velocity_favre", (*g.shape, 3)), g)
        return dict(pressure_dilatation_favre=pressure_dilatation(pressure("pressure_bar"), theta))

    def fine_conversion():
        if fine_velocity is None:
            raise ValueError("fine velocity required for filtered fine pressure-dilatation")
        local = pressure_dilatation(pressure("pressure_fine"), _divergence(fine_velocity, g))
        return dict(pressure_dilatation_filtered_fine=g(local))

    compute("deformation", deformation)
    compute("baropycnal", baropycnal)
    compute("total_transfer", lambda: add_rates("pi_plus_lambda", "pi", "lambda"))
    compute("resolved_pressure_conversion", resolved_conversion)
    compute("favre_pressure_conversion", favre_conversion)
    compute("filtered_fine_pressure_conversion", fine_conversion)
    compute("subfilter_pressure_conversion", lambda: add_rates("pressure_dilatation_subfilter",
        "pressure_dilatation_filtered_fine", "pressure_dilatation_resolved", subtract=True))
    return dict(fields=fields, availability=availability)


def signed_rate_statistics(values, *, volume_weights):
    """Volume-weighted signed rate moments, gross contributions and power.

    Neutral signs: for Pi/Lambda positive means forward transfer; for
    pressure-dilatation positive means kinetic-energy production.
    """
    raw, weights = np.asarray(values), np.asarray(volume_weights)
    if raw.shape != weights.shape:
        raise ValueError("volume weights must match the co-located rates")
    x, w = _sample(raw.ravel(), weights.ravel())
    if np.any(w <= 0):
        raise ValueError("nonrepresentable normalized volume weights")
    volume = float(np.asarray(weights, dtype=np.float64).sum())
    moments = weighted_moments(x, weights.ravel())
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        net = moments["mean"]
        positive = float(w @ np.maximum(x, 0.))
        negative = float(w @ np.minimum(x, 0.))
        absolute = positive-negative
        rates = dict(net=net, positive=positive, negative=negative, mean_absolute=absolute,
                     sign_split_closure_error=net-(positive+negative))
        integrated = {k: v*volume for k, v in rates.items()}
        rms = float(np.hypot(net, moments["std"]))
        ratio = net/absolute if absolute > 0 else None
    _finite([*rates.values(), *integrated.values(), rms, ratio if ratio is not None else 0.])
    return dict(status="ok", unit="W/m^3", physical_volume_m3=volume, point_count=x.size,
                moments=moments, mean_rate_W_m3=rates, integrated_rate_W=integrated, rms_W_m3=rms,
                net_over_absolute=ratio, volume_fractions=dict(positive=float(w[x>0].sum()),
                    negative=float(w[x<0].sum()), zero=float(w[x==0].sum())))


def snapshot_sgs_transfers(snapshot, grid, *, policy, width_m, kind="top_hat"):
    """Compute one B4.2 filtered state and its B4.3 transfers, with compact report.

    The returned arrays include B4.2 fields (possibly invalid EOS values) and
    available transfer rates. Only 'report' is intended for strict JSON.
    """
    from .filtered_favre import snapshot_filtered_favre_moments
    from .multiscale import _scalar_grid

    base = snapshot_filtered_favre_moments(snapshot, grid, policy=policy, width_m=width_m, kind=kind)
    moments = base["fields"]
    g = PeriodicSpatialFilter(grid.shape, grid.spacing, width_m=width_m, kind=kind)
    fine_velocity = None
    if "pressure_fine" in moments and base["report"]["filtered_pressure"]["status"] == "ok":
        fine_velocity = np.stack([_scalar_grid(snapshot, grid, policy, name,
            base["report"]["endpoint_audit"])[0] for name in "uvw"], axis=-1)
    return _snapshot_transfer_report(base, g, fine_velocity, np.full(g.shape, grid.cell_volume))


def _snapshot_transfer_report(base, g, fine_velocity, weights):
    """Reduce already evaluated B4.2 moments on their qualified support."""
    moments = base["fields"]
    result = filtered_transfer_fields(moments, g, fine_velocity=fine_velocity)
    local = result["fields"]
    statistics = {}
    for name in TRANSFER_UNITS:
        family = next(k for k, names in FAMILIES.items() if name in names)
        if name not in local:
            statistics[name] = dict(result["availability"][family], unit=TRANSFER_UNITS[name])
            continue
        try:
            statistics[name] = signed_rate_statistics(local[name], volume_weights=weights)
        except ValueError as exc:
            statistics[name] = dict(status="unavailable", reason=str(exc), unit=TRANSFER_UNITS[name])
    # Global summation by parts: not a pointwise product rule or energy balance.
    names = ("pressure_dilatation_favre", "pressure_dilatation_resolved", "lambda")
    closure = None
    if all(statistics[k]["status"] == "ok" for k in names):
        f, r, lam = (statistics[k]["mean_rate_W_m3"]["net"] for k in names)
        error = (f-r)+lam
        if np.isfinite(error):
            closure = error
    report = dict(protocol=_PROTOCOL, filtered_favre=base["report"],
                  derivative="centered_periodic_order2", field_units={**base["report"]["field_units"], **TRANSFER_UNITS},
                  sign_conventions=dict(inter_scale="positive_forward_transfer", pressure="positive_kinetic_energy_source"),
                  availability=result["availability"], statistics=statistics,
                  periodic_pressure_work_mean_closure_error_W_m3=closure)
    return dict(report=report, fields={**moments, **local})
