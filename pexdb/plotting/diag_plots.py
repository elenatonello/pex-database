"""Diagnostic-specific plots built on plot_types.py.

All functions take a list of shotdb.Shot and return (fig, axes). Typical use:

    from pexdb import shotdb
    from pexdb.plotting import diag_plots as dp
    shots = shotdb.load("shots/")
    dp.profiles_ne_te_ti(shots, times=(0.8, 1.0, 1.2))
    dp.lp_target_profiles(shots, times=(0.8, 1.0, 1.2), target="outer")
    dp.mantis_maps(shots, times=(0.8, 1.0, 1.2))
    dp.upstream_vs_time(shots)
    dp.upstream_vs_pressure(shots)
    dp.plot_geometry(shots)
    dp.power_summary(shots)
    dp.vs_density(shots)
    dp.power_balance_vs_density(shots)
    dp.vir_vs_hir(shots)
    dp.ir_qperp_profiles(shots, times=(0.8, 1.0, 1.2))                      # phase="time" | "elm" | "inter_elm"
    dp.dss_profiles(shots, lines=("CII_6582", "Ti"), x="z")
    dp.dss_chords(shots, chords=(5, 15, 25), lines=("CII_6582", "Ti"), x="nesep")
"""
import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from pexdb.plotting import plot_types as pt
from pexdb.shotdb import Unavailable, dss_root


# ---------------------------------------------------------------------------
# Thomson scattering + CXRS profiles
# ---------------------------------------------------------------------------
def profiles_ne_te_ti(shots, times=(0.8, 1.0, 1.2), x="rho", quantities=("ne", "te", "ti"),
                      xrange=None, color_by="auto", **kw):
    """ne, Te (Thomson) and Ti (CXRS) profiles, one column per time.

    x = 'rho' (TS and CXRS) or 'dsep' (distance to the separatrix at the
    midplane in mm, TS only: the Ti row is then dropped).
    quantities: any of 'ne', 'te', 'ti' (rows, in that order).
    xrange: (min, max) in the units of x (None = open end) keeps only points
    inside, e.g. x='dsep', xrange=(-7, None) for dsep >= -7 mm."""
    xs = 1 if x == "rho" else 1e3

    def inside(xv, yv):
        if xrange is None:
            return yv
        m = np.ones(xv.shape, bool)
        if xrange[0] is not None:
            m &= xv >= xrange[0]
        if xrange[1] is not None:
            m &= xv <= xrange[1]
        return np.where(m, yv, np.nan)

    def ts(y, err):
        xp = "thomson_scattering/rho" if x == "rho" else \
             "thomson_scattering/distance_separatrix_midplane"

        def g(s):
            xv = s[xp] * xs
            return xv, inside(xv, s[y]), inside(xv, s[err])
        return g

    def cx(s):
        xv = s["charge_exchange/rho"].T
        return xv, inside(xv, s["charge_exchange/t_i/data"].T), \
               inside(xv, s["charge_exchange/t_i/error"].T)

    avail = {"ne": {"label": r"$n_e$ [$10^{19}$ m$^{-3}$]",
                    "get": ts("thomson_scattering/n_e/data", "thomson_scattering/n_e/error"), "scale": 1e-19},
             "te": {"label": r"$T_e$ [eV]",
                    "get": ts("thomson_scattering/t_e/data", "thomson_scattering/t_e/error")}}
    if x == "rho":
        avail["ti"] = {"label": r"$T_i$ [eV]", "get": cx}
    rows = [avail[q] for q in quantities if q in avail]
    xlabel = r"$\rho$" if x == "rho" else r"$R-R_{sep}$ midplane [mm]"
    return pt.profile_grid(shots, rows, times, xlabel, color_by=color_by, **kw)


# ---------------------------------------------------------------------------
# Langmuir probes at the targets
# ---------------------------------------------------------------------------
def despike(y, factor=3.0, floor=15.0, half=2):
    """NaN out spikes in y (probe, t): a point is a spike if it exceeds both
    `floor` and `factor` x the median of its neighbours (+-`half` probes in
    probe order, same time). Only those points are removed; the rest of the
    profile is untouched."""
    y = y.copy()
    n = y.shape[0]
    pad = np.full((half, y.shape[1]), np.nan)
    ext = np.concatenate([pad, y, pad])
    neigh = np.stack([ext[half + k: half + k + n] for k in range(-half, half + 1) if k != 0])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # all-NaN neighbourhoods
        med = np.nanmedian(neigh, axis=0)
    spike = (y > floor) & (y > factor * np.where(np.isnan(med), 0, med))
    y[spike] = np.nan
    return y


LP_QUANTITIES = {
    "t_e": (r"$T_e$ [eV]", 1),
    "n_e": (r"$n_e$ [$10^{18}$ m$^{-3}$]", 1e-18),
    "j_i_saturation": (r"$j_{sat}$ [kA m$^{-2}$]", 1e-3),
    "v_floating": (r"$V_{fl}$ [V]", 1),
}


def lp_target_profiles(shots, times=(0.8, 1.0, 1.2), target="outer",
                       quantities=("t_e", "n_e", "j_i_saturation"), x="rho",
                       spike_factor=3.0, spike_floor=15.0, te_range=(0, None), low_ne=1e17,
                       low_ne_factor=0.1, color_by="auto", **kw):
    """Langmuir-probe profiles on the 'inner' or 'outer' target (or 'embedded'
    = all probes), against distance to the separatrix (x='dsep', mm) or rho.

    Quality control (applied to the plot only; the database keeps the raw data):
      t_e is multiplied by `low_ne_factor` (0.1) where n_e < `low_ne` [m^-3]
      (1e17; Te is unreliable there); low_ne=None disables it.
      t_e spikes are then removed point by point (see despike): a point is dropped if
      it is above `spike_floor` [eV] AND above `spike_factor` x the median of
      the neighbouring probes. spike_factor=None disables the filter.
      te_range (min, max) [eV]: t_e outside this range is masked; None = open end.
      t_e, n_e, j_i_saturation <= 0 are always masked.
    The y range is set from the 0-99.5 percentiles of the plotted data."""
    grp = "embedded" if target == "all" else f"{target}_target"
    base = f"langmuir_probes/{grp}/"
    xp = "distance_separatrix_midplane" if x == "dsep" else "rho"
    xs, xlabel = (1e3, r"$R-R_{sep}$ midplane [mm]") if x == "dsep" else (1, r"$\rho$")

    def getter(q):
        def g(s):
            y = s[base + q].copy()                          # (probe, t)
            if q in ("t_e", "n_e", "j_i_saturation"):
                y[y <= 0] = np.nan
            if q == "t_e":
                if low_ne is not None:
                    ne = s[base + "n_e"]
                    y[(ne < low_ne) & (y > 0)] *= low_ne_factor
                if spike_factor is not None:
                    y = despike(y, spike_factor, spike_floor)
                if te_range[0] is not None:
                    y[y < te_range[0]] = np.nan
                if te_range[1] is not None:
                    y[y > te_range[1]] = np.nan
            return s[base + xp].T * xs, y.T, None, s["langmuir_probes/time"]
        return g

    rows = []
    for q in quantities:
        label, scale = LP_QUANTITIES[q]
        row = {"label": label, "scale": scale, "get": getter(q)}
        vals = []
        for s in shots:
            try:
                vals.append(np.ravel(row["get"](s)[1]) * scale)
            except Unavailable:
                pass
        if vals:
            v = np.concatenate(vals)
            v = v[np.isfinite(v)]
            if v.size:
                row["ylim"] = (min(0, np.percentile(v, 1)), 1.1 * np.percentile(v, 99.5))
        rows.append(row)
    fig, axes = pt.profile_grid(shots, rows, times, xlabel, color_by=color_by, **kw)
    cuts = (f"Te spikes removed (>{spike_floor:g} eV and >{spike_factor:g}x neighbours)"
            if spike_factor is not None else "")
    fig.suptitle(f"Langmuir probes, {target} target   {cuts}", fontsize=10)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# MANTIS maps
# ---------------------------------------------------------------------------
def mantis_maps(shots, times=(0.8, 1.0, 1.2), camera="camera_1", line="CIII", vmax=None, log=False, **kw):
    """Reconstructed emissivity maps, one row per shot, with the LCFS and wall."""
    base = f"camera_visible/{camera}/"
    ln = base + f"spectral_line/{line}/"

    def getter(s):
        return {"r_values": s[base + "grid/r_values"], "z_values": s[base + "grid/z_values"],
                "values": s[ln + "emissivity"]}
    return pt.map_grid(shots, getter, times, label=f"{camera} {line} emissivity", vmax=vmax, log=log, **kw)


# ---------------------------------------------------------------------------
# Upstream (separatrix) Thomson values
# ---------------------------------------------------------------------------
def upstream_vs_time(shots, color_by="auto", t_range=(0.6, 1.6), err_style="bar",
                     capsize=pt.CAPSIZE):
    """Upstream ne_u and Te_u against time (with errors) for all shots."""
    items = [("thomson_scattering/separatrix_data/n_e/data", r"$n_{e,u}$ [$10^{19}$ m$^{-3}$]", 1e-19,
              "thomson_scattering/separatrix_data/n_e/error"),
             ("thomson_scattering/separatrix_data/t_e/data", r"$T_{e,u}$ [eV]", 1, "thomson_scattering/separatrix_data/t_e/error")]
    return pt.time_traces(shots, items, t_range=t_range, color_by=color_by, err_style=err_style,
                          capsize=capsize)


def upstream_vs_pressure(shots, pressure="barometry/baratron_gauges/divertor/pressure",
                         xlabel="divertor pressure (baratron)", color_by="auto",
                         t_range=(0.6, 1.6), err_style="bar", capsize=pt.CAPSIZE):
    """ne_u and Te_u against the divertor baratron pressure (scatter, markers only)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (q, dq, lab, sc) in zip(axes, [
            ("separatrix_data/n_e/data", "separatrix_data/n_e/error", r"$n_{e,u}$ [$10^{19}$ m$^{-3}$]", 1e-19),
            ("separatrix_data/t_e/data", "separatrix_data/t_e/error", r"$T_{e,u}$ [eV]", 1)]):
        pt.xy_plot(shots, lambda s: s[pressure],
                   lambda s, q=q, sc=sc: s["thomson_scattering/" + q] * sc,
                   xlabel, lab, yerr_get=lambda s, d=dq, sc=sc: s["thomson_scattering/" + d] * sc,
                   t_range=t_range, color_by=color_by, ax=ax, err_style=err_style, capsize=capsize)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# Geometry check
# ---------------------------------------------------------------------------
GEOMETRY_LAYERS = ("fir", "bolo", "gauges", "lp", "ts", "cxrs")


def plot_geometry(shots, layers=GEOMETRY_LAYERS, with_equilibrium=True, t=1.0):
    """Poloidal cross-section per shot: wall (vessel patch + tiles), LCFS at time t and
    the geometry of the diagnostics in `layers` (subset of GEOMETRY_LAYERS):
      fir     interferometer chords (dotted red = bad channel)
      bolo    bolometer lines of sight, detector (squares) and aperture (dots)
      gauges  ports of the pressure gauges / barometer (filled patches)
      lp      Langmuir probes   ts  Thomson points   cxrs  CXRS measurement points
    """
    fig, axes = plt.subplots(1, len(shots), squeeze=False, figsize=(4.4 * len(shots) + 0.5, 7))
    for ax, s in zip(axes[0], shots):
        ax.set_aspect("equal")
        pt.draw_wall(ax, s)
        if with_equilibrium and s.has("equilibrium/boundary/r_lcfs"):
            k = s.frame(t)
            ax.plot(s["equilibrium/boundary/r_lcfs"][:, k], s["equilibrium/boundary/z_lcfs"][:, k], color="0.3", lw=1.4)
        legend = []

        def lines(name, r0, z0, r1, z1, color, ls="-", lw=0.7):
            for a_, b_, c_, d_ in zip(r0, z0, r1, z1):
                ax.plot([a_, c_], [b_, d_], color=color, ls=ls, lw=lw)
            legend.append(plt.Line2D([], [], color=color, lw=1.2, label=name))

        def points(name, r, z, color, marker, ms=18):
            ax.scatter(r, z, s=ms, c=color, marker=marker, zorder=4)
            legend.append(plt.Line2D([], [], color=color, marker=marker, ls="none", label=name))

        if "fir" in layers and s.has("interferometer/line_of_sight/first_point/r"):
            p = "interferometer/line_of_sight/"
            ok = s["interferometer/validity"].astype(bool)
            for good in (True, False):
                m = ok == good
                if m.any():
                    lines("FIR" + ("" if good else " (bad ch.)"),
                          s[p + "first_point/r"][m], s[p + "first_point/z"][m],
                          s[p + "second_point/r"][m], s[p + "second_point/z"][m],
                          "tab:orange" if good else "tab:red", "-" if good else ":", 0.9)
        if "bolo" in layers and s.has("bolometer/line_of_sight/first_point/r"):
            p = "bolometer/"
            has = ~np.isnan(s[p + "brightness"]).all(axis=0)         # channels with data in this shot
            for good in (True, False):
                m = has == good
                if m.any():
                    lines("bolometer LOS" + ("" if good else " (no data)"),
                          s[p + "line_of_sight/first_point/r"][m], s[p + "line_of_sight/first_point/z"][m],
                          s[p + "line_of_sight/second_point/r"][m], s[p + "line_of_sight/second_point/z"][m],
                          "tab:green" if good else "0.7", "-" if good else ":", 0.5)
            points("bolo detector", s[p + "detector/r"], s[p + "detector/z"], "tab:green", "s", 10)
            points("bolo aperture", s[p + "aperture/r"], s[p + "aperture/z"], "darkgreen", ".", 10)
        if "gauges" in layers:
            # each geometry entry is the outline of the port the gauge is connected to
            for grp, col in (("baratron_gauges", "tab:purple"), ("pressure_gauges", "tab:brown")):
                base = f"barometry/{grp}/"
                found = False
                for nm in ("main_chamber_lfs", "roof_lfs", "floor_lfs", "divertor", "turbo_pump"):
                    if s.has(base + nm + "/position/r"):
                        xy = np.column_stack([s[base + nm + "/position/r"], s[base + nm + "/position/z"]])
                        ax.add_patch(plt.Polygon(xy, closed=True, fc=col, ec=col, alpha=0.55,
                                                 lw=0.8, zorder=4))
                        ax.annotate(nm, xy.mean(axis=0), fontsize=6, color=col,
                                    xytext=(5, 5), textcoords="offset points")
                        found = True
                if found:
                    legend.append(plt.Rectangle((0, 0), 1, 1, fc=col, alpha=0.55,
                                                label=f"{grp} ports"))
        lp = [f"langmuir_probes/{g}/position/" for g in ("embedded", "inner_target", "outer_target")]
        lp = [q for q in lp if s.has(q + "r")]
        if "lp" in layers and lp:
            points("LP", np.concatenate([s[q + "r"] for q in lp]), np.concatenate([s[q + "z"] for q in lp]),
                   "tab:blue", "o", 8)
        if "ts" in layers and s.has("thomson_scattering/r"):
            points("TS", s["thomson_scattering/r"], s["thomson_scattering/z"], "tab:pink", "|", 20)
        if "cxrs" in layers and s.has("charge_exchange/r"):
            points("CXRS", s["charge_exchange/r"], s["charge_exchange/z"], "tab:olive", "x", 25)
        ax.set_title(s.label, fontsize=9)
        ax.set_xlabel("R [m]")
        ax.set_ylabel("Z [m]")
        ax.grid(alpha=0.3)
        if legend:
            ax.legend(handles=legend, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
        if not s.wall():
            ax.text(0.5, 0.5, "no wall data", transform=ax.transAxes, ha="center", color="gray")
    fig.tight_layout()
    return fig, axes


def plot_wall(shots, **kw):
    """Wall (+ LCFS and FIR chords) only; see plot_geometry."""
    return plot_geometry(shots, layers=kw.pop("layers", ("fir",)), **kw)


# ---------------------------------------------------------------------------
# Geometry of all diagnostics
# ---------------------------------------------------------------------------
IR_GROUP = {"HIR": "horizontal_camera", "VIR": "vertical_camera"}   # TCV camera -> camera_ir group


def _rz(s, base):
    return s[base + "/r"], s[base + "/z"]


def _segments(s, base):
    """Line segments first_point -> second_point of a line-of-sight group."""
    r1, z1 = _rz(s, base + "/first_point")
    r2, z2 = _rz(s, base + "/second_point")
    return np.stack([np.column_stack([r1, z1]), np.column_stack([r2, z2])], axis=1)


def _valves(s):
    """(name, r, z) of the gas valves with a stored exit position."""
    out = []
    if s.has("gas_injection"):
        with h5py.File(s.path, "r") as f:
            for n, v in f["gas_injection/valve"].items():
                p = v["exit_position"] if "exit_position" in v else {}
                if "r" in p:
                    out.append((n, float(p["r"][0]), float(p["z"][0])))
    return out


def _geometry_layers(s):
    """(label, diagnostic group, draw(ax, color)) for every diagnostic with a
    geometry. draw raises Unavailable if the shot has no such data."""
    def pts(base, **st):
        return lambda ax, c: ax.plot(*_rz(s, base), ls="none", color=c, **st)[0]

    def seg(base, **st):
        return lambda ax, c: ax.add_collection(LineCollection(_segments(s, base), colors=c, **st))

    def dss_los(**st):
        """Lines of sight of the DSS systems (drawn once per distinct geometry)."""
        def draw(ax, c):
            seen, art = [], None
            for base in _dss_systems(s):
                p = base + "line_of_sight"
                if not s.has(p + "/first_point/r"):
                    continue
                seg_ = _segments(s, p)
                if any(np.array_equal(seg_, o) for o in seen):
                    continue
                seen.append(seg_)
                art = ax.add_collection(LineCollection(seg_, colors=c, **st))
            if art is None:
                raise Unavailable("no DSS line of sight")
            return art
        return draw

    def pd_los(**st):
        """Lines of sight of the photodiodes (centre of each view; channels with the same line are drawn once)."""
        def draw(ax, c):
            seen, art = [], None
            if s.diagnostics.get("spectrometer_visible", False):
                with h5py.File(s.path, "r") as f:
                    g = f["spectrometer_visible/photodiode"] if "spectrometer_visible/photodiode" in f else {}
                    systems = sorted((k for k in g if k.startswith("system_") and g[k].attrs.get("available", 1)),
                                     key=lambda k: int(k[7:]))
                for k in systems:
                    p = f"spectrometer_visible/photodiode/{k}/line_of_sight"
                    if not s.has(p + "/first_point/r"):
                        continue
                    seg_ = _segments(s, p)
                    if any(np.array_equal(seg_, o) for o in seen):
                        continue
                    seen.append(seg_)
                    art = ax.add_collection(LineCollection(seg_, colors=c, **st))
            if art is None:
                raise Unavailable("no photodiode line of sight")
            return art
        return draw

    def line(base, **st):
        return lambda ax, c: ax.plot(*_rz(s, base), color=c, **st)[0]

    def ir_camera(cam, **st):
        """IR target profile (thick line) plus, when stored: the outline of the port the
        camera looks through (closed contour, transparent fill) and the field of view, a
        shaded triangle from the detector to the two ends of the target profile, shown
        only where it is inside the vessel (clipped to the inner vessel contour; the
        detector itself is not drawn)."""
        def draw(ax, c):
            r, z = _rz(s, f"camera_ir/{IR_GROUP[cam]}")
            art = ax.plot(r, z, color=c, **st)[0]
            if s.has(f"camera_ir/{IR_GROUP[cam]}/port/outline/r"):
                pr, pz = _rz(s, f"camera_ir/{IR_GROUP[cam]}/port/outline")
                ax.add_patch(plt.Polygon(np.column_stack([pr, pz]), closed=True, fc=c, ec=c,
                                         alpha=0.5, lw=1.2))
            if s.has(f"camera_ir/{IR_GROUP[cam]}/detector/r"):
                dr, dz = (float(v[0]) for v in _rz(s, f"camera_ir/{IR_GROUP[cam]}/detector"))
                ok = np.isfinite(r) & np.isfinite(z)
                if ok.sum() >= 2:                                  # first / last valid target point
                    ends = np.array([[r[ok][0], z[ok][0]], [r[ok][-1], z[ok][-1]]])
                    # add_artist (not add_patch): the unclipped triangle, which reaches the
                    # detector outside the vessel, must not stretch the axis limits
                    fov = ax.add_artist(plt.Polygon(np.vstack([[dr, dz], ends]), closed=True, fc=c,
                                                    ec="none", alpha=0.18, zorder=0))
                    vi = s.wall().get("vessel_inner")
                    if vi is not None:                             # keep only the part inside the vessel
                        fov.set_clip_path(plt.Polygon(np.column_stack(vi), closed=True,
                                                      transform=ax.transData))
            return art
        return draw

    def pressure(grps, **st):
        """Gauge ports: closed contour (edge) filled with a transparent colour, no markers. The ports of all the
        gauge groups `grps` are drawn, each once (the turbo pump port is only in the baratron gauges)."""
        def draw(ax, c):
            ports = {}
            for grp in grps:
                if not s.has(f"barometry/{grp}"):
                    continue
                with h5py.File(s.path, "r") as f:
                    names = [k for k, v in f[f"barometry/{grp}"].items()
                             if isinstance(v, h5py.Group) and "position" in v]
                for pos in names:
                    if pos not in ports and s.has(f"barometry/{grp}/{pos}/position/r"):
                        ports[pos] = f"barometry/{grp}/{pos}/position"
            if not ports:
                raise Unavailable("no gauge port position")
            patches = []
            for pos, base in ports.items():
                r, z = _rz(s, base)
                patches.append(ax.add_patch(plt.Polygon(np.column_stack([r, z]), closed=True,
                                                        fc=c, ec=c, alpha=0.5, lw=1.2, **st)))
                up = z.mean() > 0 or pos == "main_chamber_lfs"
                ax.annotate(pos, (r.mean(), z.mean()), fontsize=7, color=c,
                            xytext=(6, 6 if up else -10), textcoords="offset points",
                            bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.5))
            return patches[0]                   # carries the legend label
        return draw

    def valves(ax, c):
        v = _valves(s)
        if not v:
            raise Unavailable("no valve exit position")
        for n, r, z in v:
            art = ax.plot(r, z, "*", ms=10, color=c)[0]
            ax.annotate(n, (r, z), fontsize=7, xytext=(4, 4), textcoords="offset points")
        return art

    def mantis(ax, c):
        b = "camera_visible/camera_1/grid/"
        r, z = s[b + "r_values"], s[b + "z_values"]
        return ax.add_patch(plt.Rectangle((np.nanmin(r), np.nanmin(z)), np.nanmax(r) - np.nanmin(r),
                                          np.nanmax(z) - np.nanmin(z), fill=False, ec=c, ls="--",
                                          lw=1))

    return [
        ("Thomson", "thomson_scattering", "tab:red", pts("thomson_scattering", marker=".", ms=4)),
        ("CXRS", "charge_exchange", "tab:orange", pts("charge_exchange", marker="x", ms=5)),
        ("FIR chords", "interferometer", "tab:green",
         seg("interferometer/line_of_sight", lw=1.2)),
        ("bolometer LOS", "bolometer", "tab:blue",
         seg("bolometer/line_of_sight", lw=0.3, alpha=0.5)),
        ("DSS LOS", "spectrometer_visible", "tab:orange", dss_los(lw=0.8)),
        ("PD LOS", "spectrometer_visible", "tab:purple", pd_los(lw=1.0)),
        # the probes are split in three groups: embedded (not on a target), inner_target, outer_target
        ("Langmuir probes", "langmuir_probes", "tab:pink",
         lambda ax, c: [pts(f"langmuir_probes/{g}/position", marker="o", ms=3, zorder=4)(ax, c)
                        for g in ("embedded", "inner_target", "outer_target")
                        if s.has(f"langmuir_probes/{g}/position/r")][0]),
        ("pressure gauge ports", "barometry", "tab:brown", pressure(("pressure_gauges", "baratron_gauges"))),
        ("IR HIR", "camera_ir", "darkcyan", ir_camera("HIR", lw=3, alpha=0.7)),
        ("IR VIR", "camera_ir", "teal", ir_camera("VIR", lw=3, alpha=0.7)),
        ("gas valve", "gas_injection", "tab:olive", valves),
        ("MANTIS FOV", "camera_visible", "tab:cyan", mantis),
    ]


def _geometry_extent(shots, margin=0.04):
    """(rmin, rmax, zmin, zmax) common to all panels: the outer vessel and the bolometer
    detectors of every shot, whatever layers are drawn, so the boxes always have the same size."""
    r, z = [], []
    for s in shots:
        w = s.wall()
        for name in ("vessel_outer", "vessel", "tiles"):
            if name in w:
                r.append(np.nanmin(w[name][0])); r.append(np.nanmax(w[name][0]))
                z.append(np.nanmin(w[name][1])); z.append(np.nanmax(w[name][1]))
                break
        if s.has("bolometer/detector/r"):
            r += [np.nanmin(s["bolometer/detector/r"]), np.nanmax(s["bolometer/detector/r"])]
            z += [np.nanmin(s["bolometer/detector/z"]), np.nanmax(s["bolometer/detector/z"])]
    if not r:
        return None
    return min(r) - margin, max(r) + margin, min(z) - margin, max(z) + margin


def plot_geometry(shots, t=1.0, with_equilibrium=True, layers=None):
    """Poloidal cross-section per shot with the position / line of sight of every
    available diagnostic (Thomson, CXRS, FIR, bolometer, Langmuir probes,
    DSS lines of sight, pressure gauge ports, IR cameras, gas valve, MANTIS field of view), the
    wall and the LCFS at time t. Diagnostics missing in a shot are listed below
    its panel. All panels share the same axis limits (vessel + bolometer extent), so the
    boxes have the same size whatever is drawn.

    layers: draw only these entries (None = all), by label: 'Thomson', 'CXRS',
    'FIR chords', 'bolometer LOS', 'DSS LOS', 'PD LOS', 'Langmuir probes',
    'pressure gauge ports', 'IR HIR', 'IR VIR', 'gas valve', 'MANTIS FOV'."""
    if layers is not None:
        known = [l[0] for l in _geometry_layers(shots[0])]
        bad = [l for l in layers if l not in known]
        if bad:
            raise ValueError(f"unknown geometry layer(s) {bad}; choose from {known}")
    extent = _geometry_extent(shots)
    fig, axes = plt.subplots(1, len(shots), squeeze=False,
                             figsize=(4.4 * len(shots) + 0.5, 8))
    for ax, s in zip(axes[0], shots):
        ax.set_aspect("equal", adjustable="box")
        pt.draw_wall(ax, s)
        missing = []
        for label, grp, color, draw in _geometry_layers(s):
            if layers is not None and label not in layers:
                continue
            try:
                if not s.diagnostics.get(grp, False):
                    raise Unavailable(grp)
                draw(ax, color).set_label(label)
            except Unavailable:
                missing.append(label)
        if with_equilibrium and s.has("equilibrium/boundary/r_lcfs"):
            k = s.frame(t)
            ax.plot(s["equilibrium/boundary/r_lcfs"][:, k], s["equilibrium/boundary/z_lcfs"][:, k], color="0.3", lw=1.4,
                    label=f"LCFS t={t:.2f}s")
        if extent:
            ax.set_xlim(extent[:2])
            ax.set_ylim(extent[2:])
        else:
            ax.autoscale_view()
        ax.set_title(s.label, fontsize=9, color=s.color())
        ax.set_xlabel("R [m]")
        ax.set_ylabel("Z [m]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.08))
        if missing:
            ax.text(0.5, -0.25, "no data: " + ", ".join(missing), transform=ax.transAxes,
                    ha="center", va="top", fontsize=7, color="gray")
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# Power balance
# ---------------------------------------------------------------------------
NBI_KEYS = ("power_nbi1", "power_nbi2", "power_dnbi")


def nbi_total(s):
    """NBI1 + NBI2 + DNBI [W], or None if the file has none of them."""
    parts = [s["heating/" + k] for k in NBI_KEYS if s.has("heating/" + k)]
    return np.nansum(parts, axis=0) if parts else None


def heating_total(s):
    """Input power ohmic + ECRH + NBI [W] (MHD term excluded)."""
    parts = [s["heating/" + k] for k in ("power_ohmic", "power_ecrh") if s.has("heating/" + k)]
    if nbi_total(s) is not None:
        parts.append(nbi_total(s))
    if not parts:
        raise Unavailable(f"shot {s.shot}: no heating data")
    return np.nansum(parts, axis=0)


def power_summary(shots, color_by="auto", t_range=(0.6, 1.6)):
    """All powers [kW] on one plot, colour = shot:
    P_in = ohmic+ECRH+NBI (filled), core radiated power (bolometer power_radiated_inside_lcfs,
    open), NBI alone (x, only if non-zero) and P_in - P_rad,core (dashed line)."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    nbi_used = False
    for s in shots:
        c = s.color(color_by)
        try:
            pin = heating_total(s) * 1e-3
        except Unavailable as ex:
            pt._warn(s, "P_in", ex)
            continue
        ax.plot(s.t, pin, color=c, marker=s.marker, ms=4, ls="none")
        nbi = nbi_total(s)
        if nbi is not None and np.nanmax(nbi) > 0:
            ax.plot(s.t, nbi * 1e-3, color=c, marker="x", ms=4, ls="none")
            nbi_used = True
        try:
            prad = s["bolometer/power_radiated_inside_lcfs"] * 1e-3
        except Unavailable as ex:
            pt._warn(s, "P_rad,core", ex)
            continue
        ax.plot(s.t, prad, color=c, marker=s.marker, ms=4, ls="none", mfc="none")
        ax.plot(s.t, pin - prad, color=c, ls="--", lw=1)
    ax.set_ylabel("power [kW]")
    ax.set_xlabel("t [s]")
    ax.set_xlim(t_range)
    ax.grid(alpha=0.3)
    quantities = [plt.Line2D([], [], color="gray", marker="o", ls="none",
                             label=r"$P_{in}$ (OH+ECRH+NBI)"),
                  plt.Line2D([], [], color="gray", marker="o", mfc="none", ls="none",
                             label=r"$P_{rad,core}$"),
                  plt.Line2D([], [], color="gray", ls="--", label=r"$P_{in}-P_{rad,core}$")]
    if nbi_used:
        quantities.insert(1, plt.Line2D([], [], color="gray", marker="x", ls="none",
                                        label=r"$P_{NBI}$"))
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)                  # headroom for the legends
    leg = ax.legend(handles=quantities, fontsize=8, frameon=False, loc="upper left", ncol=2)
    ax.add_artist(leg)
    ax.legend(handles=[plt.Line2D([], [], color=s.color(color_by), marker=s.marker, ls="none",
                                  label=s.label) for s in shots],
              fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig, ax


def power_balance_vs_density(shots, x="necore", color_by="auto", t_range=(0.6, 1.6)):
    """Total input power (ohmic+ECRH+NBI, filled), total power on the targets
    (IR HIR+VIR, open) and total radiated power (bolometer power_radiated_total, x) [kW] and
    their output sum targets + P_rad (dashed line, in time order), colour = shot, against the Thomson line-average density (x='necore') or
    time (x='t')."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for s in shots:
        c = s.color(color_by)
        try:
            xv = s.t if x == "t" else s["thomson_scattering/n_e_average_inside_lcfs"] * 1e-19
        except Unavailable as ex:
            pt._warn(s, "TS line-average density", ex)
            continue
        m = (s.t >= t_range[0]) & (s.t <= t_range[1])
        for get, kw in ((lambda: heating_total(s), dict(marker=s.marker, color=c)),
                        (lambda: s["camera_ir/horizontal_camera/total_power"] + s["camera_ir/vertical_camera/total_power"],
                         dict(marker=s.marker, facecolors="none", edgecolors=c)),
                        (lambda: s["bolometer/power_radiated_total"], dict(marker="x", color=c))):
            try:
                ax.scatter(xv[m], (get() * 1e-3)[m], s=18, **kw)
            except Unavailable as ex:
                pt._warn(s, "power", ex)
        try:                                           # output: targets + total radiation
            out = (s["camera_ir/horizontal_camera/total_power"] + s["camera_ir/vertical_camera/total_power"] + s["bolometer/power_radiated_total"]) * 1e-3
            ok = m & np.isfinite(xv) & np.isfinite(out)
            ax.plot(xv[ok], out[ok], color=c, ls="--", lw=1)
        except Unavailable as ex:
            pt._warn(s, "targets + P_rad", ex)
    ax.set_xlabel("t [s]" if x == "t" else r"$\bar n_e$ (TS) [$10^{19}$ m$^{-3}$]")
    ax.set_ylabel("power [kW]")
    ax.grid(alpha=0.3)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)                   # headroom for the legends
    leg = ax.legend(handles=[
        plt.Line2D([], [], color="gray", marker="o", ls="none", label=r"$P_{in}$ (OH+ECRH+NBI)"),
        plt.Line2D([], [], color="gray", marker="o", mfc="none", ls="none",
                   label="targets (IR HIR+VIR)"),
        plt.Line2D([], [], color="gray", marker="x", ls="none", label=r"$P_{rad}$ total (bolometer)"),
        plt.Line2D([], [], color="gray", ls="--", label=r"targets + $P_{rad}$")],
        fontsize=8, frameon=False, loc="upper left")
    ax.add_artist(leg)
    ax.legend(handles=[plt.Line2D([], [], color=s.color(color_by), marker=s.marker, ls="none",
                                  label=s.label) for s in shots],
              fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return fig, ax


def vir_vs_hir(shots, color_by="auto", t_range=(0.6, 1.6)):
    """Power on the outer target (IR VIR) against the inner target (IR HIR) [kW];
    first / last frame labelled with their time; dashed line VIR = HIR."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    pt.xy_plot(shots, lambda s: s["camera_ir/horizontal_camera/total_power"] * 1e-3,
               lambda s: s["camera_ir/vertical_camera/total_power"] * 1e-3, "inner target, IR HIR [kW]",
               "outer target, IR VIR [kW]", t_range=t_range, color_by=color_by, ax=ax)
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, "k--", lw=0.8, zorder=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig, ax


IR_QPERP_SCALE = 1e-6      # W/m^2 -> MW/m^2 (units of qperp are not stored in the database; assumed W/m^2)


def _mean_on_grid(xs, ys, dx=0.5):
    """Mean of profiles (list of x [mm], y), each interpolated on a common grid of x (the strike point moves, so
    the points of different profiles are not at the same distance to the separatrix). -> (grid, mean) or None."""
    prof = []
    for x, y in zip(xs, ys):
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 2:
            o = np.argsort(x[ok])
            prof.append((x[ok][o], y[ok][o]))
    if not prof:
        return None
    grid = np.arange(np.floor(min(p[0][0] for p in prof)), max(p[0][-1] for p in prof), dx)
    Q = np.array([np.interp(grid, px, py, left=np.nan, right=np.nan) for px, py in prof])
    n = np.sum(np.isfinite(Q), axis=0)
    good = n >= max(1, 0.5 * len(prof))                      # only where most of the profiles reach
    with np.errstate(all="ignore"):
        mean = np.nanmean(Q, axis=0)
    return grid[good], mean[good]


def ir_qperp_profiles(shots, times=(0.8, 1.0, 1.2), targets=("HIR", "VIR"), color_by="auto", phase="time",
                      elm_range=None, inter_range=None, average=True, quantity="perp",
                      max_profiles=300, **kw):
    """Heat flux from the IR cameras [MW/m^2] against the distance to the separatrix at the
    midplane [mm]: quantity = "perp" (q_perp, to the surface) or "par" (q_parallel, along the field line; stored when
    the camera analysis provides it); one row per camera (HIR = inner, VIR = outer target). Every profile that goes into the average is
    drawn (small light markers); the average (line) is drawn on top if `average`.

    phase = "time":      one column per entry of `times`: a time [s] (the 5 ms frame closest to it) or a window
                         (t0, t1): all the frames inside it, ELMs included.
    phase = "elm":       a single column with all the native profiles of the ELM window stored in
                         `camera_ir/<camera>/elm_analysis/elm` (every ELM of the stationary interval); `elm_range` =
                         (t0, t1) [s] keeps only the samples with that time since the onset (default: all).
    phase = "inter_elm": the same with `elm_analysis/inter_elm`, `inter_range` = (t0, t1) time since the last onset.
    Each profile is plotted against its own dsep; at most `max_profiles` of them are drawn (evenly spread), the
    average always uses all. They need an ELM-mode file with `elm_analysis`."""
    from pexdb.ciii_front import _native
    if phase not in ("time", "elm", "inter_elm"):
        raise ValueError(f"phase must be 'time', 'elm' or 'inter_elm', not {phase!r}")
    names = {"HIR": "inner target (HIR)", "VIR": "outer target (VIR)"}
    if quantity not in ("perp", "par"):
        raise ValueError(f"quantity must be 'perp' or 'par', not {quantity!r}")
    qname = {"perp": "power_flux_perpendicular", "par": "power_flux_parallel"}[quantity]
    qlabel = {"perp": r"$q_\perp$", "par": r"$q_\parallel$"}[quantity]
    if phase == "time":
        cols = [tuple(t) if np.ndim(t) else float(t) for t in times]
    else:
        rng = elm_range if phase == "elm" else inter_range
        cols = [tuple(rng) if rng is not None else (None, None)]

    def profiles(s, cam, col):
        """(list of x [mm], list of y [W/m^2], label) of the profiles drawn for one shot, camera and column."""
        s = _native(s)
        base = f"camera_ir/{IR_GROUP[cam]}/"
        if phase == "time":
            if not s.has(base + qname):
                raise Unavailable(f"{cam}: no {qname}")
            q = np.asarray(s[base + qname])                                           # (position, t)
            d = np.asarray(s[base + "distance_separatrix_midplane"])
            t = np.asarray(s.t_of(base + qname))
            if np.ndim(col):
                f = np.flatnonzero((t >= col[0]) & (t <= col[1]))
            elif s.covers(col, t):
                f = [int(np.argmin(abs(t - col)))]
            else:
                f = []
            if len(f) == 0:
                raise Unavailable(f"{cam}: no frame at {col}")
            return [d[:, k] * 1e3 for k in f], [q[:, k] for k in f]
        grp = base + f"elm_analysis/{phase}/"
        if not s.has(grp + qname):
            raise Unavailable(f"{cam}: no {phase} samples of {qname} (not an ELM-mode file, or built before elm_analysis)")
        ts = np.asarray(s[grp + "time_since_onset"])
        keep = np.ones(ts.size, bool)
        if col[0] is not None:
            keep &= ts >= col[0]
        if col[1] is not None:
            keep &= ts <= col[1]
        k = np.flatnonzero(keep)
        if k.size == 0:
            raise Unavailable(f"{cam}: no {phase} sample in {col}")
        y, x = np.asarray(s[grp + qname])[:, k], np.asarray(s[grp + "distance_separatrix_midplane"])[:, k]
        return list(x.T * 1e3), list(y.T)

    fig, axes = plt.subplots(len(targets), len(cols), sharex="col", sharey="row", squeeze=False,
                             figsize=(3.6 * len(cols) + 0.9 if len(cols) > 1 else 6.2, 2.5 * len(targets) + 0.7))
    for i, cam in enumerate(targets):
        top = []
        for j, col in enumerate(cols):
            ax = axes[i, j]
            for s in shots:
                try:
                    xs, ys = profiles(s, cam, col)
                except Unavailable as ex:
                    pt._warn(s, f"{cam} {col}", ex)
                    continue
                c = s.color(color_by)
                draw = np.unique(np.linspace(0, len(xs) - 1, min(len(xs), max_profiles)).astype(int))
                al = min(0.3, max(0.05, 60.0 / draw.size))
                for n in draw:
                    x, y = xs[n], ys[n]
                    ax.plot(x, y * IR_QPERP_SCALE, ls="none", marker=s.marker, ms=3, color=c, alpha=al, mew=0,
                            rasterized=True)
                top.append(np.concatenate([np.asarray(y, float) for y in ys]) * IR_QPERP_SCALE)
                if average and len(ys) > 1:
                    m = _mean_on_grid(xs, ys)
                    if m is not None:
                        ax.plot(m[0], m[1] * IR_QPERP_SCALE, "-", color="k", lw=2.8, zorder=3)       # visible on dense clouds
                        ax.plot(m[0], m[1] * IR_QPERP_SCALE, "-", color=c, lw=1.4, zorder=4)
            if i == 0:
                if phase == "time":
                    ax.set_title(f"t = {col:.2f} s" if not np.ndim(col) else f"t = {col[0]:.2f}-{col[1]:.2f} s",
                                 fontsize=10)
                else:
                    w = next((_native(s)[f"camera_ir/{IR_GROUP[cam]}/elm_analysis/{phase}/window"] for s in shots
                              if _native(s).has(f"camera_ir/{IR_GROUP[cam]}/elm_analysis/{phase}/window")), None)
                    ax.set_title(("ELM" if phase == "elm" else "inter-ELM")
                                 + (f" window ({w[0] * 1e3:g}, {w[1] * 1e3:g}) ms" if w is not None else "")
                                 + ("" if col[0] is None and col[1] is None else f", t since onset in {col}"),
                                 fontsize=10)
            ax.grid(alpha=0.3)
            ax.axhline(0, color="k", lw=0.5)
            if j == 0:
                ax.set_ylabel(names.get(cam, cam) + "\n" + qlabel + r" [MW m$^{-2}$]")
            if i == len(targets) - 1:
                ax.set_xlabel(r"$R-R_{sep}$ midplane [mm]")
        v = np.concatenate(top) if top else np.array([])
        v = v[np.isfinite(v)]
        if v.size:
            axes[i, 0].set_ylim(min(0, np.percentile(v, 1)), 1.1 * np.percentile(v, 99.5))
    pt._legend(axes[0, -1], shots, line=False)
    fig.tight_layout()
    return fig, axes


def lp_vs_ir_qperp(shot, times=(0.7, 0.8, 0.9), ir_window=0.005, targets=("inner", "outer")):
    """q_perp [MW/m^2] from the Langmuir probes (`power_flux_perpendicular` = gamma*Te*jsat*|sin(angle)|, native 10 ms
    samples, nearest sample to each time) and from the IR cameras (median and 16-84 % range over
    +-`ir_window` [s] around the same sample time, which smooths the ELMs), against distance to the
    separatrix at the midplane [mm]. One row per target, one column per time."""
    cams = {"inner": "HIR", "outer": "VIR"}
    fig, axes = plt.subplots(len(targets), len(times), sharex=True, squeeze=False,
                             figsize=(3.6 * len(times) + 0.6, 2.8 * len(targets) + 0.6))
    tl = shot["langmuir_probes/time"]
    for i, tg in enumerate(targets):
        base, cam = f"langmuir_probes/{tg}_target/", f"camera_ir/{IR_GROUP[cams[tg]]}/"
        P = shot[base + "power_flux_perpendicular"] * IR_QPERP_SCALE
        xl = shot[base + "distance_separatrix_midplane"] * 1e3
        Q, xi, ti = shot[cam + "power_flux_perpendicular"] * IR_QPERP_SCALE, shot[cam + "distance_separatrix_midplane"] * 1e3, shot.t_of(cam + "power_flux_perpendicular")
        for j, t in enumerate(times):
            ax = axes[i, j]
            k = int(np.argmin(abs(tl - t)))
            tk = tl[k]
            sel = abs(ti - tk) <= max(ir_window, 0.5 * np.median(np.diff(ti)))   # at least the nearest frame
            lo, med, hi = np.nanpercentile(Q[:, sel], [16, 50, 84], axis=1)
            x = np.nanmedian(xi[:, sel], axis=1)
            o = np.argsort(x)
            ax.fill_between(x[o], lo[o], hi[o], color="C0", alpha=0.25, lw=0)
            ax.plot(x[o], med[o], "-", color="C0", lw=1.2, label="IR (median, 16-84 %)")
            ax.plot(xl[:, k], P[:, k], "s", color="C3", ms=3.5, label=r"LP ($P_\perp$)")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{cams[tg]} {tg}   t = {tk:.2f} s", fontsize=9)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(r"$q_\perp$ [MW m$^{-2}$]")
            if i == len(targets) - 1:
                ax.set_xlabel(r"$R-R_{sep}$ midplane [mm]")
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle(f"#{shot.shot}  LP vs IR $q_\\perp$", fontsize=10)
    fig.tight_layout()
    return fig, axes


def ir_qperp_interelm(shots, times=(0.7, 0.8, 0.9), window=0.015, excl=(0.001, 0.003),
                      targets=("HIR", "VIR"), compare_all=True):
    """Inter-ELM q_perp [MW/m^2] profiles from the IR cameras vs distance to the separatrix at the
    midplane [mm]; rows = target, columns = time, shots overlaid.
    Frames within [t_elm - excl[0], t_elm + excl[1]] of any ELM (`shot.elm_times`) are removed; the
    profile is the median (line) and 16-84 % range (band) of the remaining frames within
    +-`window` [s] of each time. compare_all: dashed line = median of all frames in the window
    (ELMs included). The IR ELM spike lasts ~1 ms and peaks ~1 ms after the stored ELM time."""
    names = {"HIR": "inner target (HIR)", "VIR": "outer target (VIR)"}
    fig, axes = plt.subplots(len(targets), len(times), sharex=True, squeeze=False,
                             figsize=(3.6 * len(times) + 0.6, 2.8 * len(targets) + 0.6))
    for i, cam in enumerate(targets):
        for sh_i, s in enumerate(shots):
            q = s[f"camera_ir/{IR_GROUP[cam]}/power_flux_perpendicular"] * IR_QPERP_SCALE
            x = s[f"camera_ir/{IR_GROUP[cam]}/distance_separatrix_midplane"] * 1e3
            t = s.t_of(f"camera_ir/{IR_GROUP[cam]}/power_flux_perpendicular")
            te = np.asarray(s.elm_times, float)
            dt = t[:, None] - te[None, :]                                   # time since each ELM
            elm = (((dt >= -excl[0]) & (dt <= excl[1])).any(axis=1)) if te.size else np.zeros(t.size, bool)
            for j, t0 in enumerate(times):
                ax = axes[i, j]
                w = abs(t - t0) <= window
                keep = w & ~elm
                if keep.sum() == 0:
                    continue
                xm = np.nanmedian(x[:, keep], axis=1)
                o = np.argsort(xm)
                lo, med, hi = np.nanpercentile(q[:, keep], [16, 50, 84], axis=1)
                c = f"C{sh_i}"
                ax.fill_between(xm[o], lo[o], hi[o], color=c, alpha=0.2, lw=0)
                ax.plot(xm[o], med[o], "-", color=c, lw=1.3, label=f"#{s.shot} inter-ELM")
                if compare_all:
                    ax.plot(xm[o], np.nanmedian(q[:, w], axis=1)[o], "--", color=c, lw=0.8, alpha=0.7,
                            label=f"#{s.shot} all frames")
                ax.set_title(f"{cam}   t = {t0:.2f} s", fontsize=9)
        for j in range(len(times)):
            ax = axes[i, j]
            ax.axhline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(names.get(cam, cam) + "\n" + r"$q_\perp$ [MW m$^{-2}$]")
            if i == len(targets) - 1:
                ax.set_xlabel(r"$R-R_{sep}$ midplane [mm]")
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle(f"IR inter-ELM $q_\\perp$  (ELM masked -{excl[0]*1e3:g}/+{excl[1]*1e3:g} ms, "
                 f"median of $\\pm${window*1e3:g} ms)", fontsize=10)
    fig.tight_layout()
    return fig, axes


def ir_power_proxy(s, cam="VIR"):
    """(t, P): integral of the IR q_perp [MW/m^2] over the midplane-mapped distance [mm] in each frame
    (not a real power: no R weighting / flux expansion). Used to detect the ELMs on the target.
    Files with the fast IR power (`camera_ir/<camera>/fast/total_power`, 0.2 ms) return that instead (in W)."""
    fast = f"camera_ir/{IR_GROUP[cam]}/fast/total_power"
    if s.has(fast):
        return s.time_of(fast), np.asarray(s[fast], float)
    q = s[f"camera_ir/{IR_GROUP[cam]}/power_flux_perpendicular"] * IR_QPERP_SCALE
    x = s[f"camera_ir/{IR_GROUP[cam]}/distance_separatrix_midplane"] * 1e3
    t = s.t_of(f"camera_ir/{IR_GROUP[cam]}/power_flux_perpendicular")
    P = np.full(t.size, np.nan)
    for n in range(t.size):
        ok = np.isfinite(q[:, n]) & np.isfinite(x[:, n])
        if ok.sum() > 2:
            o = np.argsort(x[ok, n])
            P[n] = np.trapz(q[ok, n][o], x[ok, n][o])
    return t, P


def ir_elm_peaks(s, cam="VIR", factor=5.0, min_gap=0.003):
    """ELM times [s] detected on the target itself: local maxima of the IR power proxy above `factor` x
    its running median (baseline), at least `min_gap` [s] apart. The `elm_times` stored in the file
    come from several diagnostics and include detections that do not show on the IR."""
    from scipy.signal import find_peaks
    from scipy.ndimage import median_filter
    t, P = ir_power_proxy(s, cam)
    P0 = np.nan_to_num(P)
    base = median_filter(P0, size=max(3, int(0.03 / np.median(np.diff(t)))), mode="nearest")
    pk, _ = find_peaks(P0, height=factor * np.maximum(base, 1.0),
                       distance=max(1, int(min_gap / np.median(np.diff(t)))))
    return t[pk]


def ir_qperp_interelm_average(shots, t_range=(0.9, 1.0), cam="VIR", excl=(0.0005, 0.003),
                              elm_window=(0.0003, 0.0007), dx=0.5, compare_all=True, elm_cam="VIR", ax=None):
    """Statistical inter-ELM average of the IR q_perp profile [MW/m^2] of one camera over `t_range`.
    ELMs are detected on the IR power of camera `elm_cam` (ir_elm_peaks). Frames within [t_peak - excl[0],
    t_peak + excl[1]] are dropped; each remaining frame is interpolated on a common grid of the
    distance to the separatrix at the midplane (step `dx` [mm]; the strike point moves with the
    equilibrium), then the mean (line), standard deviation (light band) and standard error (dark band)
    over frames are drawn. Dashed: mean over the ELM peak frames (t_peak -elm_window[0] ..
    +elm_window[1]); dotted (compare_all): mean over all frames.
    ELM-mode files built with the ELM layers have the profiles on the 5 ms grid and the flag
    `camera_ir/<camera>/elm_affected` (an ELM overlaps the frame): inter-ELM = frames without the flag
    (`excl`, `elm_window`, `elm_cam` are not used). The dashed line is the ELM-synchronised profile
    (`elm_average`) in the bin 0-0.5 ms after the onset; if no 5 ms frame is free of ELMs (ELM period below about
    10 ms) the solid line is the bin about 1 ms before the ELM onset instead. Both are plotted at the mean position of
    each point over `t_range`. Older files: the 0.1 ms frames, as before."""
    from pexdb.ciii_front import _native
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.4))
    else:
        fig = ax.figure
    for k, s in enumerate(shots):
        s = _native(s)
        base = f"camera_ir/{IR_GROUP[cam]}/"
        q = s[base + "power_flux_perpendicular"] * IR_QPERP_SCALE
        x = s[base + "distance_separatrix_midplane"] * 1e3
        t = s.t_of(base + "power_flux_perpendicular")
        flagged = s.has(base + "elm_affected")
        if flagged:                            # 5 ms frames flagged by the builder
            pkf = np.asarray(s[base + "elm_affected"]).astype(bool)
            elm = pkf
            te = np.asarray(s["elm/time_onset"]) if s.has("elm/time_onset") else s.elm_times
        else:
            te = ir_elm_peaks(s, elm_cam)      # ELMs detected on `elm_cam` (VIR: cleaner than HIR)
            dt = t[:, None] - te[None, :]
            elm = ((dt >= -excl[0]) & (dt <= excl[1])).any(axis=1)
            pkf = ((dt >= -elm_window[0]) & (dt <= elm_window[1])).any(axis=1)
        win = (t >= t_range[0]) & (t <= t_range[1])
        grid = np.arange(np.floor(np.nanmin(x[:, win])), np.nanmax(x[:, win]), dx)

        def on_grid(frames):
            out = np.full((frames.size, grid.size), np.nan)
            for n, f in enumerate(frames):
                ok = np.isfinite(x[:, f]) & np.isfinite(q[:, f])
                o = np.argsort(x[ok, f])
                if ok.sum() > 2:
                    out[n] = np.interp(grid, x[ok, f][o], q[ok, f][o], left=np.nan, right=np.nan)
            return out

        keep = np.flatnonzero(win & ~elm)
        c = f"C{k}"
        nel = int(np.sum((te >= t_range[0]) & (te <= t_range[1])))
        avg = base + "elm_average/"
        ea = flagged and s.has(avg + "all/power_flux_perpendicular/mean")
        if ea:                                   # ELM-synchronised profiles, drawn at the mean position of each point
            tau = s[avg + "time_since_elm"]
            prof = s[avg + "all/power_flux_perpendicular/mean"] * IR_QPERP_SCALE          # (position, bin)
            n_elm = s[avg + "all/n_elm"]
            xe = np.nanmean(x[:, win], axis=1)
            o = np.argsort(xe)
        if keep.size >= 3:
            Q = on_grid(keep)
            n = np.sum(np.isfinite(Q), axis=0)
            mean, std = np.nanmean(Q, axis=0), np.nanstd(Q, axis=0)
            sem = std / np.sqrt(np.maximum(n, 1))
            good = n >= min(10, keep.size)
            ax.fill_between(grid[good], (mean - std)[good], (mean + std)[good], color=c, alpha=0.15, lw=0)
            ax.fill_between(grid[good], (mean - sem)[good], (mean + sem)[good], color=c, alpha=0.35, lw=0)
            ax.plot(grid[good], mean[good], "-", color=c, lw=1.5,
                    label=f"#{s.shot} inter-ELM ({keep.size}/{int(win.sum())} frames, {nel} ELMs)")
        else:                                    # every 5 ms frame has an ELM in it (flag: -0.5 .. +4 ms around an onset)
            good = np.ones(grid.size, bool)
            if ea:
                ib = int(np.argmin(np.abs(tau + 1e-3)))
                ax.plot(xe[o], prof[o, ib], "-", color=c, lw=1.5,
                        label=f"#{s.shot} before the ELM ({tau[ib] * 1e3:.1f} ms, {int(n_elm[ib])} ELMs; "
                              f"no ELM-free 5 ms frame)")
        if ea:
            ib = int(np.argmin(np.abs(tau - 0.25e-3)))
            ax.plot(xe[o], prof[o, ib], "--", color=c, lw=1.0,
                    label=f"#{s.shot} ELM {tau[ib] * 1e3:.2f} ms after onset ({int(n_elm[ib])} ELMs)")
        else:
            Qe = on_grid(np.flatnonzero(win & pkf))
            ax.plot(grid[good], np.nanmean(Qe, axis=0)[good], "--", color=c, lw=1.0,
                    label=f"#{s.shot} " + ("ELM-affected" if flagged else "ELM peak") + f" ({Qe.shape[0]} frames)")
        if compare_all:
            ax.plot(grid[good], np.nanmean(on_grid(np.flatnonzero(win)), axis=0)[good], ":", color=c,
                    lw=1.0, label=f"#{s.shot} all frames")
    ax.axhline(0, color="k", lw=0.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel(r"$R-R_{sep}$ midplane [mm]")
    ax.set_ylabel(r"$q_\perp$ [MW m$^{-2}$]")
    ax.set_title(f"{cam} inter-ELM mean, {t_range[0]}-{t_range[1]} s  (" + (
        "ELM flags of the database; " if flagged else f"ELMs from IR power, masked -{excl[0]*1e3:g}/+{excl[1]*1e3:g} ms; ")
        + "band $\\pm1\\sigma$, dark s.e.m.)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig, ax

def lp_jsat_interelm_average(shot, t_range=(0.9, 1.0), targets=("outer", "inner"), elm_cam="VIR",
                             excl=(0.0005, 0.004), elm_window=(0.0003, 0.0007), dx=1.0, perp=True, axes=None):
    """Statistical inter-ELM average of the Langmuir-probe ion saturation current density [kA/m^2]
    against the distance to the separatrix at the midplane [mm], one panel per target.
    Uses the fast probe data (`langmuir_probes/<target>_target/fast/j_i_{saturation,parallel}`, 0.1 ms grid).
    The probe positions (10 ms samples) are interpolated in time on the fast grid. ELMs are the IR power peaks
    (ir_elm_peaks, camera `elm_cam`); frames within [t_peak - excl[0], t_peak + excl[1]] are dropped
    (the Jsat tail after an ELM is longer than the IR one). Each frame is interpolated on a common grid
    (step `dx` [mm]); lines = mean over inter-ELM frames, light band +-1 sigma, dark band s.e.m.;
    dashed = mean over the ELM peak frames (t_peak -elm_window[0] .. +elm_window[1]); dotted = all frames.
    perp=True: j_i_saturation, the current density projected on the target (j_i_parallel x |sin(b_field_angle)|,
    as in power_flux_perpendicular). perp=False: j_i_parallel, along B.
    Files with the ELM layers have no fast per-probe data. They give the 1 ms profile averaged in 5 ms frames
    (`binned_5ms`): the inter-ELM mean uses `j_i_saturation_inter_elm` (frames without an inter-ELM sample are
    left out), dotted = all samples, and the dashed line is the ELM-synchronised average (`elm_average`) in the
    bin 0-0.5 ms after the onset, placed at the mean position of each probe over `t_range` (`excl`, `elm_window`,
    `elm_cam` are not used). j_i_parallel there is j_i_saturation / |sin(angle)|."""
    from pexdb.ciii_front import _native
    shot = _native(shot)
    if axes is None:
        fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 4.2), squeeze=False)
        axes = axes[0]
    else:
        fig = axes[0].figure
    from pexdb.elm_sync import PRE as elm_sync_pre, POST as elm_sync_post
    binned = shot.has(f"langmuir_probes/{targets[0]}_target/binned_5ms/j_i_saturation_inter_elm")
    te = None if binned else ir_elm_peaks(shot, elm_cam)
    for ax, tg in zip(axes, targets):
        base = f"langmuir_probes/{tg}_target/"
        ts = shot["langmuir_probes/time"]
        ds = shot[base + "distance_separatrix_midplane"] * 1e3              # (probe, 10 ms samples)
        if binned:
            b = base + "binned_5ms/"
            t = shot[b + "time"]
            x = np.array([np.interp(t, ts, d) for d in ds])                 # (probe, 5 ms frames)
            if perp:
                sinf = np.ones_like(x)
            else:
                ang = shot[base + "b_field_angle"]
                sinf = np.abs(np.sin(np.deg2rad(np.array([np.interp(t, ts, a) for a in ang]))))
            J = shot[b + "j_i_saturation_inter_elm"] * 1e-3 / sinf          # inter-ELM mean per frame, kA/m^2
            Jall = shot[b + "j_i_saturation"] * 1e-3 / sinf
            J, Jall = np.where(J > 0, J, np.nan), np.where(Jall > 0, Jall, np.nan)
            elm = np.zeros(t.size, bool)
            pkf = np.zeros(t.size, bool)
        else:
            jname = "fast/j_i_saturation" if perp else "fast/j_i_parallel"
            J = shot[base + jname] * 1e-3                                   # (probe, t) kA/m^2
            t = shot.t_of(base + jname)
            x = np.array([np.interp(t, ts, d) for d in ds])                 # (probe, t)
            J = np.where(J > 0, J, np.nan)
            Jall = J
            dt = t[:, None] - te[None, :]
            elm = ((dt >= -excl[0]) & (dt <= excl[1])).any(axis=1)
            pkf = ((dt >= -elm_window[0]) & (dt <= elm_window[1])).any(axis=1)
        win = (t >= t_range[0]) & (t <= t_range[1])
        grid = np.arange(np.floor(np.nanmin(x[:, win])), np.nanmax(x[:, win]), dx)

        def on_grid(frames, A=None):
            A = J if A is None else A
            out = np.full((frames.size, grid.size), np.nan)
            for n, f in enumerate(frames):
                ok = np.isfinite(x[:, f]) & np.isfinite(A[:, f])
                o = np.argsort(x[ok, f])
                if ok.sum() > 2:
                    out[n] = np.interp(grid, x[ok, f][o], A[ok, f][o], left=np.nan, right=np.nan)
            return out

        keep = np.flatnonzero(win & ~elm)
        Q = on_grid(keep)
        n = np.sum(np.isfinite(Q), axis=0)
        mean, std = np.nanmean(Q, axis=0), np.nanstd(Q, axis=0)
        sem = std / np.sqrt(np.maximum(n, 1))
        good = n >= 10
        ax.fill_between(grid[good], (mean - std)[good], (mean + std)[good], color="C0", alpha=0.15, lw=0)
        ax.fill_between(grid[good], (mean - sem)[good], (mean + sem)[good], color="C0", alpha=0.35, lw=0)
        ax.plot(grid[good], mean[good], "-", color="C0", lw=1.5,
                label=f"inter-ELM ({keep.size}/{int(win.sum())} frames)")
        if binned:
            ea = shot.has(base + "elm_average/all/j_i_saturation/mean")
            if ea:                                  # ELM-synchronised profile, bin 0-0.5 ms after the onset
                tau = shot[base + "elm_average/time_since_elm"]
                ib = int(np.argmin(np.abs(tau - 0.25e-3)))
                pe = shot[base + "elm_average/all/j_i_saturation/mean"][:, ib] * 1e-3
                if not perp:
                    pe = pe / np.nanmean(sinf[:, win], axis=1)
                xe = np.nanmean(x[:, win], axis=1)
                o = np.argsort(xe)
                ax.plot(xe[o], pe[o], "--", color="C3", lw=1.0,
                        label=f"ELM {tau[ib] * 1e3:.2f} ms after onset ({int(shot[base + 'elm_average/all/n_elm'][ib])} ELMs)")
            ax.plot(grid[good], np.nanmean(on_grid(np.flatnonzero(win), Jall), axis=0)[good], ":", color="k",
                    lw=1.0, label="all frames")
        else:
            Qe = on_grid(np.flatnonzero(win & pkf))
            ax.plot(grid[good], np.nanmean(Qe, axis=0)[good], "--", color="C3", lw=1.0,
                    label=f"ELM peak ({Qe.shape[0]} frames)")
            ax.plot(grid[good], np.nanmean(on_grid(np.flatnonzero(win)), axis=0)[good], ":", color="k",
                    lw=1.0, label="all frames")
        ax.grid(alpha=0.3)
        ax.set_xlabel(r"$R-R_{sep}$ midplane [mm]")
        ax.set_title(f"{tg} target", fontsize=9)
    axes[0].set_ylabel(r"$j_{sat,\perp}$ [kA m$^{-2}$]" if perp else r"$j_{sat,\parallel}$ [kA m$^{-2}$]")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"#{shot.shot} Langmuir probes, inter-ELM $j_{{sat,{"\\perp" if perp else "\\parallel"}}}$, {t_range[0]}-{t_range[1]} s  "
                 + (f"(5 ms frames, inter-ELM samples only: outside -{elm_sync_pre*1e3:g}/+{elm_sync_post*1e3:g} ms of an ELM onset; "
                    if binned else f"(ELMs from IR power, masked -{excl[0]*1e3:g}/+{excl[1]*1e3:g} ms; ")
                 + "band $\\pm1\\sigma$, dark s.e.m.)", fontsize=9)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# DSS divertor spectroscopy
# ---------------------------------------------------------------------------
DSS_LINES = {   # name in the database -> (label, scale)
    "CII_6582": (r"C II 6582 [$10^{18}$ a.u.]", 1e-18),
    "CIII_trip": (r"C III triplet [$10^{18}$ a.u.]", 1e-18),
    "D3_2": (r"D$_\alpha$ [$10^{18}$ a.u.]", 1e-18),
    "Ti": (r"$T_i$ (CIII) [eV]", 1),
}


def _dss_systems(s):
    """Paths (spectrometer_visible/divertor_spectrometer/system_<N>/) of the DSS systems of the shot, in numeric order."""
    if not s.diagnostics.get("spectrometer_visible", False):
        raise Unavailable(f"shot {s.shot}: DSS not available")
    with h5py.File(s.path, "r") as f:
        root = dss_root(f)
        systems = sorted((k for k in f[root] if k.startswith("system_") and f[root][k].attrs.get("available", 1)),
                         key=lambda k: int(k[7:]))
    return [f"{root}/{k}/" for k in systems]


def _dss_paths(s, line):
    """(system path, data path, error path or None) of the first DSS system that holds `line`. 'Ti' is the
    ion temperature t_i of the CIII triplet; the other lines give their emissivity."""
    for base in _dss_systems(s):
        if line == "Ti":
            d = base + "spectral_line/CIII_trip/t_i/data"
            e = base + "spectral_line/CIII_trip/t_i/error"
        else:
            d, e = base + f"spectral_line/{line}/emissivity", None
        if s.has(d):
            return base, d, (e if e and s.has(e) else None)
    raise Unavailable(f"shot {s.shot}: DSS line '{line}' not available")


def dss_profiles(shots, times=(0.8, 1.0, 1.2), lines=("CII_6582", "CIII_trip", "Ti"),
                 x="channel", color_by="auto", **kw):
    """DSS divertor spectroscopy profiles along the lines of sight, one row per
    line, one column per time.

    lines: one name or several of DSS_LINES: 'CII_6582', 'CIII_trip', 'D3_2'
    (D-alpha) and 'Ti' (CIII ion temperature, with errors). Only lines that
    hold data in a shot are drawn.
    x: 'channel' (chord number, 1 at the bottom), or 'z' / 'r' (position of the
    chord along the divertor leg [m], NaN for chords without a position)."""
    lines = [lines] if isinstance(lines, str) else list(lines)
    bad = [l for l in lines if l not in DSS_LINES]
    if bad:
        raise ValueError(f"unknown DSS line(s) {bad}; choose from {list(DSS_LINES)}")
    if x not in ("channel", "z", "r"):
        raise ValueError("x must be 'channel', 'z' or 'r'")

    def getter(line):
        def g(s):
            base, dpath, epath = _dss_paths(s, line)
            y = s[dpath].T                                           # (t, channel)
            xv = np.broadcast_to(np.arange(1, y.shape[1] + 1), y.shape) if x == "channel" \
                else s[base + x].T
            e = s[epath].T if epath else None
            return xv, y, e
        return g

    rows = [{"label": DSS_LINES[l][0], "scale": DSS_LINES[l][1], "get": getter(l)} for l in lines]
    xlabel = {"channel": "DSS channel", "z": "Z of chord [m]", "r": "R of chord [m]"}[x]
    return pt.profile_grid(shots, rows, times, xlabel, color_by=color_by, **kw)


DSS_X = {   # name -> (path, scale, label)
    "t": (None, 1, "t [s]"),
    "nesep": ("thomson_scattering/separatrix_data/n_e/data", 1e-19, r"$n_{e,sep}$ (TS) [$10^{19}$ m$^{-3}$]"),
    "necore": ("thomson_scattering/n_e_average_inside_lcfs", 1e-19,
               r"$\bar n_e$ core (TS) [$10^{19}$ m$^{-3}$]"),
    "pressure": ("barometry/pressure_gauges/divertor/pressure", 1e3, "divertor pressure [mPa]"),
}


def dss_chords(shots, chords=(5, 15, 25), lines=("CII_6582",), x="t", pressure=None,
               t_range=(0.6, 1.6), color_by="auto", figsize=None):
    """DSS signal of selected chords against time or a plasma parameter.
    One row per line, one column per chord, colour = shot.

    chords: chord numbers (1-based, as the 'channel' axis of dss_profiles).
    lines: name(s) from DSS_LINES ('CII_6582', 'CIII_trip', 'D3_2', 'Ti' with errors).
    x: 't', 'nesep' (TS upstream ne_u), 'necore' (TS line-average density) or
       'pressure' (divertor pressure, path set by `pressure=`, default the APG
       divertor gauge; scaled to mPa).
    A shot / line without data is skipped with a message."""
    chords = [chords] if np.isscalar(chords) else list(chords)
    lines = [lines] if isinstance(lines, str) else list(lines)
    bad = [l for l in lines if l not in DSS_LINES]
    if bad:
        raise ValueError(f"unknown DSS line(s) {bad}; choose from {list(DSS_LINES)}")
    if x not in DSS_X:
        raise ValueError(f"x must be one of {list(DSS_X)}")
    xpath, xscale, xlabel = DSS_X[x]
    if x == "pressure" and pressure:
        xpath = pressure
    fig, axes = plt.subplots(len(lines), len(chords), sharex="col", sharey="row", squeeze=False,
                             figsize=figsize or (3.4 * len(chords) + 0.8, 2.4 * len(lines) + 0.8))
    zpos = {}
    for i, line in enumerate(lines):
        label, scale = DSS_LINES[line]
        for j, ch in enumerate(chords):
            ax = axes[i, j]
            for s in shots:
                try:
                    base, dpath, epath = _dss_paths(s, line)
                    arr = s[dpath]
                    if not 1 <= ch <= arr.shape[0]:
                        raise ValueError(f"chord {ch} outside 1..{arr.shape[0]}")
                    y = arr[ch - 1] * scale
                    e = s[epath][ch - 1] * scale if epath else None
                    xv = s.t if xpath is None else s[xpath] * xscale
                    if ch not in zpos and s.has(base + "z"):
                        zpos[ch] = np.nanmedian(s[base + "z"][ch - 1])
                except Unavailable as ex:
                    pt._warn(s, f"{line} chord {ch}", ex)
                    continue
                m = (s.t >= t_range[0]) & (s.t <= t_range[1]) & np.isfinite(xv) & np.isfinite(y)
                c = s.color(color_by)
                if e is not None:
                    ax.errorbar(xv[m], y[m], yerr=e[m], color=c, marker=s.marker, ms=4, ls="none",
                                elinewidth=0.8, capsize=pt.CAPSIZE, capthick=0.8)
                else:
                    ax.plot(xv[m], y[m], color=c, marker=s.marker, ms=4, ls="none")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(label)
    for j, ch in enumerate(chords):
        z = zpos.get(ch)
        axes[0, j].set_title(f"chord {ch}" + (f"  (Z = {z:.2f} m)" if z is not None and np.isfinite(z)
                                              else ""), fontsize=10)
        axes[-1, j].set_xlabel(xlabel)
    pt._legend(axes[0, -1], shots, line=False)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# Pressures and separatrix density against the Thomson line-average density
# ---------------------------------------------------------------------------
PRESSURES = {   # panel -> [(path, instrument, marker)]
    "divertor": [("barometry/baratron_gauges/divertor/pressure", "baratron", "o"),
                 ("barometry/pressure_gauges/divertor/pressure", "APG gauge", "s")],
}
GAS = {   # flow quantity -> (label, scale)
    "flow_rate": (r"gas flow [Pa m$^3$ s$^{-1}$]", 1),
    "flow_particles": (r"gas flow [$10^{21}$ particles s$^{-1}$]", 1e-21),
}


def gas_flow(s, key="flow_rate", valve=None):
    """Gas flow of valve `valve` (name, e.g. 'V1'), or the sum over all valves of the shot
    (None); NaN-aware. key: 'flow_rate' [Pa m^3/s] or 'flow_particles' [particles/s]."""
    if not s.diagnostics.get("gas_injection", False):
        raise Unavailable(f"shot {s.shot}: gas_injection not available")
    with h5py.File(s.path, "r") as f:
        names = list(f["gas_injection/valve"]) if "valve" in f["gas_injection"] else []
    names = [valve] if valve else names
    flows = [s[f"gas_injection/valve/{n}/{key}"] for n in names
             if s.has(f"gas_injection/valve/{n}/{key}")]
    if not flows:
        raise Unavailable(f"shot {s.shot}: no gas valve data")
    return np.nansum(flows, axis=0)


def vs_density(shots, color_by="auto", t_range=(0.6, 1.6), err_style="bar", gas="flow_rate",
               valve=None):
    """Divertor pressure (baratron = circles, APG gauge = squares), valve gas flow
    (`gas`: 'flow_rate' or 'flow_particles'; `valve`: name, default the sum of all valves)
    and upstream ne_u (with errors) against the Thomson line-average density; colour = shot."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    xlabel = r"$\bar n_e$ (TS) [$10^{19}$ m$^{-3}$]"
    gas_label, gas_scale = GAS[gas]
    panels = [(axes[0], "divertor pressure [mPa]", PRESSURES["divertor"]),
              (axes[1], gas_label, [(None, None, "o")])]
    for ax, ylabel, items in panels:
        for s in shots:
            try:
                x = s["thomson_scattering/n_e_average_inside_lcfs"] * 1e-19
            except Unavailable as ex:
                pt._warn(s, "TS line-average density", ex)
                continue
            m = (s.t >= t_range[0]) & (s.t <= t_range[1])
            for path, _, mk in items:
                try:
                    y = gas_flow(s, gas, valve) * gas_scale if path is None else s[path] * 1e3
                    ax.scatter(x[m], y[m], color=s.color(color_by),
                               marker=s.marker if path is None else mk, s=18)
                except Unavailable as ex:
                    pt._warn(s, path or "gas flow", ex)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if items[0][0] is None:
            pt._legend(ax, shots, line=False)
        else:
            ax.legend(handles=[plt.Line2D([], [], color="gray", marker=mk, ls="none", label=lab)
                               for _, lab, mk in items], fontsize=8, frameon=False,
                      loc="upper left")
    pt.xy_plot(shots, lambda s: s["thomson_scattering/n_e_average_inside_lcfs"] * 1e-19,
               lambda s: s["thomson_scattering/separatrix_data/n_e/data"] * 1e-19, xlabel,
               r"$n_{e,u}$ (separatrix, TS) [$10^{19}$ m$^{-3}$]",
               yerr_get=lambda s: s["thomson_scattering/separatrix_data/n_e/error"] * 1e-19, t_range=t_range,
               color_by=color_by, ax=axes[2], err_style=err_style, annotate=False)
    fig.tight_layout()
    return fig, axes
