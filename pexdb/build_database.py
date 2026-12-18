#!/usr/bin/env python3
"""Build a uniform-in-time HDF5 database (one file per shot) from STRUCexp .mat files.

Every time-dependent quantity of every diagnostic is resampled on the same
N_FRAMES-point time base between T_START and T_END. Each frame is the
NaN-aware average of all native samples falling in [t - WINDOW/2, t + WINDOW/2)
(WINDOW = 10 ms, i.e. +-5 ms around the frame time; the frame spacing is
25.6 ms, so windows do not touch). This is done automatically only when the
diagnostic is sampled fast enough (>= MIN_SAMPLES_PER_WINDOW samples per window);
slower diagnostics (old TS system, CXRS, DSS, MANTIS...) are linearly interpolated
instead (see resample(), interpolate()), otherwise many frames would be empty.
The method used is stored in the `time_resampling` attribute of each group.

Top-level groups are named after the IMAS IDS they correspond to (see IDS_MAP);
the original TCV name is kept in each group's `tcv_name` attribute.

Langmuir probes (10 ms sweep fits) follow the same time vector as everything else: in the 40-frame base each
frame keeps ALL the native samples of its bin, as a flat list of (sample, probe) rows on the first axis (see
bin_samples() and d_lp); in ELM mode they are interpolated on the slow grid.

Missing diagnostics: every diagnostic is a top-level HDF5 group carrying an
attribute `available` (1/0). If the source is absent, flagged unavailable,
empty, or fails to convert, the group is still written, with available=0, an
`reason` attribute, and no datasets. Check `available` before reading.

Layout: a dict leaf is an HDF5 group, an array is a dataset, a string/number
is an attribute-free scalar dataset. Time is the first axis, except where
noted in the `layout` attribute of a group or in the docs below.

Usage: python3 -m pexdb.build_database STRUCTexp.mat [out_dir] [--strict] [--mode=auto|default|elm]
         [--regime=L|H] [--t0=0.6] [--t1=1.2] [--dt-fast=2e-4] [--dt-slow=5e-3] [--elm-interval=t0,t1] [--mhd=mhd.mat]  (mat file with t_dMHD, dEMHD and optionally EMHD)
       python3 -m pexdb.build_database STRUCTexp.mat --detect      # prints ELMY=0|1 only
The time base is chosen automatically (--mode=auto, default): ELMy H-mode shots (detected from the
data, see detect_elms) get the ELM-resolved base (0.6-1.2 s; fast 0D signals - heating, valve, APG pressure
gauges, photodiodes, IR power - on a 0.2 ms grid, profiles and everything else on a 5 ms grid, see configure()),
with an `elm` group (ELM list and windows), `elm_affected` flags and `elm_analysis/{elm, inter_elm}` groups (the native
samples in the ELM / inter-ELM windows, see elm_sync.py); all others the 40-frame base.
--mode=elm / default force one; --elm is the same as --mode=elm. --regime forces the L/H label (and
the base when --mode=auto). The NBI1, NBI2 and DNBI powers are stored separately (heating/power_nbi1, power_nbi2, power_dnbi; empty traces are left out) as time traces (window average per frame) in
all regimes; in the 40-frame base the chopped DNBI is averaged over the whole frame bin instead (see frame_average).
Output: <out_dir>/shot_<shot>.h5
"""
import os
import re
import sys
import warnings
import numpy as np
import h5py
import scipy.io as sio

try:                                   # python -m pexdb.build_database
    from . import elm_sync
except ImportError:                    # python3 pexdb/build_database.py (as build_pex_database.m calls it)
    import elm_sync

# Time base. The functions below read these module globals at call time.
#   default mode: one grid for every diagnostic (L-mode: 40 frames, 0.6-1.6 s, 10 ms window)
#   ELM mode    : two nested grids on a shorter window (see configure()): a fast grid for the
#                 fast diagnostics and a coarser slow grid for the slow ones, whose samples are
#                 held on the nearest frames instead of being interpolated.
T_START, T_END, N_FRAMES = 0.6, 1.6, 40
T_FRAMES = np.linspace(T_START, T_END, N_FRAMES)
DT = T_FRAMES[1] - T_FRAMES[0]            # frame spacing
WINDOW = 0.010                            # total averaging window width [s], centred on each frame
MODE = "default"                          # "default" or "elm"
CURRENT_TIER = "fast"                     # grid in use: "fast" or "slow"
GRIDS = {}                                # tier -> (frames, window); filled by configure()
# ELM mode has three layers (see the README):
#  1. every profile / 2D quantity on the slow grid (5 ms), with flags telling which samples an ELM affected;
#  2. fast 0D / integrated signals (HEATING, VALVE, APG, PD, the IR total power, the LP target currents) on the
#     fast grid (0.2 ms; the LP target currents interpolated from 1 ms samples, see d_lp);
#  3. ELM phases (`elm_analysis/{elm, inter_elm}` groups): the native samples of a stationary interval in each window.
# The slow-grid diagnostics hold their samples when they are sampled slower than the slow frames (nearest-sample
# hold, time_sample / measured) and are averaged in each bin otherwise. WALL is static geometry (no time axis).
SLOW_DIAGNOSTICS = ("BAR", "BOLO", "FIR", "LIUQE", "TS", "CXRS", "MANTIS", "DSS", "IR")
HOLD_DIAGNOSTICS = ("TS", "CXRS", "IR", "MANTIS", "DSS")
CURRENT_HOLD = False                      # True while converting a HOLD_DIAGNOSTICS entry


def configure(mode="default", t_start=None, t_end=None, dt_fast=2e-4, dt_slow=5e-3):
    """Set the time grids. mode='default': one grid (the module defaults, or t_start/t_end with
    40 frames). mode='elm': fast grid with step dt_fast and slow grid with step dt_slow between
    t_start and t_end (defaults 0.6-1.2 s, 0.2 ms -> 3001 frames and 5 ms -> 121 frames); window =
    frame step (contiguous bins). dt_slow should be a multiple of dt_fast so the slow frames are a
    subset of the fast ones."""
    global MODE, T_START, T_END, GRIDS
    MODE = mode
    if mode == "elm":
        T_START = 0.6 if t_start is None else t_start
        T_END = 1.2 if t_end is None else t_end
        GRIDS = {}
        for tier, dt in (("fast", dt_fast), ("slow", dt_slow)):
            n = int(round((T_END - T_START) / dt)) + 1
            GRIDS[tier] = (np.linspace(T_START, T_END, n), dt)
        if abs(dt_slow / dt_fast - round(dt_slow / dt_fast)) > 1e-6:
            print(f"  WARNING: dt_slow ({dt_slow}) is not a multiple of dt_fast ({dt_fast})")
    else:
        T_START = 0.6 if t_start is None else t_start
        T_END = 1.6 if t_end is None else t_end
        GRIDS = {tier: (np.linspace(T_START, T_END, 40), 0.010) for tier in ("fast", "slow")}
    set_grid("fast")


def set_hold(flag):
    global CURRENT_HOLD
    CURRENT_HOLD = bool(flag)


class on_grid:
    """`with on_grid("slow"): ...` makes `tier` the active grid inside the block and restores the previous one."""
    def __init__(self, tier):
        self.tier = tier

    def __enter__(self):
        self.prev = CURRENT_TIER
        set_grid(self.tier)

    def __exit__(self, *exc):
        set_grid(self.prev)


def set_grid(tier):
    """Make `tier` ('fast' or 'slow') the active grid for the d_* functions."""
    global CURRENT_TIER, T_FRAMES, N_FRAMES, DT, WINDOW
    if not GRIDS:
        return
    CURRENT_TIER = tier
    T_FRAMES, WINDOW = GRIDS[tier]
    N_FRAMES = len(T_FRAMES)
    DT = T_FRAMES[1] - T_FRAMES[0]


configure("default")                      # default grid until configure() is called


class Missing(Exception):
    """Raised when a diagnostic has no usable data in the source file."""


MIN_SAMPLES_PER_WINDOW = 2     # window average only if the window holds >= this many native samples
_METHOD_LOG = []               # (method, native step) of every resampling call; see build()


_ALIGN_NOTED = set()


def align(y, t, axis=0):
    """Trim `y` (along `axis`) and `t` to their common length when they differ by a few samples
    (some traces come with one value more than time stamps, e.g. dEMHD); the extra samples at the
    end are dropped. Larger mismatches are left alone (they will raise)."""
    y, t = np.asarray(y), np.asarray(t).ravel()
    n = y.shape[axis] if y.ndim else 0
    if n != t.size and y.ndim and abs(n - t.size) <= 3 and min(n, t.size) > 0:
        k = min(n, t.size)
        if (n, t.size) not in _ALIGN_NOTED:
            _ALIGN_NOTED.add((n, t.size))
            print(f"  note: trace with {n} values but {t.size} time stamps: trimmed to {k}")
        return np.take(y, np.arange(k), axis=axis), t[:k]
    return y, t


def native_step(t):
    """Median sampling step of the time vector [s] (inf if it cannot be determined)."""
    d = np.diff(np.asarray(t, dtype=float).ravel())
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if d.size else np.inf


def held_index(t):
    """Index of the native sample nearest to each frame (-1 if farther than 2 native steps,
    i.e. across a gap in the time vector). Uses the time vector only, not the values."""
    t = np.asarray(t, dtype=float).ravel()
    n = t.size
    p = np.searchsorted(t, T_FRAMES)
    left, right = np.clip(p - 1, 0, n - 1), np.clip(p, 0, n - 1)
    dl, dr = np.abs(T_FRAMES - t[left]), np.abs(t[right] - T_FRAMES)
    j = np.where(dl <= dr, left, right)
    j[np.minimum(dl, dr) > 2 * native_step(t)] = -1
    return j


def hold(arr, t, axis):
    """Nearest-sample hold onto T_FRAMES: each frame takes the value of the native sample
    closest in time (repeating it over the frames around that sample). No interpolation,
    so values before and after an ELM are never mixed. Frames farther than 2 native steps
    from any sample are NaN. See sample_info() for the matching `time_sample` / `measured`."""
    arr = np.asarray(arr, dtype=float)
    t = np.asarray(t, dtype=float).ravel()
    if arr.size == 0 or t.size == 0:
        raise Missing("empty array")
    _METHOD_LOG.append(("nearest-sample hold", native_step(t)))
    j = held_index(t)
    a = np.moveaxis(arr, axis, 0)
    out = np.full((N_FRAMES,) + a.shape[1:], np.nan)
    ok = j >= 0
    out[ok] = a[j[ok]]
    return np.moveaxis(out, 0, axis)


def sample_info(t):
    """For slow diagnostics in ELM mode: {'time_sample', 'measured'} describing the held data.
      time_sample  time [s] of the native sample each frame holds (NaN if none)
      measured  1 on the single frame nearest to each sample, 0 on its repeats; use it so that
                statistics / error bars do not count one sample many times.
    Empty dict outside ELM mode."""
    if MODE != "elm" or not CURRENT_HOLD:
        return {}
    t = np.asarray(t, dtype=float).ravel()
    if native_step(t) / WINDOW < 0.5:                      # averaged in bins: nothing is repeated
        return {}
    j = held_index(t)
    ts = np.where(j >= 0, t[np.clip(j, 0, t.size - 1)], np.nan)
    owner = np.rint((ts - T_FRAMES[0]) / DT)                       # frame nearest to the sample
    measured = (j >= 0) & (owner == np.arange(N_FRAMES)) & (np.abs(ts - T_FRAMES) <= DT / 2 + 1e-9)
    return {"time_sample": ts, "measured": measured.astype(np.uint8)}


def resample(arr, t, axis, method="auto"):
    """Resample `arr` along `axis` (native times `t`) onto T_FRAMES.

    method='auto' (default) picks the method from the native sampling step (default mode):
      window average  if the +-WINDOW/2 window holds >= MIN_SAMPLES_PER_WINDOW samples
                      (NaN-aware mean of the samples in [t - WINDOW/2, t + WINDOW/2));
      interpolation   otherwise (slow diagnostic, e.g. TS 10-25 ms, CXRS, DSS): a
                      window would often contain no sample at all, see interpolate().
    'mean' / 'interpolate' / 'hold' force one of them; 'slow' = hold in ELM mode, interpolate
    otherwise. In ELM mode, 'auto' on the slow grid means hold."""
    arr = np.asarray(arr, dtype=float)
    t = np.asarray(t, dtype=float).ravel()
    if arr.size == 0 or t.size == 0:
        raise Missing("empty array")
    arr, t = align(arr, t, axis)
    if arr.ndim == 0 or arr.shape[axis] != t.size:
        raise ValueError(f"array {arr.shape} has {arr.shape[axis] if arr.ndim else 'no'} values along axis {axis} "
                         f"but its time vector has {t.size} stamps (a trace on another time base?)")
    step = native_step(t)
    if method == "slow":
        method = "hold" if MODE == "elm" else "interpolate"
    if method == "auto" and MODE == "elm":
        # average when the diagnostic is much faster than the bins; otherwise keep real samples:
        # nearest-sample hold for the diagnostics in HOLD_DIAGNOSTICS (never mixes samples before
        # and after an ELM), linear interpolation for the smooth ones (heating, pressure)
        ratio = step / WINDOW
        method = "mean" if ratio < 0.5 else "hold" if CURRENT_HOLD else "interpolate"
    if method == "auto":
        method = "mean" if round(WINDOW / step, 6) >= MIN_SAMPLES_PER_WINDOW else "interpolate"
    if method == "hold":
        return hold(arr, t, axis)
    if method == "interpolate":
        return interpolate(arr, t, axis)
    _METHOD_LOG.append(("window average", step))
    arr = np.moveaxis(arr, axis, 0)
    out = np.full((N_FRAMES,) + arr.shape[1:], np.nan)
    for i, tf in enumerate(T_FRAMES):
        sel = (t >= tf - WINDOW / 2) & (t < tf + WINDOW / 2)
        if sel.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
                out[i] = np.nanmean(arr[sel], axis=0)
    return np.moveaxis(out, 0, axis)


def resample_slow(arr, t, axis):
    """Slow diagnostic: nearest-sample hold in ELM mode, linear interpolation otherwise."""
    return resample(arr, t, axis, method="slow")


def interpolate(arr, t, axis):
    """Linear interpolation of `arr` along `axis` onto T_FRAMES, for slow diagnostics.

    Each 1D series is interpolated using only its valid (non-NaN) samples.
    A frame is NaN if it lies outside the valid range, or if the two valid
    samples around it are more than 2 native sampling steps apart (no
    interpolation across long gaps of missing data). A frame time that coincides
    with a valid sample takes that sample. Vectorised over all series (chunked).
    """
    arr = np.asarray(arr, dtype=float)
    t = np.asarray(t, dtype=float).ravel()
    if arr.size == 0 or t.size == 0:
        raise Missing("empty array")
    step = native_step(t)
    _METHOD_LOG.append(("interpolation", step))
    max_gap = 2 * step
    a = np.moveaxis(arr, axis, 0)
    n_t = a.shape[0]
    a2 = a.reshape(n_t, -1)
    out2 = np.full((N_FRAMES, a2.shape[1]), np.nan)
    p = np.searchsorted(t, T_FRAMES)                       # first native sample at or after each frame
    left_i, right_i = np.clip(p - 1, 0, n_t - 1), np.clip(p, 0, n_t - 1)
    has_left, has_right = (p >= 1)[:, None], (p < n_t)[:, None]
    idx = np.arange(n_t)[:, None]
    tf = T_FRAMES[:, None]
    for s0 in range(0, a2.shape[1], 2048):
        y = a2[:, s0:s0 + 2048]
        valid = ~np.isnan(y)
        last = np.maximum.accumulate(np.where(valid, idx, -1), axis=0)            # last valid index <= i
        nxt = np.minimum.accumulate(np.where(valid, idx, n_t)[::-1], axis=0)[::-1]  # next valid index >= i
        L = np.where(has_left, last[left_i], -1)           # nearest valid sample before the frame
        R = np.where(has_right, nxt[right_i], n_t)         # nearest valid sample at/after the frame
        Lc, Rc = np.clip(L, 0, n_t - 1), np.clip(R, 0, n_t - 1)
        tL, tR = t[Lc], t[Rc]
        yL, yR = np.take_along_axis(y, Lc, 0), np.take_along_axis(y, Rc, 0)
        gap = tR - tL
        with np.errstate(invalid="ignore", divide="ignore"):
            val = yL + np.where(gap > 0, (tf - tL) / gap, 0.0) * (yR - yL)
        good = (L >= 0) & (R < n_t) & (gap <= max_gap)
        exact = (R < n_t) & (tR == tf)                      # frame time = a valid sample
        out2[:, s0:s0 + 2048] = np.where(exact, yR, np.where(good, val, np.nan))
    out = out2.reshape((N_FRAMES,) + a.shape[1:])
    return np.moveaxis(out, 0, axis)


def bin_samples(t):
    """Native samples of the time vector `t` in contiguous bins, one per frame of the active grid (bounds: the midpoints
    between the frames, and T_START / T_END at the ends, so the bins tile the window and every sample is in exactly
    one). Returns the index array (K, N_FRAMES) of the samples in each bin, K = the largest count, -1 where a bin
    holds fewer samples. Nothing is averaged: the samples of each frame are all kept."""
    t = np.asarray(t, dtype=float).ravel()
    edges = np.concatenate([[T_START], 0.5 * (T_FRAMES[1:] + T_FRAMES[:-1]), [T_END]])
    bins = [np.flatnonzero((t >= edges[i]) & ((t < edges[i + 1]) if i < N_FRAMES - 1 else (t <= edges[i + 1])))
            for i in range(N_FRAMES)]
    k = max(len(b) for b in bins)
    if k == 0:
        raise Missing("no samples in the time window")
    take = np.full((k, N_FRAMES), -1, dtype=int)
    for i, b in enumerate(bins):
        take[:len(b), i] = b
    return take


def time_for(obj, n, names):
    """The time vector among obj.<names> that has exactly n samples (first match, in the order
    given); if none matches, the first one present, so that resample() reports the mismatch."""
    for k in names:
        if hasattr(obj, k) and np.size(getattr(obj, k)) == n:
            return getattr(obj, k)
    for k in names:
        if hasattr(obj, k):
            return getattr(obj, k)
    raise Missing(f"none of the time vectors {names} exists")


def rs_as(obj, mapping, t, axis):
    """Like rs() but renames: mapping = {output_name: source_field}."""
    return {out: resample(getattr(obj, src), t, axis) for out, src in mapping.items()}


def rs(obj, names, t, axis):
    """Resample several fields of a MATLAB struct that share one time axis."""
    return {n: resample(getattr(obj, n), t, axis) for n in names}


def get(obj, name):
    """Struct field, or Missing if the field/struct is absent."""
    if obj is None or not hasattr(obj, name):
        raise Missing(f"no field '{name}'")
    return getattr(obj, name)


def need_available(obj, label):
    if obj is None or getattr(obj, "available", 1) == 0:
        raise Missing(f"{label} not available")
    return obj


# --------------------------------------------------------------------------
# ELM layers. `ELM` holds the ELM list of the shot (set by setup_elm() for ELMy shots in ELM mode, else None);
# the diagnostics use it for their `elm_analysis` groups, build() for the ELM flags.
# Timing / averaging rules: elm_sync.py.
# --------------------------------------------------------------------------
ELM = None
ELM_INTERVAL = None            # (t0, t1) [s] stationary interval of the ELM averages (--elm-interval=t0,t1);
                               # default: from ELM_SETTLE after the first ELM onset to the end of the window
ELM_SETTLE = 0.05              # [s]
# integration window [s] of the slow diagnostics that hold their samples (default: the slow frame width)
ELM_WINDOWS = {"charge_exchange": 8e-3, "spectrometer_visible": 5e-3, "thomson_scattering": 0.0}
ELM_FLAG_MIN_STEP = 2e-3       # only groups sampled this slowly (or slower) get an `elm_affected` flag
HELD_ANALYSIS = {"thomson_scattering": dict(axis=0, phases=("elm", "inter_elm")),     # time on the first axis, instantaneous
                 "charge_exchange": dict(axis=-1, phases=("inter_elm",),                # (channel, t); integration window
                                         inter=(1e-3, 0.5e-3)),   # [s] shorter recovery than the global window: samples are sparse
                 # DSS: 5 ms contiguous samples; the ELM response ends 5 ms after the onset, so the time stamp is taken as the
                 # END of the integration window (no physical delay): the window is [time - w, time], centre time - w/2
                 "spectrometer_visible": dict(axis=-1, phases=("elm", "inter_elm"), stamp="end")}


def setup_elm(det):
    """Fill ELM from the detection result (ELM mode and ELMy shots only): peaks, onsets (refined on the reference
    trace), amplitudes and the stationary interval."""
    global ELM
    ELM = None
    if MODE != "elm" or not det["elmy"] or not len(det["times"]):
        return
    peaks = np.sort(np.asarray(det["times"], float))
    tr = det.get("trace")
    if tr is not None:
        onsets, amp, pkt = elm_sync.refine_onsets(tr[0], tr[1], peaks)
        peaks = np.where(np.isfinite(pkt), pkt, peaks)        # the time of the maximum of the reference trace
    else:
        onsets, amp = np.full(peaks.size, np.nan), np.full(peaks.size, np.nan)
    bad = ~np.isfinite(onsets)
    onsets[bad] = peaks[bad]                                  # no onset found: the peak (amplitude stays NaN)
    iv = ELM_INTERVAL or (max(T_START, float(onsets.min()) + ELM_SETTLE), T_END)
    in_iv = (onsets >= iv[0]) & (onsets <= iv[1])
    ELM = {"peaks": peaks, "onsets": onsets, "amplitude": amp, "in_interval": in_iv,
           "interval": (float(iv[0]), float(iv[1])), "n_refined": int((~bad).sum()),
           "reference": det.get("best") or ""}
    print(f"  ELM list: {peaks.size} ELMs ({int((~bad).sum())} onsets refined on {ELM['reference']}); stationary "
          f"interval {iv[0]:.3f}-{iv[1]:.3f} s: {int(in_iv.sum())} ELMs")
    if in_iv.sum() < 10:
        print(f"  WARNING: only {int(in_iv.sum())} ELMs in the interval for the ELM analysis")


def elm_analysis(t, arrays, units=None, window=None):
    """`elm_analysis` group of a diagnostic: every native sample (time t) of `arrays` {name: array with time on the
    last axis} that falls in the ELM phase and in the inter-ELM phase of the ELMs of the stationary interval
    (elm_sync.window_samples), without any averaging. Per phase: time, time_since_onset, [time_to_next_onset],
    elm_index (index into elm/time_onset) and the arrays restricted to those samples. None outside ELMy shots.
    window = {"elm": (t0, t1), "inter_elm": (after the previous onset, before the next onset)} [s], default
    elm_sync.ELM_WINDOW / INTER_ELM_WINDOW; the windows used are stored in the group. Only the samples inside the
    stationary interval of the ELM analysis are kept."""
    if ELM is None:
        return None
    t = np.asarray(t, float).ravel()
    arrays = {k: np.asarray(v, float) for k, v in arrays.items()}
    win = {"elm": elm_sync.ELM_WINDOW, "inter_elm": elm_sync.INTER_ELM_WINDOW, **(window or {})}
    sel = elm_sync.window_samples(t, ELM["onsets"], ELM["in_interval"], win["elm"], win["inter_elm"],
                                  t_range=ELM["interval"])
    out = {}
    for ph, r in sel.items():
        idx = r["index"]
        g = {"time": t[idx], **{k: v for k, v in r.items() if k != "index"}}
        g["elm_index"] = g["elm_index"].astype(np.int32)
        for k, v in arrays.items():
            g[k] = v[..., idx]
        g["n_elm"] = int(np.unique(r["elm_index"]).size)
        g["window"] = np.array(win[ph], float)
        g["window_description"] = (
            "[first, last] time since the ELM onset kept" if ph == "elm" else
            "[time after the previous onset the phase starts, time before the next onset it ends]")
        out[ph] = g
    out["units_note"] = "native samples of the original data, not resampled or averaged"
    for ph in ("elm", "inter_elm"):
        for nm, u in (units or {}).items():
            out[ph][nm + "_units"] = u
    return out


def window_mean(Y, t, frames, window, keep=None):
    """Mean of Y (time on the last axis, native times t) in [f - window/2, f + window/2) for each frame f, using
    only the samples with keep True; also the number of samples. NaN where a window holds none."""
    Y, t = np.asarray(Y, float), np.asarray(t, float).ravel()
    lo = np.searchsorted(t, frames - window / 2, side="left")
    hi = np.searchsorted(t, frames + window / 2, side="left")
    out = np.full(Y.shape[:-1] + (frames.size,), np.nan)
    cnt = np.zeros(frames.size, np.int32)
    for i in range(frames.size):
        seg = Y[..., lo[i]:hi[i]]
        if keep is not None:
            seg = seg[..., keep[lo[i]:hi[i]]]
        cnt[i] = seg.shape[-1]
        if seg.shape[-1]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[..., i] = np.nanmean(seg, axis=-1)
    return out, cnt


def window_max(y, t, frames, window):
    """Maximum of the 1-D signal y(t) in [f - window/2, f + window/2) for each frame f (NaN if none)."""
    y, t = np.asarray(y, float).ravel(), np.asarray(t, float).ravel()
    lo = np.searchsorted(t, frames - window / 2, side="left")
    hi = np.searchsorted(t, frames + window / 2, side="left")
    out = np.full(frames.size, np.nan)
    for i in range(frames.size):
        if hi[i] > lo[i] and np.isfinite(y[lo[i]:hi[i]]).any():
            out[i] = np.nanmax(y[lo[i]:hi[i]])
    return out


def window_peak(q, dsep, r, z, t, frames, window):
    """Peak over position of the profile q (position, t) in [f - window/2, f + window/2) for each frame f: the native
    sample with the largest peak decides. Returns {peak, dsep, r, z} (frames,): the peak value, its distance to the
    separatrix (dsep[position, t]) and its (r, z) [position r, z of that sample]; NaN where there is no valid sample."""
    q, dsep = np.asarray(q, float), np.asarray(dsep, float)
    t = np.asarray(t, float).ravel()
    r, z = np.asarray(r, float).ravel(), np.asarray(z, float).ravel()
    lo = np.searchsorted(t, frames - window / 2, side="left")
    hi = np.searchsorted(t, frames + window / 2, side="left")
    out = {k: np.full(frames.size, np.nan) for k in ("peak", "dsep", "r", "z")}
    good = np.isfinite(q).any(0)
    pk = np.full(t.size, np.nan)
    ip = np.zeros(t.size, int)
    pk[good] = np.nanmax(q[:, good], axis=0)
    ip[good] = np.nanargmax(q[:, good], axis=0)
    for n in range(frames.size):
        seg = pk[lo[n]:hi[n]]
        if seg.size and np.isfinite(seg).any():
            j = lo[n] + int(np.nanargmax(seg))
            out["peak"][n], out["r"][n], out["z"][n] = pk[j], r[ip[j]], z[ip[j]]
            if dsep.shape == q.shape:
                out["dsep"][n] = dsep[ip[j], j]
    return out


def add_elm_flags(node, ids):
    """Add `elm_affected` (uint8 per frame: 1 if an ELM crash/recovery overlaps the integration interval of the
    sample, see elm_sync.affected) to every group of `node` that is sampled on the slow grid or slower. Groups that
    hold samples use the time of the held sample (time_sample)."""
    if isinstance(node, Missing_group) or not isinstance(node, dict):
        return
    t = node.get("time")
    if t is not None and np.ndim(t) == 1 and np.size(t) > 3 and native_step(t) >= ELM_FLAG_MIN_STEP:
        held = "time_sample" in node
        ts = np.asarray(node["time_sample"] if held else t, float)
        w = node["window"] if "window" in node else (ELM_WINDOWS.get(ids, native_step(t)) if (held or ids in ELM_WINDOWS) else native_step(t))
        node["elm_affected"] = elm_sync.affected(ts, w, ELM["onsets"])
        node["elm_affected_description"] = (f"1 if an ELM overlaps the sample (integration window {w * 1e3:g} ms) "
                                            f"between {elm_sync.PRE * 1e3:g} ms before the onset and "
                                            f"{elm_sync.POST * 1e3:g} ms after it")
    for k, v in list(node.items()):
        if isinstance(v, dict):
            add_elm_flags(v, ids)


HELD_SKIP = {"time", "time_sample", "measured", "window", "elm_affected"}


def _subset_samples(d, frames, n, axis=0):
    """Copy of the group `d` with every array that has a sample axis of length n (the time axis `axis`) restricted to
    the sample indices `frames`; the other entries (geometry, text) are left out."""
    out = {}
    for k, v in d.items():
        if k in HELD_SKIP or k.startswith("elm_") or isinstance(v, Missing_group):
            continue
        if isinstance(v, dict):
            sub = _subset_samples(v, frames, n, axis)
            if sub:
                out[k] = sub
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[axis] == n and v.dtype.kind in "fiu":
            out[k] = np.take(v, frames, axis=axis)
    return out


def add_held_analysis(node, ids):
    """`elm_analysis/{elm, inter_elm}` of the diagnostics that hold slow samples (TS: both phases; CXRS: inter-ELM
    only), from the real samples (the `measured` frames of the group, at their `time_sample`) of every array that has
    the time on the axis HELD_ANALYSIS[ids]["axis"], with `time`, `time_since_onset`, [`time_to_next_onset`],
    `elm_index`, `frame` and `window`. Same layout as the group, restricted to the samples.
    TS samples are instantaneous: a sample is in a phase if its time is in the window of elm_sync.window_samples.
    CXRS samples integrate over `window` (node attribute, ELM_WINDOWS): a sample is kept only if its whole
    integration window is inside the inter-ELM window, i.e. no ELM touches it; every sample an ELM touches is dropped."""
    if isinstance(node, Missing_group) or not isinstance(node, dict):
        return
    cfg = HELD_ANALYSIS[ids]
    if "time_sample" in node and "measured" in node:
        meas = np.flatnonzero(np.asarray(node["measured"]).astype(bool))
        tsa = np.asarray(node["time_sample"], float)
        n = tsa.size
        w = float(node["window"]) if "window" in node else ELM_WINDOWS.get(ids, 0.0)
        a, b = cfg.get("inter", elm_sync.INTER_ELM_WINDOW)
        e0, e1 = elm_sync.ELM_WINDOW
        # the integration window is [centre - w/2, centre + w/2]; the time stamp is its centre or (stamp="end") its end
        centre = tsa - (w / 2 if cfg.get("stamp") == "end" else 0.0)
        # ELM phase: the window overlaps the ELM window; inter-ELM: the whole window lies inside the inter-ELM window
        sel = elm_sync.window_samples(centre[meas], ELM["onsets"], ELM["in_interval"], elm=(e0 - w / 2, e1 + w / 2),
                                      inter=(a + w / 2, b + w / 2), t_range=ELM["interval"])
        res = {}
        for ph in cfg["phases"]:
            r = sel[ph]
            frames = meas[r["index"]]
            g = {"time": tsa[frames], "time_units": "s",
                 "time_since_onset": r["time_since_onset"],      # of the centre of the integration window
                 "elm_index": r["elm_index"].astype(np.int32),
                 "n_elm": int(np.unique(r["elm_index"]).size),
                 "window": np.array(elm_sync.ELM_WINDOW if ph == "elm" else (a, b), float),
                 "frame": frames.astype(np.int32),
                 "frame_description": "index of the sample in the frames of the group's `time`",
                 **_subset_samples({k: v for k, v in node.items() if isinstance(v, (dict, np.ndarray))}, frames, n,
                                   cfg["axis"])}
            if w:
                g["integration_window"], g["integration_window_units"] = w, "s"
                g["window_on_centre"] = np.array([e0 - w / 2, e1 + w / 2] if ph == "elm" else [a + w / 2, b + w / 2])
                g["window_on_centre_description"] = ("`window` widened by half the integration window: what applies to "
                                                     "the centre time (time_since_onset) of the samples")
                g["time_center"], g["time_center_units"] = centre[frames], "s"
                g["time_center_description"] = ("centre of the integration window: `time` for stamp = centre, "
                                                "`time` - integration_window/2 if `time` is the end of the integration")
            if "time_to_next_onset" in r:
                g["time_to_next_onset"] = r["time_to_next_onset"]
            res[ph] = g
        res["description"] = ("real samples only (no hold), in the windows of elm/windows (or the one stated below); "
                              + ("time_since_onset is that of the window centre, `time` is the END of the integration "
                                 "window (no physical delay assumed); " if cfg.get("stamp") == "end" else "")
                              + "elm = the integration window overlaps the ELM window (widened by half the window)"
                              + (f"; each sample's whole integration window lies inside the inter-ELM window [{a * 1e3:g} ms "
                                 f"after the previous onset, {b * 1e3:g} ms before the next] (the window widened by half "
                                 "the integration window on each side), so no ELM touches it; samples an ELM touches are "
                                 "not stored" if w else "")
                              + "; arrays as in the parent group, restricted to those samples")
        node["elm_analysis"] = res
        return
    for k, v in list(node.items()):
        if isinstance(v, dict):
            add_held_analysis(v, ids)


# --------------------------------------------------------------------------
# One function per diagnostic: (matfile dict) -> dict
# --------------------------------------------------------------------------
def bolo_geometry(b):
    """Geometry of ALL channels in BOLO.geometry.channel (IDS-style structs), ordered
    by identifier. Returns (identifiers, dict) or (None, {}) if absent."""
    g = getattr(b, "geometry", None)
    ch = getattr(g, "channel", None)
    if ch is None:
        return None, {}
    ident = np.array([c.identifier for c in ch]).astype(int)
    o = np.argsort(ident)
    ch, ident = [ch[i] for i in o], ident[o]

    def arr(f):
        return np.array([f(c) for c in ch], float)
    part = lambda name: {
        "r": arr(lambda c: getattr(c, name).centre.r),
        "z": arr(lambda c: getattr(c, name).centre.z),
        "width_x1": arr(lambda c: getattr(c, name).x1_width),
        "width_x2": arr(lambda c: getattr(c, name).x2_width),
        "surface": arr(lambda c: getattr(c, name).surface)}
    return ident, {
        "channel_name": [str(c.name) for c in ch],
        "detector": part("detector"), "aperture": part("aperture"),
        "etendue": arr(lambda c: c.etendue), "etendue_units": "m^2.sr",
        "line_of_sight": {
            "first_point": {"r": arr(lambda c: c.line_of_sight.first_point.r),
                            "z": arr(lambda c: c.line_of_sight.first_point.z)},
            "second_point": {"r": arr(lambda c: c.line_of_sight.second_point.r),
                             "z": arr(lambda c: c.line_of_sight.second_point.z)}}}


def d_bolo(m):
    b = need_available(get(get(m, "EdgeData"), "BOLO"), "BOLO")
    # the bolometer traces are not always on one time base (t, t_LOS, t_tot, t_emi may differ in
    # length in some shots): each array takes the time vector that has its length
    signals = np.asarray(b.signals)
    nt = {np.size(getattr(b, k)) for k in ("t", "t_LOS", "t_tot", "t_emi") if hasattr(b, k)}
    if signals.ndim == 2 and signals.shape[0] not in nt and signals.shape[1] in nt:
        # some shots store the signals as (channel, t) instead of (t, channel)
        print(f"  note: bolometer signals {signals.shape} are (channel, t): transposed")
        signals = signals.T
    if signals.ndim == 2 and signals.shape[1] == np.size(b.chn):
        sig = resample(signals, time_for(b, np.shape(signals)[0], ("t", "t_LOS", "t_tot", "t_emi")), 0)
    else:
        # e.g. 77040: `signals` is one 1-D trace while `chn` lists 112 channels, so no per-channel data:
        # keep the reconstruction and the powers, and store the brightness as NaN
        print(f"  WARNING: bolometer signals {signals.shape} do not match the {np.size(b.chn)} channels: "
              f"no per-channel brightness (NaN); emissivity and powers are kept")
        sig = np.full((N_FRAMES, np.size(b.chn)), np.nan)
    ident, geometry = bolo_geometry(b)
    if ident is None:                                      # no geometry: measured channels only
        chn, channels = np.asarray(b.chn), sig
    else:                                                  # all channels, NaN where not measured
        chn = ident
        channels = np.full((N_FRAMES, ident.size), np.nan)
        pos = {n: i for i, n in enumerate(ident)}
        miss = [int(n) for n in np.asarray(b.chn) if int(n) not in pos]
        if miss:                                           # geometry does not cover every measured channel
            print(f"  WARNING: bolometer channels {miss} have no geometry: storing the measured channels "
                  f"without geometry")
            chn, channels, geometry = np.asarray(b.chn), sig, {}
        else:
            channels[:, [pos[int(n)] for n in np.asarray(b.chn)]] = sig
    unit = clean_unit(getattr(b, "dim", "")).replace("m2", "m^2")
    return {
        "time": T_FRAMES,
        # line-integrated radiated power density of each chord (brightness), (t, channel); NaN = no data
        "brightness": channels, **({"brightness_units": unit} if unit else {}),
        "channel_id": chn,                                # TCV channel number (channel_name is its label)
        # reconstructed radiated power density, (R, Z, t)
        "power_density": resample(b.emi, time_for(b, np.shape(b.emi)[2], ("t_emi", "t", "t_LOS", "t_tot")), 2),
        "r": b.R, "z": b.Z,
        **{out: resample(getattr(b, src), time_for(b, np.size(getattr(b, src)), ("t", "t_tot", "t_LOS", "t_emi")), 0)
           for out, src in {"power_radiated_inside_lcfs": "p_cor", "power_radiated_divertor": "p_div",
                            "power_radiated_xpoint": "p_xpt"}.items()},
        "power_radiated_total": resample(b.p_tot, time_for(b, np.size(b.p_tot), ("t_tot", "t", "t_LOS", "t_emi")), 0),
        **geometry,
    }


FIR_Z_TOP, FIR_Z_BOTTOM = 0.8, -0.8      # [m] vertical extent of the FIR chords (user-supplied)


def d_fir(m):
    fd = get(m, "FIRdata")
    ok = np.asarray(get(fd, "ok_ch")).astype(bool)        # bad channels -> NaN

    def fir(sub):
        data, err, t = np.asarray(sub.data), np.asarray(sub.error), np.asarray(sub.time)
        if err.shape[0] > t.size and data.shape[0] == t.size:
            # e.g. 77040: av_dens.error has 50 more samples than data/time; its own time axis is not stored, so
            # keep the first len(time) (the alignment is a guess; the 10 ms frame means differ by < 1% either way)
            print(f"  WARNING: FIR error has {err.shape[0]} samples but data/time {t.size}: error truncated to the "
                  f"first {t.size}")
            err = err[:t.size]
        return {"data": resample(np.where(ok, data, np.nan), t, 0),
                "error": resample(np.where(ok, err, np.nan), t, 0)}
    r = np.asarray(fd.R, float).ravel()
    n = r.size
    top, bottom = np.full(n, FIR_Z_TOP), np.full(n, FIR_Z_BOTTOM)
    return {"time": T_FRAMES, "r": r, "validity": ok.astype(np.uint8),                  # 1 = good channel
            # 14 vertical chords at radius r, from z = FIR_Z_TOP down to FIR_Z_BOTTOM
            "line_of_sight": {"first_point": {"r": r, "z": top},
                              "second_point": {"r": r, "z": bottom}},
            "n_e_line_average": fir(get(fd, "av_dens")),  # (t, channel): line-averaged density
            "n_e_line": fir(get(fd, "int_dens"))}      # line-integrated density


KB = 1.380649e-23      # J/K
T_GAS = 273.15         # K, ASSUMED gas temperature for particles/s -> Pa.m3/s


def d_valve(m):
    """IDS layout: gas_injection/valve/<name> (exit position included)."""
    valve = need_available(get(get(m, "EdgeData"), "VALVE"), "VALVE")
    out = {"valve": {}}
    for k in [n for n in valve._fieldnames if n != "available"]:
        v = getattr(valve, k)
        try:
            flow = resample(v.flow, v.t, 0)                # particles/s (molecules assumed)
        except (Missing, ValueError, AttributeError) as e:  # one bad valve must not hide the others
            out["valve"][k] = Missing_group(str(e))
            print(f"  gas_injection/valve/{k}: unavailable ({e})")
            continue
        out["valve"][k] = {
            "time": T_FRAMES,
            "species_name": str(v.gas),
            "exit_position": {"r": np.array([float(v.R)]), "z": np.array([float(v.Z)])},
            "flow_rate": flow * KB * T_GAS,                # Pa.m^3.s^-1
            "flow_rate_units": "Pa.m^3.s^-1",
            "flow_particles": flow,                        # original TCV quantity
            "flow_particles_units": str(v.units)}
    if all(isinstance(v, Missing_group) for v in out["valve"].values()):      # (Missing_group is a dict too)
        raise Missing("no valves" if not out["valve"] else
                      "no valve has data: " + "; ".join(f"{k}: {v.reason}" for k, v in out["valve"].items()))
    return out


def d_ts(m):
    """thomson_scattering/{time, r, z, rho, distance_separatrix_midplane, n_e_average_inside_lcfs,
    n_e/{data, error}, t_e/{data, error}, separatrix_data/{n_e, t_e}/{data, error}}.
    Fields are (t, point), the separatrix ones (t,)."""
    s = need_available(get(get(m, "EdgeData"), "TS"), "TS")

    def pair(data, error):
        return {"data": resample(getattr(s, data), s.t, 0), "error": resample(getattr(s, error), s.t, 0)}
    return {"time": T_FRAMES, "r": s.R, "z": s.Z,
            "rho": resample(s.rho, s.t, 0),
            "n_e": pair("ne", "dne"), "t_e": pair("te", "dte"),
            # values at the separatrix, TCV names ne_u, dne_u, te_u, dte_u
            "separatrix_data": {"n_e": pair("ne_u", "dne_u"), "t_e": pair("te_u", "dte_u")},
            "distance_separatrix_midplane": resample(s.dru, s.t, 0),
            # line-averaged density inside the LCFS, computed from TS (the FIR quantity is n_e_line_average)
            "n_e_average_inside_lcfs": resample(s.nel, s.t, 0),
            **sample_info(s.t)}


def _zero_crossings(x, y):
    """x positions where the piecewise-linear y(x) crosses zero (x increasing, y finite)."""
    sg = np.sign(y)
    i = np.flatnonzero(sg[:-1] * sg[1:] < 0)
    z = x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    return np.sort(np.concatenate([z, x[sg == 0]]))


def lp_target_current(r, z, probe_ids, j, rho):
    """Ion current to a target [A], assuming toroidal symmetry: 2 pi * integral of R * j ds along the row of probes
    (probes in the order of their numbers, s = distance along them), j = ion saturation current density projected on
    the surface (probe, t) [A/m^2]. The integration window follows the strike point (as in the TCV LP routine):
      * the strike point is where rho (probe, t) crosses 1 along s; exactly one crossing is required, otherwise
        the current is NaN at that time;
      * the window runs from the nearest local extremum of rho below the strike point to the nearest one above
        (where the field lines no longer belong to the strike-point leg), or to the ends of the row if there is none;
      * inside it, only the probes with data enter (the integral interpolates linearly across a missing probe, the
        unmeasured ends do not contribute); NaN with fewer than 2 valid probes.
    Returns the current, the maximum and mean j over the valid probes in the window, their number and the strike point
    position s [m] (probe row coordinate), all (t,)."""
    o = np.argsort(probe_ids)
    r, z, j, rho = (np.asarray(a, float)[o] for a in (r, z, j, rho))
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
    nt = j.shape[1]
    cur, jmax, jmean, ssp = (np.full(nt, np.nan) for _ in range(4))
    nval = np.zeros(nt, int)
    for i in range(nt):
        g = np.isfinite(rho[:, i])
        if g.sum() < 3:
            continue
        sg, rg = s_[g], rho[g, i]
        sp = _zero_crossings(sg, rg - 1)
        if sp.size != 1:
            continue
        ssp[i] = sp[0]
        smin, smax = s_[0], s_[-1]
        sh = _zero_crossings((sg[:-1] + sg[1:]) / 2, np.diff(rg))        # local extrema of rho
        if sh.size:
            smin = max([smin, *sh[sh < sp[0]]])
            smax = min([smax, *sh[sh > sp[0]]])
        v = np.isfinite(j[:, i]) & (s_ >= smin) & (s_ <= smax)
        nval[i] = v.sum()
        if nval[i] > 1:
            f_, x_ = r[v] * j[v, i], s_[v]
            cur[i] = 2 * np.pi * np.sum(0.5 * (f_[1:] + f_[:-1]) * np.diff(x_))
            jmax[i], jmean[i] = j[v, i].max(), j[v, i].mean()
    return cur, jmax, jmean, nval, ssp


ION_CURRENT_DESCRIPTION = ("ion_saturation_current = 2 pi integral of R j_i_saturation ds along the probes of the target "
                           "(toroidal symmetry assumed), over the strike-point leg: from the nearest local extremum of rho "
                           "below the strike point (rho = 1) to the nearest above; NaN without exactly one strike point")
LP_INNER, LP_OUTER = (136, 190), (1, 42)         # probe numbers of the target tiles


def d_lp(m):
    """langmuir_probes/{time, embedded, inner_target, outer_target}.

    embedded = the probes that are NOT on a target (no ion current); inner_target / outer_target = the target probes.
    All the sweep-fit quantities (FourParamsFit, 10 ms native; they are inter-ELM data, there is no ELM resolution) are
    (probe, t) arrays on the group's `time`:
      default mode (L-mode): ALL the native samples of each 25 ms frame bin, nothing averaged: the first axis is the
        flat list of (sample, probe) rows (K samples per bin x probes, sample-major: row = k * n_probes + probe), the
        second the frames, so (K * n_probes, 40); `probes`, `sample` and `position/{r,z}` give the probe, the sample
        number and the position of every row, and `langmuir_probes/time_sample` (K, 40) the native time of each
        sample (NaN where a bin holds fewer than K);
      ELM mode: linearly interpolated on the slow grid (5 ms), the same time vector as the other slow data.
    The target groups also hold the total current to the target (strike-point window, see lp_target_current):
      default mode (L-mode): `ion_saturation_current` [A] (K, 40), computed on the native 10 ms samples, one per
      sample of each frame bin (times: `langmuir_probes/time_sample`);
      ELM mode: only `<target>/fast/{time, ion_saturation_current}`, from the 1 ms ion saturation current density
      (Jsat2) interpolated on the fast grid (0.2 ms); there is no slow current in H-mode."""
    L = get(m, "LPdata")
    probes = np.asarray(get(L, "probes")).astype(int)
    fit = get(L, "FourParamsFit")
    pos = np.asarray(L.pos)
    elm = MODE == "elm"
    t_nat = np.asarray(L.time, float).ravel()

    take = None if elm else bin_samples(t_nat)                  # (K, frames) native sample of each slot of each bin, -1 = none
    n_slots = 1 if elm else take.shape[0]

    def to_time(arr):
        """(n, t_native) array on the 10 ms samples -> the output time vector of the group: ELM mode, interpolated on
        the slow grid (n, frames); L-mode, every sample of each frame bin, (K * n, frames), sample-major."""
        arr = np.atleast_2d(np.asarray(arr, float))
        if elm:
            with on_grid("slow"):
                return interpolate(arr, t_nat, 1)
        g = np.where(take[None] >= 0, arr[:, np.clip(take, 0, None)], np.nan)      # (n, K, frames)
        return np.moveaxis(g, 1, 0).reshape(take.shape[0] * arr.shape[0], take.shape[1])     # explicit: a group may have 0 probes

    def per_row(x):
        """Per-probe array (n, ...) -> per-row array, repeated for each sample slot (L-mode; unchanged in ELM mode)."""
        return x if elm else np.tile(x, (n_slots,) + (1,) * (np.ndim(x) - 1))

    with on_grid("slow") if elm else on_grid("fast"):
        t_out = np.array(T_FRAMES)
    sat = lambda jpar, ang: jpar * np.abs(np.sin(np.deg2rad(ang)))      # projection on the target surface

    def subset(sel, target):
        """j_i_parallel = ion saturation current density along B (the quantity fitted); j_i_saturation =
        its projection on the target surface, j_i_parallel * |sin(b_field_angle)| (angle in degrees: the
        same factor as in power_flux_perpendicular = gamma * T_e * j_i_saturation)."""
        d = {"probes": per_row(probes[sel]),
             "position": {"r": per_row(pos[sel, 0]), "z": per_row(pos[sel, 1])}}
        if not elm:
            d["sample"] = np.repeat(np.arange(n_slots), int(np.sum(sel)))       # sample slot of each row in its frame bin
        for out_n, arr in [("b_field_angle", L.ang),
                           ("distance_separatrix_midplane", L.dsep_mid),
                           ("t_e", fit.Te), ("n_e", fit.dens),
                           ("v_floating", fit.Vfl), ("j_i_parallel", fit.Jsat),
                           ("rho", L.rho_psi), ("power_flux_perpendicular", fit.Pperp)]:
            d[out_n] = to_time(np.asarray(arr, float)[sel])             # (probe, t)
        d["j_i_saturation"] = sat(d["j_i_parallel"], d["b_field_angle"])
        if not target:
            return d
        args = (pos[sel, 0], pos[sel, 1], probes[sel])
        cur = lp_target_current(*args, sat(np.asarray(fit.Jsat, float)[sel], np.asarray(L.ang, float)[sel]),
                                np.asarray(L.rho_psi, float)[sel])[0]
        if not elm:      # in H-mode only the fast trace is stored: the 10 ms fit current has no ELM meaning
            d["ion_saturation_current"] = to_time(cur)                      # (K, frames) in L-mode
            d["ion_saturation_current_units"] = "A"
            d["ion_saturation_current_description"] = ION_CURRENT_DESCRIPTION
        if elm and hasattr(L, "Jsat2") and hasattr(L, "time2"):
            t1 = np.asarray(L.time2, float).ravel()
            cur1 = lp_target_current(*args, sat(np.asarray(L.Jsat2, float)[sel], np.asarray(L.ang2, float)[sel]),
                                     np.asarray(L.rho_psi2, float)[sel])[0]
            with on_grid("fast"):
                d["fast"] = {"time": np.array(T_FRAMES), "ion_saturation_current": interpolate(cur1[None], t1, 1)[0],
                             "ion_saturation_current_units": "A",
                             "time_resampling": f"interpolation of the native {native_step(t1) * 1e3:g} ms samples",
                             "description": ION_CURRENT_DESCRIPTION}
        return d

    is_in = (probes >= LP_INNER[0]) & (probes <= LP_INNER[1])
    is_out = (probes >= LP_OUTER[0]) & (probes <= LP_OUTER[1])
    out = {"time": t_out,
           "time_resampling": ("linear interpolation of the native 10 ms samples on the slow grid" if elm
                               else "none: all the native 10 ms samples of each frame bin are kept (no average)"),
           "embedded": subset(~(is_in | is_out), False),
           "inner_target": subset(is_in, True),
           "outer_target": subset(is_out, True)}
    if not elm:
        out["time_sample"] = np.where(take >= 0, t_nat[np.clip(take, 0, None)], np.nan)     # (K, frames) native time of each sample
        out["time_sample_units"] = "s"
        out["layout"] = ("L-mode: each frame keeps all the native samples of its bin. Arrays are (K * n_probes, frames), "
                         "sample-major (row = k * n_probes + probe index in `probes`): `probes`, `sample` (k) and "
                         "`position` tag every row; the time of row r in frame i is time_sample[sample[r], i] "
                         "(NaN = no sample). Target ion_saturation_current is (K, frames).")
    return out


# Port each IR camera looks through: which poloidal axis the port *thickness* runs along.
# HIR sits in the outer wall (thickness along R, width along Z); VIR in the top of the
# vessel (thickness along Z, width along R).
IR_PORT_THICKNESS_AXIS = {"HIR": "r", "VIR": "z"}
# TCV camera -> (group name in camera_ir, comment)
IR_GROUPS = {"HIR": ("horizontal_camera", "views the inner target"),
             "VIR": ("vertical_camera", "views the outer target")}


def ir_cam_geometry(IR, cam):
    """EdgeData.IR.geometry.<cam> (or .geom), or None."""
    geom = next((getattr(IR, n) for n in ("geometry", "geom") if hasattr(IR, n)), None)
    return next((getattr(geom, n) for n in (cam, cam.lower()) if hasattr(geom, n)), None)


def ir_detector(IR, cam):
    """Detector position {r, z} [m] from geometry.<cam>.Rd / .Zd, or None if absent."""
    g = ir_cam_geometry(IR, cam)
    try:
        rd, zd = (float(np.squeeze(getattr(g, f))) for f in ("Rd", "Zd"))
    except (AttributeError, TypeError, ValueError):
        return None
    return {"r": np.array([rd]), "z": np.array([zd]), "units": "m"}


def ir_port(IR, cam):
    """Port geometry of an IR camera from EdgeData.IR.geometry.<cam> (fields Rp, Zp = centre
    of the port, Dp = width, Lp = thickness, all in m). Returns None if absent/incomplete.

    Output (consistent with the other geometry: arrays, `outline` as for the gauge ports):
      port/{r, z}            centre            port/{width, thickness}
      port/outline/{r, z}    the 4 corners of the port rectangle (closed contour)."""
    g = ir_cam_geometry(IR, cam)
    try:
        rp, zp, dp, lp = (float(np.squeeze(getattr(g, f))) for f in ("Rp", "Zp", "Dp", "Lp"))
    except (AttributeError, TypeError, ValueError):
        return None
    axis = IR_PORT_THICKNESS_AXIS[cam]
    hr, hz = (lp / 2, dp / 2) if axis == "r" else (dp / 2, lp / 2)      # half sizes along r, z
    return {"r": np.array([rp]), "z": np.array([zp]),
            "width": np.array([dp]), "thickness": np.array([lp]), "units": "m",
            "thickness_axis": axis,
            "outline": {"r": np.array([rp - hr, rp + hr, rp + hr, rp - hr]),
                        "z": np.array([zp - hz, zp - hz, zp + hz, zp + hz])}}


def d_ir(m):
    """camera_ir/<camera>/: profiles and total_power on the slow grid (5 ms mean of the native 0.08-0.13 ms samples),
    `fast/` = total_power (mean of the native samples in each fast frame), power_flux_perpendicular_max (peak over the
    target) and where it is (distance to the separatrix, r, z) on the fast grid, and `elm_analysis/{elm, inter_elm}`:
    all the native samples of the perpendicular (and parallel, if stored) heat flux profile and the distance of each
    point to the separatrix that fall in the ELM / inter-ELM window (elm_sync.window_samples); the scalars (total
    power, peak) are not repeated there: they are the fast traces."""
    IR = get(get(m, "EdgeData"), "IR")
    out = {}
    for k, name in (("HIR", "hir"), ("VIR", "vir")):
        try:
            i = need_available(get(IR, name), name)
            g = IR_GROUPS[k][0]
            out[k] = {"time": T_FRAMES, "r": i.r, "z": i.z,
                      "total_power": resample(i.power, i.t, 0),
                      "power_flux_perpendicular": resample(i.qperp, i.t, 1),   # (position, t)
                      **({"power_flux_parallel": resample(i.qpar, i.t, 1)}
                         if np.size(getattr(i, "qpar", [])) else {}),
                      "distance_separatrix_midplane": resample(i.dru, i.t, 1),
                      "comment": IR_GROUPS[k][1],
                      **sample_info(i.t)}
            if MODE == "elm":
                with on_grid("fast"):
                    out[k]["fast"] = {"time": T_FRAMES,
                                      "total_power": resample(i.power, i.t, 0, method="mean"),
                                      **{k: v for k, v in zip(
                                          ("power_flux_perpendicular_max", "distance_separatrix_midplane_at_peak",
                                           "r_at_peak", "z_at_peak"),
                                          (lambda w: (w["peak"], w["dsep"], w["r"], w["z"]))(
                                              window_peak(i.qperp, i.dru, i.r, i.z, i.t, T_FRAMES, WINDOW)))},
                                      "native_step": native_step(i.t), "native_step_units": "s",
                                      "description": "total_power = mean of the native samples (0.08-0.13 ms) in each frame; "
                                                     "power_flux_perpendicular_max = largest peak over the target of "
                                                     "the native profiles in the frame, with its distance to the "
                                                     "separatrix and its (r, z) (the sample with the largest peak)"}
                arrs = {"power_flux_perpendicular": np.asarray(i.qperp, float)}
                units = {"power_flux_perpendicular": "W/m^2"}
                if np.size(getattr(i, "qpar", [])) and np.shape(i.qpar) == np.shape(i.qperp):
                    arrs["power_flux_parallel"] = np.asarray(i.qpar, float)
                    units["power_flux_parallel"] = "W/m^2"
                dru = np.asarray(i.dru, float)
                if dru.shape == arrs["power_flux_perpendicular"].shape:
                    arrs["distance_separatrix_midplane"] = dru
                    units["distance_separatrix_midplane"] = "m"
                blk = elm_analysis(i.t, arrs, units)
                if blk is not None:
                    out[k]["elm_analysis"] = blk
            port, det = ir_port(IR, k), ir_detector(IR, k)
            if port:
                out[k]["port"] = port
            else:
                print(f"  camera_ir/{k}: no port geometry (EdgeData.IR.geometry.{k}: Rp, Zp, Dp, Lp)")
            if det:
                out[k]["detector"] = det                  # as bolometer/detector: r, z
            else:
                print(f"  camera_ir/{k}: no detector position (EdgeData.IR.geometry.{k}: Rd, Zd)")
        except Missing as e:
            out[k] = Missing_group(str(e))
    return {IR_GROUPS[k][0]: v for k, v in out.items()}


PRESSURE_UNITS = "Pa"      # as stated by the user (magnitudes ~1e-3 look more like mbar)


def gauge_positions(obj):
    """geometry.r_<name>/z_<name> point sets -> {name: {r, z}} (empty if absent)."""
    g = getattr(obj, "geometry", None)
    out = {}
    for f in getattr(g, "_fieldnames", []):
        if f.startswith("r_") and hasattr(g, "z_" + f[2:]):
            out[f[2:]] = {"r": np.asarray(getattr(g, f), float).ravel(),
                          "z": np.asarray(getattr(g, "z_" + f[2:]), float).ravel()}
    return out


# TCV port tag -> location name in the database (IMAS-style, one group per measurement location).
BARATRON_LOCATIONS = {"div": "divertor", "45d": "floor_lfs", "tmp": "turbo_pump", "mid": "main_chamber_lfs"}
APG_LOCATIONS = {"div": "divertor", "bot": "floor_lfs", "mic": "main_chamber_lfs", "top": "roof_lfs"}


def pressure_locations(obj, locations, t):
    """barometry/<gauge type>/<location>/{pressure, time, position/{r, z}} + units, one group per port.
    `locations` = {TCV port tag: database name}; a port without a signal in the struct is skipped."""
    pos = gauge_positions(obj)
    out = {}
    for tag, name in locations.items():
        if not hasattr(obj, "p_" + tag):
            continue
        out[name] = {"pressure": resample(getattr(obj, "p_" + tag), t, 0), "pressure_units": PRESSURE_UNITS,
                     "time": T_FRAMES, "time_units": "s",
                     **({"position": pos[tag]} if tag in pos else {})}
    if not out:
        raise Missing("no pressure signal")
    return out


def d_bar(m):
    b = need_available(get(get(m, "EdgeData"), "BAR"), "BAR")
    return pressure_locations(b, BARATRON_LOCATIONS, b.t)


def d_apg(m):
    a = need_available(get(get(m, "EdgeData"), "APG"), "APG")
    return pressure_locations(a, APG_LOCATIONS, a.t)


def mantis_vpar(c):
    """Parallel velocity of the ions that emit the light (C2+ for the CIII camera), reconstructed with coherence
    imaging spectroscopy (CIS), on exactly the same triangle mesh as the emissivity: (triangle, t), resampled like
    `emi`. Optional: None if the struct has no `vpar` or it is empty (the MATLAB code returns vpar = [] when
    there is none), so structs without it still build."""
    if not hasattr(c, "vpar") or np.size(c.vpar) == 0:
        return None
    v = np.asarray(c.vpar, dtype=float)
    if v.shape != np.shape(c.emi):
        raise ValueError(f"MANTIS vpar has shape {v.shape}, expected {np.shape(c.emi)} (same grid as emi)")
    return resample(v, c.t, 1)


LINE_SPECIES = {"CIII": "C2+"}     # emitting ion of each spectral line (for the velocity); others left out


def split_camera_line(name):
    """MANTIS struct field 'CIII_cam1' -> ('camera_1', 'CIII')."""
    mt = re.fullmatch(r"(.+)_cam(\d+)", name)
    return (f"camera_{mt.group(2)}", mt.group(1)) if mt else (name, name)


def d_mantis(m):
    """camera_visible/camera_<n>/{grid, time, spectral_line/<line>/{emissivity, parallel_ion_velocity}}.
    The mesh and time axis belong to the camera; every line of that camera has its own emissivity (and velocity)
    on them. The struct holds one entry per (line, camera) named '<line>_cam<n>'; entries of one camera must
    share mesh and time axis."""
    mt = need_available(get(get(m, "EdgeData"), "MANTIS"), "MANTIS")
    out, ref = {}, {}
    for k in [n for n in mt._fieldnames if n != "available"]:
        c = getattr(mt, k)
        cam, line = split_camera_line(k)
        g = c.grid
        if cam not in out:
            # triangle j has vertices (r_values[j,:], z_values[j,:]);
            # MATLAB: patch(r_values', z_values', emissivity(:,it)')
            out[cam] = {"time": T_FRAMES,
                        "grid": {"r_values": g.R_values, "z_values": g.Z_values,
                                 "r_mean": g.R_mean, "z_mean": g.Z_mean, "area": g.Area},
                        # The CIII front (c.sFront*, c.l*) is NOT stored: its definition involves analysis
                        # choices and the MANTIS routine gave wrong values. It is computed from the emissivity
                        # and the equilibrium by pexdb.ciii_front.
                        **sample_info(c.t), "spectral_line": {}}
            ref[cam] = (np.asarray(c.t, float), np.asarray(g.R_values, float))
        elif (np.shape(c.t) != ref[cam][0].shape or not np.allclose(c.t, ref[cam][0], rtol=0, atol=1e-4)   # lines differ by ~1 us
              or np.shape(g.R_values) != ref[cam][1].shape or not np.allclose(g.R_values, ref[cam][1])):
            raise ValueError(f"MANTIS {k}: time axis or mesh differs from the other lines of {cam}")
        vpar = mantis_vpar(c)
        out[cam]["spectral_line"][line] = {
            "emissivity": resample(c.emi, c.t, 1),                 # (triangle, t)
            "emissivity_units": "photons/m^3",
            **({"species": LINE_SPECIES[line]} if line in LINE_SPECIES else {}),
            # parallel velocity of the emitting ion from coherence imaging spectroscopy (CIS), same mesh
            **({"parallel_ion_velocity": vpar,
                "parallel_ion_velocity_description": "parallel velocity of the emitting ion, reconstructed with "
                "coherence imaging spectroscopy (CIS); same triangles as the emissivity"}
               if vpar is not None else {})}
    if not out:
        raise Missing("no cameras")
    return out


def lower_xpoint_series(q):
    """Lower X-point (R, Z) at every LIUQE time: of the X-points of a time slice (LIUQE gives up to two, with
    0 for a missing one) the one with the smallest Z that lies below the magnetic axis; NaN where there is
    none."""
    r, z = np.atleast_2d(np.asarray(q.r_xpts, float)), np.atleast_2d(np.asarray(q.z_xpts, float))
    nt = np.size(q.t)
    if r.shape[1] != nt and r.shape[0] == nt:                 # (t, 2) -> (2, t)
        r, z = r.T, z.T
    zax = np.asarray(q.z_axis, float).ravel()
    ok = np.isfinite(r) & np.isfinite(z) & (r > 0) & (z < zax[None, :])
    zz = np.where(ok, z, np.inf)
    i = np.argmin(zz, axis=0)
    cols = np.arange(nt)
    has = np.isfinite(zz[i, cols])
    return np.where(has, r[i, cols], np.nan), np.where(has, z[i, cols], np.nan)


# units of the datasets of d_equilibrium (TCV LIUQE, COCOS 17); "constraints" names also give
# <name>_measured / _reconstructed, and <name>_weight is 1/units^2
EQUILIBRIUM_UNITS = {
    "vacuum_toroidal_field": {"b0": "T"},
    "global_quantities": {
        "area": "m^2", "beta_normal": "-", "beta_pol": "-", "beta_tor": "-", "energy_mhd": "J", "ip": "A",
        "li_3": "-", "r_axis": "m", "z_axis": "m", "psi_axis": "Wb", "psi_boundary": "Wb", "q_95": "-",
        "q_axis": "-", "q_min": "-", "q_min_rho_tor_norm": "-", "volume": "m^3", "b_field_axis": "T"},
    "boundary": {
        "elongation": "-", "minor_radius": "m", "triangularity": "-", "triangularity_lower": "-",
        "triangularity_upper": "-", "r_geometric_axis": "m", "z_geometric_axis": "m", "r_lcfs": "m",
        "z_lcfs": "m", "n_x_point": "-", "r_x_point": "m", "z_x_point": "m",
        "r_lower_x_point": "m", "z_lower_x_point": "m"},
    "profiles_1d": {
        "rho_pol": "-", "dpressure_dpsi": "Pa/Wb", "f_df_dpsi": "T^2.m^2/Wb", "f": "T.m", "phi": "Wb",
        "pressure": "Pa", "q": "-", "rho_tor": "m", "rho_tor_norm": "-", "rho_volume_norm": "-",
        "volume": "m^3", "psi": "Wb", "gm1": "m^-2", "gm9": "m^-1", "j_tor": "A/m^2", "j_parallel": "A/m^2"},
    "profiles_2d": {"r": "m", "z": "m", "psi": "Wb", "b_field_r": "T", "b_field_z": "T", "b_field_tor": "T"},
    "constraints": {"time_measurement": "s", "bpol_probe": "T", "flux_loop": "Wb", "ip": "A",
                    "diamagnetic_flux": "Wb", "pf_current": "A"},
}
EQUILIBRIUM_STATIC = {("profiles_1d", "rho_pol"), ("profiles_2d", "r"), ("profiles_2d", "z")}   # + *_weight


def d_equilibrium(m):
    """Groups of `equilibrium` from the struct of matlab/fetch_equilibrium.m, on the frames of
    `equilibrium/time` (time is the last axis of every time-dependent array). {} if the source has none."""
    eq = getattr(m, "equilibrium", None)
    if not hasattr(eq, "time"):
        return {}
    t = np.asarray(eq.time, float).ravel()
    out = {}
    for group, units in EQUILIBRIUM_UNITS.items():
        src = getattr(eq, group, None)
        g = {}
        for name in getattr(src, "_fieldnames", []):
            v = getattr(src, name)
            if name == "pf_current_name":
                g[name] = [str(x).strip() for x in np.atleast_1d(v)]
                continue
            if name == "r0":
                g["r0"], g["r0_units"] = float(v), "m"
                continue
            if name.endswith("_weight") or (group, name) in EQUILIBRIUM_STATIC:
                data = np.asarray(v, float)
            else:
                try:
                    data = resample(v, t, np.ndim(v) - 1)
                except (Missing, ValueError, IndexError) as e:
                    print(f"  WARNING: equilibrium/{group}/{name} skipped: {e}")
                    continue
                if name == "n_x_point":
                    data = np.round(data)
            g[name] = data
            base = re.sub("_(measured|reconstructed|weight)$", "", name)
            if base in units:
                g[name + "_units"] = f"({units[base]})^-2" if name.endswith("_weight") else units[base]
        if g:
            out[group] = g
    return out


def basic_equilibrium(q, pb):
    """The part of `equilibrium` that EdgeData.LIUQE provides, in the same layout as d_equilibrium. pb: psi at
    the boundary on the frames, added to the LIUQE psi (which is relative to the boundary)."""
    rx, zx = lower_xpoint_series(q)
    return {
        "vacuum_toroidal_field": {"b0": resample(q.b_zero, q.t, 0), "b0_units": "T"},
        "global_quantities": {
            "ip": resample(q.i_p, q.t, 0), "ip_units": "A",
            **rs(q, ["r_axis", "z_axis"], q.t, 0),
            "psi_axis": resample(q.psi_axis, q.t, 0) + pb, "psi_axis_units": "Wb",
            "psi_boundary": pb, "psi_boundary_units": "Wb"},
        "boundary": {
            "r_lcfs": resample(q.r_contour, q.t, 1), "r_lcfs_units": "m",          # (point, t)
            "z_lcfs": resample(q.z_contour, q.t, 1), "z_lcfs_units": "m",
            # lower X-point [m] (NaN if none), used by pexdb.ciii_front
            "r_lower_x_point": resample(rx, q.t, 0), "r_lower_x_point_units": "m",
            "z_lower_x_point": resample(zx, q.t, 0), "z_lower_x_point_units": "m"},
        "profiles_2d": {
            "r": np.asarray(q.R, float), "z": np.asarray(q.Z, float),
            "psi": resample(q.psi, q.t, 2) + pb, "psi_units": "Wb",               # (R, Z, t)
            "rho": resample(q.rho, q.t, 2)},
    }


def d_liuqe(m):
    """equilibrium/{time, vacuum_toroidal_field, global_quantities, boundary, profiles_1d, profiles_2d,
    constraints}. Taken from matlab/fetch_equilibrium.m; EdgeData.LIUQE gives rho, the lower X-point and anything
    the former lacks. psi is absolute (separatrix at global_quantities/psi_boundary), or relative to the boundary
    (psi_boundary = 0, attribute psi_reference = 'boundary') if the source has no psi_boundary."""
    q = getattr(getattr(m, "EdgeData", None), "LIUQE", None)
    if q is not None and getattr(q, "available", 1) == 0:
        q = None
    full = d_equilibrium(m)
    if q is None and not full:
        raise Missing("LIUQE not available")
    pb = full.get("global_quantities", {}).get("psi_boundary")
    reference = "boundary" if pb is None else "absolute"
    base = {} if q is None else basic_equilibrium(q, np.zeros(N_FRAMES) if pb is None else pb)
    f2d = full.get("profiles_2d", {})
    if base and "psi" in f2d:                          # rho must be on the same (R, Z) grid as psi
        b2d = base["profiles_2d"]
        if not all(f2d[k].shape == b2d[k].shape and np.allclose(f2d[k], b2d[k], atol=1e-4) for k in ("r", "z")):
            print("  WARNING: equilibrium/profiles_2d/rho dropped: EdgeData.LIUQE uses another (R, Z) grid")
            del b2d["rho"]
    out = {"time": T_FRAMES, "cocos": 17, "psi_reference": reference}
    for group in EQUILIBRIUM_UNITS:
        g = {**base.get(group, {}), **full.get(group, {})}
        if g:
            out[group] = g
    return out


def clean_unit(u, default=""):
    """Unit string of the MATLAB struct ('[m^-^3]', '[km/s]', or an empty array) -> 'm^-3', 'km/s'."""
    u = str(u).strip().strip("[]").replace("^-^", "^-") if np.size(u) else ""
    return u or default


# charge_exchange quantity -> (TCV field, error field). t_i / n_i / velocity are those of the impurity ion that emits
# the CXRS line (C6+ at 529 nm: see the group attributes); zeff is the effective charge.
CXRS_QUANTITIES = {"t_i": ("Ti", "err_Ti"), "n_i": ("ni", "err_ni"), "zeff": ("zeff", "err_zeff")}
# Quality checks (see cxrs_good): a point must be finite with finite errors, Ti > 0, n_i > 0, 1 <= Zeff <= the smaller of
# CXRS_ZEFF_MAX and the impurity charge, relative errors <= CXRS_MAX_REL_ERR; a frame is dropped if more than
# CXRS_MAX_BAD_FRACTION of its finite points have Zeff above the bound (the fit is stuck, e.g. at the ion charge) or if fewer
# than CXRS_MIN_CHANNELS good points are left. Dropped data are NaN in the file: bad data are not stored.
CXRS_ZEFF_MAX = 4.0
CXRS_MAX_REL_ERR = 1.0
CXRS_MAX_BAD_FRACTION = 0.2
CXRS_MIN_CHANNELS = 5


def cxrs_good(c):
    """Boolean (channel, time) mask of the usable points of one CXRS system `c` (a `calc` struct) and a dict with the
    counts {finite, good, frames, frames_good, frames_stuck}. Ti, n_i, Zeff (and the velocity) come from one fit, so
    one mask serves all of them."""
    f = lambda n: np.asarray(getattr(c, n), float)
    ti, ni, ze = f("Ti"), f("ni"), f("zeff")
    ets, eni, eze = f("err_Ti"), f("err_ni"), f("err_zeff")
    charge = float(c.ion_charge) if hasattr(c, "ion_charge") and np.size(c.ion_charge) else np.inf
    zmax = min(CXRS_ZEFF_MAX, 0.999 * charge)
    fin = np.all([np.isfinite(x) for x in (ti, ni, ze, ets, eni, eze)], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.all([np.abs(e / v) <= CXRS_MAX_REL_ERR for v, e in ((ti, ets), (ni, eni), (ze, eze))], axis=0)
        point = fin & (ti > 0) & (ni > 0) & (ze >= 1) & (ze <= zmax) & rel
        stuck = np.sum(fin & (ze > zmax), axis=0) > CXRS_MAX_BAD_FRACTION * np.maximum(fin.sum(axis=0), 1)
    good = point & ~stuck[None, :]
    enough = good.sum(axis=0) >= CXRS_MIN_CHANNELS
    good &= enough[None, :]
    return good, {"finite": int(fin.sum()), "good": int(good.sum()), "frames": int(fin.any(axis=0).sum()),
                  "frames_good": int(good.any(axis=0).sum()), "frames_stuck": int((stuck & fin.any(axis=0)).sum())}


def d_cxrs(m):
    """charge_exchange/system_<N>/{time, r, z, rho, gamma, t_i, n_i, zeff, toroidal_velocity | poloidal_velocity}/{data, error};
    arrays (channel, t), one group per CXRS system (CXRS_get_profiles(shot, 'ALL'): systems 1-4, 20 channels each). The
    toroidal views (view angle to the toroidal direction below 30 deg: systems 1, 2) measure the toroidal velocity, the poloidal
    ones (about 90 deg: systems 3, 4) the poloidal one. Only the points that pass cxrs_good are stored (the others are NaN) and a
    system with no good point is left out (`systems_without_good_data`): bad data are not stored. The fitted profiles
    (`proffit`) mix the systems and are not stored. Samples are 24 ms apart with an 8 ms window (`window`):
    interpolation (default mode) or nearest-sample hold (ELM mode). Units are those of the source (velocity in km/s)."""
    cd = get(m, "CXRSdata")
    systems = np.atleast_1d(get(cd, "data"))
    out, dropped = {}, []
    for d in systems:
        c, n = d.calc, int(d.system)
        good, st = cxrs_good(c)
        note = (f"system {n}: {st['good']} of {st['finite']} finite points kept in {st['frames_good']} of "
                f"{st['frames']} frames ({st['frames_stuck']} frames with a stuck fit)")
        print("  charge_exchange " + note)
        if not good.any():
            dropped.append(n)
            continue
        t = np.asarray(c.time, float).ravel()
        g = np.rad2deg(np.nanmean(np.asarray(c.gamma, float)))
        poloidal = abs(g - 90.0) < 30.0

        def masked(field):
            return resample_slow(np.where(good, np.asarray(getattr(c, field), float), np.nan), t, 1)
        sysd = {"time": T_FRAMES, "r": c.R, "z": c.Z, "gamma": c.gamma, "gamma_units": "rad",
                "rho": resample_slow(c.rho, t, 1),
                "view": "poloidal" if poloidal else "toroidal", "view_angle_to_toroidal_mean": float(g),
                "window": float(c.dtime), "window_units": "s",
                "quality": {"zeff_max": min(CXRS_ZEFF_MAX, 0.999 * float(c.ion_charge)),
                            "max_relative_error": CXRS_MAX_REL_ERR, "max_bad_fraction": CXRS_MAX_BAD_FRACTION,
                            "min_channels": CXRS_MIN_CHANNELS, "finite_points": st["finite"],
                            "good_points": st["good"], "good_frames": st["frames_good"]}}
        for name, (f, ef) in CXRS_QUANTITIES.items():
            u = clean_unit(getattr(c, f + "_units", ""), "-" if name == "zeff" else "")
            sysd[name] = {"data": masked(f), "error": masked(ef), **({"data_units": u, "error_units": u} if u else {})}
        vname = "poloidal_velocity" if poloidal else "toroidal_velocity"
        u = clean_unit(getattr(c, "vi_units", ""), "km/s")
        sysd[vname] = {"data": masked("vi"), "error": masked("err_vi"), "data_units": u, "error_units": u}
        # the measured ion / line (all quantities refer to it)
        for key, f in (("line_name", "cxrs_line_name"), ("line_wavelength", "cxrs_line"),
                       ("ion_charge", "ion_charge"), ("ion_mass_number", "atom_numb")):
            if hasattr(c, f) and np.size(getattr(c, f)):
                v = getattr(c, f)
                sysd[key] = str(v) if isinstance(v, str) else float(v)
        if "line_wavelength" in sysd:
            sysd["line_wavelength_units"] = "angstrom"
        sysd.update(sample_info(t))
        out[f"system_{n}"] = sysd
    if not out:
        raise Missing("no CXRS system has good data (" + "; ".join(f"system {int(d.system)}" for d in systems) + ")")
    if dropped:
        out["systems_without_good_data"] = ",".join(map(str, dropped))
    return out


def d_wall(m):
    """Wall contours from the `wall` struct, written as wall/<name>/{r,z}.

    Recognised layouts inside `wall`:
      R_<name>, Z_<name>   vectors            e.g. R_tiles, Z_tiles   -> 'tiles'
      RZv_<name>           (2, N) = [R; Z]    e.g. RZv_ivessel        -> 'vessel_inner'
                                                   RZv_ovessel        -> 'vessel_outer'
      <name>.R, <name>.Z   sub-struct (also SHOTINFO.wall.R/Z -> 'vessel')
    """
    rename = {"ivessel": "vessel_inner", "ovessel": "vessel_outer"}
    parts = {}
    w = getattr(m, "wall", None)
    fields = getattr(w, "_fieldnames", [])
    vec = lambda x: np.asarray(x, float).ravel()
    for k in fields:
        v = getattr(w, k)
        if k.startswith("R_") and ("Z_" + k[2:]) in fields:
            parts[rename.get(k[2:], k[2:])] = {"r": vec(v), "z": vec(getattr(w, "Z_" + k[2:]))}
        elif k.startswith("RZv_") and np.ndim(v) == 2 and 2 in np.shape(v):
            a = np.asarray(v, float)
            a = a if a.shape[0] == 2 else a.T
            parts[rename.get(k[4:], k[4:])] = {"r": a[0], "z": a[1]}
        elif hasattr(v, "R") and hasattr(v, "Z"):
            parts[k] = {"r": vec(v.R), "z": vec(v.Z)}
    si = getattr(getattr(m, "SHOTINFO", None), "wall", None)
    if not parts and si is not None and hasattr(si, "R"):
        parts["vessel"] = {"r": vec(si.R), "z": vec(si.Z)}
    if not parts:
        raise Missing("no wall coordinates in struct 'wall' (MATLAB graphics handles hold no data)")
    return parts


REGIME_OVERRIDE = None     # 'L' / 'H', set by --regime=L on the command line
AUX_MIN_POWER = 5e3        # [W] a source is named in the description only above this mean power


# --------------------------------------------------------------------------
# ELM detection: is this shot an ELMy H-mode? (decided from the data, no input needed)
# --------------------------------------------------------------------------
DETECT_WINDOW = (0.6, 1.6)     # [s] analysed (clipped to what each signal covers, >= MIN_COVERAGE)
MIN_COVERAGE = 0.1             # [s]
ELM_K = 5.0                    # spike threshold, in robust sigmas of the high-passed signal
ELM_MIN_SEP = 3e-3             # [s] minimum separation between two ELMs
ELM_FREQ_RANGE = (20.0, 600.0) # [Hz] plausible ELM frequencies
ELM_MIN_COUNT = 8              # at least this many spikes
ELM_MAX_CV = 0.6               # max coefficient of variation of the intervals (a spike train is
                               # fairly regular; random intermittent turbulence has CV ~ 1)
ELM_STRONG = (15, 0.4)         # (min spikes, max cv): a train this clean is convincing on its own
ELM_COINCIDENCE = 3e-3         # [s] spikes of two signals closer than this are the same event
ELM_MIN_COINCIDENCE = 0.4      # fraction of spikes that must coincide between two signals
# Photodiode D-alpha (pd1) is the reference ELM monitor: when it is usable it decides alone (the other signals are
# only reported). Small precursor spikes are dropped (PD_MIN_REL) and a train must stand out of the baseline.
PD_SIGNAL = "photodiode D-alpha"
PD_MIN_REL = 0.5               # keep spikes at least this fraction of the 90th-percentile spike height
PD_MIN_PROMINENCE = 0.5        # median spike height / baseline D-alpha must exceed this (ELMs are >> 1)


def _running_median(y, size):
    """Centred running median (odd `size`), edges padded with the nearest value. Plain numpy, so
    the builder does not depend on scipy.ndimage (fragile on some servers)."""
    h = size // 2
    pad = np.pad(y, h, mode="edge")
    win = np.lib.stride_tricks.as_strided(pad, shape=(y.size, size), strides=(pad.strides[0],) * 2)
    return np.median(win, axis=1)


def _find_peaks(x, height, distance):
    """Indices of the local maxima of x with x >= height, keeping the tallest of any group closer
    than `distance` samples (same rule as scipy.signal.find_peaks(x, height=, distance=); a flat top
    is reported at its first sample). Plain numpy: scipy.signal pulls in scipy.stats / integrate,
    which break on servers with an old system numpy."""
    x = np.asarray(x, float)
    if x.size < 3:
        return np.array([], int)
    pk = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])) + 1
    pk = pk[x[pk] >= height]
    keep = np.ones(pk.size, bool)
    for i in np.argsort(-x[pk], kind="stable"):                   # tallest first
        if not keep[i]:
            continue
        k = i - 1
        while k >= 0 and pk[i] - pk[k] < distance:
            keep[k] = False
            k -= 1
        k = i + 1
        while k < pk.size and pk[k] - pk[i] < distance:
            keep[k] = False
            k += 1
    return pk[keep]


def spike_train(t, y, sign=1.0, window=None, min_rel=None, refine=False):
    """ELM-like spikes in y(t) within `window` (default DETECT_WINDOW; sign=-1 for negative spikes).

    The signal is put on a uniform 1 ms grid (point-sampled if it is slower than that, maximum of
    each 1 ms bin if it is faster, so that narrow spikes survive), a running median (25 ms) is
    subtracted and spikes above ELM_K sigmas are picked (sigma: robust noise level of the lower half
    of the residuals). Returns a dict with the spike times, their number, frequency (from the median
    interval), regularity (cv) and 'ok' (True if it looks like an ELM train), or a dict with 'reason'
    if the signal cannot be used. min_rel: drop spikes smaller than this fraction of the 90th-percentile
    spike height (precursors). refine: (fast signals) put each spike at the time of the raw maximum instead
    of the start of its 1 ms bin. 'prominence': median spike height / median baseline."""
    y, t = align(np.asarray(y, float).ravel(), np.asarray(t, float).ravel())
    good = np.isfinite(t) & np.isfinite(y)
    t, y = t[good], y[good]
    if t.size < 50:
        return {"ok": False, "reason": "too few samples"}
    w0, w1 = DETECT_WINDOW if window is None else window
    w0, w1 = max(w0, t[0]), min(w1, t[-1])                   # what the signal covers
    if w1 - w0 < MIN_COVERAGE:
        return {"ok": False, "reason": "signal does not cover the window"}
    step = np.median(np.diff(t))
    if step > 2e-3:
        return {"ok": False, "reason": f"too slow ({step * 1e3:.1f} ms) to resolve ELMs"}
    dt = 1e-3
    tu = np.arange(w0 - 0.05, w1 + 0.05, dt)                 # margin for the running median
    if step < 0.9e-3:                                        # faster than 1 ms: keep the spike maxima
        k = np.clip(np.floor((t - tu[0]) / dt).astype(int), -1, tu.size)
        ys = sign * y
        yu = np.full(tu.size, np.nan)
        ok = (k >= 0) & (k < tu.size)
        np.fmax.at(yu, k[ok], ys[ok])
        yu = np.interp(tu, tu[np.isfinite(yu)], yu[np.isfinite(yu)])
    else:
        yu = sign * np.interp(tu, t, y)
    r = yu - _running_median(yu, 25)
    # noise level from the lower half of the residuals only: ELM spikes are positive, so a high
    # ELM duty cycle cannot inflate it (a plain MAD would, and hide the spikes)
    low = r[r < np.median(r)]
    sigma = 1.4826 * np.median(np.abs(low - np.median(r))) if low.size > 10 else 0.0
    if not sigma > 0:
        return {"ok": False, "reason": "no fluctuations"}
    pk = _find_peaks(r, ELM_K * sigma, max(1, int(round(ELM_MIN_SEP / dt))))
    if min_rel and pk.size:
        pk = pk[r[pk] >= min_rel * np.percentile(r[pk], 90)]
    inw = (tu[pk] >= w0) & (tu[pk] <= w1)
    base = float(np.median((yu - r)[(tu >= w0) & (tu <= w1)]))
    prom = float(np.median(r[pk][inw]) / base) if inw.any() and base > 0 else np.nan
    times = tu[pk]
    if refine and step < 0.9e-3:
        times = np.array([t[(t >= x) & (t < x + dt)][np.argmax(y[(t >= x) & (t < x + dt)])] if
                          ((t >= x) & (t < x + dt)).any() else x for x in times])
    times = times[(times >= w0) & (times <= w1)]
    n = times.size
    out = {"ok": False, "times": times, "n": n, "frequency": n / (w1 - w0), "cv": np.nan, "prominence": prom}
    if n >= 3:
        iv = np.diff(times)
        out["cv"] = float(np.std(iv) / np.mean(iv))
        out["frequency"] = float(1.0 / np.median(iv))        # ELMs may only fill part of the window
    out["ok"] = bool(n >= ELM_MIN_COUNT and ELM_FREQ_RANGE[0] <= out["frequency"] <= ELM_FREQ_RANGE[1]
                     and out["cv"] <= ELM_MAX_CV)
    if not out["ok"]:
        out["reason"] = f"{n} spikes ({out['frequency']:.0f} Hz), cv {out['cv']:.2f}: not an ELM train"
    return out


def _pd_signal(m):
    """(t, y) of the photodiode D-alpha signal pd1 (200 kHz), cropped to the detection window; None if absent."""
    P = getattr(m, "PDdata", None)
    try:
        if str(np.atleast_1d(P.atom)[0]).strip() != "D" or str(np.atleast_1d(P.los)[0]).strip().lower() == PD_NOT_INSTALLED:
            return None
        t, y = np.asarray(P.t, float).ravel(), np.asarray(P.pd1, float).ravel()
    except Exception:
        return None
    k = (t >= DETECT_WINDOW[0] - 0.1) & (t <= DETECT_WINDOW[1] + 0.1)
    return (t[k], y[k]) if k.sum() > 50 else None


def _elm_signals(m):
    """(name, t, y, sign, divertor) of the signals that can show ELMs, for those present in `m`.
    Divertor signals are preferred: core signals (dW/dt) also respond to sawteeth."""
    sigs = []
    try:                                                     # fast gauges near the target / midplane
        A = m.EdgeData.APG
        for name, field in (("APG divertor pressure", "p_div"), ("APG midplane pressure", "p_mic")):
            if hasattr(A, field):
                sigs.append((name, np.asarray(A.t, float), np.asarray(getattr(A, field), float), 1.0, True))
    except Exception:
        pass
    try:                                                     # IR cameras: power on the target (fast in some shots)
        for cam in ("hir", "vir"):
            c = getattr(m.EdgeData.IR, cam)
            if getattr(c, "available", 1) != 0 and hasattr(c, "power"):
                sigs.append((f"IR {cam.upper()} power", np.asarray(c.t, float), np.asarray(c.power, float), 1.0, True))
    except Exception:
        pass
    L = getattr(m, "LPdata", None)
    try:                                                     # outer-target ion saturation current
        probes = np.asarray(L.probes).astype(int)
        t = np.asarray(L.time2, float)
        k = (t >= DETECT_WINDOW[0]) & (t <= DETECT_WINDOW[1])
        idx = np.flatnonzero((probes >= 1) & (probes <= 42))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                # all-NaN probes
            med = np.array([np.nanmedian(np.asarray(L.Jsat2)[i][k]) for i in idx])
            top = idx[np.argsort(-np.nan_to_num(med, nan=-np.inf))[:3]]    # the 3 probes nearest the strike point
            sigs.append(("Jsat outer target", t, np.nanmean(np.asarray(L.Jsat2)[top], axis=0), 1.0, True))
    except Exception:
        pass
    try:                                                     # divertor radiated power
        b = m.EdgeData.BOLO
        sigs.append(("bolometer divertor power", np.asarray(b.t, float), np.asarray(b.p_div, float), 1.0, True))
    except Exception:
        pass
    try:                                                     # stored-energy loss, dW_MHD/dt (core)
        h = m.heating
        if np.size(h.t_dMHD) == np.size(h.dEMHD):            # a mismatched pair means a wrong time vector
            sigs.append(("dEMHD", np.asarray(h.t_dMHD, float), np.asarray(h.dEMHD, float), -1.0, False))
    except Exception:
        pass
    return sigs


ELM_ENERGY_TSTAT = -5.0        # mean W_MHD drop across the ELMs must be this many standard errors below 0


def elm_energy_drop(times, m):
    """Independent physical check that spikes at `times` are ELMs: the stored energy W_MHD drops
    across an ELM. Mean of (W after - W before) over the events, its t-statistic, the fraction of
    events with a drop, and the mean drop relative to W. None if W_MHD (heating.EMHD with
    a consistent t_MHD) is not available. Random times give t ~ 0 +- 1 (min about -4)."""
    try:
        # the whole-shot 1 ms W_MHD if it was replaced by the (shorter) LIUQE trace: more ELMs, so a
        # stronger test, independent of the fetch window
        tw, w = getattr(m, "_mhd_native", None) or (m.heating.t_MHD, m.heating.EMHD)
        tw, w = np.asarray(tw, float).ravel(), np.asarray(w, float).ravel()
        if tw.size != w.size or tw.size < 50 or len(times) < 5:
            return None
    except Exception:
        return None
    d = []
    for tk in np.asarray(times, float):
        a = (tw >= tk - 4e-3) & (tw <= tk - 0.5e-3)
        b = (tw >= tk + 0.5e-3) & (tw <= tk + 3e-3)
        if a.sum() >= 2 and b.sum() >= 2:
            d.append(np.nanmean(w[b]) - np.nanmean(w[a]))
    d = np.array(d)
    if d.size < 5 or not np.std(d, ddof=1) > 0:
        return None
    k = (tw >= np.min(times)) & (tw <= np.max(times))
    return {"n": int(d.size), "mean_drop": float(d.mean()),
            "tstat": float(d.mean() / (d.std(ddof=1) / np.sqrt(d.size))),
            "fraction_down": float(np.mean(d < 0)),
            "relative": float(d.mean() / np.nanmean(w[k])) if k.any() else np.nan}


def detect_elms(m):
    """Is this an ELMy H-mode? Looks for a regular train of spikes (ELMs, 20-600 Hz) in divertor
    signals (fast pressure gauges, IR power, ion saturation current, radiated power) and in dW_MHD/dt, within
    DETECT_WINDOW.

    ELMy if at least two signals show an ELM train and their spikes coincide (ELM_MIN_COINCIDENCE),
    or if a single divertor signal shows a very clean train (ELM_STRONG), or if it is the only usable
    signal. Heating power is not used, so high-power L-modes are not mistaken for H-modes.
    Returns {'elmy', 'frequency' [Hz], 'times' [s] (of the best signal), 'signals': {name: result},
    'n_available', 'n_flagged', 'summary'}; cached on `m`."""
    if hasattr(m, "_elm_detection"):
        return m._elm_detection
    sigs = _elm_signals(m)
    res = {}
    for name, t, y, sg, _ in sigs:
        try:
            res[name] = spike_train(t, y, sg)
        except Exception as e:                               # a bad trace must not stop the build
            res[name] = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    pd = _pd_signal(m)
    if pd is not None:
        try:
            res[PD_SIGNAL] = spike_train(*pd, min_rel=PD_MIN_REL, refine=True)
        except Exception as e:
            res[PD_SIGNAL] = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
        sigs.append((PD_SIGNAL, *pd, 1.0, True))
    divertor = {name: dv for name, _, _, _, dv in sigs}
    avail = {k: v for k, v in res.items() if "times" in v}          # usable (even if no ELMs)
    flagged = {k: v for k, v in avail.items() if v["ok"]}
    elmy, best, energy = False, None, None
    kinds = {k: ("photodiode" if k == PD_SIGNAL else "pressure" if k.startswith("APG") else "ir" if k.startswith("IR") else
                 "jsat" if k.startswith("Jsat") else "bolometer" if k.startswith("bolo") else "energy")
             for k in res}
    if flagged:
        best = max(flagged, key=lambda k: flagged[k]["n"])
        energy = elm_energy_drop(flagged[best]["times"], m)
        confirmed = energy is not None and energy["tstat"] <= ELM_ENERGY_TSTAT
        coincide = False
        if len(flagged) >= 2:
            others = [k for k in flagged if k != best and kinds[k] != kinds[best]]
            if others:
                tb = flagged[best]["times"]
                co = max(np.mean([np.min(np.abs(flagged[k]["times"] - x)) <= ELM_COINCIDENCE
                                  for x in tb]) for k in others)
                flagged[best]["coincidence"] = float(co)
                coincide = co >= ELM_MIN_COINCIDENCE
        # evidence: two different kinds of signal agreeing, or one train confirmed by the energy loss;
        # without any energy data a single very clean divertor train (or the only usable signal) is
        # accepted; a train whose events show NO energy loss is not taken for ELMs
        if energy is None:
            elmy = coincide or len(avail) == 1 or any(
                divertor[k] and v["n"] >= ELM_STRONG[0] and v["cv"] <= ELM_STRONG[1] for k, v in flagged.items())
        else:
            elmy = confirmed or (coincide and energy["tstat"] <= -2.0)
    pdr = res.get(PD_SIGNAL)
    if pdr is not None and "times" in pdr:                   # the photodiode decides alone
        elmy = bool(pdr["ok"] and pdr["prominence"] >= PD_MIN_PROMINENCE)
        if pdr["ok"] and not elmy:
            pdr["ok"], pdr["reason"] = False, f"spikes are only {pdr['prominence']:.2f} x the baseline: not ELMs"
        flagged = {PD_SIGNAL: pdr} if elmy else {}
        best = PD_SIGNAL if elmy else None
        energy = elm_energy_drop(pdr["times"], m) if elmy else None
    parts = [f"{k}: {v['n']} spikes, {v['frequency']:.0f} Hz, cv {v['cv']:.2f}" if v.get("ok")
             else f"{k}: no ({v.get('reason', '?')})" for k, v in res.items()]
    if energy is not None:
        parts.append(f"energy: W_MHD drops {-1e-3 * energy['mean_drop']:.2f} kJ per ELM "
                     f"({-100 * energy['relative']:.1f}%), t={energy['tstat']:.1f}")
    trace = None                                             # reference trace for the ELM onsets (positive spikes only)
    if elmy and best:
        for name, tt, yy, sg, _ in sigs:
            if name == best and sg > 0:
                trace = (np.asarray(tt, float), np.asarray(yy, float))
    out = {"elmy": bool(elmy), "n_available": len(avail), "n_flagged": len(flagged), "energy": energy,
           "best": best if elmy else None, "trace": trace,
           "signals": res, "summary": "; ".join(parts) or "no usable fast signal",
           "frequency": float(np.median([flagged[k]["frequency"] for k in flagged])) if elmy else np.nan,
           "times": flagged[best]["times"] if (elmy and best) else np.array([])}
    try:
        m._elm_detection = out
    except Exception:
        pass
    return out


def heating_means(m):
    """Mean power [W] of the ohmic, ECRH and NBI1/NBI2/DNBI raw traces over the analysis window;
    'nbi' = their sum (used for the regime and the description)."""
    out = {k: 0.0 for k in ("ohmic", "ecrh") + HEATING_NBI}
    try:
        tr = heating_traces(getattr(m, "heating"))
    except Exception:
        tr = {}
    for k in out:
        if ("power", k) in tr:
            try:
                out[k] = mean_power(tr[("power", k)][1], tr[("power", k)][0])
            except Missing:
                pass
    out["nbi"] = sum(out[k] for k in HEATING_NBI)
    return out


def shot_date(m):
    """(date 'YYYY-MM-DD', source text): the shot date is not stored in the file, so use the
    earliest analysis timestamp found (TS data time, CXRS analysis time in its comment)."""
    import datetime as dt
    import re
    found = []
    ts = getattr(getattr(getattr(m, "EdgeData", None), "TS", None), "date", None)
    if isinstance(ts, str) and ts.strip():
        for fmt in ("%d-%b-%Y %H:%M:%S.%f", "%d-%b-%Y %H:%M:%S"):
            try:
                found.append(("TS", dt.datetime.strptime(ts.strip(), fmt)))
                break
            except ValueError:
                pass
    cx = getattr(m, "CXRSdata", None)
    # CXRS_get_profiles: data(i).calc. CXRS may be absent or empty (no data for the shot): then there is no
    # timestamp to use, and the other sources decide. (An empty numpy array also has a `.data` attribute.)
    if cx is None or isinstance(cx, np.ndarray):
        first = None
    elif hasattr(cx, "data"):
        systems = np.atleast_1d(cx.data)
        first = systems[0] if systems.size else None
    else:
        first = cx                                           # older files: one system struct with .calc
    cm = getattr(getattr(first, "calc", None), "comment", None)
    mt = re.search(r"\((\d{1,2}-[A-Za-z]{3}-\d{4} \d{2}:\d{2}:\d{2})\)", cm) if isinstance(cm, str) else None
    if mt:
        found.append(("CXRS", dt.datetime.strptime(mt.group(1), "%d-%b-%Y %H:%M:%S")))
    if not found:
        return None, None
    src, first = min(found, key=lambda x: x[1])
    return first.date().isoformat(), (f"earliest analysis timestamp ({src} {first:%Y-%m-%d %H:%M}); "
                                      "proxy for the shot date, which is not stored")


def shot_info(m):
    """Shot-level information written as root attributes of the HDF5 file.

      t_end        EdgeData.tend [s]
      baffle       wall.baffle ('SILO'/'NINO'); SHOTINFO.baffle overrides
      regime       'L' or 'H' (see below);       description  e.g. 'Ohmic L-mode'
      date         from analysis timestamps (see shot_date)
      heating_mean_{ohmic,ecrh,nbi}  mean powers [W] over the analysis window

    Regime (priority: --regime on the command line > SHOTINFO > ELM detection > heating power):
    ELM detection (detect_elms) looks for a train of ELMs in divertor signals: ELMy -> 'H'
    ('ELMy H-mode (NBI)', ...), none -> 'L' ('Ohmic L-mode', or 'heated L-mode (no ELMs)' when the
    auxiliary power exceeds the ohmic power). Only if no usable fast signal exists, the heating
    power decides: auxiliary (ECRH + NBI) below ohmic = L-mode, else H-mode.
    Also stored: elmy, elm_frequency [Hz], elm_detection (text report).
    """
    info = {}
    t_end = getattr(getattr(m, "EdgeData", None), "tend", None)
    if t_end is not None and np.size(t_end) == 1:
        info["t_end"] = float(t_end)
    date, src = shot_date(m)
    if date:
        info["date"], info["date_source"] = date, src

    si = getattr(m, "SHOTINFO", None)
    explicit = {k: str(getattr(si, k)) for k in ("description", "regime", "baffle") if hasattr(si, k)}
    baffle = explicit.get("baffle") or getattr(getattr(m, "wall", None), "baffle", None)
    if isinstance(baffle, str) and baffle.strip():
        info["baffle"] = baffle.strip().upper()

    pm = heating_means(m)
    for k, v in pm.items():
        info[f"heating_mean_{k}"] = pm[k]
    aux = pm["ecrh"] + pm["nbi"]
    if pm["ohmic"] > 0 or aux > 0:
        auto_regime = "L" if aux < pm["ohmic"] else "H"
        # name only the auxiliary sources that matter: >= 20% of the auxiliary power
        on = [n for n, k in (("NBI", "nbi"), ("ECRH", "ecrh"))
              if pm[k] > AUX_MIN_POWER and pm[k] >= 0.2 * aux]
        auto_desc = "Ohmic L-mode" if auto_regime == "L" else ("+".join(on) + " H-mode").strip()
    else:
        auto_regime, auto_desc = "", ""

    regime, source = auto_regime, "heating power (ECRH + NBI below ohmic = L-mode, else H-mode)"
    det = detect_elms(m)
    on = [n for n, k in (("NBI", "nbi"), ("ECRH", "ecrh")) if pm[k] > AUX_MIN_POWER and pm[k] >= 0.2 * aux]
    if det["n_available"] > 0:                             # decided from the data: ELMs or not
        info["elmy"] = int(det["elmy"])
        info["elm_detection"] = det["summary"]
        if det["elmy"]:
            info["elm_frequency"] = det["frequency"]
            if det.get("energy"):
                info["elm_energy_drop"] = -det["energy"]["mean_drop"]          # [J], mean W_MHD loss per ELM
                info["elm_energy_tstat"] = det["energy"]["tstat"]
            regime, source = "H", "ELM detection"
            auto_desc = "ELMy H-mode" + (f" ({'+'.join(on)})" if on else "")
        else:
            regime, source = "L", "ELM detection (no ELMs)"
            auto_desc = ("L-mode" if pm["ohmic"] + aux == 0 else
                         "Ohmic L-mode" if aux < pm["ohmic"] else "heated L-mode (no ELMs)")
        auto_regime = regime
    if explicit.get("regime"):
        regime, source = explicit["regime"].strip().upper()[:1], "SHOTINFO"
    elif "description" in explicit:
        d = explicit["description"].upper().replace(" ", "")
        guess = "H" if "H-MODE" in d or "HMODE" in d else "L" if "L-MODE" in d or "LMODE" in d else ""
        if guess:
            regime, source = guess, "SHOTINFO description"
    if REGIME_OVERRIDE:
        regime, source = REGIME_OVERRIDE, "command line"
    if regime:
        info["regime"], info["regime_source"] = regime, source
    if det["n_available"] > 0 and regime and regime != ("H" if det["elmy"] else "L"):
        print(f"  WARNING: regime {regime} ({source}) disagrees with the ELM detection "
              f"({'ELMs found' if det['elmy'] else 'no ELMs'})")
    desc = explicit.get("description") or (auto_desc if regime == auto_regime else
                                           {"L": "L-mode", "H": "H-mode"}.get(regime, ""))
    if desc:
        info["description"] = desc
    return info


# Output (kind, name) of each heating trace; the struct is gdat(shot,'powers') (heating.ohm, .ec, .nbi1, .nbi2,
# .dnbi, each with .t and .data; the MHD terms heating.t_MHD/EMHD and t_dMHD/dEMHD are added by fetch_shot_data)
HEATING_NBI = ("nbi1", "nbi2", "dnbi")                      # kept separate in the database (power_nbi1, ...)
HEATING_SOURCES = [("power", "ohmic"), ("power", "ecrh")] + [("power", n) for n in HEATING_NBI] \
                  + [("energy", "mhd"), ("power", "mhd")]


def heating_traces(h):
    """{(kind, name): (t, data)} of the traces present in the heating struct h (empty ones are left out).
    ECRH = total of the gyrotrons (last column of heating.ec.data)."""
    out = {}

    def put(key, t, p):
        t, p = np.asarray(t, float).ravel(), np.asarray(p, float)
        if p.ndim == 2:                                      # (time, gyrotron #1..N, total): keep the total
            p = p[:, -1] if p.shape[0] == t.size else p[-1, :]
        p = p.ravel()
        if t.size and p.size:
            out[key] = (t, p)

    def sub(name, field="data"):
        o = getattr(h, name, None)
        return (getattr(o, "t", []), getattr(o, field, [])) if o is not None else ([], [])

    for key, name in (("ohmic", "ohm"), ("ecrh", "ec"), ("nbi1", "nbi1"), ("nbi2", "nbi2"), ("dnbi", "dnbi")):
        put(("power", key), *sub(name))
    for key, tn, dn in (("energy", "t_MHD", "EMHD"), ("power", "t_dMHD", "dEMHD")):
        if hasattr(h, tn) and hasattr(h, dn):
            if np.size(getattr(h, tn)) != np.size(getattr(h, dn)):
                print(f"  WARNING: heating {tn} ({np.size(getattr(h, tn))} stamps) and {dn} "
                      f"({np.size(getattr(h, dn))} values) differ in length: {key}_mhd not stored")
                continue
            put((key, "mhd"), getattr(h, tn), getattr(h, dn))
    return out


def mean_power(p, t, t0=None, t1=None):
    """Mean of the raw signal p(t) over [t0, t1] = integral (trapezoid) / (t1 - t0).

    The signal is clipped to the window with linear interpolation at the edges, and
    taken as zero where the trace does not cover the window. NaN samples are skipped."""
    t0, t1 = T_START if t0 is None else t0, T_END if t1 is None else t1
    p, t = align(np.asarray(p, float).ravel(), np.asarray(t, float).ravel())
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    if t.size < 2:
        raise Missing("NBI trace too short")
    a, b = max(t0, t[0]), min(t1, t[-1])
    if b <= a:
        return 0.0                                          # beam off during the window
    inside = (t > a) & (t < b)
    tt = np.concatenate([[a], t[inside], [b]])
    pp = np.concatenate([[np.interp(a, t, p)], p[inside], [np.interp(b, t, p)]])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 renamed trapz
    return float(trapezoid(pp, tt) / (t1 - t0))


def frame_average(p, t):
    """Mean of the raw signal p(t) over contiguous bins, one per frame of the active grid: the bins are bounded
    by the midpoints between the frames (and by T_START / T_END at the ends), so they tile the window and
    the stored trace integrates to the energy of the raw one. Used for chopped beams, whose pulses a window
    narrower than the frame spacing would alias (mean_power does the clipping and the integral)."""
    edges = np.concatenate([[T_START], 0.5 * (T_FRAMES[1:] + T_FRAMES[:-1]), [T_END]])
    return np.array([mean_power(p, t, a, b) for a, b in zip(edges[:-1], edges[1:])])


def d_heating(m):
    """heating/{time, power_{ohmic,ecrh,nbi1,nbi2,dnbi,mhd}, energy_mhd, step_*}, all on the common frames.

    Sources absent from the struct (or empty, e.g. NBI2 when it did not fire) are simply left out."""
    h = need_available(get(m, "heating"), "heating")
    out = {}                                                  # units (W, J) ASSUMED: see UNITS
    # step_<quantity>: native step of each trace [s]; the stored 'power_mhd' / 'energy_mhd' are
    # interpolated to the database grid, so they are not resolved below their native step
    for (kind, src), (tt, pp) in heating_traces(h).items():
        if np.nanmin(tt) > T_START + 1e-6 or np.nanmax(tt) < T_END - 1e-6:
            print(f"  WARNING: heating {kind}_{src} covers {np.nanmin(tt):.3f}-{np.nanmax(tt):.3f} s only, "
                  f"the database window is {T_START}-{T_END} s: NaN outside "
                  f"(fetch it over the same window: build_pex_database 'Window')")
        out["time"] = T_FRAMES                               # one time axis for all sources
        out[f"step_{kind}_{src}"] = native_step(tt)          # [s] native sampling step of this trace
        if src == "dnbi" and MODE != "elm":                  # L-mode: the chopped diagnostic beam (24 ms period) would
            out[f"{kind}_{src}"] = frame_average(pp, tt)     # alias against 10 ms windows 25 ms apart: average each frame
            out[f"{kind}_{src}_averaging"] = (               # over its whole bin instead (ELM mode: 0.2 ms grid, resolved)
                "mean over the whole frame (bins between the frame midpoints), not the usual window: the beam is "
                "chopped with a period of about 24 ms")
        else:
            out[f"{kind}_{src}"] = resample(pp, tt, 0)       # time trace (window average)
    if "time" not in out:
        raise Missing("no heating sources")
    return out


DSS_LINES = ("CIII_trip", "CII_6582", "D3_2")   # lines to extract from EdgeData.DSS (D3_2 = D-alpha)
DSS_TI_LINE = "CIII_trip"                  # Ti, Ti_err are fitted on this line: stored as <line>/t_i/{data, error}
DSS_Z_CHANNELS = 30                         # geom.rLos/zLos: column 0 is a (0,0) placeholder


def d_dss(m):
    """Divertor spectroscopy, EdgeData.DSS -> spectrometer_visible/divertor_spectrometer/system_<N>, laid out like camera_visible:

      system_<N>/{time, r, z, line_of_sight/{first_point, second_point}/{r, z},
                  spectral_line/<line>/{emissivity, t_i/{data, error}}}

    Only the lines in DSS_LINES are read, and only from systems where they hold data (not all NaN inside the
    time window): a system or line that is all NaN is unavailable and is not saved. The ion temperature
    (Ti, Ti_err) is stored as t_i inside the line it is fitted on (DSS_TI_LINE), from any system that has it.
    The line of sight is stored in every system (today it is the same for all). Slow diagnostic (6-15 ms
    sampling): linear interpolation, as for CXRS. Arrays are (channel, t)."""
    D = need_available(get(get(m, "EdgeData"), "DSS"), "DSS")
    out, have = {}, set()
    g = getattr(D, "geom", None)
    los = None
    if g is not None and np.shape(g.rLos) == (2, DSS_Z_CHANNELS + 1):
        rl, zl = np.asarray(g.rLos, float)[:, 1:], np.asarray(g.zLos, float)[:, 1:]
        los = {"first_point": {"r": rl[0], "z": zl[0]},     # at the port
               "second_point": {"r": rl[1], "z": zl[1]}}    # on the wall
    for name in [n for n in D._fieldnames if n.startswith("sys")]:
        so = getattr(D, name)
        key = "system_" + name[3:]
        if getattr(so, "available", 1) == 0 or not hasattr(so, "t"):
            out[key] = Missing_group("system not available")
            continue
        lines = {}
        for f in DSS_LINES:
            if hasattr(so, f):
                a = resample_slow(getattr(so, f), so.t, 1)
                if np.isfinite(a).any():                   # all-NaN = unavailable
                    # no unit stored in the source: the values are not photons/m^3 (see camera_visible)
                    lines[f] = {"emissivity": a, "emissivity_units": "unknown"}
                    have.add(f)
        if hasattr(so, "Ti"):
            ti = resample_slow(so.Ti, so.t, 1)
            if np.isfinite(ti).any():
                t_i = {"data": ti}
                if hasattr(so, "Ti_err"):
                    t_i["error"] = resample_slow(so.Ti_err, so.t, 1)
                lines.setdefault(DSS_TI_LINE, {})["t_i"] = t_i
                have.add("Ti")
        if not lines:
            out[key] = Missing_group("no data (all NaN) for " + ", ".join(DSS_LINES))
            continue
        out[key] = {"time": T_FRAMES, "r": resample_slow(so.R, so.t, 1),
                    "z": resample_slow(so.Z, so.t, 1), **({"line_of_sight": los} if los else {}),
                    "spectral_line": lines, **sample_info(so.t)}
    if not any(isinstance(v, dict) for v in out.values()):
        raise Missing("no DSS system has data for " + ", ".join(DSS_LINES))
    none = [ln for ln in DSS_LINES if ln not in have]
    if none:
        out["lines_without_data"] = ",".join(none)
    return out


PD_NOT_INSTALLED = "not installed"

# Photodiode lines of sight in the poloidal plane, (R, Z) [m], as the DSS: first_point at the port, second_point on the
# wall (R = PD_WALL_R). Each view is a line through the centre of its port (the views are collimated, the line is
# their approximate centre):
#   top-down (PD1, PD11-18): vertical, through the centre of the VIR port (R = 0.88, Z = 0.79), down to the floor;
#   lateral (PD2, 3, 4 / 7 / 8): through the centre of the bolometer aperture of the same port (UL, ML, DIV), with the
#   inclination read off the PD layout sketch (about 1 degree): 2 looks down, 3 horizontal, 4 up, 7 horizontal,
#   8 down. The port of PD8 (bottom lateral) is assumed to be the DIV one.
# Channels 5, 6 (lower fan of the sketch), 9 and 10 are not installed.
PD_WALL_R = 0.600
PD_FLOOR_Z = -0.77


def _pd_los(r1, z1, r2, z2):
    return {"first_point": {"r": np.array([r1]), "z": np.array([z1])},     # (1,) arrays: datasets, like the DSS
            "second_point": {"r": np.array([r2]), "z": np.array([z2])}}


def _pd_lateral(rp, zp, down_deg):
    """Line through the port centre (rp, zp) looking `down_deg` degrees below the horizontal, to the wall."""
    return _pd_los(rp, zp, PD_WALL_R, round(zp - (rp - PD_WALL_R) * np.tan(np.radians(down_deg)), 3))


PD_LOS = {i: _pd_los(0.88, 0.79, 0.88, PD_FLOOR_Z) for i in (1, 11, 12, 13, 14, 15, 16, 17, 18)}
PD_LOS.update({2: _pd_lateral(1.216, 0.455, 13.8), 3: _pd_lateral(1.216, 0.455, 0.0),
               4: _pd_lateral(1.216, 0.455, -13.2), 7: _pd_lateral(1.216, -0.002, 0.0),
               8: _pd_lateral(1.168, -0.482, 12.4)})


def pd_line_name(atom, wl):
    """Photodiode filter -> spectral-line group name: ('C-III', 465.1) -> 'CIII_465p1nm'; D at 656.3 nm -> 'D_alpha'."""
    atom = str(atom).strip()
    if atom == "D" and abs(float(wl) - 656.3) < 0.5:
        return "D_alpha"
    a = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", atom.replace("-", ""))).strip("_")
    return f"{a}_{float(wl):g}nm".replace(".", "p")


def d_pd(m):
    """Photodiodes, PDdata (pd_get_data) -> spectrometer_visible/photodiode/system_<N>, laid out like the DSS:

      system_<N>/{time, line_of_sight/{description}, spectral_line/<line>/{photon_count, species, wavelength}}

    One system per installed photodiode (channels whose line of sight is 'Not Installed' are not saved).
    `photon_count` is in photon/s (units of the source) and is a bin average of the 200 kHz signal (no aliasing),
    on the fast grid; `photon_count_max` is the maximum of the native samples in each bin (the ELM spike);
    there is no `elm_average`: the fast trace and `elm/time_onset` give any ELM-synchronised average. `line_of_sight` holds the text `description` and, for the channels in PD_LOS, the poloidal
    `first_point` (port) and `second_point` (wall) {r, z} [m], (1,) arrays: a line through the centre of the port (see PD_LOS). Arrays are (t,)."""
    P = get(m, "PDdata")
    t = np.asarray(get(P, "t"), float).ravel()
    names = [n for n in P._fieldnames if re.fullmatch(r"pd\d+", n)]
    los, wl, atom = (np.atleast_1d(getattr(P, f)) for f in ("los", "wl", "atom"))
    unit = clean_unit(getattr(getattr(P, "units", None), "signal", ""), "photon/s")
    keep = (t >= T_START - 2 * WINDOW) & (t <= T_END + 2 * WINDOW)    # work on the window only (700 000 samples)
    if not keep.any():
        raise Missing("no samples in the time window")
    out, skipped = {}, []
    for n in sorted(names, key=lambda n: int(n[2:])):
        i = int(n[2:])
        if i > len(los) or str(los[i - 1]).strip().lower() == PD_NOT_INSTALLED:
            skipped.append(i)
            continue
        y = np.asarray(getattr(P, n), float).ravel()
        a = resample(y[keep], t[keep], 0, method="mean")
        if not np.isfinite(a).any():
            out[f"system_{i}"] = Missing_group("no data (all NaN)")
            continue
        yw = y[keep][np.isfinite(y[keep])]
        if np.median(yw) <= 0 or np.ptp(np.percentile(yw, (5, 95))) == 0:
            # a photon rate is positive: a non-positive median (or a flat trace) is only an offset, e.g. pd7 in
            # 2022-2026 shots (flat at about -1e8 photon/s): a dead channel, not saved
            out[f"system_{i}"] = Missing_group(f"no signal (median {np.median(yw):.2g} {unit}, flat/negative offset)")
            print(f"  photodiode pd{i} ({str(los[i - 1]).strip()}): no signal (median {np.median(yw):.2g}): dropped")
            continue
        line = {"photon_count": a, "photon_count_units": unit,
                "photon_count_max": window_max(y[keep], t[keep], T_FRAMES, WINDOW), "photon_count_max_units": unit,
                "species": str(atom[i - 1]).strip(), "wavelength": float(wl[i - 1]), "wavelength_units": "nm"}
        out[f"system_{i}"] = {
            "time": T_FRAMES,
            "line_of_sight": {"description": str(los[i - 1]).strip(), **PD_LOS.get(i, {})},
            "spectral_line": {pd_line_name(atom[i - 1], wl[i - 1]): line}}
    if not any(isinstance(v, dict) for v in out.values()):
        raise Missing("no installed photodiode has data")
    if skipped:
        out["channels_not_installed"] = ",".join(map(str, skipped))
    return out


DIAGNOSTICS = {"BOLO": d_bolo, "FIR": d_fir, "VALVE": d_valve, "TS": d_ts,
               "LP": d_lp, "IR": d_ir, "BAR": d_bar, "APG": d_apg,
               "MANTIS": d_mantis, "LIUQE": d_liuqe, "CXRS": d_cxrs,
               "DSS": d_dss, "PD": d_pd, "WALL": d_wall, "HEATING": d_heating}


# where each diagnostic stores the shot number it was loaded for
SHOT_SOURCES = {
    "BOLO": lambda m: m.EdgeData.shot, "VALVE": lambda m: m.EdgeData.shot,
    "IR": lambda m: m.EdgeData.shot, "BAR": lambda m: m.EdgeData.shot,
    "APG": lambda m: m.EdgeData.shot, "MANTIS": lambda m: m.EdgeData.shot,
    "TS": lambda m: m.EdgeData.TS.shot, "LIUQE": lambda m: m.EdgeData.LIUQE.shot,
    "FIR": lambda m: m.FIRdata.shot, "LP": lambda m: m.LPdata.shot,
    "CXRS": lambda m: m.CXRSdata.shot, "HEATING": lambda m: m.heating.shot,
    "DSS": lambda m: m.EdgeData.shot,
}


class Missing_group(dict):
    """Placeholder for an unavailable sub-group (e.g. IR/VIR)."""
    def __init__(self, reason):
        super().__init__()
        self.reason = reason


# TCV diagnostic -> (IMAS IDS name, sub-group inside the IDS or None).
# Several TCV diagnostics can feed the same IDS (barometry: BAR + APG).
IDS_MAP = {
    "BOLO": ("bolometer", None),
    "FIR": ("interferometer", None),
    "VALVE": ("gas_injection", None),
    "TS": ("thomson_scattering", None),
    "LP": ("langmuir_probes", None),
    "IR": ("camera_ir", None),                  # sub-groups horizontal_camera (HIR), vertical_camera (VIR)
    "BAR": ("barometry", "baratron_gauges"),
    "APG": ("barometry", "pressure_gauges"),
    "MANTIS": ("camera_visible", None),         # sub-group camera_<n>, lines in camera_<n>/spectral_line/<line>
    "LIUQE": ("equilibrium", None),
    "CXRS": ("charge_exchange", None),
    "DSS": ("spectrometer_visible", "divertor_spectrometer"),
    "PD": ("spectrometer_visible", "photodiode"),               # fast filtered photodiodes (D-alpha: ELM monitor)
    "WALL": ("wall", None),                     # from the user-supplied wall struct
    "HEATING": ("heating", None),               # not a single IDS (ec_launchers, nbi, summary)
}


ELM_W_PRE = 1.0e-3             # [s] W_MHD before the onset (mean over this interval) ...
ELM_W_POST = 3.0e-3            # [s] ... minus its minimum within this time after the onset = the ELM energy loss


def elm_delta_w(db):
    """Energy lost by each ELM [J], array over the ELMs of `ELM` (NaN where it cannot be determined): the mean of
    W_MHD (heating/energy_mhd on the fast grid) in the ELM_W_PRE before the onset minus its minimum in the
    ELM_W_POST after it. Empty if there is no W_MHD."""
    h = db.get("heating")
    if not (isinstance(h, dict) and not isinstance(h, Missing_group) and "energy_mhd" in h and "time" in h):
        return None
    t, w = np.asarray(h["time"], float), np.asarray(h["energy_mhd"], float)
    dw = np.full(ELM["onsets"].size, np.nan)
    for i, o in enumerate(ELM["onsets"]):
        if not np.isfinite(o):
            continue
        pre = w[(t >= o - ELM_W_PRE) & (t < o)]
        post = w[(t >= o) & (t < o + ELM_W_POST)]
        if pre.size >= 3 and post.size >= 10 and np.isfinite(pre).all() and np.isfinite(post).all():
            dw[i] = pre.mean() - post.min()
    return dw if np.isfinite(dw).any() else None


def elm_group(db=None):
    """Top-level `elm` group: the ELM list (peak and onset times, amplitude, energy), the stationary interval of the
    ELM averages, and the time since the last / to the next ELM onset on the slow and fast frames."""
    e = ELM
    grids = {"slow": GRIDS["slow"][0], "fast": GRIDS["fast"][0]}
    out = {"time_peak": e["peaks"], "time_onset": e["onsets"], "amplitude": e["amplitude"],
           "in_interval": e["in_interval"].astype(np.uint8),
           "interval": np.array(e["interval"]),
           "reference_signal": e["reference"], "onsets_refined": e["n_refined"],
           "onset_definition": (f"{elm_sync.ONSET_FRAC:g} of the way from the lowest point of the {elm_sync.SMOOTH * 1e3:g} ms-"
                                f"smoothed reference signal in the {elm_sync.LOOKBACK * 1e3:g} ms before the peak to the peak"),
           "pre": elm_sync.PRE, "post": elm_sync.POST,
           "windows": {"elm": np.array(elm_sync.ELM_WINDOW), "inter_elm": np.array(elm_sync.INTER_ELM_WINDOW),
                       "units": "s",
                       "description": "default windows of the `elm_analysis` groups, relative to the ELM onset: elm = "
                                      "[start, end] after the onset; inter_elm = [after the previous onset, before the "
                                      "next onset]; samples in neither (the recovery) are not stored"},
           "affected_description": "elm_affected flags: an ELM overlaps the sample between `pre` before the onset and "
                                   "`post` after it"}
    dw = elm_delta_w(db) if db is not None else None
    if dw is not None:
        out["delta_w_mhd"] = dw
        out["delta_w_mhd_units"] = "J"
        out["delta_w_mhd_description"] = (
            f"energy lost by each ELM (same order as time_onset): the mean of W_MHD in the {ELM_W_PRE * 1e3:g} ms before "
            f"the onset minus its minimum in the {ELM_W_POST * 1e3:g} ms after it; NaN where W_MHD is missing")
    for tier in ("slow", "fast"):
        out[tier] = {"time_since_elm": elm_sync.time_since_last(grids[tier], e["onsets"]),
                     "time_to_elm": elm_sync.time_to_next(grids[tier], e["onsets"]),
                     "description": f"time since the last / to the next ELM onset at each frame of the {tier} grid"}
    return out


def build(src, strict=False, mode="auto", t0=None, t1=None, dt_fast=2e-4, dt_slow=5e-3, mhd_file=None):
    """Convert the .mat into a dict of groups. mode: 'auto' (default) = ELM time base if the shot
    is an ELMy H-mode according to detect_elms(), else the default 40-frame base; 'default' / 'elm'
    force one of them (with a forced regime: --regime=H -> 'elm', --regime=L -> 'default')."""
    m = sio.loadmat(src, squeeze_me=True, struct_as_record=False)
    m = type("M", (), {k: v for k, v in m.items() if not k.startswith("__")})()
    if mhd_file:                                           # dW_MHD/dt fetched separately (ELMy shots only)
        mm = sio.loadmat(mhd_file, squeeze_me=True)
        if hasattr(m, "heating"):
            H = m.heating
            H.t_dMHD, H.dEMHD = mm["t_dMHD"], mm["dEMHD"]
            if "EMHD" in mm:                               # LIUQE W_MHD on the same time stamps (as fetch_shot_data.m
                if hasattr(H, "t_MHD") and hasattr(H, "EMHD"):   # does); the powers struct has no native W_MHD,
                    m._mhd_native = (np.asarray(H.t_MHD), np.asarray(H.EMHD))   # an old file's 1 ms one is kept for the ELM check
                H.t_MHD, H.EMHD = mm["t_dMHD"], mm["EMHD"]
        else:
            print("  WARNING: --mhd given but the source has no heating struct")
    det = detect_elms(m)
    if mode == "auto":
        mode = ("elm" if REGIME_OVERRIDE == "H" else "default") if REGIME_OVERRIDE else \
               ("elm" if det["elmy"] else "default")
        print(f"  ELM detection: {'ELMy H-mode' if det['elmy'] else 'no ELMs'} "
              f"({det['summary']}) -> {mode} time base")
    configure(mode, t0, t1, dt_fast, dt_slow)
    if MODE == "elm" and det["elmy"]:                      # where do the ELMs sit relative to the window?
        te = det["times"]
        inside = te[(te >= T_START) & (te <= T_END)]
        print(f"  ELM window {T_START}-{T_END} s: {inside.size} of {te.size} detected ELMs; first ELM at "
              f"{te.min():.3f} s" + (f"  -> the window starts {te.min() - T_START:.2f} s before the first ELM "
                                    f"(H-mode transition?); use --t0 to move it" if te.min() - T_START > 0.1 else ""))
    shot = int(get(get(m, "EdgeData"), "shot")) if hasattr(m, "EdgeData") else int(m.shot)
    setup_elm(det)
    db = {}
    for tcv, fn in DIAGNOSTICS.items():
        ids, sub = IDS_MAP[tcv]
        _METHOD_LOG.clear()
        set_grid("slow" if (MODE == "elm" and tcv in SLOW_DIAGNOSTICS) else "fast")
        set_hold(MODE == "elm" and tcv in HOLD_DIAGNOSTICS)
        try:
            res = fn(m)
        except Missing as e:
            res = Missing_group(str(e))
        except Exception as e:                             # corrupt/unexpected content
            if strict:
                raise
            import traceback
            fr = traceback.extract_tb(e.__traceback__)[-1]
            res = Missing_group(f"conversion failed: {type(e).__name__}: {e} "
                                f"[{os.path.basename(fr.filename)}:{fr.lineno} in {fr.name}]")
        if isinstance(res, Missing_group):
            print(f"  {ids}{'/' + sub if sub else ''} ({tcv}): unavailable ({res.reason})")
        else:
            used = {meth for meth, _ in _METHOD_LOG}
            if used and isinstance(res, dict) and "time_resampling" not in res:
                res["time_resampling"] = " + ".join(sorted(used))
            slow = [(meth, st) for meth, st in _METHOD_LOG if meth in ("interpolation", "nearest-sample hold")]
            if slow:
                print(f"  {ids}{'/' + sub if sub else ''}: native step {np.median([st for _, st in slow]) * 1e3:.1f} ms "
                      f"vs {WINDOW * 1e3:g} ms window -> {slow[0][0]}")
            # record the shot each diagnostic was read from; warn on any mismatch
            try:
                src_shot = int(SHOT_SOURCES[tcv](m))
            except Exception:
                src_shot = None                            # source has no shot field
            if src_shot is not None:
                res["source_shot"] = src_shot
                if src_shot != shot:
                    print(f"  WARNING: {ids} ({tcv}) shot {src_shot} != shot {shot}")
        if sub is None:
            db[ids] = res
            res["tcv_name"] = tcv
        else:                                              # several TCV sources in one IDS
            g = db.setdefault(ids, {})
            g[sub] = res
            g["tcv_name"] = ",".join(filter(None, [g.get("tcv_name"), tcv]))
    # an IDS fed only by unavailable sources is itself unavailable
    for ids, g in list(db.items()):
        subs = [v for v in g.values() if isinstance(v, (dict, Missing_group))]
        if not isinstance(g, Missing_group) and subs and all(isinstance(v, Missing_group) for v in subs):
            db[ids] = Missing_group("; ".join(f"{k}: {v.reason}" for k, v in g.items()
                                              if isinstance(v, Missing_group)))
            db[ids]["tcv_name"] = g["tcv_name"]
    set_grid("fast")                                       # root time base = fast grid
    set_hold(False)
    if ELM is not None:
        for ids, g in db.items():
            add_elm_flags(g, ids)
            if ids in HELD_ANALYSIS:
                add_held_analysis(g, ids)
        db["elm"] = elm_group(db)
    info = shot_info(m)
    info["_elm_times"] = detect_elms(m)["times"]
    return shot, db, info


# Units written as <name>_units next to every numeric dataset that has none yet. Keyed by dataset name;
# UNITS_BY_PARENT overrides it for a (parent group, name) pair. Entries in UNITS_ASSUMED are not stated by
# the source (guessed from the physics) and are marked with <name>_units_assumed = 1.
UNITS = {
    **{n: "m" for n in ("r", "z", "r_axis", "z_axis", "r_xpt", "z_xpt", "r_contour", "z_contour", "r_values",
                        "z_values", "r_mean", "z_mean", "width_x1", "width_x2")},
    "area": "m^2", "surface": "m^2", "time": "s", "time_sample": "s",
    "distance_separatrix_midplane": "m", "rho": "-",
    "power": "W", "total_power": "W", "power_tot": "W", "power_core": "W", "power_div": "W", "power_xpt": "W",
    "power_ohmic": "W", "power_ecrh": "W", "power_nbi1": "W", "power_nbi2": "W", "power_dnbi": "W", "power_mhd": "W", "energy_mhd": "J",
    "power_flux_perpendicular": "W/m^2", "power_flux_parallel": "W/m^2", "width": "m", "thickness": "m", "emissivity": "photons/m^3", "parallel_ion_velocity": "m/s", "emi": "W/m^3", "power_density": "W/m^3",
    **{n: "W" for n in ("power_radiated_inside_lcfs", "power_radiated_divertor", "power_radiated_xpoint",
                        "power_radiated_total")},
    "psi": "Wb", "psi_axis": "Wb",
    "n_e_average_inside_lcfs": "m^-3", "n_e": "m^-3", "t_e": "eV",
    "v_floating": "V", "j_i_saturation": "A/m^2", "j_i_saturation_sigma": "A/m^2",
    "j_i_saturation_inter_elm": "A/m^2", "j_i_saturation_max": "A/m^2", "j_i_saturation_mean": "A/m^2",
    "ion_saturation_current": "A", "power_flux_perpendicular_max": "W/m^2", "distance_separatrix_midplane_at_peak": "m",
    "r_at_peak": "m", "z_at_peak": "m", "photon_count_max": "photon/s", "native_step": "s",
    "time_peak": "s", "time_onset": "s", "time_since_elm": "s", "time_to_elm": "s", "time_since_onset": "s", "time_to_next_onset": "s", "time_since_elm_edges": "s",
    "interval": "s", "pre": "s", "post": "s", "recovery": "s",
    "j_i_parallel": "A/m^2", "j_i_parallel_sigma": "A/m^2", "b_field_angle": "deg", "Ti_err": "eV",
}
UNITS_BY_PARENT = {("n_e", "data"): "m^-3", ("n_e", "error"): "m^-3", ("t_e", "data"): "eV", ("t_e", "error"): "eV",
                   ("t_i", "data"): "eV", ("t_i", "error"): "eV",                          # ion temperature (DSS)
                   ("n_e_line_average", "data"): "m^-3", ("n_e_line_average", "error"): "m^-3",     # interferometer (line-averaged)
                   ("n_e_line", "data"): "m^-2", ("n_e_line", "error"): "m^-2",     # (line-integrated)
                   }
UNITS_ASSUMED = {"j_i_saturation_inter_elm", "j_i_saturation_max", "j_i_saturation_mean", "ion_saturation_current",
                 "power_flux_perpendicular", "power_flux_parallel", "total_power", "parallel_ion_velocity", "emi", "power_density", "brightness", "power_radiated_inside_lcfs",
                 "power_radiated_divertor", "power_radiated_xpoint", "power_radiated_total", "psi", "psi_axis", "j_i_saturation", "j_i_saturation_sigma", "j_i_parallel", "j_i_parallel_sigma", "b_field_angle", "Ti", "ni", "vi",
                 "v_floating", "Ti_err", "power_core", "power_div", "power_tot", "power_xpt", "power"}


def add_units(group):
    """Set <name>_units on every numeric dataset of `group` that has none (see UNITS)."""
    parent = group.name.rsplit("/", 1)[-1]
    for name, obj in group.items():
        if not isinstance(obj, h5py.Dataset) or obj.dtype.kind not in "fiu" or name + "_units" in group.attrs:
            continue
        u = UNITS_BY_PARENT.get((parent, name), UNITS.get(name))
        if u is None:
            continue
        group.attrs[name + "_units"] = u
        if name in UNITS_ASSUMED or (parent, name) in UNITS_BY_PARENT:
            group.attrs[name + "_units_assumed"] = 1


def write_h5(group, d):
    if "time" in d and "time_units" not in d:
        d = {**d, "time_units": "s"}                       # every time axis is in seconds
    for k, v in d.items():
        if isinstance(v, Missing_group):
            g = group.create_group(k)
            g.attrs["available"] = 0
            g.attrs["reason"] = v.reason
            for k2, v2 in v.items():                       # e.g. tcv_name
                g.attrs[k2] = v2
        elif isinstance(v, dict):
            g = group.create_group(k)
            g.attrs["available"] = 1
            write_h5(g, v)
        elif isinstance(v, str):
            group.attrs[k] = v
        elif np.ndim(v) == 0:
            group.attrs[k] = v
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
            group.create_dataset(k, data=np.array(v, dtype=h5py.string_dtype()))
        else:
            group.create_dataset(k, data=np.asarray(v), compression="gzip",
                                 compression_opts=4)
    add_units(group)


def convert(src, out_dir=".", strict=False, regime=None, mode="auto", t0=None, t1=None,
            dt_fast=2e-4, dt_slow=5e-3, mhd_file=None):
    """Convert one STRUCTexp .mat file into <out_dir>/shot_<shot>.h5; return the path.

    mode='auto'   : (default) ELM time base if the shot is an ELMy H-mode (detect_elms), else 'default'.
    mode='default': one 40-frame grid (L-mode, 0.6-1.6 s).
    mode='elm'    : fast grid (dt_fast: heating, valve, APG pressure gauges, photodiodes, IR power, ...) + slow grid
                    (dt_slow: the rest) on t0-t1 (default 0.6-1.2 s), plus the ELM layers (see README)."""
    global REGIME_OVERRIDE
    if regime:
        REGIME_OVERRIDE = regime.strip().upper()[:1]
    shot, db, info = build(src, strict, mode, t0, t1, dt_fast, dt_slow, mhd_file)
    elm_times = info.pop("_elm_times", np.array([]))
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"shot_{shot}.h5")
    with h5py.File(dst, "w") as f:
        f.attrs["shot"] = shot
        f.attrs["source_file"] = os.path.basename(src)
        f.attrs["time_mode"] = MODE
        f.attrs["t_start"], f.attrs["t_end_window"] = T_START, T_END
        if MODE == "elm":
            f.attrs["t_info"] = ("`t` = fast grid (heating, valve, APG pressure gauges, IR; frame centres [s]); all other "
                                 "diagnostics are on `t_slow` (their groups carry their own `t`); TS, CXRS, IR, "
                                 "MANTIS and DSS hold each sample on the nearest frames, see time_sample / measured")
            f.attrs["dt_fast"], f.attrs["dt_slow"] = GRIDS["fast"][1], GRIDS["slow"][1]
            f.create_dataset("t_slow", data=GRIDS["slow"][0])
            if elm_times.size:
                f.create_dataset("elm_times", data=elm_times)
        else:
            f.attrs["t_info"] = ("frame centres [s]; each value is the mean of the "
                                 "native samples in t +/- window/2")
        f.attrs["dt_frame"] = DT
        f.attrs["window"] = WINDOW
        for k, v in info.items():
            f.attrs[k] = v
        f.create_dataset("t", data=T_FRAMES)
        write_h5(f, db)
    print(f"wrote {dst}")
    return dst


def detect_only(src, regime=None):
    """Print 'ELMY=1' or 'ELMY=0' (+ the detection report) for a .mat file, without converting it.
    Used by build_pex_database.m to decide, before the slow LIUQE call, whether dEMHD is needed.
    A forced regime (--regime=H/L) decides directly."""
    if regime:
        print(f"ELMY={int(regime.strip().upper()[:1] == 'H')}  regime forced to {regime}")
        return
    m = sio.loadmat(src, variable_names=["EdgeData", "LPdata", "heating", "PDdata"], squeeze_me=True,
                    struct_as_record=False)
    m = type("M", (), {k: v for k, v in m.items() if not k.startswith("__")})()
    det = detect_elms(m)
    print(f"ELMY={int(det['elmy'])}  {det['summary']}")


def main(argv):
    strict = "--strict" in argv
    regime, mode, opts, mhd, detect = None, "auto", {}, None, "--detect" in argv
    for a in argv:
        if a.startswith("--regime="):                       # e.g. --regime=L (forces the regime label)
            regime = a.split("=", 1)[1]
        elif a == "--elm":                                  # force the ELM-resolved time base
            mode = "elm"
        elif a.startswith("--mode="):                       # auto (default) | default | elm
            mode = a.split("=", 1)[1]
        elif a.startswith("--mhd="):                        # .mat with t_dMHD, dEMHD (separate fetch)
            mhd = a.split("=", 1)[1]
        elif a.startswith("--elm-interval="):               # stationary interval of the ELM averages: t0,t1 [s]
            lo_, hi_ = a.split("=", 1)[1].split(",")
            globals()["ELM_INTERVAL"] = (float(lo_), float(hi_))
        elif a.startswith(("--t0=", "--t1=", "--dt-fast=", "--dt-slow=")):
            k, v = a[2:].split("=", 1)
            opts[k.replace("-", "_")] = float(v)
    args = [a for a in argv if not a.startswith("--")]
    src = args[0] if args else "STRUCTexp.mat"
    if detect:
        detect_only(src, regime)
        return
    out_dir = args[1] if len(args) > 1 else "."
    convert(src, out_dir, strict, regime, mode, mhd_file=mhd, **opts)


if __name__ == "__main__":
    main(sys.argv[1:])
