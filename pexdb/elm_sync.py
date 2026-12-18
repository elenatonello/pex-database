"""ELM timing, ELM flags and ELM-synchronised averages (plain numpy, used by build_database.py).

Definitions (all times in seconds)
  peak     time of the ELM spike in the reference signal (photodiode D-alpha when there is one)
  onset    start of the rise: first time after the lowest point of the signal in the (up to) 3 ms before
           the peak at which the (0.1 ms-smoothed) signal exceeds baseline + ONSET_FRAC * (peak - baseline)
  amplitude  peak - baseline [units of the reference signal]
An ELM "affects" a sample if the sample's integration interval overlaps [onset - PRE, onset + POST].

ELM-synchronised average: every sample is given the time tau from the onset of the nearest ELM
  tau < 0   sample up to -TAU_BEFORE before an onset; used only if the previous ELM was >= RECOVERY earlier
  tau >= 0  sample after the last onset; used only if the next onset is more than PRE away
(so a sample is never counted for an ELM it is contaminated by the neighbour of), and averaged in the bins of
`edges` over the ELMs with onset in the chosen interval. Mean, standard deviation (over samples), number of samples and
of ELMs per bin; mean and std are NaN in bins reached by fewer than MIN_ELM ELMs.
"""
import warnings
import numpy as np

PRE = 0.5e-3              # [s] an ELM affects data from this long before its onset ...
POST = 4e-3               # [s] ... until this long after it (crash + recovery; DSS lags the ELM by 2-5 ms)
RECOVERY = 4e-3           # [s] a pre-ELM sample needs the previous ELM to be at least this far back
TAU_BEFORE = 2e-3         # [s] longest "before the ELM" time kept in the averages
ONSET_FRAC = 0.1          # onset: this fraction of the way from the baseline to the peak
LOOKBACK = 3e-3           # [s] the baseline is searched this far (at most) before the peak
SMOOTH = 0.1e-3           # [s] running mean applied to the reference signal for the onset
ELM_WINDOW = (0.1e-3, 0.7e-3)      # [s] ELM phase: onset +0.1 ms ... +0.7 ms = the peak (IR, D-alpha: rise starts at 0.1 ms,
                                   # maximum at 0.3 ms, back to 50 % of the excess at 0.7 ms)
INTER_ELM_WINDOW = (3e-3, 0.5e-3)  # [s] inter-ELM phase: from this long AFTER the previous onset to this long BEFORE the next
MIN_ELM = 5               # bins reached by fewer ELMs than this are set to NaN (n and n_elm are still stored)


def refine_onsets(t, y, peaks):
    """(onsets, amplitudes, peak_times) of the ELMs detected at `peaks` [s] in the trace y(t); the peak time is
    that of the maximum of the trace within -1 / +1.5 ms of the detection time (which is only the start of a 1 ms
    bin for slower signals). NaN where no onset can be found (flat signal, peak outside the trace)."""
    t, y = np.asarray(t, float).ravel(), np.asarray(y, float).ravel()
    peaks = np.sort(np.asarray(peaks, float).ravel())
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    on, amp, pkt = (np.full(peaks.size, np.nan) for _ in range(3))
    if t.size < 10 or not peaks.size:
        return on, amp, pkt
    dt = float(np.median(np.diff(t)))
    n = max(1, int(round(SMOOTH / dt)))
    ys = np.convolve(y, np.ones(n) / n, mode="same") if n > 1 else y
    for k, tp in enumerate(peaks):
        gap = tp - peaks[k - 1] if k else np.inf
        a0, a1 = np.searchsorted(t, tp - 1e-3), np.searchsorted(t, tp + 1.5e-3)      # the spike itself: the peak
        if a1 - a0 < 2 or not np.isfinite(y[a0:a1]).any():                            # time may be a coarse bin start
            continue
        ipk = a0 + int(np.nanargmax(y[a0:a1]))
        pk, tpk = y[ipk], t[ipk]
        pkt[k] = tpk
        look = min(LOOKBACK, 0.5 * gap)
        i0 = np.searchsorted(t, tpk - look)
        if ipk + 1 - i0 < 3:
            continue
        j = i0 + int(np.argmin(ys[i0:ipk + 1]))                  # lowest point before the peak
        base = ys[j]
        if not pk - base > 0:
            continue
        thr = base + ONSET_FRAC * (pk - base)
        up = np.flatnonzero(ys[j:ipk + 1] >= thr)
        if not up.size:
            continue
        i = j + up[0]
        if i > j and ys[i] != ys[i - 1]:                          # linear interpolation between samples
            f = (thr - ys[i - 1]) / (ys[i] - ys[i - 1])
            on[k] = t[i - 1] + f * (t[i] - t[i - 1])
        else:
            on[k] = t[i]
        amp[k] = pk - base
    return on, amp, pkt


def time_since_last(t, onsets):
    """Time since the last onset at or before each t [s] (NaN before the first)."""
    t, onsets = np.asarray(t, float), np.sort(np.asarray(onsets, float))
    j = np.searchsorted(onsets, t, side="right") - 1
    return np.where(j >= 0, t - onsets[np.clip(j, 0, max(onsets.size - 1, 0))] if onsets.size else np.nan, np.nan)


def time_to_next(t, onsets):
    """Time to the first onset after each t [s] (NaN after the last)."""
    t, onsets = np.asarray(t, float), np.sort(np.asarray(onsets, float))
    j = np.searchsorted(onsets, t, side="right")
    return np.where(j < onsets.size, onsets[np.clip(j, 0, max(onsets.size - 1, 0))] - t if onsets.size else np.nan, np.nan)


def affected(ts, window, onsets, pre=PRE, post=POST):
    """uint8 flag per sample time `ts` [s]: 1 if its integration interval [ts - window/2, ts + window/2]
    overlaps [onset - pre, onset + post] of any ELM. NaN times give 0."""
    ts = np.asarray(ts, float)
    onsets = np.sort(np.asarray(onsets, float))
    onsets = onsets[np.isfinite(onsets)]
    out = np.zeros(ts.shape, np.uint8)
    ok = np.isfinite(ts)
    if not onsets.size:
        return out
    lo = np.searchsorted(onsets, ts[ok] - window / 2 - post, side="left")     # onsets >= ts - w/2 - post
    hi = np.searchsorted(onsets, ts[ok] + window / 2 + pre, side="right")     # onsets <= ts + w/2 + pre
    out[ok] = (hi > lo).astype(np.uint8)
    return out


def assign(t, onsets, lo=-TAU_BEFORE):
    """For sample times t: (index of the ELM each belongs to, time from its onset tau, valid). See the module doc."""
    t, onsets = np.asarray(t, float), np.asarray(onsets, float)
    n = onsets.size
    j = np.searchsorted(onsets, t, side="right") - 1                 # last onset <= t  (-1: none)
    nxt = np.clip(j + 1, 0, max(n - 1, 0))
    prv = np.clip(j, 0, max(n - 1, 0))
    has_next, has_prev = (j + 1 < n), (j >= 0)
    tau_next = np.where(has_next, t - onsets[nxt], np.inf)           # <= 0
    tau_prev = np.where(has_prev, t - onsets[prv], np.inf)           # >= 0
    pre_elm = has_next & (tau_next >= lo) & (tau_next < 0)
    k = np.where(pre_elm, nxt, prv)
    tau = np.where(pre_elm, tau_next, tau_prev)
    valid = np.where(pre_elm, ~has_prev | (tau_prev >= RECOVERY), has_prev & (~has_next | (-tau_next > PRE)))
    valid &= np.isfinite(t) & np.isfinite(tau) & (n > 0)
    return k, tau, valid


def window_samples(t, onsets, in_interval, elm=ELM_WINDOW, inter=INTER_ELM_WINDOW, t_range=None):
    """Which native samples (times t) belong to the ELM phase and to the inter-ELM phase of the ELMs flagged by
    `in_interval` (same order as `onsets`).
      ELM phase:       onset + elm[0] <= t <= onset + elm[1] (a negative elm[0]: samples just before an onset belong
                       to that ELM)
      inter-ELM phase: previous onset + inter[0] <= t <= next onset - inter[1], for the previous ELM in the interval
    The ELM phase takes priority; the samples in neither window (the recovery) are dropped. Returns
    {"elm": {index, time_since_onset, elm_index}, "inter_elm": {index, time_since_onset, time_to_next_onset,
    elm_index}} with `index` into t and `elm_index` into `onsets` (as given). t_range = (t0, t1): only the samples in
    that time range (the stationary interval)."""
    t = np.asarray(t, float).ravel()
    onsets = np.asarray(onsets, float).ravel()
    ok = np.isfinite(onsets)
    order = np.flatnonzero(ok)[np.argsort(onsets[ok])]               # indices of `onsets`, sorted in time
    on = onsets[order]
    flag = np.asarray(in_interval, bool).ravel()[order]
    nxt = np.searchsorted(on, t, side="right")                       # first onset after t
    prv = nxt - 1                                                    # last onset at or before t
    big = np.inf
    dt_prev = np.where(prv >= 0, t - on[np.clip(prv, 0, None)], big) if on.size else np.full(t.size, big)
    dt_next = np.where(nxt < on.size, on[np.clip(nxt, None, on.size - 1)] - t, big) if on.size else np.full(t.size, big)
    in_elm_next = (dt_next <= -elm[0]) & (nxt < on.size)
    in_elm_prev = (dt_prev >= elm[0]) & (dt_prev <= elm[1]) & (prv >= 0)
    e_idx = np.where(in_elm_next, nxt, prv)                          # the ELM the sample is in (next one takes priority)
    is_elm = (in_elm_next | in_elm_prev)
    is_elm &= flag[np.clip(e_idx, 0, on.size - 1)] if on.size else False
    in_range = np.ones(t.size, bool) if t_range is None else (t >= t_range[0]) & (t <= t_range[1])
    is_elm &= in_range
    is_inter = (in_range & (~in_elm_next) & (~in_elm_prev) & (prv >= 0) & (nxt < on.size)
                & (dt_prev >= inter[0]) & (dt_next >= inter[1]))
    is_inter &= flag[np.clip(prv, 0, on.size - 1)] if on.size else False
    out = {}
    i = np.flatnonzero(is_elm)
    out["elm"] = {"index": i, "time_since_onset": t[i] - on[e_idx[i]], "elm_index": order[e_idx[i]]}
    j = np.flatnonzero(is_inter)
    out["inter_elm"] = {"index": j, "time_since_onset": dt_prev[j], "time_to_next_onset": dt_next[j],
                        "elm_index": order[prv[j]]}
    return out


def _stats(Y, sel):
    """mean, std, n of Y[..., sel] over the last axis, NaN-aware."""
    a = Y[..., sel]
    n = np.sum(np.isfinite(a), axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=-1), np.nanstd(a, axis=-1), n


def sync_average(t, arrays, onsets, in_interval, edges):
    """ELM-synchronised averages. `arrays`: {name: array whose LAST axis is time t}; `onsets`, `in_interval`: per ELM.
    Returns {"time_since_elm": centres, "time_since_elm_edges": edges, "all": {"n_elm": per bin,
    name: {"mean", "std", "n"}}}, or None if nothing can be averaged."""
    t = np.asarray(t, float).ravel()
    edges = np.asarray(edges, float)
    k, tau, valid = assign(t, onsets, lo=min(edges[0], -1e-12))
    inter = np.asarray(in_interval, bool)
    base = valid & inter[np.clip(k, 0, max(inter.size - 1, 0))] if inter.size else valid
    if not base.any():
        return None
    out = {"time_since_elm": 0.5 * (edges[:-1] + edges[1:]), "time_since_elm_edges": edges}
    g = {}
    nb = edges.size - 1
    n_elm = np.zeros(nb, np.uint16)
    stats = {nm: [np.full(Y.shape[:-1] + (nb,), np.nan) for _ in range(2)]
             + [np.zeros(Y.shape[:-1] + (nb,), np.uint32)] for nm, Y in arrays.items()}
    for b in range(nb):
        sel = base & (tau >= edges[b]) & (tau < edges[b + 1])
        if not sel.any():
            continue
        n_elm[b] = np.unique(k[sel]).size
        for nm, Y in arrays.items():
            m, sd, n = _stats(np.asarray(Y, float), sel)
            stats[nm][0][..., b], stats[nm][1][..., b], stats[nm][2][..., b] = m, sd, n
    g["n_elm"] = n_elm
    thin = n_elm < MIN_ELM
    for nm, (m, sd, n) in stats.items():
        m[..., thin], sd[..., thin] = np.nan, np.nan
        g[nm] = {"mean": m, "std": sd, "n": n}
    out["all"] = g
    return out
