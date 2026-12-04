"""Match a recording's ENF trace against grid reference data.

Statistics borrowed from experimental physics: the peak correlation is converted to a
significance (sigma) against the empirical null of all other alignments, then corrected
for the look-elsewhere effect: searching a whole month gives chance many tries, so a
high peak somewhere is less surprising than the same peak at a pre-registered time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.stats import norm

from .reference import ReferenceSeries, iso


def _fill_nans(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64).copy()
    bad = ~np.isfinite(v)
    if bad.all():
        return np.zeros_like(v)
    if bad.any():
        idx = np.arange(len(v))
        v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
    return v


def sliding_pearson(ref: np.ndarray, q: np.ndarray, max_gap_frac: float = 0.1) -> np.ndarray:
    """Pearson correlation of q against every alignment in ref. NaN where ref has too many gaps."""
    m = len(q)
    if len(ref) < m:
        return np.array([])
    q = _fill_nans(q)
    qz = (q - q.mean()) / (q.std() + 1e-12)
    valid = np.isfinite(ref)
    r = np.where(valid, ref, 0.0)
    r = np.where(valid, r, np.convolve(r, np.ones(5) / 5, mode="same"))  # soften single gaps
    c = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    c1, c2, cv = c(r), c(r * r), c(valid.astype(float))
    s1, s2, nv = c1[m:] - c1[:-m], c2[m:] - c2[:-m], cv[m:] - cv[:-m]
    mean = s1 / m
    var = np.maximum(s2 / m - mean ** 2, 1e-14)
    num = signal.oaconvolve(r, qz[::-1], mode="valid")  # overlap-add: ~2x faster for long references
    corr = num / (m * np.sqrt(var))
    corr[nv < (1 - max_gap_frac) * m] = np.nan
    return np.clip(corr, -1.0, 1.0)


def _corr_length(z: np.ndarray) -> float:
    """Decorrelation length (samples) of the correlation series: sets the look-elsewhere trials factor."""
    v = z[np.isfinite(z)]
    if len(v) < 50:
        return 1.0
    v = v - v.mean()
    n = min(len(v), 1 << 16)
    ac = signal.fftconvolve(v[:n], v[:n][::-1], mode="full")[n - 1:]
    ac /= ac[0] + 1e-12
    below = np.where(ac < np.exp(-1))[0]
    return float(max(1, below[0])) if below.size else float(n)


CHUNK = 86_400        # alignments scored per pass: a day of 1 s data, so memory stays flat however much is loaded
_CORR_LEN_N = 1 << 16  # samples of the null used to measure its correlation length (as before)


@dataclass
class MatchResult:
    best_start_ts: float     # UTC unix time at which the recording started
    peak_corr: float
    sigma: float             # local significance vs empirical null
    false_match_prob: float  # look-elsewhere corrected
    trials: float
    candidates: list[dict]
    search_from_ts: float
    ref_step_s: int
    n_points: int
    rmse_mhz: float
    ref: ReferenceSeries | None = None   # the span the best match lies in
    alignments_searched: int = 0

    def summary(self) -> dict:
        return {
            "best_start_utc": iso(self.best_start_ts),
            "peak_correlation": round(self.peak_corr, 3),
            "significance_sigma": round(self.sigma, 1),
            "false_match_probability": float(f"{self.false_match_prob:.3g}"),
            "look_elsewhere_trials": int(self.trials),
            "points_compared": self.n_points,
            "alignments_searched": self.alignments_searched,
            "reference_resolution_s": self.ref_step_s,
            "residual_rmse_mhz": round(self.rmse_mhz, 2),
            "top_candidates": self.candidates,
        }


def _top_distinct(corr: np.ndarray, sep: int, k: int = 3) -> list[int]:
    """Indices of the k highest correlations at least sep apart (greedy, highest first)."""
    fin = np.where(np.isfinite(corr), corr, -2.0)
    pool = min(len(fin), 2048)
    idx = np.argpartition(-fin, pool - 1)[:pool] if pool < len(fin) else np.arange(len(fin))
    picked: list[int] = []
    for j in idx[np.argsort(-fin[idx])]:
        if fin[j] <= -2.0 or len(picked) >= k:
            break
        if all(abs(int(j) - c) > sep for c in picked):
            picked.append(int(j))
    return picked


class _Scan:
    """Running totals for one search: the peak, the null distribution's moments, the first stretch
    of the null (for its correlation length) and the best few candidates. Lets a search of many
    months run a day at a time and still give the same statistics as one pass over everything."""

    def __init__(self, m: int):
        self.m, self.excl = m, max(m, 30)
        self.best: tuple | None = None          # (corr, span, alignment)
        self.n = 0; self.s1 = 0.0; self.s2 = 0.0; self.total = 0
        self.head: list[tuple] = []             # (span, first alignment, z) until enough null is kept
        self.head_n = 0
        self.cands: list[tuple] = []            # (corr, start ts of alignment)

    def add(self, span: int, ref: ReferenceSeries, a0: int, corr: np.ndarray) -> None:
        self.total += len(corr)
        fin = np.isfinite(corr)
        if not fin.any():
            return
        z = np.arctanh(np.clip(corr, -0.999999, 0.999999))
        zf = z[fin]
        self.n += zf.size; self.s1 += float(zf.sum()); self.s2 += float(np.dot(zf, zf))
        if self.head_n < _CORR_LEN_N + 2 * self.excl + 64:
            self.head.append((span, a0, z)); self.head_n += zf.size
        k = int(np.nanargmax(corr))
        if self.best is None or corr[k] > self.best[0]:
            self.best = (float(corr[k]), span, a0 + k)
        for j in _top_distinct(corr, max(self.m // 2, 30)):
            self.cands.append((float(corr[j]), ref.t0 + (a0 + j) * ref.step_s))


def _windows(refs: list[ReferenceSeries], start_ts: float, end_ts: float, t_first: float, t_last: float):
    """Per span: the sample range [lo, hi) a search from start_ts to end_ts needs."""
    for si, r in enumerate(refs):
        lo = max(0, r.index_of(start_ts + t_first))
        hi = min(len(r), r.index_of(end_ts + t_last) + 1)
        if hi > lo:
            yield si, r, lo, hi


def match(trace_t: np.ndarray, trace_dev_hz: np.ndarray, refs: ReferenceSeries | list[ReferenceSeries],
          start_ts: float, end_ts: float, chunk: int = CHUNK) -> MatchResult:
    """Search for the recording's start time within [start_ts, end_ts], across one span or several.

    The reference is read a chunk at a time, so memory use depends on the chunk size, not on how many
    months are searched. Spans must share one resolution (forensics picks them that way)."""
    refs = [refs] if isinstance(refs, ReferenceSeries) else list(refs)
    if not refs:
        raise ValueError("No reference data to compare against.")
    step = refs[0].step_s
    if any(r.step_s != step for r in refs):
        raise ValueError("match() searches spans of one resolution at a time.")
    windows = list(_windows(refs, start_ts, end_ts, trace_t[0], trace_t[-1]))
    best_phase = None
    for phase in range(step):                      # coarse references: try each sub-step phase
        sel = np.arange(phase, len(trace_t), step)
        m = len(sel)
        if m < 8:
            continue
        q = trace_dev_hz[sel]
        scan = _Scan(m)
        for si, r, lo, hi in windows:
            for a0 in range(lo, hi - m + 1, chunk):
                a1 = min(a0 + chunk, hi - m + 1)
                corr = sliding_pearson(r.dev_hz[a0:a1 + m - 1], q)
                if corr.size:
                    scan.add(si, r, a0, corr)
        if scan.best is not None and (best_phase is None or scan.best[0] > best_phase[0].best[0]):
            best_phase = (scan, sel)
    if best_phase is None:
        raise ValueError("Not enough reference data in that window to compare against.")
    scan, sel = best_phase
    m = len(sel)
    q = trace_dev_hz[sel]
    peak, si, ak = scan.best
    ref = refs[si]
    start = ref.t0 + ak * step - trace_t[sel[0]]
    z_peak = float(np.arctanh(np.clip(peak, -0.999999, 0.999999)))

    # The null is every alignment except those overlapping the peak: rescore that neighbourhood and
    # take it out of the running totals.
    lo_s, hi_s = next((lo, hi) for i, _, lo, hi in windows if i == si)
    e0, e1 = max(lo_s, ak - scan.excl), min(hi_s - m, ak + scan.excl)
    ce = sliding_pearson(ref.dev_hz[e0:e1 + m], q)
    ze = np.arctanh(np.clip(ce[np.isfinite(ce)], -0.999999, 0.999999))
    n_null = scan.n - ze.size
    if n_null >= 30:
        s1, s2 = scan.s1 - float(ze.sum()), scan.s2 - float(np.dot(ze, ze))
        mu = s1 / n_null
        sd = float(np.sqrt(max(s2 / n_null - mu * mu, 0.0))) + 1e-12
        sigma = (z_peak - mu) / sd
        head = []
        for hs, a0, z in scan.head:
            if hs == si:
                z = z.copy()
                idx = np.arange(a0, a0 + len(z))
                z[np.abs(idx - ak) <= scan.excl] = np.nan
            head.append(z)
        L = _corr_length(np.concatenate(head))
        trials = max(1.0, n_null / L)
    else:  # tiny window: fall back to Fisher's analytic null with an effective sample size
        rho = np.corrcoef(q[:-1], q[1:])[0, 1] if m > 3 else 0.0
        n_eff = max(4.0, m * (1 - rho ** 2) / (1 + rho ** 2))
        sigma = z_peak * np.sqrt(n_eff - 3)
        trials = max(1.0, float(scan.total))
    p_local = norm.sf(sigma)
    p_global = float(-np.expm1(trials * np.log1p(-min(p_local, 1 - 1e-16))))

    # top distinct candidates across every chunk and span
    sep = max(m // 2, 30) * step
    cands: list[tuple] = []
    for c, ts in sorted(scan.cands, key=lambda x: -x[0]):
        if len(cands) >= 3:
            break
        if all(abs(ts - t2) > sep for _, t2 in cands):
            cands.append((c, ts))
    candidates = [{"start_utc": iso(ts - trace_t[sel[0]]), "correlation": round(c, 3)} for c, ts in cands]

    qc = q - np.nanmean(q)
    r = ref.dev_hz[ak:ak + m]
    rmse = float(np.sqrt(np.nanmean((qc - (r - np.nanmean(r))) ** 2)) * 1000)
    first = windows[0]
    return MatchResult(start, float(peak), float(sigma), p_global, trials, candidates,
                       first[1].t0 + first[2] * step - trace_t[sel[0]], step, m, rmse, ref, scan.total)


def segment_consistency(trace_t: np.ndarray, trace_dev_hz: np.ndarray, ref: ReferenceSeries,
                        start_ts: float, seg_s: int = 60, hop_s: int = 30) -> list[dict]:
    """Re-match each minute of the recording on its own.

    In an unedited recording every segment lands at its expected offset. If audio was cut
    out, later segments land late by the length of the cut; if it was reordered, segments
    land out of order; if material was inserted from elsewhere, those segments match nothing.
    """
    if ref.step_s != 1:
        return []  # needs 1-second reference data
    dur = int(trace_t[-1] - trace_t[0])
    seg_s = min(seg_s, max(20, dur // 3))
    hop_s = max(10, min(hop_s, seg_s // 2))
    out = []
    search = max(180, dur + 120)
    for a in range(0, max(1, dur - seg_s + 1), hop_s):
        sel = (trace_t - trace_t[0] >= a) & (trace_t - trace_t[0] < a + seg_s)
        q = trace_dev_hz[sel]
        if len(q) < 15 or np.nanstd(q) < 1e-4:
            continue
        t_first = trace_t[sel][0]
        expected = start_ts + t_first
        i0, w = ref.window(expected - search, expected + search + len(q))
        corr = sliding_pearson(w, q)
        if corr.size == 0 or not np.isfinite(corr).any():
            continue
        k = int(np.nanargmax(corr))
        found = ref.t0 + (i0 + k) - 0.0
        delta = float(found - expected)
        k0 = ref.index_of(expected) - i0
        c0 = float(corr[k0]) if 0 <= k0 < len(corr) and np.isfinite(corr[k0]) else float("nan")
        cb = float(corr[k])
        if (abs(delta) <= 3 and cb >= 0.6) or (np.isfinite(c0) and c0 >= 0.75 and cb - c0 < 0.06):
            status = "in place"
        elif cb >= 0.8 and abs(delta) > 3 and (not np.isfinite(c0) or cb - c0 >= 0.08):
            status = "displaced"
        else:
            status = "unverifiable"
        out.append({"from_s": round(float(t_first - trace_t[0]), 1), "to_s": round(float(t_first - trace_t[0] + len(q)), 1),
                    "corr_at_expected": None if not np.isfinite(c0) else round(c0, 2),
                    "best_corr": round(cb, 2), "offset_s": round(delta, 1), "status": status})
    return out
