"""Electrical Network Frequency (ENF) extraction.

Mains-powered equipment leaks a faint hum at the grid frequency (50 Hz in GB/Europe,
60 Hz in North America) and its harmonics into nearby recordings. The grid frequency
wanders by tens of millihertz from second to second, and that wander is the same
everywhere on one synchronous grid. Track it in a recording and you have a timestamp.

The hard part is everything else in the recording, above all speech: a man's voice puts
more energy on 100 and 150 Hz than the hum has. Three techniques keep the hum readable:

1. Clean-moment weighting. Speech is sparse in time and frequency: even mid-sentence, the
   low-frequency band around a harmonic is often quiet for a moment. Each harmonic's
   samples are weighted by the inverse of the local power in a band around it, which is
   the maximum-likelihood way to fit a steady tone in noise whose loudness changes. The
   estimate leans on pauses and gaps and barely hears the words.
2. Spectrum combining (Hajj-Ahmad, Garg & Wu, IEEE SPL 2013): each harmonic's spectrum is
   normalised by its own noise floor and the harmonics are added on a common frequency
   axis, so a tone present at several harmonics stands out where a voice at one does not.
3. Dynamic-programming tracking (Ojowu et al., IEEE TIFS 2012; Zhu et al., "Adaptive
   Multi-Trace Carving", 2020): instead of taking each frame's loudest peak, a Viterbi
   search finds the strongest path through the spectrogram that moves no faster than a
   grid frequency can. A voice harmonic sweeping past cannot pull the track away.

The same weighting makes grid detection and cut detection robust to speech.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

ANALYSIS_FS = 1000  # Hz; plenty for harmonics up to 180 Hz
CLEAN_BAND_HZ = (12.0, 3.0)  # weighting band around harmonic k: +-(12 + 3k) Hz, wide enough to hear a voice coming
CLEAN_SMOOTH_S = 0.12        # how quickly the weighting follows the voice: about a syllable
CLEAN_FLOOR_PCT = 10         # the quietest 10% of moments get full weight
ZOOM_BINS, ZOOM_HALF_HZ = 241, 0.6  # +-0.6 Hz around nominal (scaled per harmonic): 5 mHz bins
TRACK_MAX_STEP = 4           # the track may move at most 4 bins (20 mHz) per 1 s hop


def clean_weights(y: np.ndarray, fs: int, fc: float, harmonic: int = 1) -> np.ndarray:
    """Per-sample weight, 0..1, for estimating a tone at fc: high when the band around fc is quiet
    (only hum and room noise), low when a voice or anything else passes through it.

    The weight is the inverse of the local band power, normalised so the quietest moments get 1:
    for a sinusoid in Gaussian noise whose variance changes over time, weighting by inverse
    variance gives the maximum-likelihood frequency estimate."""
    hw = CLEAN_BAND_HZ[0] + CLEAN_BAND_HZ[1] * harmonic
    lo, hi = max(1.0, fc - hw), min(fs / 2 - 1.0, fc + hw)
    sos = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    p = uniform_filter1d(signal.sosfiltfilt(sos, y) ** 2, max(1, int(CLEAN_SMOOTH_S * fs)))
    floor = float(np.percentile(p, CLEAN_FLOOR_PCT)) + 1e-30
    return floor / np.maximum(p, floor)


def decimate(x: np.ndarray, sr: int, target: int = ANALYSIS_FS) -> tuple[np.ndarray, int]:
    if sr == target:
        return x, sr
    g = gcd(int(sr), target)
    return signal.resample_poly(x, target // g, int(sr) // g), target


# --------------------------------------------------------------------------- grid detection

def _band_snr_db(f: np.ndarray, p: np.ndarray, fc: float, peak_hw: float = 0.4, floor_hw: float = 3.0) -> float:
    peak = p[(f > fc - peak_hw) & (f < fc + peak_hw)]
    floor = p[(f > fc - floor_hw) & (f < fc + floor_hw) & ((f < fc - 1.0) | (f > fc + 1.0))]
    if peak.size == 0 or floor.size == 0:
        return float("-inf")
    return float(10 * np.log10(peak.max() / (np.median(floor) + 1e-30)))


def detect_grid(x: np.ndarray, sr: int) -> dict:
    """Which grid (50 or 60 Hz) left its hum here, and how strongly, per harmonic.

    Each harmonic is measured on the clean-moment-weighted signal, so speech doesn't bury it."""
    y, fs = decimate(x, sr)
    nper = min(len(y), 16 * fs)
    out = {}
    for nominal in (50, 60):
        out[nominal] = {}
        for k in (1, 2, 3):
            f, p = signal.welch(y * clean_weights(y, fs, k * nominal, k), fs=fs, nperseg=nper, noverlap=nper // 2)
            out[nominal][k] = _band_snr_db(f, p, k * nominal)
    best50 = max(out[50].values())
    best60 = max(out[60].values())
    nominal = 50 if best50 >= best60 else 60
    best = max(best50, best60)
    return {
        "nominal_hz": nominal if best >= 6.0 else None,
        "harmonic_snr_db": {str(k): round(v, 1) for k, v in out[nominal].items()},
        "other_grid_snr_db": {str(k): round(v, 1) for k, v in out[110 - nominal].items()},
        "best_snr_db": round(best, 1),
        "hum_detected": best >= 6.0,
    }


# --------------------------------------------------------------------------- frequency tracking

@dataclass
class ENFTrace:
    t: np.ndarray                 # seconds from start of recording (frame centres)
    f: np.ndarray                 # estimated grid frequency, Hz
    snr_db: np.ndarray            # per-frame quality
    nominal: int
    harmonics_used: list[int]
    harmonic_median_snr_db: dict
    hop_s: float
    frame_s: float
    spec: np.ndarray | None = field(default=None, repr=False)        # best-harmonic spectrogram
    spec_freqs: np.ndarray | None = field(default=None, repr=False)
    spec_harmonic: int = 1

    @property
    def deviation_mhz(self) -> np.ndarray:
        return (self.f - self.nominal) * 1000.0


def _quad_interp(spec: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sub-bin peak offset via parabolic interpolation on log power."""
    i = np.clip(idx, 1, spec.shape[1] - 2)
    rows = np.arange(spec.shape[0])
    a = np.log(spec[rows, i - 1] + 1e-30)
    b = np.log(spec[rows, i] + 1e-30)
    c = np.log(spec[rows, i + 1] + 1e-30)
    denom = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(np.abs(denom) > 1e-12, 0.5 * (a - c) / denom, 0.0)
    return i + np.clip(d, -0.5, 0.5)


def track_path(score: np.ndarray, max_step: int = TRACK_MAX_STEP) -> np.ndarray:
    """Viterbi search for the path through score[frame, bin] with the largest total that moves at
    most max_step bins between frames."""
    n_t, n_b = score.shape
    total = score[0].copy()
    back = np.zeros((n_t, n_b), dtype=np.int32)
    steps = np.arange(-max_step, max_step + 1)
    cols = np.arange(n_b)
    for i in range(1, n_t):
        cand = np.full((len(steps), n_b), -np.inf)
        for j, d in enumerate(steps):  # cand[j, b] = total of arriving at b from b - d
            if d >= 0:
                cand[j, d:] = total[:n_b - d]
            else:
                cand[j, :d] = total[-d:]
        a = cand.argmax(axis=0)
        back[i] = cols - steps[a]
        total = cand[a, cols] + score[i]
    path = np.empty(n_t, dtype=np.int32)
    path[-1] = int(total.argmax())
    for i in range(n_t - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def extract_enf(
    x: np.ndarray,
    sr: int,
    nominal: int,
    harmonics: tuple[int, ...] = (1, 2, 3),
    frame_s: float = 8.0,
    hop_s: float = 1.0,
    min_harmonic_snr_db: float = 4.0,
) -> ENFTrace:
    y, fs = decimate(x, sr)
    frame, hop = int(frame_s * fs), int(hop_s * fs)
    if len(y) < frame + hop:
        raise ValueError("Recording is too short: ENF analysis needs at least ~10 seconds of audio.")
    win = signal.windows.hann(frame, sym=False)
    starts = np.arange(0, len(y) - frame + 1, hop)
    t = (starts + frame / 2) / fs

    # 1. Zoomed spectra of each harmonic, from clean-moment-weighted samples. Every harmonic's band spans
    #    the same +-0.6 Hz of grid frequency, so bin i means the same grid frequency for each.
    white, med_snr, specs = {}, {}, {}
    for k in harmonics:
        f1, f2 = k * (nominal - ZOOM_HALF_HZ), k * (nominal + ZOOM_HALF_HZ)
        zf = signal.ZoomFFT(frame, [f1, f2], m=ZOOM_BINS, fs=fs, endpoint=True)
        yw = y * clean_weights(y, fs, k * nominal, k)
        sp = np.empty((len(starts), ZOOM_BINS))
        for c0 in range(0, len(starts), 128):  # chunk to bound memory on long files
            sl = starts[c0:c0 + 128]
            sp[c0:c0 + len(sl)] = np.abs(zf(np.stack([yw[s:s + frame] for s in sl]) * win, axis=-1)) ** 2
        white[k] = sp / (np.median(sp, axis=1, keepdims=True) + 1e-30)  # each frame over its own noise floor
        med_snr[k] = float(np.median(10 * np.log10(white[k].max(axis=1))))
        specs[k] = (sp.astype(np.float32), np.linspace(f1, f2, ZOOM_BINS))

    # 2. Combine the harmonics that carry hum (spectrum combining).
    used = [k for k in harmonics if med_snr[k] >= min_harmonic_snr_db] or [max(med_snr, key=med_snr.get)]
    combined = sum(white[k] for k in used) / len(used)

    # 3. Track: the strongest path that moves no faster than the grid can, then sub-bin refinement.
    path = track_path(np.log(combined))
    fi = _quad_interp(combined, path)
    f = nominal - ZOOM_HALF_HZ + fi * (2 * ZOOM_HALF_HZ) / (ZOOM_BINS - 1)
    rows = np.arange(len(path))
    frame_snr = 10 * np.log10(combined[rows, path] / (np.median(combined, axis=1) + 1e-30))

    best_k = max(used, key=lambda k: med_snr[k])
    return ENFTrace(
        t=t, f=f, snr_db=frame_snr, nominal=nominal, harmonics_used=used,
        harmonic_median_snr_db={str(k): round(v, 1) for k, v in med_snr.items()},
        hop_s=hop_s, frame_s=frame_s,
        spec=specs[best_k][0], spec_freqs=specs[best_k][1], spec_harmonic=best_k,
    )


# --------------------------------------------------------------------------- phase discontinuities

def phase_jumps(
    x: np.ndarray, sr: int, nominal: int, harmonic: int = 1,
    gap_s: float = 0.6, win_s: float = 1.5, z_thresh: float = 5.0, min_step_rad: float = 0.5, edge_s: float = 3.0,
    quiet_ratio: float = 2.5,
) -> list[dict]:
    """Find abrupt jumps in the phase of the hum: the signature of a cut or splice.

    A continuous recording carries a hum whose phase evolves smoothly. Cutting audio out
    and joining the ends almost always leaves a step in that phase. This check needs no
    grid reference data at all.

    Speech can fake a step: when a voice briefly outweighs the hum in the narrow band, the
    phase slips. So each step is marked "quiet" only if the band around the harmonic stayed
    quiet for the stretch the fits use (its power, smoothed over half a second, never above
    quiet_ratio times the recording's quiet level, apart from the splice's own brief click).
    phase_jumps_multi only accepts a cut that at least one harmonic saw in a quiet band. Cuts
    in the middle of speech are left to the timeline check in forensics.py.
    """
    y, fs = decimate(x, sr)
    fc = harmonic * nominal
    hw = 0.9 * harmonic
    sos = signal.butter(4, [fc - hw, fc + hw], btype="band", fs=fs, output="sos")
    a = signal.hilbert(signal.sosfiltfilt(sos, y))
    t = np.arange(len(a)) / fs
    ph = np.unwrap(np.angle(a)) - 2 * np.pi * fc * t
    env = np.abs(a)

    dec = 50  # 20 Hz phase samples
    n = len(ph) // dec
    p = ph[: n * dec].reshape(n, dec).mean(axis=1)
    e = env[: n * dec].reshape(n, dec).mean(axis=1)
    tp = (np.arange(n) + 0.5) * dec / fs
    rate = fs / dec
    g, w = int(gap_s * rate), int(win_s * rate)
    if n < 2 * (g + w) + 10:
        return []

    # Linear fits left and right of each point (closed form via cumulative sums), evaluated at the point.
    idx = np.arange(n, dtype=np.float64)
    c = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    S1, Sx, Sy, Sxx, Sxy = c(np.ones(n)), c(idx), c(p), c(idx * idx), c(idx * p)

    def fit_at(lo, hi, at):
        nn = S1[hi] - S1[lo]; sx = Sx[hi] - Sx[lo]; sy = Sy[hi] - Sy[lo]
        sxx = Sxx[hi] - Sxx[lo]; sxy = Sxy[hi] - Sxy[lo]
        den = nn * sxx - sx * sx
        b = (nn * sxy - sx * sy) / den
        a0 = (sy - b * sx) / nn
        return a0 + b * at

    i = np.arange(g + w, n - g - w)
    left = fit_at(i - g - w, i - g, i)
    right = fit_at(i + g, i + g + w, i)
    step = np.angle(np.exp(1j * (right - left)))  # wrap to (-pi, pi]
    mad = np.median(np.abs(step - np.median(step))) * 1.4826 + 1e-9
    z = np.abs(step - np.median(step)) / mad
    ok = (e[i] > 0.3 * np.median(e)) & (tp[i] > edge_s) & (tp[i] < tp[-1] - edge_s)  # ignore file edges

    cand = np.where((z > z_thresh) & (np.abs(step) > min_step_rad) & ok)[0]

    # Quiet-neighbourhood gate: the band's power around each candidate, against its quiet level.
    bw = CLEAN_BAND_HZ[0] + CLEAN_BAND_HZ[1] * harmonic
    sos_q = signal.butter(4, [max(1.0, fc - bw), min(fs / 2 - 1.0, fc + bw)], btype="band", fs=fs, output="sos")
    band = uniform_filter1d(signal.sosfiltfilt(sos_q, y) ** 2, int(0.5 * fs))
    loud = band / (np.percentile(band, 10) + 1e-30) > quiet_ratio
    reach, own = int((gap_s + win_s + 0.1) * fs), int(0.5 * fs)  # a splice's own click is brief: skip +-0.5 s of it

    def quiet(j):
        at = int(tp[i[j]] * fs)
        return not (loud[max(0, at - reach): max(0, at - own)].any() or loud[at + own: at + reach].any())

    jumps, last = [], -1e9
    for j in cand[np.argsort(-z[cand])]:  # non-maximum suppression within 3 s
        tj = tp[i[j]]
        if all(abs(tj - q["t_s"]) > 3.0 for q in jumps):
            jumps.append({"t_s": round(float(tj), 2), "step_rad": round(float(step[j]), 2), "z": round(float(z[j]), 1),
                          "quiet": bool(quiet(j))})
    return sorted(jumps, key=lambda q: q["t_s"])


def phase_jumps_multi(x: np.ndarray, sr: int, nominal: int, harmonics: list[int], radius_s: float = 2.5,
                      single_z: float = 9.0) -> list[dict]:
    """Run the phase check on every usable harmonic and merge detections that agree in time.

    A real cut shows up on several harmonics at once; noise rarely does. A detection counts if
    two or more harmonics agree (each z >= 5), or one harmonic is overwhelming (z >= 9), and at
    least one of them saw it in a quiet band (speech disturbs every low band at once; a real
    splice shows cleanly wherever the hum dominates). Time comes from the lowest harmonic
    (narrowest filter, sharpest localisation)."""
    det = []
    for k in sorted(harmonics):
        for j in phase_jumps(x, sr, nominal, k):
            det.append({**j, "harmonic": k})
    clusters: list[list[dict]] = []
    for d in sorted(det, key=lambda q: q["t_s"]):
        if clusters and d["t_s"] - clusters[-1][-1]["t_s"] <= radius_s:
            clusters[-1].append(d)
        else:
            clusters.append([d])
    out = []
    for c in clusters:
        ks = sorted({d["harmonic"] for d in c})
        low = min(c, key=lambda d: (d["harmonic"], -d["z"]))
        if len(ks) < 2 and max(d["z"] for d in c) < single_z:
            continue  # seen on one harmonic only and not overwhelming: treat as noise
        if not any(d.get("quiet", True) for d in c):
            continue  # every harmonic that saw it was busy with something else (speech): not trustworthy
        out.append({"t_s": low["t_s"], "harmonics_agreeing": ks, "max_z": max(d["z"] for d in c)})
    return out
