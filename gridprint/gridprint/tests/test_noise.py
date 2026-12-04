"""Reading the hum through noise: tracking, weighting, and cut detection that speech can't fool."""
from datetime import datetime, timezone

import numpy as np
import pytest

from gridprint.enf import clean_weights, extract_enf, phase_jumps_multi, track_path
from gridprint.forensics import Case
from gridprint.reference import iso, synthetic_grid
from gridprint.synth import make_recording

SR = 8000


def _voice(seconds, rng):
    """Speech-like: syllables gliding between 85 and 170 Hz (a man's voice), harmonics to 3.4 kHz, short pauses."""
    n = int(seconds * SR)
    f0, env, t = np.full(n, 120.0), np.zeros(n), 0
    while t < n:
        span = int(rng.uniform(0.12, 0.32) * SR)
        if rng.random() < 0.65:
            seg = slice(t, min(n, t + span))
            f0[seg] = np.linspace(*rng.uniform(85, 170, 2), seg.stop - seg.start)
            env[seg] = np.hanning(seg.stop - seg.start)
        t += span + int(rng.uniform(0.02, 0.12) * SR)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    return sum(np.sin(k * ph) / k for k in range(1, 30)) * env


@pytest.fixture(scope="module")
def grid():
    return synthetic_grid(datetime(2025, 1, 1, tzinfo=timezone.utc), 4 * 86400, seed=31)


def test_tracking_follows_a_steady_tone_past_a_louder_sweep():
    """Per-frame peak picking jumps to whatever is loudest; the tracker keeps to what moves like a grid."""
    rng = np.random.default_rng(0)
    frames, bins = 120, 241
    true = (120 + 8 * np.sin(np.arange(frames) / 15)).astype(int)
    score = rng.normal(0, 1, (frames, bins))
    score[np.arange(frames), true] += 3.0                                   # the hum: steady, modest
    sweep = (np.arange(frames) * 9) % bins                                  # a voice harmonic: moves faster than a grid can,
    talking = rng.random(frames) < 0.6                                      # comes and goes,
    score[np.arange(frames)[talking], sweep[talking]] += 6.0                # and is louder than the hum
    path = track_path(score)
    assert np.mean(np.abs(path - true) <= 1) > 0.9
    assert np.mean(np.abs(score.argmax(axis=1) - true) <= 1) < 0.5


def test_clean_weights_drop_while_the_band_is_busy():
    fs = 1000
    t = np.arange(20 * fs) / fs
    y = 0.01 * np.sin(2 * np.pi * 100 * t) + np.random.default_rng(1).normal(0, 0.002, len(t))
    y[8 * fs:10 * fs] += np.sin(2 * np.pi * 110 * t[8 * fs:10 * fs])    # two seconds of something loud nearby
    w = clean_weights(y, fs, 100.0, 2)
    assert w[2 * fs:6 * fs].mean() > 0.4 and w[8500:9500].max() < 0.01


def test_hum_tracked_under_a_mans_voice(grid):
    i = 150_000
    x = make_recording(grid.dev_hz[i:i + 200], 1, 180, sr=SR, hum_rel_db=-40, seed=2, voice=_voice(180, np.random.default_rng(5)))
    tr = extract_enf(x, SR, 50)
    truth = np.interp(tr.t, np.arange(200), grid.dev_hz[i:i + 200])
    assert np.corrcoef(tr.f - 50, truth)[0, 1] > 0.9


def test_speech_does_not_pass_for_a_splice(grid):
    """With a strong hum, a voice can make the hum's phase slip; that must not be reported as a cut."""
    i = 60_000
    x = make_recording(grid.dev_hz[i:i + 220], 1, 200, sr=SR, hum_rel_db=-30, seed=3, voice=_voice(200, np.random.default_rng(6)))
    assert phase_jumps_multi(x, SR, 50, [1, 2, 3]) == []


def test_cut_in_the_middle_of_speech_is_found_from_the_timeline(grid):
    """No clean phase step to see, but the two parts fit the grid 45 s apart."""
    i, cut_at, cut = 200_000, 100, 45
    v = _voice(300, np.random.default_rng(7))
    x = make_recording(grid.dev_hz[i:i + 320], 1, 300, sr=SR, hum_rel_db=-40, seed=8, voice=v)
    x = np.concatenate([x[:cut_at * SR], x[(cut_at + cut) * SR:]])
    c = Case(path="t", x=x, sr=SR, sha256="-", references=[grid])
    m = c.match_grid(iso(grid.t0), iso(grid.t_end))
    gaps = [g for g in m["edits_implied_by_timeline"] if g.get("seconds_missing")]
    assert m["best_recording_start_utc"] == iso(grid.t0 + i)
    assert gaps and abs(gaps[0]["seconds_missing"] - cut) <= 2
    assert c.check_edits()["edit_suspected"]
