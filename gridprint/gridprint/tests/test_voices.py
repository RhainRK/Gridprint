"""Demo voices: the ElevenLabs generator (with a fake client, no key or network) and voice/hum coexistence."""
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

from gridprint.forensics import Case
from gridprint.reference import iso, synthetic_grid
from gridprint.synth import make_recording

ROOT = Path(__file__).resolve().parents[1]
SR = 8000


def _mv():
    spec = importlib.util.spec_from_file_location("make_voices", ROOT / "scripts" / "make_voices.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VOICES = [
    {"voice_id": "gb_m1", "name": "A", "labels": {"accent": "british", "gender": "male", "age": "middle_aged"}},
    {"voice_id": "gb_m2", "name": "B", "labels": {"accent": "british", "gender": "male", "age": "young"}},
    {"voice_id": "gb_m3", "name": "C", "labels": {"accent": "british", "gender": "male", "age": "old"}},
    {"voice_id": "gb_f1", "name": "D", "labels": {"accent": "british", "gender": "female", "age": "middle_aged"}},
    {"voice_id": "gb_f2", "name": "E", "labels": {"accent": "british", "gender": "female", "age": "young"}},
    {"voice_id": "us_m1", "name": "F", "labels": {"accent": "american", "gender": "male", "age": "middle_aged"}},
]


class FakeElevenLabs:
    """Same interface as the real client. 'Speech' is a tone burst whose length follows the text."""

    def __init__(self):
        self.calls = 0

    def voices(self):
        return VOICES

    def speak(self, voice_id, text, model_id):
        self.calls += 1
        n = int(16000 * len(text) / 15)
        t = np.arange(n) / 16000
        x = 0.3 * np.sin(2 * np.pi * 440 * t) * np.hanning(n)
        return (x * 32767).astype("<i2")


@pytest.fixture()
def voices_dir(tmp_path, monkeypatch):
    mv = _mv()
    d = tmp_path / "voices"
    d.mkdir()
    shutil.copy(ROOT / "voices" / "script.json", d / "script.json")
    monkeypatch.setattr(mv, "VOICES", d)
    return mv, d


def test_voices_match_the_script_and_differ_within_a_conversation():
    mv = _mv()
    script = json.loads((ROOT / "voices" / "script.json").read_text())
    chosen = mv.pick_voices(script, VOICES, {})
    by_id = {v["voice_id"]: v for v in VOICES}
    for name, want in script["speakers"].items():
        lab = by_id[chosen[name]]["labels"]
        assert lab["gender"] == want["gender"] and lab["accent"] == "british"
    for case in script["cases"].values():
        speakers = {sp for sp, _ in case["lines"] if sp != "pause"}
        assert len({chosen[s] for s in speakers}) == len(speakers)


def test_scripts_name_no_dates_or_weekdays():
    """make_examples.py picks each case's date from the grid data, so the dialogue must not name one."""
    script = json.loads((ROOT / "voices" / "script.json").read_text())
    days = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    for case in script["cases"].values():
        for sp, text in case["lines"]:
            if sp != "pause":
                assert not any(d in text.lower() for d in days), text


def test_generates_tracks_then_reuses_saved_lines(voices_dir):
    mv, d = voices_dir
    fake = FakeElevenLabs()
    assert mv.main(["--dry-run"], client=fake) == 0 and fake.calls == 0 and not list(d.glob("*.wav"))
    assert mv.main(["--yes"], client=fake) == 0
    script = json.loads((d / "script.json").read_text())
    n_lines = sum(1 for c in script["cases"].values() for sp, _ in c["lines"] if sp != "pause")
    assert fake.calls == n_lines
    for name, case in script["cases"].items():
        sr, x = wavfile.read(d / f"{name}.wav")
        assert sr == SR and abs(len(x) / sr - case["seconds"]) < 2
        assert np.abs(x[: int(0.5 * SR)]).max() == 0          # starts in silence: no click at the join
    again = FakeElevenLabs()
    assert mv.main(["--yes"], client=again) == 0 and again.calls == 0   # every line was saved
    (d / "alibi.wav").unlink()
    assert mv.main(["--relayout"], client=None) == 0 and (d / "alibi.wav").exists()  # no key needed


def test_out_of_credits_is_reported_plainly():
    mv = _mv()
    assert "out of credits" in mv._explain(401, '{"detail":{"status":"quota_exceeded"}}')
    assert "API key" in mv._explain(401, '{"detail":{"status":"invalid_api_key"}}')


# --------------------------------------------------------------------------- voices and hum together

def _low_voice(seconds, rng):
    """A man's speech, roughly: syllables of 120-320 ms, each gliding between 85 and 170 Hz, with
    harmonics to 3.4 kHz and short pauses. Like real speech, it puts energy right on 100 and 150 Hz."""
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


def _dated(voice, ref, i):
    x = make_recording(ref.dev_hz[i:i + 220], 1, 210, sr=SR, hum_rel_db=-40, seed=3, voice=voice)
    c = Case(path="v", x=x, sr=SR, sha256="-", references=[ref])
    a = c.analyse_recording()
    if not a["mains_hum_detected"]:
        return False, a
    m = c.match_grid(iso(ref.t0), iso(ref.t_end))
    return m["best_recording_start_utc"] == iso(ref.t0 + i) and m["combined_false_match_probability"] < 0.01, a


@pytest.fixture(scope="module")
def grid():
    return synthetic_grid(datetime(2025, 1, 1, tzinfo=timezone.utc), 3 * 86400, seed=12)


def test_phone_band_voice_keeps_the_hum_datable(grid):
    """The demo voices are filtered to the phone band (from 150 Hz), as in make_examples.py, so the hum
    under them stays readable: no false cuts, and the recording is dated to the second."""
    voice = signal.sosfiltfilt(signal.butter(6, [150, 3400], btype="band", fs=SR, output="sos"),
                               _low_voice(210, np.random.default_rng(4)))
    ok, a = _dated(voice, grid, 90_000)
    assert ok and not a["phase_discontinuities"]


@pytest.mark.xfail(reason="Known limit: full-range male speech drowns the 100 and 150 Hz harmonics. "
                          "If this starts passing, the hum tracker has become robust to speech.", strict=False)
def test_full_range_male_speech_is_datable(grid):
    ok, _ = _dated(_low_voice(210, np.random.default_rng(4)), grid, 90_000)
    assert ok
