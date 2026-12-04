"""Give the demo cases real voices, spoken by ElevenLabs, instead of speech-like noise.

  export ELEVENLABS_API_KEY=...                   # Windows PowerShell: $env:ELEVENLABS_API_KEY="..."
  python scripts/make_voices.py --dry-run         # the plan, the voices and the credit cost; spends nothing
  python scripts/make_voices.py                   # generate (asks before spending any credits)
  python scripts/make_voices.py --list-voices     # voices on your account, if you'd rather choose them
  python scripts/make_voices.py --only alibi      # redo one case (comma-separate several)
  python scripts/make_examples.py                 # then rebuild the demo cases with the new voices

The dialogue is in voices/script.json. Each line is generated once and kept in voices/cache/, so a rerun
only pays for lines you've added or changed. The finished tracks are voices/<case>.wav: commit them,
and anyone can rebuild the demo cases without an ElevenLabs key (python scripts/make_voices.py --relayout
rebuilds the tracks from the cache, for free).

On ElevenLabs' free plan, audio may only be used non-commercially and must credit ElevenLabs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
VOICES = ROOT / "voices"
API = "https://api.elevenlabs.io"
TTS_SR = 16000     # pcm_16000 is available on every plan, free included, and needs no decoder
OUT_SR = 8000      # the demo cases are 8 kHz; the hum lives far below 4 kHz
HALF_CREDIT_MODELS = ("eleven_flash", "eleven_turbo")   # bill 0.5 credits a character; others bill 1


class ElevenLabsError(RuntimeError):
    pass


def _explain(code: int, body: str) -> str:
    low = body.lower()
    if code == 402 or "quota" in low or "credits" in low:  # checked first: ElevenLabs can send this as a 401
        return ("Your ElevenLabs account is out of credits. Finished lines are saved, so rerun once credits reset, "
                "or switch to a cheaper model with --model eleven_flash_v2_5.")
    if code == 401:
        return "ElevenLabs rejected the API key. Check ELEVENLABS_API_KEY (Profile → API keys on elevenlabs.io)."
    if code == 429:
        return "ElevenLabs is rate-limiting requests. Wait a minute and rerun: finished lines are saved."
    if code in (400, 404, 422) and "voice" in low:
        return f"ElevenLabs couldn't use that voice ({body[:200]}). Pick another with --list-voices."
    return f"ElevenLabs returned HTTP {code}: {body[:300]}"


class ElevenLabs:
    def __init__(self, key: str):
        self.key = key

    def _req(self, method: str, path: str, body: dict | None = None, query: dict | None = None) -> bytes:
        url = API + path + ("?" + urlencode(query) if query else "")
        req = Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                      headers={"xi-api-key": self.key, "Content-Type": "application/json", "Accept": "*/*"})
        try:
            with urlopen(req, timeout=180) as r:
                return r.read()
        except HTTPError as e:
            raise ElevenLabsError(_explain(e.code, e.read().decode(errors="replace"))) from None
        except URLError as e:
            raise ElevenLabsError(f"Couldn't reach ElevenLabs ({e.reason}). Check your internet connection.") from None

    def voices(self) -> list[dict]:
        out, token = [], None
        while True:
            q = {"page_size": 100, **({"next_page_token": token} if token else {})}
            d = json.loads(self._req("GET", "/v2/voices", query=q))
            out += d.get("voices", [])
            token = d.get("next_page_token")
            if not d.get("has_more") or not token:
                return out

    def speak(self, voice_id: str, text: str, model_id: str) -> np.ndarray:
        raw = self._req("POST", f"/v1/text-to-speech/{voice_id}", {"text": text, "model_id": model_id},
                        {"output_format": f"pcm_{TTS_SR}"})
        if len(raw) < 2:
            raise ElevenLabsError("ElevenLabs returned no audio for a line.")
        return np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2")


# --------------------------------------------------------------------------- choosing voices

def labels(v: dict) -> dict[str, str]:
    """A voice's descriptive labels, lower-cased, from wherever the API put them."""
    out = {k: str(val).lower() for k, val in ((v.get("sharing") or {}).get("labels") or {}).items()}
    out.update({k: str(val).lower() for k, val in (v.get("labels") or {}).items()})
    out["text"] = " ".join([str(v.get("name", "")), str(v.get("description") or ""), *out.values()]).lower()
    return out


def score(v: dict, want: dict) -> int:
    lab = labels(v)
    s = 0
    if want.get("gender"):
        g = lab.get("gender", "")
        s += 8 if g == want["gender"] else (-20 if g else 0)
    if want.get("accent") and want["accent"] in (lab.get("accent", "") + " " + lab["text"]):
        s += 4
    if want.get("age") and want["age"] in lab.get("age", "").replace("_", " ").replace("-", " "):
        s += 1
    return s


def pick_voices(script: dict, account: list[dict], fixed: dict[str, str]) -> dict[str, str]:
    """A voice for every speaker. Speakers in one conversation always get different voices; a speaker keeps
    the same voice across cases; ties go to voices not used yet, so the cases don't all sound alike."""
    speakers = script["speakers"]
    chosen = dict(fixed)
    uses: dict[str, int] = {}
    for vid in chosen.values():
        uses[vid] = uses.get(vid, 0) + 1
    for case in script["cases"].values():
        names = list(dict.fromkeys(sp for sp, _ in case["lines"] if sp != "pause"))
        here = {chosen[n] for n in names if n in chosen}
        for n in names:
            if n in chosen:
                continue
            ranked = sorted(account, key=lambda v: (-score(v, speakers.get(n, {})), uses.get(v["voice_id"], 0), v.get("name", "")))
            pick = next((v for v in ranked if v["voice_id"] not in here), ranked[0] if ranked else None)
            if pick is None:
                raise SystemExit("Your ElevenLabs account has no voices to use. On elevenlabs.io, open Voices → "
                                 "Voice Library, add a few (British men and women suit these scripts), then rerun. "
                                 "Or put voice IDs into voices/script.json.")
            chosen[n] = pick["voice_id"]
            here.add(pick["voice_id"])
            uses[pick["voice_id"]] = uses.get(pick["voice_id"], 0) + 1
    return chosen


# --------------------------------------------------------------------------- lines, cache, layout

def cache_path(model_id: str, voice_id: str, text: str) -> Path:
    key = hashlib.sha256(f"{model_id}\n{voice_id}\n{text}".encode()).hexdigest()[:24]
    return VOICES / "cache" / f"{key}.wav"


def trim(x: np.ndarray, floor: float = 0.006) -> np.ndarray:
    """Cut leading and trailing silence, then fade the ends so joins never click.
    (A click looks like a splice to Gridprint's cut detector.)"""
    loud = np.flatnonzero(np.abs(x) > floor * (np.abs(x).max() + 1e-12))
    if loud.size == 0:
        return x[:0]
    x = x[max(0, loud[0] - int(0.03 * OUT_SR)): loud[-1] + int(0.08 * OUT_SR)].copy()
    n = min(int(0.015 * OUT_SR), len(x) // 2)
    if n:
        ramp = np.linspace(0, 1, n)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def layout(lines: list, audio: dict[int, np.ndarray], seconds: float, seed: int) -> tuple[np.ndarray, float]:
    """Join the lines into one track of about `seconds`, with natural gaps and no looping.
    Returns (track, seconds of speech)."""
    rng = np.random.default_rng(seed)
    parts: list[tuple[str, object, str]] = []   # ("speech", array, speaker) or ("pause", secs, "")
    for i, (sp, val) in enumerate(lines):
        if sp == "pause":
            parts.append(("pause", float(val), ""))
        else:
            parts.append(("speech", trim(audio[i]), sp))
    gaps: list[float] = []
    prev, last_sp = None, None
    for kind, val, sp in parts:  # a natural gap before every line except the first and after pauses
        if kind == "speech":
            if prev == "speech":
                gaps.append(rng.uniform(0.35, 0.8) if sp == last_sp else rng.uniform(0.2, 0.6))
            else:
                gaps.append(0.0)
            last_sp = sp
        prev = kind
    speech = sum(len(v) for k, v, _ in parts if k == "speech") / OUT_SR
    fixed = sum(v for k, v, _ in parts if k == "pause") + sum(gaps) + 1.8   # 0.8 s lead-in, 1 s tail
    spare = seconds - speech - fixed
    natural = [j for j, g in enumerate(gaps) if g > 0]
    if spare > 0 and natural:  # stretch the gaps a little, never more than 3 s each; the rest goes at the end
        w = rng.uniform(0.3, 1.7, len(natural))
        extra = np.minimum(w / w.sum() * spare, 3.0)
        for j, e in zip(natural, extra):
            gaps[j] += float(e)
        spare -= float(extra.sum())
    tail = 1.0 + max(0.0, spare)
    out = [np.zeros(int(0.8 * OUT_SR))]
    g = iter(gaps)
    for kind, val, _ in parts:
        if kind == "pause":
            out.append(np.zeros(int(val * OUT_SR)))
        else:
            out.append(np.zeros(int(next(g) * OUT_SR)))
            out.append(val)
    out.append(np.zeros(int(tail * OUT_SR)))
    return np.concatenate(out), speech


def to_int16(x: np.ndarray) -> np.ndarray:
    peak = np.abs(x).max() + 1e-12
    return np.clip(x / peak * 0.7 * 32767, -32768, 32767).astype(np.int16)


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None, client: ElevenLabs | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="show the plan and the cost; spend nothing")
    ap.add_argument("--yes", action="store_true", help="don't ask before spending credits")
    ap.add_argument("--only", default="", help="cases to make, comma-separated (default: all)")
    ap.add_argument("--model", default="", help="ElevenLabs model id (default: the one in voices/script.json)")
    ap.add_argument("--list-voices", action="store_true", help="list the voices on your account and stop")
    ap.add_argument("--relayout", action="store_true", help="rebuild the tracks from saved lines only; no API calls")
    a = ap.parse_args(argv)

    script = json.loads((VOICES / "script.json").read_text(encoding="utf-8"))
    model = a.model or script.get("model_id", "eleven_flash_v2_5")
    cases = script["cases"]
    if a.only:
        wanted = [c.strip() for c in a.only.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in cases]
        if unknown:
            print(f"Unknown case(s): {', '.join(unknown)}. Cases: {', '.join(cases)}.")
            return 2
        cases = {c: cases[c] for c in wanted}

    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if client is None and key:
        client = ElevenLabs(key)

    if a.list_voices:
        if client is None:
            print("Set ELEVENLABS_API_KEY first.")
            return 2
        for v in sorted(client.voices(), key=lambda v: v.get("name", "")):
            lab = labels(v)
            print(f"{v['voice_id']}  {v.get('name', '')[:28]:28} {lab.get('gender', ''):7} {lab.get('age', ''):12} {lab.get('accent', '')}")
        return 0

    used_file = VOICES / "voices_used.json"
    previous = json.loads(used_file.read_text()) if used_file.exists() else {}
    fixed = {n: sp["voice_id"] for n, sp in script["speakers"].items() if sp.get("voice_id")}
    for n, rec in previous.get("speakers", {}).items():  # keep earlier choices, so reruns sound the same
        if n in script["speakers"] and n not in fixed:
            fixed[n] = rec["voice_id"]
    needed = {sp for c in cases.values() for sp, _ in c["lines"] if sp != "pause"}
    names: dict[str, str] = {n: rec.get("name", "") for n, rec in previous.get("speakers", {}).items()}
    if needed - fixed.keys():
        if client is None:
            voices = None
        else:
            try:
                account = client.voices()
            except ElevenLabsError as e:
                print(e)
                return 1
            voices = pick_voices({**script, "cases": cases}, account, fixed)
            names.update({v["voice_id"]: v.get("name", "") for v in account})
            names.update({n: names.get(vid, "") for n, vid in voices.items()})
    else:
        voices = fixed
    if voices is None and (a.relayout or not a.dry_run):
        print("Set ELEVENLABS_API_KEY so voices can be chosen from your account (or put voice IDs in voices/script.json).")
        return 2

    # what's already saved, what would be generated, and what it costs
    todo, chars = [], 0
    print(f"Model: {model}")
    for cname, c in cases.items():
        spk = list(dict.fromkeys(sp for sp, _ in c["lines"] if sp != "pause"))
        missing = [(i, sp, t) for i, (sp, t) in enumerate(c["lines"])
                   if sp != "pause" and (voices is None or not cache_path(model, voices[sp], t).exists())]
        n = sum(len(t) for _, _, t in missing)
        chars += n
        todo += [(cname, i, sp, t) for i, sp, t in missing]
        who = ", ".join(f"{s}={names.get(s) or (voices or {}).get(s, 'chosen when run with a key')}" for s in spk)
        print(f"  {cname:15} {len([1 for sp, _ in c['lines'] if sp != 'pause']):3} lines, {n:5} characters to generate  ({who})")
    rate = 0.5 if model.startswith(HALF_CREDIT_MODELS) else 1.0
    print(f"Total: {chars:,} characters, about {int(chars * rate):,} credits on {model}. "
          "(The free plan has 10,000 credits a month.)")
    if a.dry_run:
        return 0
    if todo and a.relayout:
        print(f"{len(todo)} line(s) aren't saved yet, so --relayout can't rebuild every track. Run without --relayout.")
        return 1
    if todo and client is None:
        print("Set ELEVENLABS_API_KEY to generate the missing lines.")
        return 2
    if todo and not a.yes:
        if input(f"Generate {len(todo)} line(s) now? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing generated.")
            return 1

    (VOICES / "cache").mkdir(parents=True, exist_ok=True)
    for k, (cname, i, sp, text) in enumerate(todo, 1):
        print(f"  [{k}/{len(todo)}] {cname}: {sp}: {text[:60]}{'…' if len(text) > 60 else ''}", flush=True)
        try:
            pcm = client.speak(voices[sp], text, model)
        except ElevenLabsError as e:
            print(f"\n{e}")
            return 1
        x = resample_poly(pcm.astype(np.float64) / 32768.0, OUT_SR, TTS_SR)
        wavfile.write(cache_path(model, voices[sp], text), OUT_SR, np.clip(x * 32767, -32768, 32767).astype(np.int16))

    for cname, c in cases.items():
        audio = {}
        for i, (sp, t) in enumerate(c["lines"]):
            if sp != "pause":
                _, x = wavfile.read(cache_path(model, voices[sp], t))
                audio[i] = x.astype(np.float64) / 32768.0
        track, speech = layout(c["lines"], audio, float(c["seconds"]), seed=zlib.crc32(cname.encode()))
        out = VOICES / f"{cname}.wav"
        wavfile.write(out, OUT_SR, to_int16(track))
        dur = len(track) / OUT_SR
        note = f"  (longer than the {c['seconds']} s needed; make_examples.py trims it)" if dur > c["seconds"] + 1 else ""
        print(f"saved voices/{out.name}: {dur:.0f} s, {speech / dur:.0%} speech{note}")

    record = {"model_id": model, "speakers": {**previous.get("speakers", {}),
                                              **{n: {"voice_id": voices[n], "name": names.get(n, "")} for n in needed}}}
    used_file.write_text(json.dumps(record, indent=2) + "\n")
    print("\nNext: python scripts/make_examples.py   (rebuilds the five demo cases with these voices)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
