---
title: Gridprint
emoji: 🔌
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Find when a recording was really made from its mains hum
---

# Gridprint

**When was it really recorded?**

![Gridprint: the hum in a recording, laid on the power grid's own record](web/og.png)

Every plugged-in room hums faintly at the power grid's frequency. In Great Britain that's about 50 Hz, but never exactly: it drifts by a few hundredths of a hertz every second as demand rises and falls. The drift is identical across the whole country, and the grid operator, NESO, publishes it second by second. Microphones record the hum, even when you can't hear it.

Gridprint reads that hum and matches it against the grid's record. That answers three questions about a recording:

- **When was it really made?** Often to the second, found by searching every month of grid data it holds.
- **Was it edited?** Gridprint finds cuts and measures how many seconds are missing.
- **Where could it have been made?** A 60 Hz hum means a 60 Hz grid, such as North America's, not Britain's.

An agent built on NVIDIA Nemotron, running on Nebius Token Factory, runs the investigation and writes a plain-English verdict: consistent with the claim, inconsistent, or inconclusive. When there's no hum to work with, it says so rather than guessing.

## Quick start

You need Python 3.10 or newer. ffmpeg is optional on your own computer: it's only needed for MP3, M4A, video files and in-browser recordings. The online version includes it.

```bash
pip install -r requirements.txt
python scripts/build_reference.py --last 12           # real NESO grid data (the latest 12 months)
python scripts/make_examples.py                        # five demo cases, rebuilt from that data
python server.py                                       # then open http://127.0.0.1:7860
```

If the automatic download fails, download the months' CSVs yourself from the [NESO data portal](https://www.neso.energy/data-portal/system-frequency-data), then run `python scripts/build_reference.py --csv path/to/folder` (files or a folder of them).

### How much grid data

`build_reference.py` takes single months (`--months 2025-01`), ranges (`--months 2024-01:2024-12`), whole years (`--months 2024`) or the most recent months NESO has published (`--last 12`). Each month is about 3 MB on disk and 5 MB in memory. Months already saved are skipped, so rerunning a command fills in any that failed, and `--list` shows what NESO publishes and what you've saved. Gridprint joins consecutive months into one continuous record when it starts, so a recording that runs across midnight at the end of a month is still matched.

To switch the AI agent on, set your keys before starting the server:

```bash
export NEBIUS_API_KEY=...      # Windows PowerShell: $env:NEBIUS_API_KEY="..."
export TAVILY_API_KEY=...      # optional: lets the agent look up when an event in a claim happened
```

Without a key, Gridprint still runs every measurement and writes its report from a built-in template.

### Demo voices

The five demo cases can speak with real voices instead of speech-like noise. The dialogue is in `voices/script.json`; every person and organisation in it is fictional.

```bash
export ELEVENLABS_API_KEY=...                  # Windows PowerShell: $env:ELEVENLABS_API_KEY="..."
python scripts/make_voices.py --dry-run        # the plan, the voices it picked and the credit cost
python scripts/make_voices.py                  # generate (asks before spending credits)
python scripts/make_examples.py                # rebuild the demo cases with the new voices
```

`make_voices.py` picks voices from your ElevenLabs account to match each speaker's accent, gender and age; put a `voice_id` into `script.json` to choose one yourself (`--list-voices` shows what you have). The whole set is about 9,900 characters, about 5,000 credits on the default Flash v2.5 model, which fits the free plan's 10,000 a month. Lines are saved in `voices/cache/`, so reruns only pay for lines you change. Commit the finished tracks in `voices/` and anyone can rebuild the demo cases without a key.

The voices are filtered to the band phone audio uses (from 150 Hz; the call and the voicemail get the telephone band, 300–3400 Hz). That's deliberate: full-range speech, especially a man's voice, sits right on the hum's 100 and 150 Hz harmonics and drowns it (see the limits below).

## How it works

1. **Extract the hum** (`gridprint/enf.py`). The audio is reduced to 1 kHz. Every second, the spectrum is zoomed in on the 50, 100 and 150 Hz harmonics (chirp-z transform), and the peak is refined by interpolation. The harmonics are combined, weighted by signal-to-noise, because phones filter out 50 Hz and the higher harmonics often carry the signal.
2. **Match it to the grid** (`gridprint/match.py`). The hum slides along every month of one-second grid data loaded, a day at a time, using overlap-add convolution, so memory use stays flat however many months there are. Each match is judged against every other alignment, then corrected for the look-elsewhere effect (searching a month gives chance thousands of tries; a year, millions). The result is a false-match probability, shown as plain odds.
3. **Check for edits** (`gridprint/enf.py`, `gridprint/forensics.py`). There are two independent methods:
   - **Phase jumps.** A cut makes the hum's phase jump, and it only counts when several harmonics agree.
   - **Timeline placement.** Each part of the recording is placed on the grid timeline separately. Parts that don't join up reveal missing audio, and a change-point scan measures how much.
4. **Investigate and explain** (`gridprint/agent.py`). Nemotron calls these tools through Nebius Token Factory, using OpenAI-compatible tool calling. It also uses Tavily to look up when an event named in a claim happened. It tests the claimed time first, widens the search if the claim fails, and writes the report. The model never touches the audio, and every number comes from tested code.
5. **Show the evidence** (`server.py`, `web/`). A FastAPI server streams each step to the browser as it happens. The front end is plain HTML, CSS and JavaScript, with light and dark modes and no build step. Every report records the file's SHA-256 fingerprint, the data used and the searches run, so another analyst can check the work.

## Deploying (free)

The demo runs on a free Hugging Face Space:

1. Create a new Space with **Docker** as the SDK and **CPU basic (free)** hardware.
2. Upload this repository. The header at the top of this file configures the Space.
3. Under **Settings → Variables and secrets**, add `NEBIUS_API_KEY` and `TAVILY_API_KEY` as **secrets**.

The same container runs anywhere Docker runs:

```bash
docker build -t gridprint . && docker run -p 7860:7860 -e NEBIUS_API_KEY=... gridprint
```

### Settings

| Variable | Default | What it does |
|---|---|---|
| `NEBIUS_API_KEY` | none | Switches on the Nemotron agent |
| `TAVILY_API_KEY` | none | Lets the agent search the web for when events happened |
| `GRIDPRINT_MODEL` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` | Which Nemotron model to use |
| `GRIDPRINT_AI_DAILY_LIMIT` | `40` | Most AI-written reports per day, which protects your credits |
| `GRIDPRINT_AI_PER_VISITOR_PER_HOUR` | `6` | Most AI-written reports per visitor per hour |
| `GRIDPRINT_MAX_CONCURRENT` | `2` | How many analyses run at once |

Past either AI limit, the analysis still runs in full; only the written report switches to the template.

## Testing

```bash
python -m pytest -q                         # 27 tests and 1 known limit: physics, statistics, server, security, messy data, many months, voices
python scripts/evaluate.py --trials 40      # accuracy on random recordings hidden in the grid data
```

The five demo cases are checked when they're built, so the walkthrough shows each feature clearly. `evaluate.py` measures accuracy on random, unchecked trials.

## Limits, stated plainly

- Gridprint needs mains hum. Battery devices outdoors, strong noise suppression and heavy compression can remove it. **Missing hum is not evidence of fakery.**
- Short recordings (under about 2 minutes) may not be unique within the grid data searched, and the more data is loaded, the longer a recording needs to be to stand out: a year gives chance about twelve times more tries than a month. When a claim names a date, Gridprint tests that day first, which needs far less luck to mean something. The odds of a coincidence say so honestly.
- A skilled forger could add an artificial hum, but matching it to the real grid record second by second is much harder.
- The demo cases are synthesised: real grid frequency hidden under fictional dialogue spoken by ElevenLabs voices (or speech-band noise, if you haven't generated voices), which is the standard way ENF methods are tested. Real field recordings vary more.
- Full-range speech can drown the hum. A man's voice puts energy right on the 100 and 150 Hz harmonics Gridprint reads. In testing, a full-range male voice over a hum 40 dB down left recordings undatable; the same voice filtered like phone audio (from 150 Hz) was dated every time. Phone calls and many phone recordings are band-limited like this anyway.
- Gridprint is an investigative aid, not an accredited forensic examination.

## Data and licence

- **Grid frequency:** NESO Data Portal, under the NESO Open Data Licence v1.0. *Supported by National Energy SO Open Data.* Gridprint is not endorsed by NESO.
- **Demo voices:** generated with [ElevenLabs](https://elevenlabs.io). The people in them are fictional.
- **Code:** MIT licence (see `LICENSE`).
