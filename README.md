# Gridprint

**When was it really recorded?**

**Live demo:** https://gridprint.onrender.com  · **Video:** https://youtu.be/Gr8nNl7ROj8?is=8vS1I-ek_gPApdgJ

![Gridprint: the hum in a recording, laid on the power grid's own record](web/og.png)

Every room hums faintly at the power grid's frequency. In Great Britain that's about 50 Hz, but never exactly: it drifts by a few hundredths of a hertz every second as demand rises and falls. The drift is identical across the whole country, and the grid operator, NESO, publishes it second by second. Microphones record the hum, even when you can't hear it.

Gridprint reads that hum and matches it against the grid's record. That answers three questions about a recording:

- **When was it really made?** Often to the second, found by searching every month of grid data it holds.
- **Was it edited?** Gridprint finds cuts and measures how many seconds are missing.
- **Where could it have been made?** A 60 Hz hum means a 60 Hz grid, such as North America's, not Britain's.

An agent built on **NVIDIA Nemotron**, running on **Nebius Token Factory**, runs the investigation and writes a plain-English verdict: consistent with the claim, inconsistent, or inconclusive. When there's no hum to work with, it says so rather than guessing.

Built for the Nebius x NVIDIA Global AI Hackathon 2026.

## Try it

Open the live demo and pick one of the five example cases:

| Case | What it shows |
|---|---|
| A voice note | The hum dates the recording to the second, and the claim checks out |
| An alibi | The recording was made three days after the claimed date |
| A leaked meeting | An "unedited" recording with 50 seconds cut out |
| A whistleblower | A "London" recording with a 60 Hz American-grid hum |
| A CEO voicemail | No hum at all, so the verdict is inconclusive rather than fake |

The demo is on a free Render service. If nobody has used it recently, it takes about a minute to wake up.

## Run it yourself

You need Python 3.10 or newer. ffmpeg is optional: it's only needed for MP3, M4A, video files and in-browser recordings.

```bash
pip install -r requirements.txt
python scripts/build_reference.py --last 12           # load the latest 12 months of real NESO grid data
python scripts/make_examples.py                        # rebuild the five demo cases from it
python server.py                                       # then open http://127.0.0.1:7860
```

If the automatic download fails, download the months' CSVs from the [NESO data portal](https://www.neso.energy/data-portal/system-frequency-data) and run `python scripts/build_reference.py --csv path/to/folder` (files or a folder of them).

### How much grid data

`build_reference.py` takes single months (`--months 2025-01`), ranges (`--months 2024-01:2024-12`), whole years (`--months 2024`) or the most recent months NESO has published (`--last 12`). Each month is about 3 MB on disk and 5 MB in memory. Months already saved are skipped, so rerunning a command fills in any that failed, and `--list` shows what NESO publishes and what you've saved. Gridprint joins consecutive months into one continuous record when it starts, so a recording that runs across midnight at the end of a month is still matched.

To switch on the AI agent, set your keys before starting the server:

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

Voices in the room (the voice note, the meeting, the whistleblower) stay full-range; the phone call and the voicemail use the telephone band, 300–3400 Hz, because that's how phone audio sounds.

## How it works

1. **Extract the hum** (`gridprint/enf.py`). The audio is reduced to 1 kHz, and every second the spectrum is zoomed in on the 50, 100 and 150 Hz harmonics (chirp-z transform). Speech is the hard part: a man's voice puts more energy on 100 and 150 Hz than the hum has. Three techniques keep the hum readable:
   - **Clean-moment weighting.** Speech is sparse in time and frequency, so even mid-sentence the band around a harmonic is often quiet for a moment. Each harmonic's samples are weighted by the inverse of the local power around it, the maximum-likelihood way to fit a steady tone in noise whose loudness changes. The estimate leans on pauses and gaps.
   - **Spectrum combining** ([Hajj-Ahmad, Garg & Wu, 2013](https://dblp.org/rec/journals/spl/Hajj-AhmadGW13)). Each harmonic's spectrum is divided by its own noise floor and the harmonics are added on a common axis, so a tone present at several harmonics stands out where a voice at one doesn't.
   - **Dynamic-programming tracking** (as in [Ojowu et al., 2012](https://people.kth.se/~johan79/papers/OjowuKLL2012.pdf) and [Zhu et al., 2020](https://arxiv.org/abs/2005.06686)). Instead of taking each second's loudest peak, a Viterbi search finds the strongest path that moves no faster than a grid frequency can, so a voice sweeping past can't pull the track away.
2. **Match it to the grid** (`gridprint/match.py`). The hum slides along every month of one-second grid data loaded, a day at a time, using overlap-add convolution, so memory use stays flat however many months there are. Each match is judged against every other alignment, then corrected for the look-elsewhere effect (searching a month gives chance thousands of tries; a year, millions). The result is a false-match probability, shown as plain odds.
3. **Check for edits** (`gridprint/enf.py`, `gridprint/forensics.py`). Two independent methods:
   - **Phase jumps.** A cut makes the hum's phase jump. It counts when several harmonics agree and at least one saw it in a quiet band, because a voice can briefly make the phase slip in a busy one.
   - **Timeline placement.** Each part of the recording is placed on the grid timeline separately. Parts that don't join up reveal missing audio, and a change-point scan measures how much. This also finds cuts made in the middle of speech: the recording is split at a few points, and if the parts fit the grid at different times, the join is located and the clean pieces either side are placed again. A short part whose own fit could be chance doesn't get to decide when the recording began or how much is missing: Gridprint says that's uncertain.
4. **Investigate and explain** (`gridprint/agent.py`). Nemotron calls these tools through Nebius Token Factory, using OpenAI-compatible tool calling, plus Tavily to look up when an event named in a claim happened. It tests the claimed time first, widens the search if the claim fails, and writes the report. The model never touches the audio, and every number comes from tested code. If the model fails, a fixed pipeline takes over; it also tests a claimed date before searching everything.
5. **Show the evidence** (`server.py`, `web/`). A FastAPI server streams each step to the browser as it happens. The front end is plain HTML, CSS and JavaScript with light and dark modes. Every report records the file's SHA-256 fingerprint, the data used and the searches run, so another analyst can check the work.

## Deploying for free on Render

1. On [Render](https://render.com), click **New → Web Service** and connect this repository.
2. Choose **Docker** and the **Free** instance type. If the project files sit inside a folder in your repo, set **Root Directory** to that folder.
3. Add `NEBIUS_API_KEY` and `TAVILY_API_KEY` under **Environment Variables**.
4. Click **Deploy**.

Gridprint searches the grid data a day at a time and holds it as 2-byte readings, so it fits in the free tier's 512 MB of memory even with a year loaded (about 370 MB at peak in testing). To give the live demo real data, run `build_reference.py` and `make_examples.py`, then commit the files in `data/`, `examples/` and (if you made voices) `voices/`. The same container runs anywhere Docker runs:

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
| `GRIDPRINT_MAX_CONCURRENT` | `1` | How many analyses run at once (others wait their turn) |

## Testing

```bash
python -m pytest -q                         # 33 tests: physics, statistics, server, security, messy data, many months, voices, noise
python scripts/evaluate.py --trials 40      # accuracy on random recordings hidden in the grid data
```

The five demo cases are checked when they're built, so the walkthrough shows each feature clearly. `evaluate.py` measures accuracy on random, unchecked trials.

### Accuracy under noise

A benchmark of 26 conditions (12 trials each) hid the grid's hum under speech-band noise, full-range men's and women's voices, phone calls, faint hum, 60 Hz grids, cuts and no hum at all, and compared this version with the previous one:

| | Before | After |
|---|---|---|
| Recordings dated correctly | 62 / 312 | 184 / 312 |
| Under a man's full-range voice | hum not found (0 / 12) | 11 / 12 |
| Under a woman's full-range voice | 0 / 12 | 11 / 12 |
| Faint hum (56 dB below the speech) | 5 / 12 | 9 / 12 |
| Cut in the middle of speech, found and dated | 0 / 12 | 8 / 12 |
| False cuts, strong hum under speech | 11-12 / 12 | 0 / 12 |
| False hum found in speech with no hum | 0 / 12 | 0 / 12 |

On `evaluate.py`'s own trials (three seeds, 180 recordings with speech-band noise), timestamps recovered rose from 131 to 142, and every one of the 85 results reported with odds of a coincidence below 1 in 100 was correct.

## Limits, stated plainly

- **Gridprint needs mains hum.** Battery devices outdoors, strong noise suppression and heavy compression can remove it. Missing hum is not evidence of fakery.
- **It can only date recordings within the grid data it holds.** NESO publishes a month at a time, about a month late, so very recent recordings can't be dated yet.
- **Short recordings** (under about 2 minutes) may not be unique within the grid data searched, and the more data is loaded, the longer a recording needs to be to stand out: a year gives chance about twelve times more tries than a month. When a claim names a date, Gridprint tests that day first, which needs far less luck to mean something. The odds of a coincidence say so honestly.
- **A skilled forger could add an artificial hum,** but matching it to the real grid record second by second is much harder.
- **The demo cases are synthesised:** grid frequency hidden under fictional dialogue spoken by ElevenLabs voices (or speech-band noise, if you haven't generated voices), which is the standard way ENF methods are tested. Unless real NESO data has been loaded with `build_reference.py`, the demo uses a synthetic test month and labels its results that way. Real field recordings vary more.
- **Speech makes cuts harder to see.** Gridprint reads the hum under speech, including men's voices at full range, but a cut made in the middle of speech leaves no clean phase step. It's found from the timeline instead, when the parts either side are long enough to place (about two in three such cuts in testing). If the audio before a cut is too short to place, Gridprint says the start time is uncertain rather than guessing.
- **Gridprint is an investigative aid,** not an accredited forensic examination.

## Data and licence

- **Grid frequency:** NESO Data Portal, under the NESO Open Data Licence v1.0. *Supported by National Energy SO Open Data.* Gridprint is not endorsed by NESO.
- **Demo voices:** generated with [ElevenLabs](https://elevenlabs.io). The people in them are fictional.
- **Code:** MIT licence (see `LICENSE`).
