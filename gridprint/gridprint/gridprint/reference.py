"""Grid frequency reference data.

Sources
- NESO (GB system operator) historic system frequency, 1-second resolution, monthly CSVs.
  NESO Open Data Licence. https://www.neso.energy/data-portal/system-frequency-data
- Elexon Insights API FREQ, ~15-second spot readings, near-live, no API key.
  https://data.elexon.co.uk/bmrs/api/v1/system/frequency
- A synthetic generator (Ornstein-Uhlenbeck model of grid frequency) for tests only.
"""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy import signal

NESO_PACKAGE = "https://api.neso.energy/api/3/action/datapackage_show?id=system-frequency-data"
ELEXON_FREQ = "https://data.elexon.co.uk/bmrs/api/v1/system/frequency"
MISSING = -32768


def to_mhz(dev_hz) -> np.ndarray:
    """Hertz from nominal (NaN for gaps) -> int16 millihertz (MISSING for gaps)."""
    v = np.asarray(dev_hz, dtype=np.float64)
    ok = np.isfinite(v) & (np.abs(v) < 32.0)
    return np.where(ok, np.round(np.where(ok, v, 0.0) * 1000), MISSING).astype(np.int16)


class HzView:
    """Read-only view of int16 millihertz as float64 hertz, converted only for the part you slice.

    Grid data is held in memory as int16 (2 bytes a second: a year is ~63 MB) instead of float64
    (8 bytes: a year would be ~250 MB, half the free hosting tier). Slicing gives float64 with NaN
    for gaps, exactly as before, so `ref.dev_hz[i:j]` works unchanged everywhere."""
    __slots__ = ("_m",)

    def __init__(self, mhz: np.ndarray):
        self._m = mhz

    def __len__(self) -> int:
        return len(self._m)

    @property
    def shape(self) -> tuple:
        return self._m.shape

    def __getitem__(self, k):
        v = self._m[k]
        if np.ndim(v) == 0:
            return float("nan") if v == MISSING else float(v) / 1000.0
        out = v.astype(np.float64)
        out[v == MISSING] = np.nan
        out /= 1000.0
        return out

    def __array__(self, dtype=None, copy=None):
        a = self[:]
        return a if dtype is None else a.astype(dtype)


class ReferenceSeries:
    """One continuous stretch of grid-frequency readings at a fixed spacing.

    grid: e.g. "GB"; nominal: 50 or 60; t0: unix seconds (UTC) of the first sample; step_s: spacing;
    dev_hz: frequency minus nominal in Hz (NaN for gaps), stored internally as int16 millihertz."""

    def __init__(self, grid: str, nominal: int, t0: int, step_s: int, dev_hz, source: str,
                 synthetic: bool = False, *, mhz: np.ndarray | None = None):
        self.grid, self.nominal, self.t0, self.step_s = grid, int(nominal), int(t0), int(step_s)
        self.source, self.synthetic = source, bool(synthetic)
        self.mhz = np.ascontiguousarray(mhz, dtype=np.int16) if mhz is not None else to_mhz(dev_hz)
        self._valid_fraction: float | None = None

    @property
    def dev_hz(self) -> HzView:
        return HzView(self.mhz)

    def __len__(self) -> int:
        return len(self.mhz)

    @property
    def t_end(self) -> int:
        return self.t0 + self.step_s * (len(self.mhz) - 1)

    def index_of(self, ts: float) -> int:
        return int(round((ts - self.t0) / self.step_s))

    def time_of(self, idx: int) -> datetime:
        return datetime.fromtimestamp(self.t0 + idx * self.step_s, tz=timezone.utc)

    def window(self, start_ts: float, end_ts: float) -> tuple[int, np.ndarray]:
        i0 = max(0, self.index_of(start_ts))
        i1 = min(len(self.mhz), self.index_of(end_ts) + 1)
        return i0, self.dev_hz[i0:i1]

    def at(self, ts) -> np.ndarray:
        """Readings (Hz from nominal) at the given UTC times; NaN outside the data or in gaps."""
        idx = np.rint((np.asarray(ts, dtype=np.float64) - self.t0) / self.step_s).astype(np.int64)
        inside = (idx >= 0) & (idx < len(self.mhz))
        out = np.full(idx.shape, np.nan)
        out[inside] = self.dev_hz[idx[inside]]
        return out

    @property
    def valid_fraction(self) -> float:
        if self._valid_fraction is None:
            self._valid_fraction = float((self.mhz != MISSING).mean()) if len(self.mhz) else 0.0
        return self._valid_fraction

    def coverage(self) -> dict:
        return {
            "grid": self.grid, "nominal_hz": self.nominal, "source": self.source,
            "synthetic": self.synthetic, "resolution_s": self.step_s,
            "from_utc": iso(self.t0), "to_utc": iso(self.t_end),
            "days": round(len(self.mhz) * self.step_s / 86400, 1),
            "valid_fraction": round(self.valid_fraction, 4),
        }

    # ---- persistence: compact int16 millihertz, a month of 1 s data is ~3 MB compressed
    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, mhz=self.mhz, meta=json.dumps({
            "grid": self.grid, "nominal": self.nominal, "t0": self.t0, "step_s": self.step_s,
            "source": self.source, "synthetic": self.synthetic}))

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceSeries":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            mhz = z["mhz"].astype(np.int16)
        return cls(meta["grid"], meta["nominal"], meta["t0"], meta["step_s"], None,
                   meta["source"], meta.get("synthetic", False), mhz=mhz)


# --------------------------------------------------------------------------- joining files into spans

MERGE_GAP_S = 3 * 86400  # files closer than this are joined; the gap between them reads as missing data


def _merged_source(sources: list[str]) -> str:
    """'NESO historic frequency (2025-01)' x 12 -> 'NESO historic frequency (2025-01 to 2025-12, 12 files)'."""
    uniq = list(dict.fromkeys(sources))
    if len(uniq) == 1:
        return uniq[0]
    import re
    parts = [re.fullmatch(r"(.*) \((.*)\)", s) for s in uniq]
    if all(parts) and len({p.group(1) for p in parts}) == 1:
        return f"{parts[0].group(1)} ({parts[0].group(2)} to {parts[-1].group(2)}, {len(uniq)} files)"
    return "; ".join(uniq)


def merge_references(refs: list[ReferenceSeries], max_gap_s: int = MERGE_GAP_S) -> list[ReferenceSeries]:
    """Join separately saved files (one per month, say) into continuous spans.

    Files are joined when they share grid, nominal frequency, resolution and test/real status, line
    up on the same sample clock, and overlap or sit within max_gap_s of each other. That lets a
    search, or a single recording, run straight across a month boundary. Where files overlap, the
    earlier file's readings win unless they are missing. Files further apart stay separate spans,
    and the matcher searches them all."""
    groups: dict[tuple, list[ReferenceSeries]] = {}
    for r in refs:
        groups.setdefault((r.grid, r.nominal, r.step_s, r.synthetic), []).append(r)
    out: list[ReferenceSeries] = []
    for (_, _, step, _), rs in groups.items():
        rs = sorted(rs, key=lambda r: r.t0)
        spans: list[list[ReferenceSeries]] = [[rs[0]]]
        for r in rs[1:]:
            end = max(x.t_end for x in spans[-1])
            if r.t0 <= end + max_gap_s and (r.t0 - spans[-1][0].t0) % step == 0:
                spans[-1].append(r)
            else:
                spans.append([r])
        for span in spans:
            if len(span) == 1:
                out.append(span[0])
                continue
            t0, t_end = span[0].t0, max(x.t_end for x in span)
            mhz = np.full((t_end - t0) // step + 1, MISSING, dtype=np.int16)
            for r in span:
                i = (r.t0 - t0) // step
                seg = mhz[i:i + len(r.mhz)]
                fill = (seg == MISSING) & (r.mhz != MISSING)
                seg[fill] = r.mhz[fill]
            first = span[0]
            out.append(ReferenceSeries(first.grid, first.nominal, t0, step, None,
                                       _merged_source([r.source for r in span]), first.synthetic, mhz=mhz))
    return sorted(out, key=lambda r: (r.synthetic, r.nominal, r.step_s, r.t0))


def load_directory(path: str | Path) -> list[ReferenceSeries]:
    """Every .npz in a folder, joined into spans. Real data wins: test data is dropped if any is present."""
    refs = [ReferenceSeries.load(p) for p in sorted(Path(path).glob("*.npz"))]
    if any(not r.synthetic for r in refs):
        refs = [r for r in refs if not r.synthetic]
    return merge_references(refs)


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> datetime:
    s = s.strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- NESO (GB, 1 s)

def neso_month_urls() -> dict[str, str]:
    """Map 'YYYY-M' -> download URL, discovered from NESO's CKAN data package.

    File names have changed over the years (f-2019-1.csv, fnew-2025-1.csv, ...), so match the year
    and month in the URL or the resource's name, in any of the common spellings."""
    import re
    with urllib.request.urlopen(NESO_PACKAGE, timeout=60) as r:
        pkg = json.load(r)
    months = ["january", "february", "march", "april", "may", "june", "july",
              "august", "september", "october", "november", "december"]
    found: dict[str, str] = {}

    def consider(url: str, text: str):
        if not url.startswith("http") or not re.search(r"\.(csv|zip)(\?|$)", url.lower()):
            return
        hay = f"{url} {text}".lower()
        m = re.search(r"(20\d\d)[-_ ](\d{1,2})(?!\d)", hay)
        if m:
            found.setdefault(f"{int(m.group(1))}-{int(m.group(2))}", url)
            return
        for i, name in enumerate(months, 1):
            m = re.search(name + r"[-_ ]?(20\d\d)", hay)
            if m:
                found.setdefault(f"{int(m.group(1))}-{i}", url)
                return

    def walk(o):
        if isinstance(o, dict):
            url = o.get("path") or o.get("url") or ""
            if isinstance(url, str) and url:
                consider(url, " ".join(str(o.get(k, "")) for k in ("name", "title", "description")))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(pkg)
    return found


def neso_from_csv_bytes(raw: bytes, name: str = "neso") -> ReferenceSeries:
    """Parse a NESO system-frequency CSV.

    Columns are found by content, not position (portal exports sometimes add an id column), and
    readings outside 47-53 Hz are treated as glitches: the GB grid has never run that far off 50 Hz."""
    import pandas as pd
    if raw[:2] == b"PK":  # some months are zipped
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            raw = zf.read(next(n for n in zf.namelist() if n.lower().endswith(".csv")))
    df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    head = df.head(200)
    tcol = fcol = None
    for c in df.columns:
        if tcol is None and not pd.api.types.is_numeric_dtype(head[c]):  # pandas 3 stores text as "str", not object
            if pd.to_datetime(head[c], errors="coerce", utc=True).notna().mean() > 0.9:
                tcol = c
                continue
        if fcol is None:
            v = pd.to_numeric(head[c], errors="coerce")
            if v.notna().mean() > 0.9 and 45 < v.median() < 65:
                fcol = c
    if tcol is None or fcol is None:
        raise ValueError(f"Couldn't find time and frequency columns in {name} (columns: {list(df.columns)}).")
    ts = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    f = pd.to_numeric(df[fcol], errors="coerce")
    nominal = 50 if f.median() < 55 else 60
    f = f.where((f > nominal - 3) & (f < nominal + 3))
    s = pd.Series(f.values, index=ts)
    s = s[s.index.notna()].dropna()
    s = s[~s.index.duplicated()].sort_index()
    if len(s) < 3600:
        raise ValueError(f"{name} holds less than an hour of usable frequency data.")
    s = s.resample("1s").mean()  # regular one-second grid; gaps become NaN
    t0 = int(s.index[0].timestamp())
    return ReferenceSeries("GB" if nominal == 50 else "60 Hz grid", nominal, t0, 1,
                           s.values.astype(np.float64) - nominal, f"NESO historic frequency ({name})")


def load_csv_file(path: str | Path) -> ReferenceSeries:
    """Manual fallback: a CSV (or zip) downloaded by hand from the NESO data portal."""
    path = Path(path)
    return neso_from_csv_bytes(path.read_bytes(), path.stem)


def fetch_neso_month(year: int, month: int, urls: dict[str, str] | None = None) -> ReferenceSeries:
    """One month of NESO 1 s data. Pass `urls` (from neso_month_urls) when fetching several months,
    so NESO's catalogue is only downloaded once."""
    url = (urls if urls is not None else neso_month_urls()).get(f"{year}-{month}")
    if not url:
        raise LookupError(f"Couldn't find NESO's file for {year}-{month:02d} automatically. Download it from "
                          "https://www.neso.energy/data-portal/system-frequency-data and run: "
                          "python scripts/build_reference.py --csv path/to/the-file.csv")
    with urllib.request.urlopen(url, timeout=300) as r:
        raw = r.read()
    return neso_from_csv_bytes(raw, f"{year}-{month:02d}")


# --------------------------------------------------------------------------- Elexon (GB, ~15 s, near-live)

def fetch_elexon(start: datetime, end: datetime) -> ReferenceSeries:
    """Near-live GB frequency. Coarser (spot values every ~15 s) but covers today."""
    rows = []
    cur = start
    while cur < end:  # the API serves bounded windows; walk in 1-hour chunks
        nxt = min(end, cur + timedelta(hours=1))
        q = f"{ELEXON_FREQ}?from={cur.strftime('%Y-%m-%dT%H:%M:%SZ')}&to={nxt.strftime('%Y-%m-%dT%H:%M:%SZ')}&format=json"
        with urllib.request.urlopen(q, timeout=60) as r:
            data = json.load(r)
        rows += data.get("data", data if isinstance(data, list) else [])
        cur = nxt
    if not rows:
        raise LookupError("Elexon returned no frequency data for that window.")
    pts = sorted({int(parse_utc(r["measurementTime"]).timestamp()): float(r["frequency"]) for r in rows}.items())
    t = np.array([p[0] for p in pts]); f = np.array([p[1] for p in pts])
    grid_t = np.arange(t[0], t[-1] + 1, 15)
    dev = np.interp(grid_t, t, f - 50.0)
    return ReferenceSeries("GB", 50, int(grid_t[0]), 15, dev, "Elexon Insights FREQ (near-live, 15 s)")


# --------------------------------------------------------------------------- synthetic (tests only)

def synthetic_grid(start: datetime, seconds: int, seed: int = 7, nominal: int = 50, grid: str = "GB") -> ReferenceSeries:
    """Two-timescale Ornstein-Uhlenbeck process plus on-the-hour dispatch dips.

    Matches the gross statistics of GB frequency (std ~50-70 mHz, minutes-long excursions).
    It is a stand-in for tests; real analyses must use NESO or Elexon data.
    """
    rng = np.random.default_rng(seed)

    def ou(tau, sigma):
        a = np.exp(-1.0 / tau)
        e = rng.normal(0, sigma * np.sqrt(1 - a * a), seconds)
        return signal.lfilter([1.0], [1.0, -a], e)

    t0 = int(start.timestamp())
    tt = np.arange(seconds) + t0
    dev = ou(25, 0.035) + ou(400, 0.04)
    sec_in_hour = tt % 3600
    dev -= 0.04 * np.exp(-sec_in_hour / 90.0) * (sec_in_hour < 600)   # hourly schedule changes
    dev += rng.normal(0, 0.0015, seconds)                              # measurement noise
    return ReferenceSeries(grid, nominal, t0, 1, dev, "synthetic OU model (TEST DATA, not a real grid)", synthetic=True)
