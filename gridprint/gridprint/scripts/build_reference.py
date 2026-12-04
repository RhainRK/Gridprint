"""Download GB grid frequency reference data into data/.

  python scripts/build_reference.py --months 2025-01                # one month of real NESO 1 s data
  python scripts/build_reference.py --months 2024-01:2024-12        # a range of months
  python scripts/build_reference.py --months 2024 2025-01:2025-06   # whole years and ranges mix freely
  python scripts/build_reference.py --last 12                       # the 12 most recent months NESO has published
  python scripts/build_reference.py --list                          # which months NESO has, and which you've saved
  python scripts/build_reference.py --csv downloads/                # CSVs (or zips) downloaded by hand: files or folders
  python scripts/build_reference.py --elexon-hours 6                # last N hours, near-live, 15 s
  python scripts/build_reference.py --synthetic                     # offline test data only

Each month is saved as data/gb-neso-YYYY-MM.npz (about 3 MB). Months already saved are skipped unless
you pass --force, so you can rerun the same command to fill in any that failed. The server joins
consecutive months into one continuous record when it starts, and ignores the synthetic test file
once any real data is present.
"""
import argparse
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gridprint.reference import (fetch_elexon, fetch_neso_month, load_csv_file, load_directory,  # noqa: E402
                                 neso_month_urls, synthetic_grid)

DATA = Path(__file__).resolve().parents[1] / "data"


def parse_months(specs: list[str]) -> list[tuple[int, int]]:
    """'2025-01', '2024-01:2024-12' (or '..'), '2024' -> sorted, de-duplicated (year, month) pairs."""
    out: set[tuple[int, int]] = set()
    for spec in specs:
        spec = spec.strip()
        if re.fullmatch(r"\d{4}", spec):
            out.update((int(spec), m) for m in range(1, 13))
            continue
        parts = re.split(r":|\.\.", spec)
        if len(parts) > 2 or not all(re.fullmatch(r"\d{4}-\d{1,2}", p) for p in parts):
            raise SystemExit(f"Can't read the month '{spec}'. Use YYYY-MM, YYYY-MM:YYYY-MM or YYYY.")
        (y0, m0), (y1, m1) = [tuple(map(int, p.split("-"))) for p in (parts[0], parts[-1])]
        if not (1 <= m0 <= 12 and 1 <= m1 <= 12):
            raise SystemExit(f"'{spec}' has a month outside 1-12.")
        if (y1, m1) < (y0, m0):
            raise SystemExit(f"'{spec}' ends before it starts.")
        y, m = y0, m0
        while (y, m) <= (y1, m1):
            out.add((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return sorted(out)


def month_file(y: int, m: int) -> Path:
    return DATA / f"gb-neso-{y}-{m:02d}.npz"


def csv_inputs(items: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            files += sorted(q for q in p.iterdir() if q.suffix.lower() in (".csv", ".zip"))
        elif any(ch in item for ch in "*?["):
            files += sorted(Path().glob(item))
        else:
            files.append(p)
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", nargs="*", default=[], help="YYYY-MM, YYYY-MM:YYYY-MM or YYYY")
    ap.add_argument("--last", type=int, default=0, help="the N most recent months NESO has published")
    ap.add_argument("--list", action="store_true", help="show which months NESO publishes and which are saved")
    ap.add_argument("--force", action="store_true", help="download months again even if already saved")
    ap.add_argument("--elexon-hours", type=float, default=0)
    ap.add_argument("--csv", nargs="*", default=[], help="NESO CSV or zip files, or folders of them")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    DATA.mkdir(exist_ok=True)
    failed: list[str] = []

    months = parse_months(a.months)
    urls = None
    if months or a.last or a.list:
        print("Reading NESO's catalogue...")
        try:
            urls = neso_month_urls()
        except Exception as e:  # noqa: BLE001
            print(f"  couldn't reach NESO ({type(e).__name__}: {e}). Download the CSVs from "
                  "https://www.neso.energy/data-portal/system-frequency-data and use --csv.")
            return 1
        published = sorted(tuple(map(int, k.split("-"))) for k in urls)
        if a.list:
            print(f"NESO publishes {len(published)} months: {published[0][0]}-{published[0][1]:02d} to "
                  f"{published[-1][0]}-{published[-1][1]:02d}.")
            saved = [f"{y}-{m:02d}" for y, m in published if month_file(y, m).exists()]
            print(f"Saved here: {', '.join(saved) if saved else 'none yet'}")
        if a.last:
            months = sorted(set(months) | set(published[-a.last:]))

    for i, (y, m) in enumerate(months, 1):
        out = month_file(y, m)
        tag = f"[{i}/{len(months)}] {y}-{m:02d}"
        if out.exists() and not a.force:
            print(f"{tag}: already saved, skipping")
            continue
        print(f"{tag}: downloading a month of 1 s data (~50-100 MB)...", flush=True)
        try:
            ref = fetch_neso_month(y, m, urls)
        except Exception as e:  # noqa: BLE001 - one bad month shouldn't stop the rest
            print(f"  failed: {e}")
            failed.append(f"{y}-{m:02d}")
            continue
        ref.save(out)
        c = ref.coverage()
        print(f"  saved {out.name}: {c['days']} days, {c['valid_fraction']:.1%} valid ({out.stat().st_size / 1e6:.1f} MB)")

    for path in csv_inputs(a.csv):
        try:
            ref = load_csv_file(path)
        except Exception as e:  # noqa: BLE001
            print(f"{path.name}: failed: {e}")
            failed.append(path.name)
            continue
        mid = datetime.fromtimestamp((ref.t0 + ref.t_end) / 2, tz=timezone.utc)  # name it by the month it holds
        out = month_file(mid.year, mid.month)
        ref.save(out)
        print(f"{path.name}: saved {out.name} ({ref.coverage()['from_utc']} to {ref.coverage()['to_utc']})")

    if a.elexon_hours:
        end = datetime.now(timezone.utc).replace(microsecond=0)
        ref = fetch_elexon(end - timedelta(hours=a.elexon_hours), end)
        out = DATA / f"gb-elexon-{end:%Y%m%dT%H%M}.npz"
        ref.save(out)
        print(f"saved {out.name}: {ref.coverage()}")

    if a.synthetic:
        ref = synthetic_grid(datetime(2025, 1, 1, tzinfo=timezone.utc), 31 * 86400)
        out = DATA / "synthetic-2025-01.npz"
        ref.save(out)
        print(f"saved {out.name} (TEST DATA ONLY)")

    spans = load_directory(DATA)
    if spans:
        days = sum(len(r) * r.step_s for r in spans) / 86400
        disk = sum(p.stat().st_size for p in DATA.glob("*.npz")) / 1e6
        ram = sum(r.mhz.nbytes for r in spans) / 1e6
        n = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"
        print(f"\nGridprint will search {n(days)} days of grid data ({n(disk)} MB on disk, ~{n(ram)} MB in memory):")
        for r in spans:
            c = r.coverage()
            print(f"  {c['from_utc'][:10]} to {c['to_utc'][:10]}  {c['resolution_s']} s  {c['source']}")
    if failed:
        print(f"\nThese didn't work: {', '.join(failed)}. Rerun the same command to retry them, or download "
              "them from https://www.neso.energy/data-portal/system-frequency-data and use --csv.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
