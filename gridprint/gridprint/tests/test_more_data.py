"""Many months of grid data: compact storage, joining monthly files, chunked search, bulk download."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from gridprint.agent import Analyst
from gridprint.forensics import Case
from gridprint.match import match
from gridprint.reference import MISSING, ReferenceSeries, iso, load_directory, merge_references, synthetic_grid
from gridprint.synth import make_recording

SR = 8000
DAY = 86400


@pytest.fixture(scope="module")
def grid():
    return synthetic_grid(datetime(2025, 1, 1, tzinfo=timezone.utc), 4 * DAY, seed=21)


def _piece(ref, a_day, b_day, label, synthetic=False):
    return ReferenceSeries("GB", 50, ref.t0 + a_day * DAY, 1, None, f"NESO historic frequency ({label})",
                           synthetic, mhz=ref.mhz[a_day * DAY:b_day * DAY])


def _recording(ref, i, seconds, seed=1):
    return make_recording(ref.dev_hz[i:i + seconds + 20], 1, seconds, sr=SR, hum_rel_db=-40, seed=seed)


def test_storage_is_int16_and_reads_back_as_hertz(grid):
    assert grid.mhz.dtype == np.int16 and grid.mhz.nbytes == 2 * len(grid)
    m = grid.mhz.copy()
    m[10] = MISSING
    r = ReferenceSeries("GB", 50, grid.t0, 1, None, "x", mhz=m)
    seg = r.dev_hz[5:15]
    assert seg.dtype == np.float64 and np.isnan(seg[5]) and np.isnan(r.dev_hz[10])
    assert np.allclose(seg[:5], grid.mhz[5:10] / 1000.0)
    assert np.isnan(r.at([r.t0 - 5, r.t0 + 10])).all() and r.at([r.t0 + 3])[0] == grid.mhz[3] / 1000.0


def test_monthly_files_join_into_one_span(grid, tmp_path):
    for k in range(4):
        _piece(grid, k, k + 1, f"2025-01-0{k + 1}").save(tmp_path / f"gb-neso-day{k}.npz")
    spans = load_directory(tmp_path)
    assert len(spans) == 1
    assert spans[0].t0 == grid.t0 and np.array_equal(spans[0].mhz, grid.mhz)
    assert spans[0].source == "NESO historic frequency (2025-01-01 to 2025-01-04, 4 files)"


def test_small_gaps_are_bridged_and_large_ones_are_not(grid):
    a, b = _piece(grid, 0, 1, "a"), _piece(grid, 2, 3, "b")       # one missing day between them
    joined = merge_references([b, a])
    assert len(joined) == 1 and len(joined[0]) == 3 * DAY
    assert (joined[0].mhz[DAY:2 * DAY] == MISSING).all()
    far = ReferenceSeries("GB", 50, a.t0 + 30 * DAY, 1, None, "c", mhz=a.mhz)
    assert len(merge_references([a, far])) == 2


def test_real_data_replaces_the_synthetic_month(grid, tmp_path):
    _piece(grid, 0, 1, "test", synthetic=True).save(tmp_path / "synthetic.npz")
    _piece(grid, 1, 2, "real").save(tmp_path / "gb-neso-real.npz")
    spans = load_directory(tmp_path)
    assert len(spans) == 1 and not spans[0].synthetic


def test_recording_across_a_file_boundary_is_dated(grid):
    refs = merge_references([_piece(grid, k, k + 1, f"d{k}") for k in range(4)])
    i = 2 * DAY - 100                                               # starts 100 s before midnight
    c = Case(path="t", x=_recording(grid, i, 240), sr=SR, sha256="-", references=refs)
    m = c.match_grid(iso(grid.t0), iso(grid.t_end))
    assert m["best_recording_start_utc"] == iso(grid.t0 + i)
    assert m["combined_false_match_probability"] < 1e-3


def test_search_covers_separate_spans(grid):
    a = _piece(grid, 0, 2, "a")
    other = synthetic_grid(datetime(2025, 3, 1, tzinfo=timezone.utc), 2 * DAY, seed=33)
    b = ReferenceSeries("GB", 50, other.t0, 1, None, "b", mhz=other.mhz)
    i = DAY + 5000
    c = Case(path="t", x=_recording(other, i, 240), sr=SR, sha256="-", references=merge_references([a, b]))
    m = c.match_grid(iso(a.t0), iso(b.t_end))                     # one window over both spans and the gap
    assert m["best_recording_start_utc"] == iso(b.t0 + i)
    assert m["anchor"]["alignments_searched"] > 3 * DAY


def test_chunked_search_matches_one_pass(grid):
    i = 3 * DAY + 1234
    from gridprint.enf import extract_enf
    tr = extract_enf(_recording(grid, i, 180, seed=5), SR, 50)
    one = match(tr.t, tr.f - 50, grid, grid.t0, grid.t_end, chunk=10 * DAY)
    many = match(tr.t, tr.f - 50, grid, grid.t0, grid.t_end, chunk=7_777)
    assert one.best_start_ts == many.best_start_ts == grid.t0 + i
    assert abs(one.sigma - many.sigma) < 1e-6 and one.candidates == many.candidates
    assert abs(np.log(one.trials) - np.log(many.trials)) < 1e-9


def test_offline_pipeline_tests_the_claimed_day_first(grid):
    i = 2 * DAY + 50_000                                            # 3 Jan 2025, about 13:53 UTC
    case = Case(path="t", x=_recording(grid, i, 150, seed=8), sr=SR, sha256="-", references=[grid])
    an = Analyst(case, use_llm=False)
    report = an.investigate("Recorded on 3 January 2025")
    searches = [s["args"] for s in an.trace if s["tool"] == "match_grid"]
    assert searches[0]["start_utc"] == "2025-01-02T22:00:00Z" and searches[0]["end_utc"] == "2025-01-04T02:00:00Z"
    assert report.split("\n")[1].startswith("Consistent with the claim")


# --------------------------------------------------------------------------- the download script

def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_reference.py"
    spec = importlib.util.spec_from_file_location("build_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_month_ranges_and_years():
    p = _script().parse_months
    assert p(["2025-01"]) == [(2025, 1)]
    assert p(["2024-11:2025-02"]) == [(2024, 11), (2024, 12), (2025, 1), (2025, 2)]
    assert p(["2024-12..2025-01", "2025-01"]) == [(2024, 12), (2025, 1)]
    assert len(p(["2023"])) == 12
    with pytest.raises(SystemExit):
        p(["2025-03:2025-01"])
    with pytest.raises(SystemExit):
        p(["Jan 2025"])


def test_bulk_download_skips_saved_months_and_survives_failures(grid, tmp_path, monkeypatch):
    br = _script()
    monkeypatch.setattr(br, "DATA", tmp_path)
    monkeypatch.setattr(br, "neso_month_urls", lambda: {"2025-1": "u1", "2025-2": "u2", "2025-3": "u3"})
    fetched = []

    def fake_fetch(y, m, urls):
        fetched.append(m)
        if m == 2:
            raise LookupError("NESO had a hiccup")
        return _piece(grid, 0, 1, f"{y}-{m:02d}")
    monkeypatch.setattr(br, "fetch_neso_month", fake_fetch)

    assert br.main(["--months", "2025-01:2025-03"]) == 1            # one month failed: say so
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == ["gb-neso-2025-01.npz", "gb-neso-2025-03.npz"]
    fetched.clear()
    br.main(["--last", "3"])                                         # rerun: only the missing month is fetched
    assert fetched == [2]
