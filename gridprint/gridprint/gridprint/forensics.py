"""A forensic case: one recording, the analyses run on it, and their results.

Every public method returns plain JSON-able dicts. These are the tools the Nemotron agent
calls, and they are deterministic, so they can be tested without any model.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .audio import load_audio, sha256_file
from .enf import ENFTrace, detect_grid, extract_enf, phase_jumps_multi
from .match import MatchResult, match, segment_consistency
from .reference import ReferenceSeries, iso, parse_utc

LONDON = ZoneInfo("Europe/London")
CUT_MARGIN_S = 5.0  # ENF frames straddling a cut are contaminated; drop this much either side

GRIDS_60HZ = ("North America (USA, Canada, Mexico), much of Central America, parts of South America "
              "(e.g. Brazil, Colombia, Venezuela, Peru), South Korea, Taiwan, the Philippines, "
              "Saudi Arabia and western Japan")
GRIDS_50HZ = "Great Britain, Ireland, continental Europe, most of Africa, Asia and Oceania, and eastern Japan"


_DSP_CACHE: "OrderedDict[str, tuple]" = OrderedDict()  # sha256 -> (grid, trace, jumps); repeat analyses skip the DSP
_DSP_CACHE_SIZE = 16


def _local(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(LONDON).strftime("%a %d %b %Y, %H:%M:%S %Z")


@dataclass
class Placement:
    joint: float                          # chance of a placement this good, all pieces together
    piece: tuple[float, float]            # the anchor piece
    match: MatchResult                    # the anchor's match
    placed: dict                          # piece -> MatchResult
    runner_up: bool = False               # anchored at a runner-up fit rather than the best


@dataclass
class Case:
    path: str
    x: np.ndarray = field(repr=False, default=None)
    sr: int = 0
    sha256: str = ""
    grid: dict | None = None
    trace: ENFTrace | None = field(repr=False, default=None)
    jumps: list | None = None
    last_match: dict | None = None
    timeline_cuts: list = field(default_factory=list)
    _history: list = field(default_factory=list, repr=False)
    _match_obj: object = field(repr=False, default=None)
    references: list[ReferenceSeries] = field(default_factory=list, repr=False)

    @classmethod
    def open(cls, path: str | Path, references: list[ReferenceSeries]) -> "Case":
        sha = sha256_file(path)
        x, sr = load_audio(path)
        case = cls(path=str(path), x=x, sr=sr, sha256=sha, references=references)
        if sha in _DSP_CACHE:
            case.grid, case.trace, case.jumps = _DSP_CACHE[sha]
            _DSP_CACHE.move_to_end(sha)
        return case

    # ------------------------------------------------------------------ tool: analyse_recording
    def analyse_recording(self) -> dict:
        if self.grid is None:
            self.grid = detect_grid(self.x, self.sr)
            if self.grid["hum_detected"]:
                self.trace = extract_enf(self.x, self.sr, self.grid["nominal_hz"])
                self.jumps = phase_jumps_multi(self.x, self.sr, self.grid["nominal_hz"], self.trace.harmonics_used)
            else:
                self.jumps = []
            if self.sha256 and self.sha256 != "-":
                _DSP_CACHE[self.sha256] = (self.grid, self.trace, self.jumps)
                while len(_DSP_CACHE) > _DSP_CACHE_SIZE:
                    _DSP_CACHE.popitem(last=False)
        g = self.grid
        out = {
            "file_sha256": self.sha256,
            "duration_s": round(len(self.x) / self.sr, 1),
            "sample_rate_hz": self.sr,
            "mains_hum_detected": g["hum_detected"],
            "hum_snr_db_by_harmonic": g["harmonic_snr_db"],
        }
        if g["hum_detected"]:
            nom = g["nominal_hz"]
            dev = self.trace.deviation_mhz
            out.update({
                "grid_nominal_hz": nom,
                "grids_with_this_frequency": GRIDS_50HZ if nom == 50 else GRIDS_60HZ,
                "harmonics_used": self.trace.harmonics_used,
                "enf_mean_mhz_from_nominal": round(float(np.mean(dev)), 1),
                "enf_range_mhz": [round(float(dev.min()), 1), round(float(dev.max()), 1)],
                "phase_discontinuities": self.jumps,
            })
        else:
            out["note"] = ("No mains hum strong enough to track. Common innocent causes: battery device "
                           "recording outdoors, aggressive noise suppression, heavy compression. It is also "
                           "consistent with fully synthetic audio. On its own this proves nothing either way.")
        return out

    # ------------------------------------------------------------------ tool: list_reference_coverage
    def list_reference_coverage(self) -> dict:
        return {"references": [r.coverage() for r in self.references],
                "live_source": "Elexon FREQ (GB, ~15 s resolution) can be fetched for recent windows if enabled."}

    def _refs_for(self, start_ts: float, end_ts: float) -> list[ReferenceSeries]:
        """Spans to search: those at the recording's grid frequency that overlap the window, at the one
        resolution covering most of it (finer data wins a tie). Several months of 1 s data, saved as
        separate files, arrive here already joined into spans; any that are not joined are all searched."""
        nom = self.grid["nominal_hz"]
        by_step: dict[int, list[tuple[float, ReferenceSeries]]] = {}
        for r in self.references:
            if r.nominal != nom:
                continue
            ov = min(end_ts, r.t_end) - max(start_ts, r.t0)
            if ov > 0:
                by_step.setdefault(r.step_s, []).append((ov, r))
        if not by_step:
            return []
        step = max(by_step, key=lambda k: (sum(o for o, _ in by_step[k]), -k))
        return sorted((r for _, r in by_step[step]), key=lambda r: r.t0)

    def _pieces(self) -> list[tuple[float, float]]:
        t = self.trace.t
        cuts = sorted([j["t_s"] for j in self.jumps or []] + [c["t_s"] for c in self.timeline_cuts])
        edges = [t[0]] + cuts + [t[-1]]
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            a2 = a + (CUT_MARGIN_S if a != t[0] else 0)
            b2 = b - (CUT_MARGIN_S if b != t[-1] else 0)
            if b2 - a2 >= 20:
                out.append((a2, b2))
        return out or [(t[0], t[-1])]

    def _place(self, pieces: list[tuple[float, float]], refs: list[ReferenceSeries], s: float, e: float) -> "Placement":
        """Place every piece of the recording on the grid record.

        Each long-enough piece is tried as the anchor: searched across the whole window at its best fit
        and, when there are other pieces, at its runner-up fits too. The other pieces are then searched
        near the anchor, where chance has far fewer places to look. The placement kept is the one chance
        would be least likely to produce: the anchor's false-match probability (none for a runner-up,
        which earns no credit on its own) times each other piece's, times the number of placements tried.
        So a piece whose best fit is a fluke can't drag the others to the wrong time: they only agree
        with the true one."""
        t, dev = self.trace.t, self.trace.f - self.trace.nominal
        dur = t[-1] - t[0]
        sel = lambda pc: (t >= pc[0]) & (t <= pc[1])
        anchors = [pc for pc in pieces if pc[1] - pc[0] >= 45] or [max(pieces, key=lambda p: p[1] - p[0])]
        options: list[tuple[tuple, MatchResult, bool]] = []
        for pc in anchors:
            m = match(t[sel(pc)], dev[sel(pc)], refs, s, e)
            options.append((pc, m, False))
            if len(pieces) > 1:
                for cand in m.candidates[1:]:
                    st = parse_utc(cand["start_utc"]).timestamp()
                    span = next((r for r in refs if r.t0 <= st + pc[0] and st + pc[1] <= r.t_end), None)
                    if span is not None:
                        mc = match(t[sel(pc)], dev[sel(pc)], span, st - 2, st + 2)
                        options.append((pc, replace(mc, false_match_prob=1.0), True))
        best = None
        for pc, ma, runner_up in options:
            ref, st = ma.ref, ma.best_start_ts
            joint, placed = ma.false_match_prob, {pc: ma}
            for other in pieces:
                if other == pc:
                    continue
                lo = max(ref.t0, st - dur - 1800)
                hi = min(ref.t_end - (other[1] - other[0]), st + dur + 1800)
                mo = match(t[sel(other)], dev[sel(other)], ref, lo, hi)
                joint *= mo.false_match_prob
                placed[other] = mo
            if best is None or joint < best.joint:
                best = Placement(joint, pc, ma, placed, runner_up)
        if len(pieces) > 1:
            best.joint = min(1.0, best.joint * len(options))
        return best

    def _change_point(self, ref: ReferenceSeries, sA: float, sB: float) -> float:
        """Where the recording switches from fitting the grid at start sA to fitting it at sB."""
        t, dev = self.trace.t, self.trace.f - self.trace.nominal
        eA, eB = dev - ref.at(sA + t), dev - ref.at(sB + t)
        eA -= np.nanmedian(eA); eB -= np.nanmedian(eB)
        cA = np.concatenate([[0], np.nancumsum(eA ** 2)]); cB = np.concatenate([[0], np.nancumsum(eB ** 2)])
        k = np.arange(10, len(t) - 10)
        return float(t[k[int(np.argmin(cA[k] + (cB[-1] - cB[k])))]])

    def _split_test(self, refs: list[ReferenceSeries], s: float, e: float) -> dict | None:
        """Backstop for cuts that left no phase step (a splice in the middle of speech, say).

        Split the recording in two at a few points and place both parts. Where they fit the grid at
        times that disagree, a change-point scan finds the join; the clean pieces either side of it are
        then placed again, and the cut is accepted only if chance would rarely produce that placement
        (allowing for every split tried)."""
        t = self.trace.t
        dur = t[-1] - t[0]
        if dur < 80:
            return None
        fracs = (1 / 3, 1 / 2, 2 / 3)
        best, joins = None, []
        for fr in fracs:
            c = t[0] + fr * dur
            A, B = (float(t[0]), c - 2.0), (c + 2.0, float(t[-1]))
            if min(A[1] - A[0], B[1] - B[0]) < 30:
                continue
            pl = self._place([A, B], refs, s, e)
            mA, mB = pl.placed[A], pl.placed[B]
            if abs(mB.best_start_ts - mA.best_start_ts) <= 2 or min(mA.peak_corr, mB.peak_corr) < 0.7:
                continue
            join = self._change_point(mA.ref, mA.best_start_ts, mB.best_start_ts)
            if any(abs(join - j) < 3 for j in joins):
                continue  # this join was already tested
            joins.append(join)
            A2, B2 = (float(t[0]), join - CUT_MARGIN_S), (join + CUT_MARGIN_S, float(t[-1]))
            if min(A2[1] - A2[0], B2[1] - B2[0]) < 20:
                continue
            pl2 = self._place([A2, B2], refs, s, e)
            m2A, m2B = pl2.placed[A2], pl2.placed[B2]
            gap = m2B.best_start_ts - m2A.best_start_ts
            joint = min(1.0, pl2.joint * len(fracs))
            if abs(gap) <= 2 or min(m2A.peak_corr, m2B.peak_corr) < 0.8 or joint > 1e-3:
                continue
            measured = all(pc == pl2.piece or pl2.placed[pc].false_match_prob <= 0.01 for pc in (A2, B2))
            if best is None or joint < best[0]:
                best = (joint, join, gap if measured else None)
        if best is None:
            return None
        _, join, gap = best
        return {"t_s": round(float(join), 1), "found_by": "timeline change-point (the two parts fit the grid at different times)",
                "seconds_missing": None if gap is None else round(float(gap), 1)}

    # ------------------------------------------------------------------ tool: match_grid
    def match_grid(self, start_utc: str, end_utc: str) -> dict:
        self.analyse_recording()
        if not self.grid["hum_detected"]:
            return {"error": "No mains hum in this recording, so there is nothing to match."}
        s, e = parse_utc(start_utc).timestamp(), parse_utc(end_utc).timestamp()
        refs = self._refs_for(s, e)
        if not refs:
            return {"error": f"No {self.grid['nominal_hz']} Hz reference data covers {start_utc} to {end_utc}.",
                    "available": [r.coverage() for r in self.references]}
        s, e = max(s, refs[0].t0), min(e, max(r.t_end for r in refs) - (self.trace.t[-1] - self.trace.t[0]))
        if e <= s:
            return {"error": "The search window is shorter than the recording or outside the reference coverage."}
        t, dev = self.trace.t, self.trace.f - self.trace.nominal
        self.timeline_cuts = []  # timeline cuts are specific to this search window

        pieces = self._pieces()
        pl = self._place(pieces, refs, s, e)
        suspect = len(pieces) == 1 and not self.timeline_cuts and (
            pl.joint > 0.01  # no confident fit as one piece: perhaps it isn't one piece
            or any(sg["status"] == "displaced" for sg in segment_consistency(t, dev, pl.match.ref, pl.match.best_start_ts)))
        if suspect:  # a confident fit can still hide a cut: parts of it landing elsewhere give it away
            cut = self._split_test(refs, s, e)
            if cut:
                self.timeline_cuts.append(cut)
                pieces = self._pieces()
                pl = self._place(pieces, refs, s, e)
        joint, longest, anchor = pl.joint, pl.piece, pl.match
        ref = anchor.ref  # the span the recording was placed in; everything after works within it

        piece_results = []
        for a, b in pieces:
            mr = pl.placed[(a, b)]
            piece_results.append({
                "recording_from_s": round(float(a), 1), "recording_to_s": round(float(b), 1),
                "implied_recording_start_utc": iso(mr.best_start_ts), "_ts": mr.best_start_ts,
                "correlation": round(mr.peak_corr, 3), "significance_sigma": round(mr.sigma, 1),
                "false_match_probability": float(f"{mr.false_match_prob:.3g}"),
                "role": ("placed near anchor" if (a, b) != longest else
                         "anchor (a runner-up fit the other pieces agree with)" if pl.runner_up else
                         "anchor (searched whole window)"),
            })
        # A piece is placed confidently if it is the anchor, or chance would rarely put it where it landed.
        # Only confidently placed pieces may say how much audio is missing, or when the recording began.
        sure = [(a, b) == longest or pl.placed[(a, b)].false_match_prob <= 0.01 for a, b in pieces]
        gaps = []
        for n_b, (p, q) in enumerate(zip(piece_results[:-1], piece_results[1:])):
            d = q["_ts"] - p["_ts"]
            at = round(p["recording_to_s"] + CUT_MARGIN_S, 1)
            if not (sure[n_b] and sure[n_b + 1]):
                gaps.append({"at_recording_s": at, "seconds_missing": None, "seconds_overlapping_or_reordered": None,
                             "amount_unknown": True})
            elif abs(d) > 2:
                gaps.append({"at_recording_s": at,
                             "seconds_missing": round(float(d), 1) if d > 0 else None,
                             "seconds_overlapping_or_reordered": round(float(-d), 1) if d < 0 else None})
        # When the recording really started: the first piece's implied start, if it was placed confidently.
        # If audio before a cut couldn't be placed, the start is uncertain, and so is the claim about it.
        start_known = sure[0] and piece_results[0]["correlation"] >= 0.6
        first_start = piece_results[0]["_ts"] if start_known else anchor.best_start_ts
        if not start_known:
            joint = max(joint, pl.placed[pieces[0]].false_match_prob)
        for p in piece_results:
            p.pop("_ts")

        segs = segment_consistency(t, dev, ref, first_start)
        all_cuts = (self.jumps or []) + self.timeline_cuts
        for sg in segs:  # a segment containing a detected cut can't be judged on its own
            if any(sg["from_s"] - CUT_MARGIN_S <= j["t_s"] <= sg["to_s"] + CUT_MARGIN_S for j in all_cuts):
                sg["status"] = "spans a cut"
        res = {
            "best_recording_start_utc": iso(first_start),
            "best_recording_start_london": _local(first_start),
            "combined_false_match_probability": float(f"{joint:.3g}"),
            "start_uncertain": not start_known,
            "searched_utc": [iso(s), iso(e)],
            "anchor_piece_s": [round(float(longest[0]), 1), round(float(longest[1]), 1)],
            "anchor": anchor.summary(),
            "combined_note": ("Probability that chance alone would place every piece where it was placed "
                              "(anchor searched across the window, other pieces searched near the anchor; assumes independence)."),
            "pieces": piece_results,
            "edits_implied_by_timeline": gaps,
            "segment_check": segs,
            "reference": ref.coverage(),
        }
        if ref.synthetic:
            res["warning"] = "Reference is SYNTHETIC test data. Do not treat this result as evidence."
        # Keep the most convincing search as the case's working answer (used by check_edits and the plots).
        self._history.append((joint, res, (anchor, ref, longest), list(self.timeline_cuts)))
        _, self.last_match, self._match_obj, self.timeline_cuts = min(self._history, key=lambda h: h[0])
        return res

    # ------------------------------------------------------------------ tool: check_edits
    def check_edits(self) -> dict:
        self.analyse_recording()
        if not self.grid["hum_detected"]:
            return {"result": "not possible", "reason": "no mains hum to test for continuity"}
        out = {"phase_discontinuities": self.jumps,
               "method": "Hum phase should evolve smoothly in an unedited recording; a step means audio was cut and joined."}
        if self.timeline_cuts:
            out["cuts_found_from_timeline"] = self.timeline_cuts
        if self.last_match:
            out["timeline_gaps"] = self.last_match["edits_implied_by_timeline"]
            out["segments"] = self.last_match["segment_check"]
            displaced = [s for s in self.last_match["segment_check"] if s["status"] == "displaced"]
            out["displaced_segments"] = len(displaced)
        susp = bool(self.jumps) or bool(self.timeline_cuts) or bool(out.get("timeline_gaps")) or bool(out.get("displaced_segments"))
        out["edit_suspected"] = susp
        return out
