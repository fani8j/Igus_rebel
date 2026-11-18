#!/usr/bin/env python3
"""Record the PHYSICAL ground truth of a cut box: per tape line, was it fully cut, and if not, which stretches are still uncut.

    python3 truth.py --box-id box_001                 # asks about top_seam, left_face, right_face
    python3 truth.py --box-id box_001 --lines top_seam

Lines and their reference end (millimetres are measured ALONG the line from that end):
  top_seam   from the end nearer the LEFT arm   (seam_start, the end on the LEFT face)      -> seam_end (RIGHT face)
  left_face  from the BACK end of the top edge  (back_left corner, the cut direction)       -> front_left corner
  right_face from the BACK end of the top edge  (back_right corner, the cut direction)      -> front_right corner
('back' = the end of the carton farther from the robot bases / scene camera, +x in `world`; the arms cut the side cuts back -> front.)

Answers per line: fully cut y/n; if n, the uncut stretches as `start-end` mm (comma separated, 'all' = the whole line); line length
in mm (prefilled from session.json = the snapshot, editable); free note.  Validation: 0 <= start < end <= length, sorted,
non-overlapping.  Output: <session>/truth.json (schema cut_inspection_truth/v1); an existing file is backed up, never silently lost.
Enter on the length / note prompts keeps the default; `s` at the first question skips the line (it is then absent from truth.json).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys
from typing import Callable, Dict, List, Optional, Tuple

SCHEMA = "cut_inspection_truth/v1"
DEFAULT_ROOT = "/media/farhan/My Passport/igus_nvidia/cut_inspection"
LINES = ("top_seam", "left_face", "right_face")
REFERENCE = {
    "top_seam": "mm from the end nearer the LEFT arm (seam_start = the left face end)",
    "left_face": "mm from the BACK end of the top edge (back_left corner), towards the front corner",
    "right_face": "mm from the BACK end of the top edge (back_right corner), towards the front corner",
}
EPS = 1e-6


class TruthError(ValueError):
    pass


def parse_stretches(text: str, length_mm: float) -> List[List[float]]:
    """'0-45, 200-441' -> [[0,45],[200,441]]; 'all' -> [[0,length]]; '' -> [].  Raises TruthError."""
    t = text.strip().lower()
    if t in ("", "none"):
        return []
    if t == "all":
        return [[0.0, float(length_mm)]]
    out = []
    for part in re.split(r"[;,]", t):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:-|to|\.\.)\s*(\d+(?:\.\d+)?)(?:\s*mm)?", part)
        if not m:
            raise TruthError(f"cannot read stretch {part!r}; write it as START-END in mm, e.g. 120-190")
        out.append([float(m.group(1)), float(m.group(2))])
    return out


def validate_stretches(stretches: List[List[float]], length_mm: float) -> List[List[float]]:
    """Check ranges inside the line, start < end, sorted, non-overlapping.  Returns the stretches (as floats)."""
    if not (length_mm > 0):
        raise TruthError("line length must be positive")
    prev_end = -1.0
    for a, b in stretches:
        if not (a >= -EPS and b <= length_mm + EPS):
            raise TruthError(f"stretch {a:g}-{b:g} lies outside the line 0-{length_mm:g} mm")
        if not a < b - EPS:
            raise TruthError(f"stretch {a:g}-{b:g}: start must be smaller than end")
        if a < prev_end - EPS:
            raise TruthError(f"stretches must be sorted and must not overlap ({a:g}-{b:g} starts before {prev_end:g})")
        prev_end = b
    return [[float(a), float(b)] for a, b in stretches]


def make_line_record(fully_cut: bool, stretches: List[List[float]], length_mm: float, note: str, line: str) -> dict:
    stretches = validate_stretches(stretches, length_mm)
    if fully_cut and stretches:
        raise TruthError("fully cut = yes but uncut stretches were given")
    if not fully_cut and not stretches:
        raise TruthError("fully cut = no needs at least one uncut stretch ('all' for the whole line)")
    unc = sum(b - a for a, b in stretches)
    return {"fully_cut": bool(fully_cut), "uncut_mm": stretches, "length_mm": float(length_mm),
            "uncut_fraction": round(unc / length_mm, 4), "reference": REFERENCE.get(line, ""), "note": note.strip()}


def summary_text(truth: dict, line: str) -> str:
    """One-line human summary of a line (shown to the annotator in Label Studio)."""
    r = (truth.get("lines") or {}).get(line)
    if not r:
        return f"{line}: no ground truth recorded"
    if r["fully_cut"]:
        s = f"{line}: FULLY CUT (physical truth), length {r['length_mm']:.0f} mm"
    else:
        st = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in r["uncut_mm"])
        s = (f"{line}: NOT fully cut - uncut {st} mm of {r['length_mm']:.0f} mm "
             f"({100 * r.get('uncut_fraction', 0):.0f}% uncut; {r.get('reference', '')})")
    if r.get("note"):
        s += f"; note: {r['note']}"
    return s


def load_defaults(session_dir: str) -> Dict[str, float]:
    """Line lengths (mm) from session.json."""
    try:
        with open(os.path.join(session_dir, "session.json")) as f:
            lines = json.load(f).get("lines") or {}
        return {k: float(v["length_mm"]) for k, v in lines.items() if isinstance(v, dict) and "length_mm" in v}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _ask(inp: Callable[[str], str], out: Callable[[str], None], prompt: str) -> str:
    try:
        return inp(prompt)
    except EOFError:
        raise TruthError("stdin closed while a question was open - nothing written")


def ask_line(line: str, default_len: Optional[float], inp, out, max_tries: int = 5) -> Optional[dict]:
    out(f"\n=== {line}: {REFERENCE[line]} ===")
    # length
    length = default_len
    for _ in range(max_tries):
        t = _ask(inp, out, f"{line}: fully cut? [y/n, s = skip this line]: ").strip().lower()
        if t in ("y", "yes", "n", "no", "s", "skip"):
            break
        out("  please answer y, n or s")
    else:
        raise TruthError(f"{line}: no valid answer")
    if t in ("s", "skip"):
        return None
    fully = t in ("y", "yes")
    for _ in range(max_tries):
        pre = f"{length:.0f}" if length else "?"
        t = _ask(inp, out, f"{line}: line length in mm [{pre}]: ").strip()
        if not t and length:
            break
        try:
            v = float(t)
            if v > 0:
                length = v
                break
        except ValueError:
            pass
        out("  give the length in mm")
    else:
        raise TruthError(f"{line}: no valid length")
    stretches: List[List[float]] = []
    if not fully:
        for _ in range(max_tries):
            t = _ask(inp, out, f"{line}: UNCUT stretches, {REFERENCE[line]}\n   as START-END mm, comma separated (all = whole line): ")
            try:
                stretches = validate_stretches(parse_stretches(t, length), length)
                if not stretches:
                    raise TruthError("fully cut = no needs at least one stretch")
                break
            except TruthError as e:
                out(f"  invalid: {e}")
        else:
            raise TruthError(f"{line}: no valid stretches")
    note = _ask(inp, out, f"{line}: note (Enter = none): ")
    return make_line_record(fully, stretches, length, note, line)


def run(session_dir: str, lines=LINES, inp: Callable[[str], str] = input, out: Callable[[str], None] = print,
        force: bool = False) -> Optional[str]:
    """Interactive truth entry for one session dir.  Returns the path of the written truth.json (None if nothing was recorded)."""
    path = os.path.join(session_dir, "truth.json")
    if not os.path.isdir(session_dir):
        raise TruthError(f"{session_dir} does not exist (capture a session first)")
    if os.path.exists(path) and not force:
        t = _ask(inp, out, f"{path} exists. Overwrite (the old file is kept as .bak)? [y/N]: ").strip().lower()
        if t not in ("y", "yes"):
            out("kept the existing truth.json")
            return None
    defaults = load_defaults(session_dir)
    recs: Dict[str, dict] = {}
    for line in lines:
        r = ask_line(line, defaults.get(line), inp, out)
        if r is not None:
            recs[line] = r
    if not recs:
        out("no line recorded - nothing written")
        return None
    doc = {"schema": SCHEMA, "box_id": os.path.basename(os.path.normpath(session_dir)),
           "recorded_at": datetime.datetime.now().isoformat(timespec="seconds"), "lines": recs}
    if os.path.exists(path):
        shutil.copy2(path, path + ".bak-" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)
    out(f"\nwrote {path}")
    for line in recs:
        out("  " + summary_text(doc, line))
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box-id", required=True)
    ap.add_argument("--out", default=DEFAULT_ROOT, help=f"dataset root (default {DEFAULT_ROOT})")
    ap.add_argument("--lines", default=",".join(LINES), help="comma list of top_seam,left_face,right_face")
    ap.add_argument("--force", action="store_true", help="overwrite an existing truth.json without asking (it is backed up)")
    args = ap.parse_args(argv)
    lines = [x.strip() for x in args.lines.split(",") if x.strip()]
    bad = [x for x in lines if x not in LINES]
    if bad:
        print(f"unknown line(s) {bad}; choose from {LINES}")
        return 2
    try:
        run(os.path.join(args.out, args.box_id), lines, force=args.force)
    except TruthError as e:
        print(f"ERROR: {e}")
        return 1
    except KeyboardInterrupt:
        print("\ncancelled - nothing written")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
