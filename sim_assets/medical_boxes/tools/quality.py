#!/usr/bin/env python3
"""Quality scores of the cartons (two independent reviewers) as catalogue data.

Files (one `units:` mapping each, unit id = "<set>/<carton id>"):
    catalog/quality_scores.yaml                      PUBLIC: main/* and public/* units
    catalog/eval_20261216/quality_scores.yaml        PRIVATE (git-ignored): full/* units
Per unit: astra / gemini {geometry, spine, faces, metadata, usd, overall}, mean_overall (mean of the two
`overall`), grade (A >= 8, B >= 6.5, C >= 5, D < 5), date, top_issues (<= 3), fix_type, fix_types (per reviewer),
`post_score_fixes` (what was changed after the scoring, from quality_fixes.yaml) and `history` (earlier scorings;
a re-score appends the previous values instead of overwriting them).

Build the files from reviewer output (re-runnable; a second date appends to `history`):
    python3 tools/quality.py build --scores-dir catalog/eval_20261216/review/scores_20261218 --date 2026-12-18

Consumers import this module: build_catalog.py / catalog_extra.py write a `quality:` block into
catalog_boxes.yaml (quality_block_lines), build_usd.py writes quality_mean / quality_band into customData,
make_viewer.py shows the badge (boxes.yaml mains read `main/<id>` from the public file).
"""
import argparse
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PUBLIC_FILE = os.path.join(ROOT, "catalog", "quality_scores.yaml")
PRIVATE_FILE = os.path.join(ROOT, "catalog", "eval_20261216", "quality_scores.yaml")
SUBSCORES = ["geometry", "spine", "faces", "metadata", "usd", "overall"]
FIX_PRIORITY = ["recapture_photo", "recrop", "redraw", "face_art", "metadata", "measure", "none"]
# issue text of PUBLIC units must not carry private material (the reviewers saw private alternatives next to them)
PRIVATE_WORDS = re.compile(r"private|full/|override|add-on|addon|eval_2026", re.I)


def band(mean):
    return "A" if mean >= 8.0 else "B" if mean >= 6.5 else "C" if mean >= 5.0 else "D"


def load_units(path):
    if not path or not os.path.isfile(path):
        return {}
    return (yaml.safe_load(open(path)) or {}).get("units") or {}


def entry_for(units, ids, *keys):
    for set_name in keys:
        for i in ids:
            e = units.get("%s/%s" % (set_name, i))
            if e:
                return e
    return None


def lookup(box_id, sets=("main", "public"), files=(PUBLIC_FILE,)):
    """Quality entry of a carton id from the given files/sets (first hit)."""
    for p in files:
        e = entry_for(load_units(p), [box_id], *sets)
        if e:
            return e
    return None


def compact(e):
    """The part of an entry that goes into catalog_boxes.yaml / the viewer / USD (no history)."""
    out = {"mean_overall": e["mean_overall"], "grade": e["grade"], "date": str(e["date"]),
           "astra": dict(e["astra"]), "gemini": dict(e["gemini"]), "top_issues": list(e.get("top_issues") or []),
           "fix_type": e.get("fix_type", "none")}
    if e.get("post_score_fixes"):
        out["post_score_fixes"] = list(e["post_score_fixes"])
    return out


def quality_block_lines(e, indent=4):
    """YAML lines of the `quality:` block of a box entry (empty list when e is None)."""
    if not e:
        return []
    txt = yaml.safe_dump({"quality": compact(e)}, sort_keys=False, default_flow_style=None, width=1000,
                         allow_unicode=True)
    pad = " " * indent
    return [pad + l for l in txt.rstrip("\n").split("\n")]


# ---------------------------------------------------------------------------------------------
def _tok(s):
    return set(re.findall(r"[a-z0-9.]+", s.lower())) - {"the", "a", "and", "of", "is", "to", "in", "with", "on", "for", "are", "as"}


def _short(s, n=130):
    s = " ".join(str(s).split())
    if len(s) <= n:
        return s
    cut = max(s.rfind(",", 0, n), s.rfind(";", 0, n), s.rfind(" ", 0, n))
    return s[:cut if cut > 40 else n].rstrip(" ,;") + "..."


def merge_issues(a_issues, g_issues, private_ok):
    out, toks = [], []
    cand = []
    for k in range(max(len(a_issues), len(g_issues))):
        for lst in (a_issues, g_issues):
            if k < len(lst):
                cand.append(lst[k])
    for s in cand:
        if not private_ok and PRIVATE_WORDS.search(s):
            continue
        t = _tok(s)
        if any(len(t & u) / max(1, min(len(t), len(u))) > 0.6 for u in toks):
            continue
        out.append(_short(s))
        toks.append(t)
        if len(out) == 3:
            break
    return out


def build(scores_dir, date, fixes_public, fixes_private, out_public, out_private):
    units = json.load(open(os.path.join(scores_dir, "units.json")))["units"]
    A = json.load(open(os.path.join(scores_dir, "astra", "scores.json")))["units"]
    G = json.load(open(os.path.join(scores_dir, "gemini", "scores.json")))["units"]
    fixes = {}
    for p in (fixes_public, fixes_private):
        if p and os.path.isfile(p):
            fixes.update((yaml.safe_load(open(p)) or {}).get("units") or {})
    for path, sets in ((out_public, ("main", "public")), (out_private, ("full",))):
        old = load_units(path)
        new = {}
        for u in units:
            if u["set"] not in sets:
                continue
            k = u["unit"]
            a, g = A[k], G[k]
            mean = round((a["overall"] + g["overall"]) / 2.0, 2)
            e = {"astra": {s: a[s] for s in SUBSCORES}, "gemini": {s: g[s] for s in SUBSCORES},
                 "mean_overall": mean, "grade": band(mean), "date": date,
                 "top_issues": merge_issues(a.get("issues") or [], g.get("issues") or [], u["set"] == "full"),
                 "fix_type": min((a["fix"]["type"], g["fix"]["type"]), key=FIX_PRIORITY.index),
                 "fix_types": {"astra": a["fix"]["type"], "gemini": g["fix"]["type"]}}
            if k in fixes:
                e["post_score_fixes"] = list(fixes[k])
            prev = old.get(k)
            hist = list((prev or {}).get("history") or [])
            if prev and str(prev.get("date")) != date:
                hist.append({"date": str(prev["date"]), "astra_overall": prev["astra"]["overall"],
                             "gemini_overall": prev["gemini"]["overall"], "mean_overall": prev["mean_overall"],
                             "grade": prev["grade"]})
            e["history"] = hist
            new[k] = e
        head = ("# Quality scores of the %s cartons: two independent reviewers (Astra, Gemini), generated by "
                "tools/quality.py build.\n# mean_overall = mean of both `overall`; grade A >= 8, B >= 6.5, C >= 5, D < 5. "
                "Scores describe the cartons AS SCORED on `date`;\n# `post_score_fixes` lists what was changed afterwards. "
                "`history` keeps earlier scorings (a re-score appends).\n" % ("PRIVATE full-set" if "full" in sets else "public"))
        with open(path, "w") as f:
            f.write(head + yaml.safe_dump({"units": new}, sort_keys=False, default_flow_style=None, width=140,
                                          allow_unicode=True))
        print("wrote %s (%d units)" % (path, len(new)))


def rescore(rescore_dir, date, prev_fixes, fixes_public, fixes_private, out_public, out_private):
    """Apply a re-score (astra/rescore.json, gemini/rescore.json, same unit keys as the first scoring) to the quality files.
    The values being replaced (and the fixes listed in `prev_fixes`, i.e. what had been changed before this re-score) are appended to
    `history`; `post_score_fixes` then holds only what was changed after the re-score (fixes_public / fixes_private).
    Units that were not re-scored are left untouched.  Re-running with the same date does not append a second history entry."""
    A = json.load(open(os.path.join(rescore_dir, "astra", "rescore.json")))["units"]
    G = json.load(open(os.path.join(rescore_dir, "gemini", "rescore.json")))["units"]
    assert set(A) == set(G), set(A) ^ set(G)
    prev, new_fix = {}, {}
    if prev_fixes and os.path.isfile(prev_fixes):
        prev.update((yaml.safe_load(open(prev_fixes)) or {}).get("units") or {})
    for p in (fixes_public, fixes_private):
        if p and os.path.isfile(p):
            new_fix.update((yaml.safe_load(open(p)) or {}).get("units") or {})
    for path in (out_public, out_private):
        units = load_units(path)
        head = "".join(l for l in open(path) if l.startswith("#"))
        n = 0
        for k in A:
            if k not in units:
                continue
            old, a, g = units[k], A[k], G[k]
            hist = list(old.get("history") or [])
            if str(old["date"]) != date:
                h = {"date": str(old["date"]), "astra_overall": old["astra"]["overall"], "gemini_overall": old["gemini"]["overall"],
                     "mean_overall": old["mean_overall"], "grade": old["grade"], "top_issues": list(old.get("top_issues") or [])}
                fx = prev.get(k) or old.get("post_score_fixes")
                if fx:
                    h["fixes_before_rescore"] = list(fx)
                hist.append(h)
            mean = round((a["overall"] + g["overall"]) / 2.0, 2)
            e = {"astra": {x: a[x] for x in SUBSCORES}, "gemini": {x: g[x] for x in SUBSCORES}, "mean_overall": mean, "grade": band(mean),
                 "date": date, "top_issues": merge_issues(a.get("issues") or [], g.get("issues") or [], k.startswith("full/")),
                 "fix_type": min((a["fix"]["type"], g["fix"]["type"]), key=FIX_PRIORITY.index),
                 "fix_types": {"astra": a["fix"]["type"], "gemini": g["fix"]["type"]}}
            if k in new_fix:
                e["post_score_fixes"] = list(new_fix[k])
            e["history"] = hist
            units[k] = e
            n += 1
        # units not re-scored keep their entry, but pick up new post-score fixes
        for k, fx in new_fix.items():
            if k in units and k not in A:
                units[k]["post_score_fixes"] = list(fx)
        with open(path, "w") as f:
            f.write(head + yaml.safe_dump({"units": units}, sort_keys=False, default_flow_style=None, width=140, allow_unicode=True))
        print("rescored %d units in %s" % (n, path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--scores-dir", required=True)
    b.add_argument("--date", required=True)
    b.add_argument("--fixes-public", default=os.path.join(ROOT, "catalog", "quality_fixes.yaml"))
    b.add_argument("--fixes-private", default=os.path.join(ROOT, "catalog", "eval_20261216", "quality_fixes.yaml"))
    b.add_argument("--out-public", default=PUBLIC_FILE)
    b.add_argument("--out-private", default=PRIVATE_FILE)
    r = sub.add_parser("rescore")
    r.add_argument("--rescore-dir", required=True)
    r.add_argument("--date", required=True)
    r.add_argument("--prev-fixes-public", default=os.path.join(ROOT, "catalog", "quality_fixes_before_rescore.yaml"))
    r.add_argument("--prev-fixes-private", default=os.path.join(ROOT, "catalog", "eval_20261216", "quality_fixes_before_rescore.yaml"))
    r.add_argument("--fixes-public", default=os.path.join(ROOT, "catalog", "quality_fixes.yaml"))
    r.add_argument("--fixes-private", default=os.path.join(ROOT, "catalog", "eval_20261216", "quality_fixes.yaml"))
    r.add_argument("--out-public", default=PUBLIC_FILE)
    r.add_argument("--out-private", default=PRIVATE_FILE)
    a = ap.parse_args()
    if a.cmd == "rescore":
        # the previous fixes files are merged (public + private keys are disjoint)
        import tempfile
        merged = {}
        for pth in (a.prev_fixes_public, a.prev_fixes_private):
            if os.path.isfile(pth):
                merged.update((yaml.safe_load(open(pth)) or {}).get("units") or {})
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as t:
            yaml.safe_dump({"units": merged}, t)
        rescore(a.rescore_dir, a.date, t.name, a.fixes_public, a.fixes_private, a.out_public, a.out_private)
        os.unlink(t.name)
        return
    build(a.scores_dir, a.date, a.fixes_public, a.fixes_private, a.out_public, a.out_private)


if __name__ == "__main__":
    sys.exit(main())
