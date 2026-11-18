#!/usr/bin/env python3
"""Build a Label Studio import file (tasks.json) for every colour image of a cut_inspection dataset root.

    python3 make_tasks.py --root "/media/farhan/My Passport/igus_nvidia/cut_inspection" --out tasks.json [--box-id X ...] [--stage after]

Images are served by Label Studio's local-files serving: start it with
    LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<the same --root>
(setup_label_studio.sh prints the exact command) and the task URLs are /data/local-files/?d=<path relative to that root>.
Each task shows the PHYSICAL truth of its line (from <box>/truth.json) as text so the annotator sees what to expect:
the stretch(es) of the line that are really uncut, measured from the line's reference end, and which part of the line this
image covers.  'before' images (taken before the cut) are shown as "not yet cut (assumed uncut)".
Scene-camera frames (scene_color.png) are included as tasks too (no truth line; they are overview images) unless --no-scene.
"""
import argparse
import glob
import json
import os
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import truth as T  # noqa: E402


def local_files_url(rel_path: str) -> str:
    return "/data/local-files/?d=" + urllib.parse.quote(rel_path.replace(os.sep, "/"))


def truth_text(truth, line, stage, span_mm=None, line_len=None) -> str:
    cover = ""
    if span_mm:
        cover = f" This image covers {span_mm[0]:.0f}-{span_mm[1]:.0f} mm of the {line_len:.0f} mm line."
    if stage == "before":
        return f"{line}: BEFORE the cut - the tape is not cut yet (assumed uncut along the whole line).{cover}"
    if not truth:
        return f"{line}: no ground truth recorded for this box (run truth.py).{cover}"
    return T.summary_text(truth, line) + cover


def build_tasks(root: str, box_ids=None, stages=("before", "after"), with_scene=True):
    tasks = []
    for box_dir in sorted(glob.glob(os.path.join(root, "*"))):
        box = os.path.basename(box_dir)
        if not os.path.isdir(box_dir) or box.startswith(".") or (box_ids and box not in box_ids):
            continue
        try:
            truth = json.load(open(os.path.join(box_dir, "truth.json")))
        except (OSError, ValueError):
            truth = None
        for stage in stages:
            sdir = os.path.join(box_dir, stage)
            for color in sorted(glob.glob(os.path.join(sdir, "*_color.png"))):
                name = os.path.basename(color)[:-len("_color.png")]
                is_scene = name == "scene"
                if is_scene and not with_scene:
                    continue
                try:
                    meta = json.load(open(os.path.join(sdir, name + "_meta.json")))
                except (OSError, ValueError):
                    meta = {}
                line = meta.get("line", "scene")
                rel = os.path.relpath(color, root)
                txt = ("scene camera overview (no tape line to mark; label visible tape if you like)" if is_scene else
                       truth_text(truth, line, stage, meta.get("span_mm"), meta.get("line_len_mm")))
                tasks.append({"data": {"image": local_files_url(rel), "truth_summary": txt,
                                       "info": f"box {box} | stage {stage} | view {name} | arm {meta.get('arm', '-')}"
                                               f"{' | right mount NOMINAL (line prediction less exact)' if meta.get('mount_nominal') else ''}",
                                       "box_id": box, "stage": stage, "view": name, "line": line, "rel_path": rel.replace(os.sep, "/")},
                              "meta": {"span_mm": meta.get("span_mm"), "line_len_mm": meta.get("line_len_mm")}})
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset root (= LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT)")
    ap.add_argument("--out", default="tasks.json")
    ap.add_argument("--box-id", action="append", help="only these boxes (repeatable)")
    ap.add_argument("--stage", choices=["before", "after"], action="append", help="only these stages (repeatable)")
    ap.add_argument("--no-scene", action="store_true")
    a = ap.parse_args(argv)
    tasks = build_tasks(os.path.abspath(a.root), a.box_id, tuple(a.stage or ("before", "after")), not a.no_scene)
    with open(a.out, "w") as f:
        json.dump(tasks, f, indent=1)
    print(f"{len(tasks)} tasks -> {a.out}")
    return 0 if tasks else 1


if __name__ == "__main__":
    sys.exit(main())
