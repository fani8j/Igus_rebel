#!/usr/bin/env python3
"""Build a local HTML viewer of the uncut-tape model results next to the original inspection photos.

  python3 tools/uncut_inspect/make_viewer.py [--root DIR] [--run-model]

DIR (default scan_results/real_angle_trial_right_20261130) holds run_log.csv, inspect/<run>/<HHMMSS>/ (after the cut)
and inspect_before/<run>/<HHMMSS>/ (before the cut). Writes DIR/uncut_viewer.html: one card per run with the operator
label from run_log.csv (tape_result, cut mm, notes) and, for the before and after photo, the ORIGINAL wrist photo and
the MODEL photo (red line on uncut tape) with the model status. Images are linked with relative paths (nothing is
copied), so open the file in a browser on this PC: xdg-open DIR/uncut_viewer.html. Re-run to refresh;
run_right_cut.sh does that at the end of every run.

--run-model also runs the model (inspect_uncut.sh, CPU, ~3 s per photo) on captures that have no uncut_v3/ output yet
(older runs). Agreement shown per run: label full -> the after photo should be none_detected; label partial/none ->
uncut_found. The model is a TEST model; this is for looking, not for deciding.
"""
import argparse
import csv
import html
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1] / "scan_results" / "real_angle_trial_right_20261130"


def latest_capture(folder):
    caps = sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    caps = [c for c in caps if (c / "wrist_color.png").is_file()]
    return caps[-1] if caps else None


def model_result(cap):
    if cap is None:
        return None
    j = cap / "uncut_v3" / "wrist_color_pred.json"
    if not j.is_file():
        return {"status": "not run", "segments": []}
    try:
        return json.loads(j.read_text())
    except ValueError:
        return {"status": "unreadable", "segments": []}


def rel(root, p):
    return os.path.relpath(p, root).replace(os.sep, "/")


def photo_block(root, title, cap, res):
    if cap is None:
        return f'<div class="shot empty"><h4>{title}</h4><p>no capture</p></div>'
    status = res["status"]
    nseg = len(res.get("segments", []))
    cls = {"uncut_found": "bad", "none_detected": "good"}.get(status, "na")
    orig = rel(root, cap / "wrist_color.png")
    pred = cap / "uncut_v3" / "wrist_color_pred.png"
    pred_html = (f'<a href="{html.escape(rel(root, pred))}" target="_blank"><img loading="lazy" '
                 f'src="{html.escape(rel(root, pred))}"></a>') if pred.is_file() else '<p class="na">model not run</p>'
    return (f'<div class="shot"><h4>{title} <span class="tag {cls}">{html.escape(status)}'
            f'{f" ({nseg})" if status == "uncut_found" else ""}</span> <small>{html.escape(cap.name)}</small></h4>'
            f'<div class="pair"><figure><a href="{html.escape(orig)}" target="_blank"><img loading="lazy" '
            f'src="{html.escape(orig)}"></a><figcaption>original</figcaption></figure>'
            f'<figure>{pred_html}<figcaption>model (red = uncut)</figcaption></figure></div></div>')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--run-model", action="store_true", help="run the model on captures without output first")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    log = {}
    if (root / "run_log.csv").is_file():
        with open(root / "run_log.csv", newline="") as f:
            for row in csv.DictReader(f):
                log[row["run_id"]] = row
    runs = set(log)
    for sub in ("inspect", "inspect_before"):
        if (root / sub).is_dir():
            runs |= {p.name for p in (root / sub).iterdir() if p.is_dir()}
    runs = sorted(runs, key=lambda r: (int(r[1:]) if r[1:].isdigit() else 10**6, r), reverse=True)

    if a.run_model:
        todo = [c for r in runs for c in (latest_capture(root / "inspect_before" / r), latest_capture(root / "inspect" / r))
                if c is not None and not (c / "uncut_v3" / "wrist_color_pred.json").is_file()]
        if todo:
            print(f"running the model on {len(todo)} captures ...")
            subprocess.run([str(HERE / "inspect_uncut.sh"), *map(str, todo)], check=False)

    cards, n_agree, n_dis, n_cmp = [], 0, 0, 0
    for r in runs:
        row = log.get(r, {})
        before, after = latest_capture(root / "inspect_before" / r), latest_capture(root / "inspect" / r)
        rb, ra = model_result(before), model_result(after)
        label = (row.get("tape_result") or "").strip().lower()
        agree = ""
        if ra and ra["status"] in ("uncut_found", "none_detected") and label in ("full", "partial", "none"):
            ok = (ra["status"] == "none_detected") == (label == "full")
            n_cmp += 1
            n_agree += ok
            n_dis += not ok
            agree = '<span class="tag good">model agrees</span>' if ok else '<span class="tag bad">model DISAGREES</span>'
        notes = html.escape(row.get("notes", ""))
        cards.append(
            f'<section class="card" data-dis="{int("DISAGREES" in agree)}" data-before="{int(before is not None)}">'
            f'<header><h3>{html.escape(r)}</h3><span>{html.escape(row.get("time", ""))}</span>'
            f'<span class="label">label: <b>{html.escape(label or "-")}</b>'
            f'{" / cut " + html.escape(row["cut_mm"]) + " mm" if row.get("cut_mm") else ""}</span>{agree}</header>'
            f'<p class="notes">{notes}</p><div class="shots">'
            f'{photo_block(root, "BEFORE cut", before, rb) if before is not None else ""}'
            f'{photo_block(root, "AFTER cut", after, ra)}</div></section>')

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Uncut tape viewer</title>
<style>
:root {{ --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --muted:#667; --line:#dde1e7; --good:#1b7f3b; --bad:#c62828; --na:#888; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171c; --card:#1d2128; --ink:#e6e8ec; --muted:#9aa3ad; --line:#2d333c; --good:#4caf6e; --bad:#ef5350; --na:#888; }} }}
body {{ margin:0; padding:16px; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui,sans-serif; }}
h1 {{ font-size:20px; margin:0 0 4px; }} .sub {{ color:var(--muted); margin:0 0 12px; }}
.bar {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
.bar button {{ border:1px solid var(--line); background:var(--card); color:var(--ink); padding:6px 12px; border-radius:6px; cursor:pointer; }}
.bar button.on {{ border-color:var(--ink); font-weight:600; }}
.bar .upd {{ margin-left:auto; background:var(--good); color:#fff; border-color:var(--good); font-weight:600; }}
.bar .upd:disabled {{ opacity:.6; cursor:wait; }} #updmsg {{ align-self:center; margin:0; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; margin-bottom:14px; }}
.card header {{ display:flex; gap:12px; align-items:baseline; flex-wrap:wrap; }} .card h3 {{ margin:0; font-size:18px; }}
.card header span {{ color:var(--muted); }} .label b {{ color:var(--ink); }}
.notes {{ color:var(--muted); margin:4px 0 8px; }}
.shots {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:12px; }}
.shot h4 {{ margin:0 0 6px; font-size:14px; }} .shot small {{ color:var(--muted); font-weight:400; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:6px; }}
figure {{ margin:0; }} img {{ width:100%; display:block; border-radius:6px; border:1px solid var(--line); }}
figcaption {{ color:var(--muted); font-size:12px; text-align:center; }}
.tag {{ display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; font-weight:600; color:#fff; }}
.tag.good {{ background:var(--good); }} .tag.bad {{ background:var(--bad); }} .tag.na {{ background:var(--na); }}
.na {{ color:var(--muted); }} .empty p {{ color:var(--muted); }}
@media (max-width:520px) {{ .shots {{ grid-template-columns:1fr; }} }}
</style></head><body>
<h1>Uncut tape: model vs. photos</h1>
<p class="sub">{html.escape(str(root))} &middot; model uncut_v3 (TEST model, information only) &middot; built {time.strftime("%Y-%m-%d %H:%M")}
&middot; after-cut photo vs. operator label: {n_agree}/{n_cmp} agree, {n_dis} disagree &middot; click a photo for full size</p>
<div class="bar"><button class="on" data-f="all">All runs ({len(runs)})</button>
<button data-f="dis">Model disagrees with the label ({n_dis})</button><button data-f="before">With before photo</button>
<button id="upd" class="upd">&#8635; Update (new cuts)</button><span id="updmsg" class="sub"></span></div>
{''.join(cards)}
<script>
document.getElementById('upd').onclick = async () => {{
  const b = document.getElementById('upd'), m = document.getElementById('updmsg');
  if (location.protocol === 'file:') {{
    m.textContent = 'Update needs the viewer server (http://127.0.0.1:8098): reloading the page only';
    setTimeout(() => location.reload(), 800); return;
  }}
  b.disabled = true; m.textContent = 'running the model on new captures and rebuilding ...';
  try {{
    const r = await fetch('/update', {{method: 'POST'}}); const t = await r.text();
    m.textContent = t; if (r.ok) setTimeout(() => location.reload(), 600); else b.disabled = false;
  }} catch (e) {{ m.textContent = 'viewer server not reachable: ' + e; b.disabled = false; }}
}};
document.querySelectorAll('.bar button[data-f]').forEach(b => b.onclick = () => {{
  document.querySelectorAll('.bar button[data-f]').forEach(x => x.classList.toggle('on', x === b));
  const f = b.dataset.f;
  document.querySelectorAll('.card').forEach(c => c.style.display =
    f === 'all' || (f === 'dis' && c.dataset.dis === '1') || (f === 'before' && c.dataset.before === '1') ? '' : 'none');
}});
</script></body></html>"""
    out = root / "uncut_viewer.html"
    out.write_text(page, encoding="utf-8")
    print(f"viewer: {out} ({len(runs)} runs; after-cut model vs label: {n_agree}/{n_cmp} agree)")


if __name__ == "__main__":
    main()
