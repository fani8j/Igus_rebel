# Spine studio

Pick a product line, change only the size (diameter x length), see the finished box, export boxes.  One blank
picture per line; the numbers are typeset by `render.py`.  Listens on 127.0.0.1 only and needs no network.

    python3 server.py --templates DIR --set DIR [--port 8124] [--usd-python PATH]

Then open `http://127.0.0.1:8124/`.  Stop with Ctrl+C.

- `--templates DIR`: `<slug>/{template.json,blank.png}` (format in the docstring of `render.py`).  Changed files are
  read again automatically; reload the page to see new templates.
- `--set DIR`: a built set with `catalog_boxes.yaml` and `textures/<id>/<face>.png`.  The first box of a line is its
  base box: front, back, left, right, dimensions and mass come from it.

## The page

- Diameter and length: type, use -/+ (or the arrow keys), or click a known size.
- "Other printed text": REF (follows the size when the template has a rule), LOT, dates, SN.
- "Adjust lettering": the preview changes at once, but nothing is stored until "Save to template".  Export uses only
  saved templates.  The first original is kept as `template.json.orig`; "Reset to original" restores one field.
- "Boxes to export": add the current box or all ticked size combinations (REF is then automatic).

## Export

Writes `<set>/studio_exports/<name>/`: `textures/`, `catalog_boxes.yaml`, `usd/`, `verify.json`, `verify.log`.  An
existing name is refused.  The spine texture is 8 px/mm (`size_mm` of the template); top and bottom are the same.
The other four faces are copies of the base box, so any text printed on them does not follow the new size.
If the template's `size_mm` ratio differs from the base box by 5 % or more, the verify step fails that box.

The USD step runs with the USD python (needs pxr, cv2, numpy, yaml, PIL) and uses `../build_sim300.py` and
`../verify_usd.py`.  Without it the textures and yaml are still written and the job is reported as failed.

From the command line:

    python3 export.py --templates DIR --set DIR --out NAME_OR_DIR --rows rows.csv [--usd-python PATH] [--skip-usd]

`rows.csv` columns: `slug,diameter,length` and optionally `ref,lot,date,mfg,sn` (empty = automatic or default).

## Tests

    python3 -m pytest -p no:anyio -p no:cacheprovider test

They use a synthetic template and set.  `python3 test/test_studio.py DIR` writes that synthetic data for a manual run.

## New product line

1. Make one finished spine picture of the line (all panels, sharp text), cut to the exact spine proportions.
2. Describe its printed fields in a `spec.json` (rough rectangles and the text in them; format in the docstring of
   `make_templates.py`).
3. `python3 make_templates.py --spec spec.json --out LINES_DIR` finds the ink, picks the closest font by overlap, erases the
   text and writes `<slug>/{blank.png,template.json,check.png}`.  Compare the three rows of `check.png` (master, blank, typeset).
