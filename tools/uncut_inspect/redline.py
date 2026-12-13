"""Draw a thin red centre line on uncut areas and save its pixel points as JSON.
Check your labels:  --image X.png --label X.txt
Run the model:      --image X.png --weights best.pt
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np

def centerline(mask, step=8):
    """Ordered points along the long axis of one blob (assumes a gently curved strip)."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    mean = pts.mean(0)
    axis = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
    if axis[1] < 0:            # always order top -> bottom
        axis = -axis
    t = (pts - mean) @ axis
    n = max(2, int(np.ceil((t.max() - t.min()) / step)))
    edges = np.linspace(t.min(), t.max(), n + 1)
    idx = np.clip(np.digitize(t, edges) - 1, 0, n - 1)
    line = [pts[idx == i].mean(0) for i in range(n) if np.any(idx == i)]
    # extend to the true ends of the blob
    start = line[0] + axis * (t.min() - (line[0] - mean) @ axis)
    end = line[-1] + axis * (t.max() - (line[-1] - mean) @ axis)
    return np.round([start, *line, end]).astype(int)

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--label")
g.add_argument("--weights")
ap.add_argument("--class-id", type=int, default=0, help="use 1 for your ORIGINAL labels")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--min-area", type=int, default=50)
ap.add_argument("--out", default="redline_out")
a = ap.parse_args()

image = cv2.imread(a.image)
if image is None:
    raise SystemExit("Image not found: " + a.image)
h, w = image.shape[:2]
mask = np.zeros((h, w), np.uint8)

def fill(poly):
    if len(poly) >= 3:
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)

if a.label:
    for p in (l.split() for l in Path(a.label).read_text().splitlines()):
        if p and int(p[0]) == a.class_id:
            fill(np.array(p[1:], float).reshape(-1, 2) * [w, h])
else:
    from ultralytics import YOLO
    r = YOLO(a.weights).predict(a.image, imgsz=1280, conf=a.conf, retina_masks=True, verbose=False)[0]
    if r.masks is not None:
        for cls, poly in zip(r.boxes.cls.tolist(), r.masks.xy):
            if int(cls) == a.class_id:
                fill(poly)

count, comps = cv2.connectedComponents(mask)
segments = []
for i in range(1, count):
    blob = comps == i
    if blob.sum() < a.min_area:
        continue
    line = centerline(blob)
    cv2.polylines(image, [line], False, (0, 0, 255), 2, cv2.LINE_AA)
    segments.append({"start": line[0].tolist(), "end": line[-1].tolist(), "points": line.tolist()})

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
stem = Path(a.image).stem + ("_gt" if a.label else "_pred")
cv2.imwrite(str(out / f"{stem}.png"), image)
status = "uncut_found" if segments else "none_detected"
(out / f"{stem}.json").write_text(json.dumps({"status": status, "image_size": [w, h], "segments": segments}))
print(status, "| segments:", len(segments), "| saved:", out / f"{stem}.png")
