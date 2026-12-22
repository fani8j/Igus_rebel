"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k in e) e[k] = v; else e.setAttribute(k, v);
  }
  e.append(...kids);
  return e;
};
const TEXT_KEYS = ["ref", "lot", "date", "mfg", "sn"];
const LABELS = { ref: "REF", lot: "LOT", date: "Date", mfg: "Made on", sn: "SN", diameter: "Diameter", length: "Length" };
const NUM_RE = /^\d{1,4}([.,]\d{1,3})?$/;

let lines = [], fonts = [], current = null, rows = [];
const state = {};          // per slug: {diameter, length, ref, autoRef, lot, date, mfg, sn}
let override = {};         // unsaved lettering changes of the current line: {key: changes}

// ---------------------------------------------------------------- server

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let r;
  try { r = await fetch(path, opt); } catch (e) { throw new Error("The studio server does not answer."); }
  if (!r.ok) {
    let msg = "Request failed (" + r.status + ").";
    try { msg = (await r.json()).error || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  return (r.headers.get("Content-Type") || "").startsWith("image/") ? r.blob() : r.json();
}

function showError(id, msg) {
  $(id).textContent = msg || "";
  $(id).hidden = !msg;
}

function has(line, key) { return line.fields.some((f) => f.key === key); }

function query(line, scale, extra) {
  const s = state[line.slug];
  const q = new URLSearchParams({ slug: line.slug, diameter: s.diameter, length: s.length, scale: String(scale) });
  for (const k of TEXT_KEYS) {
    if (k === "ref" && line.ref_pattern && s.autoRef) continue;
    if (has(line, k) || k === "ref") q.set(k, s[k]);
  }
  if (extra && Object.keys(extra).length) q.set("override", JSON.stringify(extra));
  return "/api/render?" + q.toString();
}

// ---------------------------------------------------------------- line list

function lineName(l) { return l.variant ? l.line + " (" + l.variant + ")" : l.line; }

function initState(l) {
  if (state[l.slug]) return;
  const d = l.defaults || {}, first = (l.sizes && l.sizes[0]) || ["", ""];
  const s = { diameter: String(d.diameter || first[0]), length: String(d.length || first[1]), autoRef: !!l.ref_pattern };
  for (const k of TEXT_KEYS) s[k] = String(d[k] || "");
  state[l.slug] = s;
}

function renderList() {
  const q = $("search").value.trim().toLowerCase();
  const items = lines.filter((l) => lineName(l).toLowerCase().includes(q)).map((l) => {
    const b = el("button", { type: "button", onclick: () => select(l.slug) }, lineName(l));
    b.dataset.slug = l.slug;
    if (current && current.slug === l.slug) b.setAttribute("aria-current", "true");
    if (l.error) b.append(el("div", { className: "error", textContent: l.error }));
    else b.append(el("img", { loading: "lazy", alt: "", src: query(l, 1) }));
    return el("li", {}, b);
  });
  if (!items.length) items.push(el("li", { className: "muted", textContent: lines.length ? "No line matches." : "No templates." }));
  $("lines").replaceChildren(...items);
}

function refreshThumb(line) {
  for (const b of $("lines").querySelectorAll("button")) {
    const img = b.querySelector("img");
    if (b.dataset.slug === line.slug && img) img.src = query(line, 1);
  }
}

// ---------------------------------------------------------------- selection

function select(slug) {
  const l = lines.find((x) => x.slug === slug);
  if (!l || l.error) return;
  current = l;
  override = {};
  for (const b of $("lines").querySelectorAll("button")) {
    if (b.dataset.slug === slug) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
  }
  $("title").textContent = lineName(l);
  $("subtitle").textContent = l.count + (l.count === 1 ? " box" : " boxes") + " of this line in the set, spine " + l.size_mm[0] + " x " + l.size_mm[1] + " mm";
  showError("setProblem", l.set_problem);
  $("diameter").value = state[slug].diameter;
  $("length").value = state[slug].length;
  renderChips();
  renderOther();
  renderAdjust();
  buildCube();
  updatePreview(0);
}

function known(key) {
  const i = key === "diameter" ? 0 : 1;
  return [...new Set(current.sizes.map((s) => String(s[i])))].sort((a, b) => parseFloat(a.replace(",", ".")) - parseFloat(b.replace(",", ".")));
}

function renderChips() {
  for (const key of ["diameter", "length"]) {
    $("chips-" + key).replaceChildren(...known(key).map((v) => {
      const b = el("button", { type: "button", textContent: v, onclick: () => setValue(key, v) });
      b.setAttribute("aria-pressed", String(parseFloat(v.replace(",", ".")) === parseFloat(state[current.slug][key].replace(",", "."))));
      return b;
    }));
    const boxes = known(key).map((v) => el("label", {}, el("input", { type: "checkbox", value: v }), " " + v));
    const target = $(key === "diameter" ? "manyD" : "manyL");
    if (target.dataset.slug !== current.slug) {
      target.dataset.slug = current.slug;
      target.replaceChildren(...boxes);
      if (!boxes.length) target.textContent = "No sizes are listed for this line.";
    }
  }
}

function setValue(key, v) {
  state[current.slug][key] = v;
  if ($(key).value !== v) $(key).value = v;
  renderChips();
  updatePreview(80);
}

function step(key, dir) {
  const raw = state[current.slug][key].replace(",", ".");
  const v = parseFloat(raw);
  const inc = key === "diameter" ? 0.25 : 1;
  const next = Math.max(inc, (Number.isFinite(v) ? v : 0) + dir * inc);
  let text = String(Math.round(next * 1000) / 1000);
  if (state[current.slug][key].includes(",")) text = text.replace(".", ",");
  setValue(key, text);
}

function renderOther() {
  const s = state[current.slug], line = current;
  const items = TEXT_KEYS.filter((k) => has(line, k)).map((k) => {
    const input = el("input", { id: "val-" + k, value: s[k], maxLength: 64, autocomplete: "off" });
    input.oninput = () => { s[k] = input.value; updatePreview(80); };
    const box = el("label", {}, LABELS[k], input);
    if (k === "ref" && line.ref_pattern) {
      const auto = el("input", { type: "checkbox", checked: s.autoRef });
      input.disabled = s.autoRef;
      auto.onchange = () => { s.autoRef = auto.checked; input.disabled = s.autoRef; updatePreview(0); };
      return el("div", { className: "row" }, box, el("label", { className: "row" }, auto, "auto from size"));
    }
    return box;
  });
  $("other").replaceChildren(...items);
  $("otherBox").hidden = !items.length;
}

async function updateRef() {
  const line = current, s = state[line.slug];
  const input = $("val-ref");
  if (!input || !line.ref_pattern || !s.autoRef) return;
  try {
    const r = await api("/api/ref?" + new URLSearchParams({ slug: line.slug, diameter: s.diameter, length: s.length }));
    if (current === line && s.autoRef) {
      input.value = r.ref;
      input.placeholder = r.ref ? "" : "no rule for this size: untick auto and type it";
      s.ref = r.ref;
    }
  } catch (e) { /* the preview shows the error */ }
}

// ---------------------------------------------------------------- preview

let timer = 0, seq = 0, abort = null, spineUrl = "";

function updatePreview(delay) {
  clearTimeout(timer);
  timer = setTimeout(loadPreview, delay);
}

async function loadPreview() {
  if (!current) return;
  const line = current, s = state[line.slug], n = ++seq;
  if (abort) abort.abort();
  abort = new AbortController();
  const width = $("previewBox").clientWidth || 900;
  const scale = Math.min(3, Math.max(1, Math.ceil(width * window.devicePixelRatio / line.size_px[0])));
  try {
    for (const k of ["diameter", "length"]) {
      if (s[k] && !NUM_RE.test(s[k])) throw new Error(LABELS[k] + " must be a number such as 2.75 or 15.");
    }
    const r = await fetch(query(line, scale, override), { signal: abort.signal });
    if (!r.ok) throw new Error((await r.json()).error || "Cannot render.");
    const blob = await r.blob();
    if (n !== seq) return;            // a newer request is on its way
    if (spineUrl) URL.revokeObjectURL(spineUrl);
    spineUrl = URL.createObjectURL(blob);
    $("preview").src = spineUrl;
    $("download").href = spineUrl;
    $("download").download = line.slug + "_" + s.diameter + "x" + s.length + ".png";
    for (const f of $("cube").querySelectorAll(".spine-face")) f.style.backgroundImage = "url(" + spineUrl + ")";
    showError("renderError", "");
    updateRef();
    refreshThumb(line);
  } catch (e) {
    if (e.name === "AbortError" || n !== seq) return;
    showError("renderError", e.message);
  }
}

// ---------------------------------------------------------------- 3D box

// Box frame as in build_usd.py: X = height (spine length), Y = length, Z = thickness.  normal, image right, image up.
const FACE_AXES = {
  front: [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
  back: [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  top: [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
  bottom: [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
  right: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  left: [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
};
// CSS axes (x right, y down, z to the viewer) with the spine towards the viewer, reading upright.
const toCss = (v) => [-v[0], -v[2], v[1]];
const VIEWS = { angle: [-28, 32], spine: [0, 0], front: [-90, 0], back: [90, 180] };
let pitch = VIEWS.angle[0], yaw = VIEWS.angle[1];

function turn() { $("cube").style.transform = "rotateX(" + pitch + "deg) rotateY(" + yaw + "deg)"; }

function buildCube() {
  const d = current.dims_mm;
  $("cube").replaceChildren();
  showError("faceError", d ? "" : "No base box in the set, so there is no 3D preview.");
  $("dims").textContent = d ? d.height + " x " + d.length + " x " + d.thickness + " mm" : "";
  if (!d) return;
  const size = [d.height, d.length, d.thickness];
  const k = Math.min(($("stage").clientWidth || 500) * 0.75 / d.height, 260 / d.length, 260 / d.thickness);
  const extent = (axis) => size[axis.findIndex((c) => c !== 0)] * k;
  for (const [name, [n, r, u]] of Object.entries(FACE_AXES)) {
    const w = extent(r), h = extent(u), half = extent(n) / 2;
    const a = toCss(r), b = toCss(u.map((c) => -c)), c = toCss(n);
    const face = el("div", { className: "face" + (name === "top" || name === "bottom" ? " spine-face" : "") });
    face.style.width = w + "px";
    face.style.height = h + "px";
    face.style.left = -w / 2 + "px";
    face.style.top = -h / 2 + "px";
    face.style.transform = "matrix3d(" + [...a, 0, ...b, 0, ...c, 0, c[0] * half, c[1] * half, c[2] * half, 1].join(",") + ")";
    if (!face.classList.contains("spine-face")) {
      const src = "/api/face?" + new URLSearchParams({ slug: current.slug, face: name });
      const probe = new Image();
      const slug = current.slug;
      probe.onerror = () => { if (current.slug === slug) showError("faceError", "The " + name + " picture of the base box is missing."); };
      probe.src = src;
      face.style.backgroundImage = "url(\"" + src + "\")";
    } else if (spineUrl) {
      face.style.backgroundImage = "url(" + spineUrl + ")";
    }
    $("cube").append(face);
  }
  turn();
}

function initStage() {
  const stage = $("stage");
  let last = null;
  stage.onpointerdown = (e) => { last = [e.clientX, e.clientY]; stage.setPointerCapture(e.pointerId); };
  stage.onpointerup = stage.onpointercancel = () => { last = null; };
  stage.onpointermove = (e) => {
    if (!last) return;
    yaw += (e.clientX - last[0]) * 0.5;
    pitch = Math.max(-90, Math.min(90, pitch - (e.clientY - last[1]) * 0.5));
    last = [e.clientX, e.clientY];
    turn();
  };
  stage.onkeydown = (e) => {
    const move = { ArrowLeft: [0, -10], ArrowRight: [0, 10], ArrowUp: [10, 0], ArrowDown: [-10, 0] }[e.key];
    if (!move) return;
    e.preventDefault();
    pitch = Math.max(-90, Math.min(90, pitch + move[0]));
    yaw += move[1];
    turn();
  };
  for (const b of document.querySelectorAll("[data-view]")) {
    b.onclick = () => { [pitch, yaw] = VIEWS[b.dataset.view]; turn(); };
  }
}

// ---------------------------------------------------------------- lettering

const fieldKey = () => $("adjField").value;
function field() {
  const base = current.fields.find((f) => f.key === fieldKey());
  return Object.assign({}, base, override[fieldKey()] || {});
}

function renderAdjust() {
  const keep = $("adjField").value;
  $("adjField").replaceChildren(...[...new Set(current.fields.map((f) => f.key))].map((k) => el("option", { value: k, textContent: LABELS[k] || k })));
  if (current.fields.some((f) => f.key === keep)) $("adjField").value = keep;
  $("adjFont").replaceChildren(...fonts.map((f) => el("option", { value: f.name, textContent: f.name.replace(/\.[ot]tf$/i, "") })));
  $("adjustBox").hidden = !current.fields.length;
  $("adjStatus").textContent = "";
  showError("adjError", "");
  showField();
}

function showField() {
  if (!current.fields.length) return;
  const f = field(), text = f.type === "text";
  for (const e of document.querySelectorAll("#adjustBox .text-only")) e.hidden = !text;
  $("adjColor").value = "#" + (f.color || [0, 0, 0]).map((c) => c.toString(16).padStart(2, "0")).join("");
  if (!text) return;
  $("adjFont").value = f.font;
  $("adjXScale").value = f.x_scale == null ? 1 : f.x_scale;
  $("adjAlign").value = f.align || "left";
  const font = fonts.find((x) => x.name === f.font);
  for (const [tag, row, input] of [["wght", "wghtRow", "adjWght"], ["wdth", "wdthRow", "adjWdth"]]) {
    const axis = font && font.axes.find((a) => a.tag === tag);
    $(row).hidden = !axis;
    if (!axis) continue;
    $(input).min = axis.min;
    $(input).max = axis.max;
    $(input).value = (f.axes && f.axes[tag] != null) ? f.axes[tag] : axis.default;
  }
}

function change(changes) {
  override[fieldKey()] = Object.assign({}, override[fieldKey()] || {}, changes);
  $("adjStatus").textContent = "Not saved yet";
  showError("adjError", "");
  updatePreview(80);
}

function changeAxis(tag, input) {
  const v = parseFloat($(input).value);
  if (!Number.isFinite(v) || v < +$(input).min || v > +$(input).max) {
    showError("adjError", "Use a value from " + $(input).min + " to " + $(input).max + ".");
    return;
  }
  change({ axes: Object.assign({}, field().axes || {}, { [tag]: v }) });
}

function initAdjust() {
  $("adjField").onchange = showField;
  $("adjFont").onchange = () => {
    const font = fonts.find((x) => x.name === $("adjFont").value);
    const old = field().axes || {}, axes = {};
    for (const a of font.axes) if (old[a.tag] != null) axes[a.tag] = Math.min(a.max, Math.max(a.min, old[a.tag]));
    change({ font: font.name, axes });
    showField();
  };
  $("adjWght").oninput = () => changeAxis("wght", "adjWght");
  $("adjWdth").oninput = () => changeAxis("wdth", "adjWdth");
  $("adjXScale").oninput = () => { const v = parseFloat($("adjXScale").value); if (Number.isFinite(v)) change({ x_scale: v }); };
  $("adjAlign").onchange = () => change({ align: $("adjAlign").value });
  $("adjColor").oninput = () => change({ color: [1, 3, 5].map((i) => parseInt($("adjColor").value.slice(i, i + 2), 16)) });
  for (const b of document.querySelectorAll("[data-nudge]")) {
    b.onclick = () => {
      const [dx, dy] = b.dataset.nudge.split(",").map(Number), box = field().box.slice();
      box[0] += dx; box[1] += dy;
      change({ box });
    };
  }
  // the letter height is the box side across the reading direction; grow it about its centre
  for (const b of document.querySelectorAll("[data-grow]")) {
    b.onclick = () => {
      const f = field(), box = f.box.slice(), d = Number(b.dataset.grow);
      const i = (f.rotate || 0) % 180 === 0 ? 3 : 2;
      if (box[i] + d < 2) return;
      box[i] += d; box[i - 2] -= d / 2;
      change({ box });
    };
  }
  $("adjDiscard").onclick = () => { delete override[fieldKey()]; $("adjStatus").textContent = ""; showError("adjError", ""); showField(); updatePreview(0); };
  $("adjSave").onclick = () => saveField({ changes: override[fieldKey()] }, "Saved");
  $("adjReset").onclick = () => {
    if (window.confirm("Put this field back to the original template?")) saveField({ reset: true }, "Original restored");
  };
}

async function saveField(body, done) {
  const line = current, key = fieldKey();
  if (!body.reset && !body.changes) { $("adjStatus").textContent = "Nothing to save"; return; }
  try {
    const r = await api("/api/field", Object.assign({ slug: line.slug, key }, body));
    for (const f of line.fields) if (f.key === key) Object.assign(f, r.field);
    delete override[key];
    $("adjStatus").textContent = done;
    showError("adjError", "");
    showField();
    updatePreview(0);
  } catch (e) { showError("adjError", e.message); }
}

// ---------------------------------------------------------------- export list

function makeRow(line, diameter, length) {
  const s = state[line.slug];
  const row = { slug: line.slug, diameter, length };
  for (const k of TEXT_KEYS) {
    if (k === "ref" && line.ref_pattern && s.autoRef) continue;
    if (has(line, k)) row[k] = s[k];
  }
  return row;
}

function addRow(row) {
  const key = JSON.stringify(row);
  if (rows.some((r) => JSON.stringify(r) === key)) return false;
  rows.push(row);
  return true;
}

function renderRows() {
  const items = rows.map((r, i) => {
    const line = lines.find((l) => l.slug === r.slug);
    const text = (line ? lineName(line) : r.slug) + ": " + r.diameter + " x " + r.length + (r.ref ? ", REF " + r.ref : "");
    const remove = el("button", { type: "button", textContent: "Remove", onclick: () => { rows.splice(i, 1); renderRows(); } });
    remove.setAttribute("aria-label", "Remove " + text);
    return el("li", {}, el("span", { textContent: text }), remove);
  });
  if (!items.length) items.push(el("li", { className: "none", textContent: "Nothing yet. Add the current box, or add many sizes." }));
  $("rows").replaceChildren(...items);
  $("count").textContent = rows.length ? "(" + rows.length + ")" : "";
}

function checked(id) { return [...$(id).querySelectorAll("input:checked")].map((i) => i.value); }

async function startExport() {
  const name = $("name").value.trim();
  showError("exportError", "");
  if (!/^[a-z0-9_-]{1,40}$/.test(name)) return showError("exportError", "The name may use a-z, 0-9, _ and - (1 to 40 characters).");
  if (!rows.length) return showError("exportError", "The export list is empty.");
  $("export").disabled = true;
  try {
    const r = await api("/api/export", { name, rows });
    $("job").hidden = false;
    $("folder").textContent = r.folder;
    poll(r.job);
  } catch (e) {
    showError("exportError", e.message);
    $("export").disabled = false;
  }
}

async function poll(job) {
  let st;
  try { st = await api("/api/export/" + job); } catch (e) {
    showError("exportError", e.message);
    $("export").disabled = false;
    return;
  }
  $("progress").max = st.total;
  $("progress").value = st.done;
  $("log").textContent = st.log.join("\n");
  $("log").scrollTop = $("log").scrollHeight;
  if (st.state === "running") {
    $("jobState").textContent = st.step + " (" + st.done + " of " + st.total + " boxes)";
    setTimeout(() => poll(job), 700);
    return;
  }
  $("export").disabled = false;
  $("jobState").textContent = st.state === "done"
    ? "Finished. Check: " + st.pass + " PASS, " + st.fail + " FAIL."
    : "Export failed: " + st.error;
  $("jobState").className = st.state === "done" && !st.fail ? "" : "error";
}

// ---------------------------------------------------------------- start

async function start() {
  try {
    [lines, fonts] = await Promise.all([api("/api/lines"), api("/api/fonts")]);
  } catch (e) {
    $("empty").hidden = false;
    $("empty").textContent = e.message;
    return;
  }
  lines.filter((l) => !l.error).forEach(initState);
  renderList();
  renderRows();
  const first = lines.find((l) => !l.error);
  if (!first) {
    $("empty").hidden = false;
    $("empty").textContent = lines.length
      ? "No template can be used. The problems are listed on the left."
      : "No templates yet. Put <line>/template.json and blank.png into the templates folder, then reload this page.";
    return;
  }
  $("work").hidden = false;
  select(first.slug);
}

$("search").oninput = renderList;
for (const key of ["diameter", "length"]) {
  $(key).oninput = () => setValue(key, $(key).value.trim());
  $(key).onkeydown = (e) => {
    if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
    e.preventDefault();
    step(key, e.key === "ArrowUp" ? 1 : -1);
  };
}
for (const b of document.querySelectorAll("[data-step]")) b.onclick = () => step(b.dataset.step, Number(b.dataset.dir));
$("add").onclick = () => {
  const s = state[current.slug];
  if (!NUM_RE.test(s.diameter) || !NUM_RE.test(s.length)) return showError("renderError", "Enter a diameter and a length first.");
  addRow(makeRow(current, s.diameter, s.length));
  renderRows();
};
$("addMany").onclick = () => {
  const ds = checked("manyD"), ls = checked("manyL");
  if (!ds.length || !ls.length) { $("manyStatus").textContent = "Tick at least one diameter and one length."; return; }
  let n = 0;
  for (const d of ds) {
    for (const l of ls) {
      const row = makeRow(current, d, l);
      delete row.ref;          // one typed REF cannot belong to several sizes
      if (addRow(row)) n++;
    }
  }
  $("manyStatus").textContent = "Added " + n + ".";
  renderRows();
};
$("clear").onclick = () => { rows = []; renderRows(); };
$("export").onclick = startExport;
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("folder").textContent);
    $("copy").textContent = "Copied";
  } catch (e) { $("copy").textContent = "Select the path and copy it"; }
  setTimeout(() => { $("copy").textContent = "Copy path"; }, 2000);
};
window.addEventListener("resize", () => { if (current) { buildCube(); updatePreview(200); } });
initStage();
initAdjust();
start();
