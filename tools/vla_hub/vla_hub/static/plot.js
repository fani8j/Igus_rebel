/* VLA hub: one small reusable canvas line plot (axes with units, hover readout, optional draggable cursor and markers). */
(function () {
  'use strict';
  const VH = window.VH;
  const h = VH.h;
  // colours come from the CSS tokens on :root (style.css); the literals are only the fallback (no DOM style, e.g. the node smoke test)
  VH.tok = function (name, fallback) {
    try {
      if (typeof getComputedStyle === 'function' && document.documentElement) {
        const v = String(getComputedStyle(document.documentElement).getPropertyValue(name) || '').trim();
        if (v) return v;
      }
    } catch (e) { /* use the fallback */ }
    return fallback;
  };
  const SERIES_FALLBACK = ['#ff6b6b', '#3fb950', '#4d9fff', '#f0883e', '#bc8cff', '#39c5cf'];
  const JOINT_COLORS = SERIES_FALLBACK.map((c, i) => VH.tok('--series-' + (i + 1), c));
  VH.JOINT_COLORS = JOINT_COLORS;

  function niceStep(range, target) {
    const raw = range / Math.max(1, target);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  }
  function ticks(lo, hi, target) {
    if (!(hi > lo)) return [lo];
    const step = niceStep(hi - lo, target);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }
  function fmtTick(v, step) {
    const d = step >= 1 ? 0 : Math.min(6, Math.ceil(-Math.log10(step)) + 0);
    return v.toFixed(d);
  }
  // instrument plots: 1/2/5 x 10^n steps, never closer than minPx on screen; values come from k*step so no float residue ("0.30000000000000004")
  function niceTicks(lo, hi, minPx, len) {
    if (!(hi > lo) || !(len > 0)) return { ticks: [lo], step: 1 };
    const raw = (hi - lo) * minPx / len;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    const step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * mag;
    const out = [];
    for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) out.push(Number((k * step).toPrecision(12)));
    return { ticks: out, step };
  }
  function nearestIndex(xs, x) {         // xs ascending (null-free where it matters)
    let lo = 0, hi = xs.length - 1;
    if (hi < 0) return -1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
    return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
  }

  /* opts: { height, xLabel, yLabel, series:[{name,color,x[],y[],dash,visible,width}], cursor:bool, onCursor(x),
             markers:[{x,color,label}], xFmt(x)->string, yFmt(y)->string, xMin, xMax, yMin, yMax }  */
  VH.nearestIndex = nearestIndex;
  VH.niceTicks = niceTicks;

  /* Opt-in "instrument" mode (episode page), everything else behaves as before:
       instrument:true, heightCss:'clamp(...)' (CSS height, backing store follows size and DPR), margins:() -> {l,r,t,b} in px,
       xMin/xMax (visible domain, ctl.setDomain), onInspect(x|null) (hover, never seeks), ctl.setHover(x) (hover drawn from another plot),
       zoom:{min,max,minSpan,onChange(lo,hi)} (Ctrl+wheel/pinch zoom at the pointer, Shift+wheel / Shift+drag pan, double click = whole range).
       No axis titles or tooltip in this mode: units live in the page header and the values in the readout.  Draws are coalesced to one per frame. */
  VH.linePlot = function (opts) {
    const o = Object.assign({ height: 260, series: [], markers: [], cursor: false, xLabel: '', yLabel: '' }, opts);
    const ins = !!o.instrument;
    const canvas = h('canvas', ins ? { style: 'height:' + (o.heightCss || o.height + 'px'), 'aria-label': o.yLabel + ' versus ' + o.xLabel, role: 'img' } : { height: String(o.height), 'aria-label': o.yLabel + ' versus ' + o.xLabel, role: 'img' });
    const tip = h('div', { class: 'tip', hidden: true });
    const el = h('div', { class: ins ? 'plot instrument' : 'plot' }, canvas, ins ? null : tip);
    let cursorX = null, hoverX = null, dragging = false, view = null, destroyed = false, pending = false, drag = null, ro = null, preSeek = null;
    let M = { l: 72, r: 22, t: 10, b: 38 };

    function bounds() {
      let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
      for (const s of o.series) {
        if (s.visible === false) continue;
        for (let i = 0; i < s.x.length; i++) {
          const x = s.x[i], y = s.y[i];
          if (typeof x === 'number' && isFinite(x)) { if (x < xmin) xmin = x; if (x > xmax) xmax = x; }
          if (typeof y === 'number' && isFinite(y)) { if (y < ymin) ymin = y; if (y > ymax) ymax = y; }
        }
      }
      if (!isFinite(xmin)) { xmin = 0; xmax = 1; }
      if (!isFinite(ymin)) { ymin = 0; ymax = 1; }
      if (o.xMin != null) xmin = o.xMin;
      if (o.xMax != null) xmax = o.xMax;
      if (xmax <= xmin) xmax = xmin + 1;
      if (ymax - ymin < 1e-9) { ymin -= 1; ymax += 1; }
      const pad = (ymax - ymin) * (ins ? 0.05 : 0.06);
      return { xmin, xmax, ymin: o.yMin != null ? o.yMin : ymin - pad, ymax: o.yMax != null ? o.yMax : ymax + pad };
    }

    function draw() {
      if (destroyed) return;
      const dpr = (window.devicePixelRatio || 1);
      const W = Math.max(200, canvas.clientWidth || (el.clientWidth) || 600), H = ins ? (canvas.clientHeight || o.height) : o.height;
      let rem = 16;
      if (ins) {
        try { rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16; } catch (e) { /* no DOM style: 16 px */ }
        if (o.margins) M = o.margins(rem);
      }
      if (canvas.width !== Math.round(W * dpr)) canvas.width = Math.round(W * dpr);
      if (canvas.height !== Math.round(H * dpr)) canvas.height = Math.round(H * dpr);
      const ctx = canvas.getContext && canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const b = bounds();
      const pw = W - M.l - M.r, ph = H - M.t - M.b;
      const X = (x) => M.l + (x - b.xmin) / (b.xmax - b.xmin) * pw;
      const Y = (y) => M.t + (1 - (y - b.ymin) / (b.ymax - b.ymin)) * ph;
      view = { b, X, Y, pw, ph, W, H };
      const C = { text2: VH.tok('--text-2', '#939090'), grid: VH.tok('--grid', '#222222'), frame: VH.tok('--border-strong', '#454545'), warn: VH.tok('--warn-fg', '#e3b341'),
        text: VH.tok('--text', '#cccccc'), accent: VH.tok('--series-3', '#4d9fff'), bad: VH.tok('--series-1', '#ff6b6b'),
        strong: VH.tok('--text-strong', '#ffffff'), hover: VH.tok('--accent-hover', '#a2b2ff'), line: VH.tok('--border', '#343333') };
      ctx.font = ins ? (0.9 * rem) + 'px ' + VH.tok('--font-mono', 'ui-monospace, monospace') : '11px ' + VH.tok('--font-mono', 'ui-monospace, monospace');
      ctx.lineWidth = 1;
      // grid + ticks
      ctx.fillStyle = C.text2;
      ctx.strokeStyle = ins ? C.line : C.grid;
      const yTk = ins ? niceTicks(b.ymin, b.ymax, 2 * rem, ph) : null, xTk = ins ? niceTicks(b.xmin, b.xmax, 5 * rem, pw) : null;
      const yt = ins ? yTk.ticks : ticks(b.ymin, b.ymax, Math.max(2, Math.floor(ph / 40)));
      const ystep = ins ? yTk.step : (yt.length > 1 ? yt[1] - yt[0] : 1);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (const v of yt) {
        const y = Y(v);
        ctx.beginPath(); ctx.moveTo(M.l, y); ctx.lineTo(W - M.r, y); ctx.stroke();
        ctx.fillText(o.yFmt ? o.yFmt(v) : fmtTick(v, ystep), M.l - 6, y);
      }
      const xt = ins ? xTk.ticks : ticks(b.xmin, b.xmax, Math.max(2, Math.floor(pw / 80)));
      const xstep = ins ? xTk.step : (xt.length > 1 ? xt[1] - xt[0] : 1);
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (const v of xt) {
        const x = X(v);
        ctx.beginPath(); ctx.moveTo(x, M.t); ctx.lineTo(x, M.t + ph); ctx.stroke();
        const lab = o.xFmt ? o.xFmt(v) : fmtTick(v, xstep);
        const half = (ctx.measureText ? (ctx.measureText(lab) || { width: 0 }).width : 0) / 2;
        const lx = Math.min(Math.max(x, half + 2), W - half - 2);          // a label never leaves the canvas
        ctx.fillText(lab, lx, M.t + ph + 4);
      }
      ctx.strokeStyle = ins ? C.line : C.frame;
      ctx.strokeRect(M.l, M.t, pw, ph);
      if (!ins) {
        // axis labels
        ctx.fillStyle = C.text2;
        ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        ctx.fillText(o.xLabel, M.l + pw / 2, H - 2);
        ctx.save();
        ctx.translate(8, M.t + ph / 2); ctx.rotate(-Math.PI / 2);
        ctx.textBaseline = 'top';
        ctx.fillText(o.yLabel, 0, -4);
        ctx.restore();
      }
      // series (clipped to the plot area)
      ctx.save();
      ctx.beginPath(); ctx.rect(M.l, M.t, pw, ph); ctx.clip();
      for (const s of o.series) {
        if (s.visible === false || !s.x.length) continue;
        ctx.strokeStyle = s.color || C.accent;
        ctx.lineWidth = s.width || 1.5;
        ctx.setLineDash(s.dash ? [6, 4] : []);
        ctx.beginPath();
        let pen = false;
        for (let i = 0; i < s.x.length; i++) {
          const x = s.x[i], y = s.y[i];
          if (typeof x !== 'number' || typeof y !== 'number' || !isFinite(x) || !isFinite(y)) { pen = false; continue; }
          if (!pen) { ctx.moveTo(X(x), Y(y)); pen = true; } else ctx.lineTo(X(x), Y(y));
        }
        ctx.stroke();
        if (s.points) {               // sparse series: show the samples
          ctx.fillStyle = s.color || C.accent;
          for (let i = 0; i < s.x.length; i++) if (isFinite(s.x[i]) && isFinite(s.y[i])) ctx.fillRect(X(s.x[i]) - 2, Y(s.y[i]) - 2, 4, 4);
        }
      }
      ctx.setLineDash([]);
      // markers
      for (const m of o.markers || []) {
        if (!(m.x >= b.xmin && m.x <= b.xmax)) continue;
        ctx.strokeStyle = m.color || C.bad;
        ctx.lineWidth = m.width || 1;
        ctx.setLineDash(m.solid ? [] : [3, 3]);
        ctx.beginPath(); ctx.moveTo(X(m.x), M.t); ctx.lineTo(X(m.x), M.t + ph); ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.restore();
      ctx.fillStyle = C.warn; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      for (const m of o.markers || []) {
        if (m.label && m.x >= b.xmin && m.x <= b.xmax) ctx.fillText(m.label, Math.min(X(m.x) + 3, W - 90), M.t + 2 + (m.row || 0) * 12);
      }
      // cursor
      if (cursorX != null && cursorX >= b.xmin && cursorX <= b.xmax) {
        ctx.strokeStyle = ins ? C.strong : C.text; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(X(cursorX), M.t); ctx.lineTo(X(cursorX), M.t + ph); ctx.stroke();
      }
      if (hoverX != null && !(dragging && !(drag && drag.pan)) && hoverX >= b.xmin && hoverX <= b.xmax) {
        if (ins) { ctx.strokeStyle = C.hover; ctx.lineWidth = 1; ctx.setLineDash([4, 3]); } else { ctx.globalAlpha = .4; ctx.strokeStyle = C.text; ctx.lineWidth = 1; }
        ctx.beginPath(); ctx.moveTo(X(hoverX), M.t); ctx.lineTo(X(hoverX), M.t + ph); ctx.stroke();
        ctx.globalAlpha = 1; ctx.setLineDash([]);
      }
    }
    // instrument plots: at most one draw per animation frame
    function request() {
      if (!ins || typeof requestAnimationFrame !== 'function') { draw(); return; }
      if (pending || destroyed) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; draw(); });
    }

    // the visible time range as last SET (a draw may still be waiting for its frame), else as last drawn
    function curDomain() { return [o.xMin != null ? o.xMin : view.b.xmin, o.xMax != null ? o.xMax : view.b.xmax]; }
    function xFromEvent(ev, free) {
      if (!view) return null;
      const r = canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : { left: 0, width: view.W };
      const px = ev.clientX - r.left;
      const f = (px - M.l) / view.pw, d = curDomain();
      return d[0] + (free ? f : Math.max(0, Math.min(1, f))) * (d[1] - d[0]);
    }
    function showTip(x, ev) {
      const lines = [];
      let xs = null;
      for (const s of o.series) {
        if (s.visible === false || !s.x.length) continue;
        const i = nearestIndex(s.x, x);
        if (i < 0) continue;
        if (xs == null) xs = s.x[i];
        const y = s.y[i];
        lines.push({ name: s.name, color: s.color, text: typeof y === 'number' && isFinite(y) ? (o.yFmt ? o.yFmt(y) : y.toFixed(3)) : '-' });
      }
      if (!lines.length) { tip.hidden = true; return; }
      VH.clear(tip);
      tip.appendChild(h('div', null, o.xLabel.split(' ')[0] + ' ' + (xs != null ? (o.xFmt ? o.xFmt(xs) : xs.toFixed(2)) : '-')));
      for (const l of lines.slice(0, 14)) {
        const row = h('div', null, h('span', { class: 'swatch' }), ' ' + l.name + ': ' + l.text);
        row.firstChild.style.background = l.color || VH.tok('--series-3', '#4d9fff');
        tip.appendChild(row);
      }
      tip.hidden = false;
      const r = el.getBoundingClientRect ? el.getBoundingClientRect() : { left: 0, top: 0, width: 600 };
      let left = ev.clientX - r.left + 14;
      if (left > r.width - 160) left = ev.clientX - r.left - 170;
      tip.style.left = Math.max(0, left) + 'px';
      tip.style.top = '14px';
    }
    // zoom/pan: the plot computes the new visible range and reports it; the owner applies it to every plot (setDomain)
    function zoomTo(lo, hi) {
      const z = o.zoom;
      const span = Math.max(z.minSpan || 0, Math.min(hi - lo, z.max - z.min));
      lo = Math.max(z.min, Math.min(lo, z.max - span));
      z.onChange(lo, lo + span);
    }
    function onMove(ev) {
      if (dragging && drag && drag.pan) {
        const span = drag.hi - drag.lo, dx = (ev.clientX - drag.px) / view.pw * span;
        zoomTo(drag.lo - dx, drag.hi - dx);
        return;
      }
      const x = xFromEvent(ev);
      if (x == null) return;
      if (dragging && o.cursor) { cursorX = x; if (o.onCursor) o.onCursor(x); }
      else { hoverX = x; if (o.onInspect) o.onInspect(x); }
      if (!ins) { hoverX = x; showTip(x, ev); }
      request();
    }
    canvas.addEventListener('mousemove', onMove);
    canvas.addEventListener('mouseleave', () => { hoverX = null; if (ins) { if (o.onInspect && !dragging) o.onInspect(null); } else tip.hidden = true; request(); });
    const onWinMove = (ev) => { if (ev.target !== canvas) onMove(ev); };           // a drag that left the canvas (the canvas itself gets its events directly)
    const release = () => {
      dragging = false; drag = null;
      if (window.removeEventListener) { window.removeEventListener('mousemove', onWinMove); window.removeEventListener('blur', release); window.removeEventListener('pointercancel', release); window.removeEventListener('contextmenu', release); }
    };
    canvas.addEventListener('mousedown', (ev) => {
      if (ins && ev.button) return;
      if (ins && o.zoom && ev.shiftKey && view) {
        const d = curDomain();
        dragging = true; drag = { pan: true, px: ev.clientX, lo: d[0], hi: d[1] };
      } else {
        if (!o.cursor) return;
        const x = xFromEvent(ev);
        if (x == null) return;
        if (ins && !(ev.detail > 1)) preSeek = cursorX;          // the playhead before a click: a double click (Fit) puts it back
        dragging = true; drag = { pan: false }; cursorX = x;
        if (o.onCursor) o.onCursor(x);
      }
      if (ins && window.addEventListener) { window.addEventListener('mousemove', onWinMove); window.addEventListener('blur', release); window.addEventListener('pointercancel', release); window.addEventListener('contextmenu', release); }
      if (ins && ev.preventDefault) ev.preventDefault();                  // no text selection while dragging
      request();
    });
    if (ins && o.zoom) {
      // a plain wheel is left alone (the page scrolls); Ctrl+wheel (also a trackpad pinch) zooms at the pointer, Shift+wheel pans
      canvas.addEventListener('wheel', (ev) => {
        if (!view || !(ev.ctrlKey || ev.shiftKey)) return;
        ev.preventDefault();
        const px = ev.deltaMode === 1 ? 16 : 1, dy = (ev.deltaY || 0) * px, dx = (ev.deltaX || 0) * px;
        const [lo, hi] = curDomain(), span = hi - lo;
        if (ev.ctrlKey) {
          const at = xFromEvent(ev, true), f = Math.exp(Math.max(-300, Math.min(300, dy)) * 0.002);
          const ns = Math.max(o.zoom.minSpan || 0, Math.min(span * f, o.zoom.max - o.zoom.min));
          const k = ns / span;
          zoomTo(at - (at - lo) * k, at + (hi - at) * k);
        } else {
          const d = (dx || dy) / view.pw * span;
          zoomTo(lo + d, hi + d);
        }
      }, { passive: false });
      canvas.addEventListener('dblclick', () => {
        if (preSeek != null && o.onCursor) { cursorX = preSeek; o.onCursor(preSeek); preSeek = null; }
        o.zoom.onChange(o.zoom.min, o.zoom.max);
      });
    }
    const up = () => { if (ins) release(); else dragging = false; };
    window.addEventListener && window.addEventListener('mouseup', up);
    const onResize = () => request();
    window.addEventListener && window.addEventListener('resize', onResize);
    if (ins) {
      if (typeof ResizeObserver === 'function') { ro = new ResizeObserver(() => request()); ro.observe(canvas); }
      try { if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => request()); } catch (e) { /* no font API */ }
    }

    const ctl = {
      el,
      redraw: draw,
      setSeries(s) { o.series = s; request(); },
      setMarkers(m) { o.markers = m; request(); },
      setCursor(x) { cursorX = x; request(); },
      setHover(x) { hoverX = x; request(); },
      setDomain(lo, hi) { o.xMin = lo; o.xMax = hi; request(); },
      domain() { return view ? curDomain() : null; },
      series() { return o.series; },
      destroy() {
        destroyed = true; release();
        window.removeEventListener && window.removeEventListener('mouseup', up); window.removeEventListener && window.removeEventListener('resize', onResize);
        if (ro) ro.disconnect();
      },
    };
    // first paint after the element is in the document
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(draw);
    draw();
    if (VH.plotRegistry) VH.plotRegistry.push(ctl);       // the router destroys the plots of a page when it is left
    return ctl;
  };

  /* A legend row with a checkbox per series group; groups: [{label, color, dash, get(), set(bool)}] */
  VH.legendToggles = function (groups, onChange) {
    const row = h('div', { class: 'legendrow' });
    for (const g of groups) {
      const cb = h('input', { type: 'checkbox', checked: g.get() });
      cb.addEventListener('change', () => { g.set(cb.checked); onChange(); });
      const sw = h('span', { class: 'swatch' });
      if (g.color) sw.style.background = g.color;
      row.appendChild(h('label', null, cb, g.color ? sw : null, g.label));
    }
    return row;
  };
})();
