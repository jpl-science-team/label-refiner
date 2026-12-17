"use strict";
// RECLAIM v2 full-tile Recovery view: every vehicle of a tile at once, colour-coded status, click to select,
// per-object and batch decisions, tile queue ordered by tile completion (v3 default) / recovery deficit / union bound / alpha.
const TOKEN = new URLSearchParams(location.search).get("token") || "";
const $ = id => document.getElementById(id);
async function api(path, body) {
  const opt = {headers: {"X-Reclaim-Token": TOKEN}};
  if (body !== undefined) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  if (!r.ok) { let e; try { e = (await r.json()).error } catch (_) { e = r.status } throw new Error(e); }
  return (r.headers.get("Content-Type") || "").startsWith("application/json") ? r.json() : r.blob();
}
let tiles = [], T = null, img = null, sel = null, checked = new Set(), RO = false, zoom = 1, center = null, manual = null;
let activeMs = 0, lastAct = Date.now();
["mousemove", "keydown", "wheel", "pointerdown", "input"].forEach(e => addEventListener(e, () => { const n = Date.now(); if (n - lastAct < 30000) activeMs += n - lastAct; lastAct = n; }, {passive: true}));
const takeMs = () => { const v = activeMs; activeMs = 0; return v; };
function msg(t) { $("msg").textContent = t; }
function corners(o) { const [cx, cy, L, W, t] = o, c = Math.cos(t), s = Math.sin(t);
  const ux = c * L / 2, uy = s * L / 2, vx = -s * W / 2, vy = c * W / 2;
  return [[cx + ux + vx, cy + uy + vy], [cx - ux + vx, cy - uy + vy], [cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy]]; }
function scale() { const cv = $("cv"); const n = img ? Math.max(img.width, img.height) : 512; return cv.width / n * zoom; }
function toS(x, y) { const k = scale(), cv = $("cv"), c = center || [cv.width / 2 / k, cv.height / 2 / k];
  return zoom === 1 ? [x * k, y * k] : [(x - c[0]) * k + cv.width / 2, (y - c[1]) * k + cv.height / 2]; }
function fromS(X, Y) { const k = scale(), cv = $("cv"), c = center || [0, 0];
  return zoom === 1 ? [X / k, Y / k] : [(X - cv.width / 2) / k + c[0], (Y - cv.height / 2) / k + c[1]]; }
function poly(ctx, o, color, dashed, lw) { const p = corners(o).map(q => toS(q[0], q[1]));
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw || 2; ctx.setLineDash(dashed ? [5, 4] : []);
  ctx.beginPath(); p.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath(); ctx.stroke(); ctx.restore(); }
function statusColor(o) {
  if (o.status === "quarantined") return "#a855f7";
  if (o.status === "verified_repaired") return "#06b6d4";
  if (o.status.startsWith("verified")) return "#22c55e";
  return o.flagged ? "#ef4444" : "#f59e0b";
}
function render() {
  const cv = $("cv"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#6b7280"; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!T) return;
  if (img) { const [x0, y0] = toS(0, 0), [x1, y1] = toS(img.width, img.height); ctx.imageSmoothingEnabled = false; ctx.drawImage(img, x0, y0, x1 - x0, y1 - y0); }
  for (const o of T.objects) {
    const col = statusColor(o), isSel = sel === o.obj;
    if (o.status !== "unverified" && o.final_obb) poly(ctx, o.final_obb, col, false, isSel ? 3.5 : 2.2);
    else {
      if ($("showOrig").checked) poly(ctx, o.original_obb, col, false, isSel ? 3.5 : 2);
      if ($("showCand").checked && o.candidate) poly(ctx, o.candidate.obb, "#22c55e", true, isSel ? 3 : 1.6);
    }
    if (isSel) { poly(ctx, manual || (o.candidate ? o.candidate.obb : o.original_obb), "#ffffff", false, 1.2); }
    const [X, Y] = toS(o.point[0], o.point[1]);
    ctx.fillStyle = isSel ? "#fff" : "#facc15"; ctx.beginPath(); ctx.arc(X, Y, isSel ? 3.5 : 2.2, 0, 7); ctx.fill();
    if (zoom >= 1.5 || T.n <= 40) { ctx.fillStyle = "#fff"; ctx.font = "11px sans-serif"; ctx.fillText(String(o.obj), X + 4, Y - 4); }
  }
}
function renderQueue() {
  const ul = $("tileList"); ul.innerHTML = "";
  $("qCount").textContent = tiles.length + " tiles";
  for (const t of tiles) {
    const li = document.createElement("li"); if (T && t.tile_id === T.tile_id) li.className = "active";
    const pct = t.n ? Math.round(100 * t.verified / t.n) : 0;
    li.innerHTML = '<span class="nm"></span><span>#' + t.rank + ' · ' + t.verified + '/' + t.n + ' verified · deficit ' + t.recovery_deficit.toFixed(1) +
      ' · flagged ' + t.flagged_unverified + '</span><div class="prog"><i style="width:' + pct + '%"></i></div>';
    li.querySelector(".nm").textContent = t.tile_id.split("__").slice(1).join("__") || t.tile_id;
    li.onclick = () => openTile(t.tile_id); ul.appendChild(li);
  }
}
function renderObjects() {
  const box = $("objList"); box.innerHTML = "";
  const order = T.work_order.concat(T.objects.map(o => o.obj).filter(i => !T.work_order.includes(i)));
  for (const i of order) {
    const o = T.objects[i];
    const row = document.createElement("div"); row.className = "orow" + (sel === i ? " sel" : "");
    const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = checked.has(i); cb.disabled = o.status !== "unverified" || RO;
    cb.onclick = e => { e.stopPropagation(); cb.checked ? checked.add(i) : checked.delete(i); };
    row.appendChild(cb);
    const a = document.createElement("span"); a.innerHTML = (o.flagged ? '<span class="flag">!</span> ' : '') + '#' + i; row.appendChild(a);
    const b = document.createElement("span"); b.textContent = o.suspected_failure + (o.candidate ? " · " + o.candidate.action : ""); row.appendChild(b);
    const c = document.createElement("span"); c.className = "st " + o.status; c.textContent = o.status === "unverified" ? "f " + o.f.toFixed(2) : o.status.replace("verified_", "✓"); row.appendChild(c);
    row.onclick = () => select(i); box.appendChild(row);
  }
  $("tileName").textContent = T.tile_id;
  $("tileProg").textContent = T.verified + "/" + T.n + " verified";
  $("tileDef").textContent = "recovery deficit " + T.recovery_deficit.toFixed(2);
  $("tilePart").textContent = T.partition || T.pool;
}
function setSlider(id, v, lo, hi, step) { const s = $(id); s.min = lo; s.max = hi; s.step = step; s.value = v; }
function select(i) {
  sel = i; manual = null; const o = T.objects[i];
  $("detail").classList.remove("hidden");
  $("dTitle").textContent = "Vehicle #" + i; $("dStatus").textContent = o.status;
  $("dInfo").textContent = (o.flagged ? "FLAGGED · " : "") + o.suspected_failure + " · f=" + o.f.toFixed(2) + " · baseline " + (o.baseline_source || "") +
    (o.candidate ? " · candidate " + o.candidate.action : " · no candidate yet");
  const b = o.final_obb || (o.candidate ? o.candidate.obb : o.original_obb);
  setSlider("mcx", b[0], b[0] - 15, b[0] + 15, 0.25); setSlider("mcy", b[1], b[1] - 15, b[1] + 15, 0.25);
  setSlider("mL", b[2], 2, b[2] * 2 + 10, 0.25); setSlider("mW", b[3], 1, b[3] * 2 + 6, 0.25); $("mT").value = (b[4] * 180 / Math.PI).toFixed(0);
  updVals(); renderObjects(); render();
}
function updVals() { ["cx", "cy", "L", "W", "T"].forEach(k => $("v" + k).textContent = Number($("m" + k).value).toFixed(1)); }
function manualObb() { return [+$("mcx").value, +$("mcy").value, +$("mL").value, +$("mW").value, +$("mT").value * Math.PI / 180]; }
["mcx", "mcy", "mL", "mW", "mT"].forEach(id => $(id).addEventListener("input", () => { manual = manualObb(); updVals(); render(); }));
async function loadQueue() { const r = await api("/api/tiles?order=" + $("orderSel").value); tiles = r.tiles; RO = r.readonly; applyRO(); $("poolBadge").textContent = r.pool; renderQueue(); }
async function openTile(tid) {
  T = await api("/api/tile?tile=" + encodeURIComponent(tid)); sel = null; checked = new Set(); manual = null; center = null;
  $("detail").classList.add("hidden");
  const b = await api("/api/image?tile=" + encodeURIComponent(tid) + "&view=original");
  img = await createImageBitmap(b); renderQueue(); renderObjects(); render();
  if (T.work_order.length) select(T.work_order[0]);
}
async function refreshTile() { T = await api("/api/tile?tile=" + encodeURIComponent(T.tile_id)); await loadQueue(); renderObjects(); render(); }
function applyRO() { $("roBadge").classList.toggle("hidden", !RO);
  document.querySelectorAll(".btns button, #saveManual, #repairAll, #approveFlagged, #keepUnflagged").forEach(b => b.disabled = RO); }
async function decide(d) {
  if (sel === null || RO) return;
  try {
    const r = await api("/api/feedback", {tile: T.tile_id, obj: sel, decision: d, active_ms: takeMs(), corrected_obb: d === "manual_correction" ? manualObb() : null});
    msg(d + " saved for #" + sel); await refreshTile();
    const nxt = T.work_order[0]; if (nxt !== undefined && d !== "request_repair") select(nxt); else select(sel);
  } catch (e) { msg("error: " + e.message); }
}
document.querySelectorAll(".btns button").forEach(b => b.onclick = () => decide(b.dataset.d));
$("saveManual").onclick = () => decide("manual_correction");
$("repairAll").onclick = async () => { msg("generating repairs (SAM on CPU, first tile view takes ~5-15 s)…");
  try { const r = await api("/api/tile/repair_all", {tile: T.tile_id}); msg(r.generated + " candidates in " + r.runtime_s + " s"); T = r.tile; renderObjects(); render(); } catch (e) { msg("error: " + e.message); } };
$("approveFlagged").onclick = async () => { if (!checked.size) return msg("check vehicles in the list first");
  if (!confirm("Approve the shown repair for " + checked.size + " vehicles?")) return;
  const r = await api("/api/tile/batch", {tile: T.tile_id, objs: [...checked], decision: "approve_repair", active_ms: takeMs()}); msg("approved " + r.applied.length); checked = new Set(); await refreshTile(); };
$("keepUnflagged").onclick = async () => { const ids = T.objects.filter(o => o.status === "unverified" && !o.flagged).map(o => o.obj);
  if (!ids.length) return msg("no unflagged unverified vehicles"); if (!confirm("Keep the original box for " + ids.length + " unflagged vehicles?")) return;
  const r = await api("/api/tile/batch", {tile: T.tile_id, objs: ids, decision: "keep_original", active_ms: takeMs()}); msg("kept " + r.applied.length); await refreshTile(); };
$("nextTile").onclick = () => { const i = tiles.findIndex(t => T && t.tile_id === T.tile_id); const nx = tiles.find((t, k) => k !== i && t.verified < t.n) || tiles[(i + 1) % tiles.length]; if (nx) openTile(nx.tile_id); };
$("orderSel").onchange = async () => { await loadQueue(); if (tiles.length) openTile(tiles[0].tile_id); };
["showCand", "showOrig"].forEach(id => $(id).onchange = render);
$("zoom").oninput = () => { zoom = +$("zoom").value; if (zoom > 1 && sel !== null && !center) center = T.objects[sel].point; if (zoom === 1) center = null; render(); };
$("cv").addEventListener("click", e => {
  if (!T) return; const r = $("cv").getBoundingClientRect(); const k = $("cv").width / r.width;
  const [x, y] = fromS((e.clientX - r.left) * k, (e.clientY - r.top) * k);
  let best = null, bd = 1e9; for (const o of T.objects) { const d = Math.hypot(o.point[0] - x, o.point[1] - y); if (d < bd) { bd = d; best = o.obj; } }
  if (best !== null) { if (zoom > 1) center = T.objects[best].point; select(best); }
});
addEventListener("keydown", e => { if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "range") return;
  const m = {a: "approve_repair", k: "keep_original", r: "request_repair", q: "quarantine", m: "manual_correction"}[e.key.toLowerCase()];
  if (m) decide(m); if (e.key === "n" || e.key === "N") $("nextTile").click();
  if (e.key === "Tab" && T) { e.preventDefault(); const wo = T.work_order; if (wo.length) select(wo[(wo.indexOf(sel) + 1) % wo.length]); } });
$("objLink").href = "/object?token=" + encodeURIComponent(TOKEN);
(async () => { try { await loadQueue(); if (tiles.length) await openTile(tiles[0].tile_id); } catch (e) { msg("error: " + e.message); } })();
