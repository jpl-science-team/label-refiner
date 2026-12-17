"use strict";
// RECLAIM v3 human verification. Records active interaction time per decision (idle gaps > 30 s excluded):
//   t_decide_ms = active time from selecting the vehicle to the decision (or to starting a geometry edit),
//   t_edit_ms   = active time spent editing geometry, active_ms = total.
const TOKEN = new URLSearchParams(location.search).get("token") || "";
const $ = id => document.getElementById(id);
async function api(path, body) {
  const opt = {headers: {"X-Reclaim-Token": TOKEN}};
  if (body !== undefined) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  if (!r.ok) { let e; try { e = (await r.json()).error } catch (_) { e = r.status } throw new Error(e); }
  return (r.headers.get("Content-Type") || "").startsWith("application/json") ? r.json() : r.blob();
}
let S = null, tiles = [], T = null, img = null, sel = null, C = null, shownIdx = null, edit = null, editKind = null, zoom = 1;
let active = 0, last = Date.now(), tSel = 0, tEditStart = null;
["mousemove", "keydown", "wheel", "pointerdown", "input"].forEach(e => addEventListener(e, () => { const n = Date.now(); if (n - last < 30000) active += n - last; last = n; }, {passive: true}));
const msg = (t, bad) => { $("msg").textContent = t; $("msg").style.color = bad ? "#fca5a5" : "#9ca3af"; };
function timing() { const tot = active - tSel; const td = tEditStart === null ? tot : tEditStart - tSel; return {active_ms: tot, t_decide_ms: td, t_edit_ms: tot - td}; }
function corners(o) { const [cx, cy, L, W, t] = o, c = Math.cos(t), s = Math.sin(t), ux = c * L / 2, uy = s * L / 2, vx = -s * W / 2, vy = c * W / 2;
  return [[cx + ux + vx, cy + uy + vy], [cx - ux + vx, cy - uy + vy], [cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy]]; }
function k() { return $("cv").width / Math.max(img ? img.width : 512, img ? img.height : 512) * zoom; }
function ctr() { if (zoom === 1 || sel === null || !T) return null; const o = T.objects.find(o => o.obj === sel); return o ? o.point : null; }
function toS(x, y) { const s = k(), c = ctr(), cv = $("cv"); return c ? [(x - c[0]) * s + cv.width / 2, (y - c[1]) * s + cv.height / 2] : [x * s, y * s]; }
function fromS(X, Y) { const s = k(), c = ctr(), cv = $("cv"); return c ? [(X - cv.width / 2) / s + c[0], (Y - cv.height / 2) / s + c[1]] : [X / s, Y / s]; }
function poly(ctx, o, col, dash, lw) { const p = corners(o).map(q => toS(q[0], q[1])); ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw || 2;
  ctx.setLineDash(dash ? [5, 4] : []); ctx.beginPath(); p.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath(); ctx.stroke(); ctx.restore(); }
const DEC_COL = {approve_candidate: "#22c55e", keep_original: "#22c55e", manual_correction: "#06b6d4", manual_correction_added: "#06b6d4", reference_obb: "#06b6d4",
  mark_duplicate: "#a855f7", not_vehicle: "#a855f7", quarantine: "#a855f7", uncertain: "#eab308"};
function render() {
  const cv = $("cv"), ctx = cv.getContext("2d"); ctx.fillStyle = "#4b5563"; ctx.fillRect(0, 0, cv.width, cv.height); if (!T) return;
  if (img) { const [x0, y0] = toS(0, 0), [x1, y1] = toS(img.width, img.height); ctx.imageSmoothingEnabled = false; ctx.drawImage(img, x0, y0, x1 - x0, y1 - y0); }
  for (const o of T.objects) {
    const isSel = o.obj === sel;
    if (o.decision) { if (o.final_obb) poly(ctx, o.final_obb, DEC_COL[o.decision] || "#22c55e", false, isSel ? 3 : 1.8); }
    else if (!T.blinded) {
      if ($("showOrig").checked && o.original_obb) poly(ctx, o.original_obb, (o.f !== null && o.f >= 0.5) ? "#ef4444" : "#f59e0b", false, isSel ? 3 : 1.6);
      if ($("showProp").checked && o.proposed) poly(ctx, o.proposed.obb, "#22c55e", true, isSel ? 2.6 : 1.3);
    }
    const [X, Y] = toS(o.point[0], o.point[1]);
    ctx.fillStyle = o.point_source === "cowc_dot" || o.point_source === "eagle_box_center" ? (isSel ? "#fff" : "#facc15") : (isSel ? "#fff" : "#f472b6");
    ctx.beginPath(); ctx.arc(X, Y, isSel ? 4 : 2.5, 0, 7); ctx.fill();
    if (o.decision === "mark_duplicate" || o.decision === "not_vehicle") { ctx.strokeStyle = "#a855f7"; ctx.beginPath(); ctx.moveTo(X - 5, Y - 5); ctx.lineTo(X + 5, Y + 5); ctx.moveTo(X + 5, Y - 5); ctx.lineTo(X - 5, Y + 5); ctx.stroke(); }
  }
  if (!T.blinded && C && shownIdx !== null && !edit) poly(ctx, C.obbs[shownIdx], "#ffffff", false, 1.4);
  if (edit) poly(ctx, edit, "#38bdf8", false, 2.4);
}
function setMode(t) { $("mode").textContent = t || ""; }
async function loadQueue() { const r = await api("/api/v3/tiles?order=" + $("orderSel").value); tiles = r.tiles; $("qCount").textContent = tiles.length + " tiles";
  const ul = $("tileList"); ul.innerHTML = "";
  for (const t of tiles) { const li = document.createElement("li"); li.className = (T && t.tile_id === T.tile_id ? "active " : "") + (t.complete ? "done" : "");
    li.textContent = "#" + t.rank + " " + t.name + " · " + t.decided + "/" + t.n + (t.complete ? " ✓" : "") + (t.flagged_unverified !== undefined ? " · flagged " + t.flagged_unverified : "");
    li.onclick = () => openTile(t.tile_id); ul.appendChild(li); } }
async function openTile(tid) { T = await api("/api/v3/tile?tile=" + encodeURIComponent(tid)); const b = await api("/api/v3/image?tile=" + encodeURIComponent(tid));
  img = await createImageBitmap(b); sel = null; C = null; edit = null; $("tileName").textContent = T.name; $("tileCond").textContent = T.imaging_condition + " · " + T.partition;
  prog(); render(); await loadQueue(); if (T.work_order.length) select(T.work_order[0]); }
function prog() { $("tileProg").textContent = T.decided + "/" + T.n + " decided" + (T.complete ? " · COMPLETE" : ""); }
async function select(i) {
  sel = i; C = null; shownIdx = null; edit = null; editKind = null; tSel = active; tEditStart = null; $("editBox").classList.add("hidden");
  const o = T.objects.find(o => o.obj === i); $("vTitle").textContent = "#" + i; $("vStatus").textContent = o.decision || "undecided";
  $("vInfo").textContent = "point: " + o.point.map(v => v.toFixed(1)).join(", ") + " (" + o.point_source + ")" + (T.blinded ? "" : " · baseline: " + o.baseline_source + (o.f !== null && o.f !== undefined ? " · f=" + o.f : ""));
  render();
  if (!T.blinded) { $("candTbl").innerHTML = "<tr><td>computing 12 candidates + diagnostics…</td></tr>";
    try { C = await api("/api/v3/candidates?tile=" + encodeURIComponent(T.tile_id) + "&obj=" + i); if (sel !== i) return;
      shownIdx = C.rank_neural[0]; renderCands(); T = await api("/api/v3/tile?tile=" + encodeURIComponent(T.tile_id)); render(); } catch (e) { msg(e.message, true); } }
}
function renderCands() { const tb = $("candTbl"); tb.innerHTML = "<tr><td>#</td><td>procedure</td><td>NN</td><td>logit p</td></tr>";
  C.rank_neural.forEach((ix, r) => { const tr = document.createElement("tr"); tr.className = (r === 0 ? "top " : "") + (ix === shownIdx ? "sel" : "");
    tr.innerHTML = "<td>" + (r + 1) + "</td><td>" + C.actions[ix] + (C.ok[ix] ? "" : " ⚠") + "</td><td>" + C.scores_neural[ix].toFixed(2) + "</td><td>" + C.probs_logistic[ix].toFixed(2) + "</td>";
    tr.onclick = () => { shownIdx = ix; renderCands(); render(); }; tb.appendChild(tr); });
  $("vInfo").textContent += " · suspected: " + C.suspected_failure + " · policy " + C.policy.neural; }
async function decide(d) {
  if (sel === null) return; const body = {tile: T.tile_id, obj: sel, decision: d, timing: timing()};
  if (d === "approve_candidate") { if (!C) return msg("candidates not ready yet", true); body.action = C.actions[shownIdx]; }
  try { const r = await api("/api/v3/decide", body); T = r.tile; prog(); msg("saved #" + r.seq + " " + d + (r.trainable ? " (trainable)" : "")); nextVehicle(); } catch (e) { msg(e.message, true); }
}
function nextVehicle() { render(); loadQueue(); if (T.work_order.length) select(T.work_order[0]); else { sel = null; msg("all vehicles decided — add any missed vehicles (+), then Tile complete ✓"); render(); } }
function defaultBox(p) { const g = T.gsd_m; return [p[0], p[1], 4.5 / g, 1.85 / g, 0]; }
function startEdit(kind) { if (kind !== "add" && sel === null) return; tEditStart = active; editKind = kind;
  const o = sel !== null ? T.objects.find(o => o.obj === sel) : null;
  edit = kind === "add" ? null : (kind === "ref" ? (o.final_obb ? o.final_obb.slice() : defaultBox(o.point)) : (C ? C.obbs[shownIdx].slice() : o.original_obb.slice()));
  if (kind === "add") tSel = active;
  $("editBox").classList.remove("hidden"); setMode(kind === "add" ? "ADD MISSING: drag along the missed car's long axis" : "EDIT"); upd(); render(); }
function upd() { $("editVals").textContent = edit ? "cx " + edit[0].toFixed(1) + " cy " + edit[1].toFixed(1) + " L " + edit[2].toFixed(1) + " W " + edit[3].toFixed(1) + " θ " + (edit[4] * 180 / Math.PI).toFixed(0) + "°" : "(drag to place)"; }
async function saveEdit() { if (!edit) return msg("draw the box first", true); const tm = timing();
  try { let r;
    if (editKind === "add") r = await api("/api/v3/add_missing", {tile: T.tile_id, obb: edit, timing: tm});
    else r = await api("/api/v3/decide", {tile: T.tile_id, obj: sel, decision: editKind === "ref" ? "reference_obb" : "manual_correction", obb: edit, timing: tm});
    T = r.tile; prog(); msg("saved #" + r.seq); cancelEdit(); nextVehicle(); } catch (e) { msg(e.message, true); } }
function cancelEdit() { edit = null; editKind = null; tEditStart = null; $("editBox").classList.add("hidden"); setMode(""); render(); }
let drag = null;
$("cv").addEventListener("pointerdown", e => { const r = $("cv").getBoundingClientRect(), p = fromS(e.clientX - r.left, e.clientY - r.top);
  if (editKind) { drag = p; return; }
  let best = null, bd = 1e9; for (const o of T.objects) { const d = Math.hypot(o.point[0] - p[0], o.point[1] - p[1]); if (d < bd) { bd = d; best = o.obj; } }
  if (best !== null && bd * k() < 25) select(best); });
$("cv").addEventListener("pointermove", e => { if (!drag || !editKind) return; const r = $("cv").getBoundingClientRect(), p = fromS(e.clientX - r.left, e.clientY - r.top);
  const L = Math.hypot(p[0] - drag[0], p[1] - drag[1]); if (L < 2) return; const W = edit ? edit[3] : 1.85 / T.gsd_m;
  edit = [(p[0] + drag[0]) / 2, (p[1] + drag[1]) / 2, L, W, Math.atan2(p[1] - drag[1], p[0] - drag[0])]; upd(); render(); });
addEventListener("pointerup", () => { drag = null; });
document.querySelectorAll("button[data-d]").forEach(b => b.onclick = () => decide(b.dataset.d));
$("startEdit").onclick = () => startEdit("fix"); $("startRef").onclick = () => startEdit("ref"); $("addMissing").onclick = () => startEdit("add");
$("saveEdit").onclick = saveEdit; $("cancelEdit").onclick = cancelEdit;
$("completeTile").onclick = async () => { try { const r = await api("/api/v3/complete_tile", {tile: T.tile_id, timing: {active_ms: 0}}); T = r.tile; prog(); msg("tile complete"); loadQueue(); } catch (e) { msg(e.message, true); } };
$("nextTile").onclick = async () => { await loadQueue(); const n = tiles.find(t => !t.complete && (!T || t.tile_id !== T.tile_id)); if (n) openTile(n.tile_id); };
$("orderSel").onchange = loadQueue; $("zoom").oninput = () => { zoom = parseFloat($("zoom").value); render(); };
["showOrig", "showProp"].forEach(id => $(id).onchange = render);
addEventListener("keydown", e => { if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return; const f = e.shiftKey ? 0.25 : 1;
  if (editKind) { if (!edit) { if (e.key === "Escape") cancelEdit(); return; }
    const m = {w: [2, 1], s: [2, -1], x: [3, 1], z: [3, -1]}[e.key.toLowerCase()];
    if (m) edit[m[0]] = Math.max(2, edit[m[0]] + m[1] * f); else if (e.key.toLowerCase() === "q") edit[4] -= 0.035 * f; else if (e.key.toLowerCase() === "e") edit[4] += 0.035 * f;
    else if (e.key === "ArrowLeft") edit[0] -= f; else if (e.key === "ArrowRight") edit[0] += f; else if (e.key === "ArrowUp") edit[1] -= f; else if (e.key === "ArrowDown") edit[1] += f;
    else if (e.key === "Enter") return saveEdit(); else if (e.key === "Escape") return cancelEdit(); else return;
    e.preventDefault(); upd(); render(); return; }
  const key = e.key.toLowerCase();
  if (T && !T.blinded) { const map = {a: "approve_candidate", k: "keep_original", d: "mark_duplicate", n: "not_vehicle", q: "quarantine"}; if (map[key]) return decide(map[key]); if (key === "m") return startEdit("fix"); }
  if (T && T.blinded) { const map = {d: "mark_duplicate", n: "not_vehicle", u: "uncertain"}; if (map[key]) return decide(map[key]); if (key === "r") return startEdit("ref"); }
  if (e.key === "+" || e.key === "=") return startEdit("add");
  if (e.key === "Tab" && T) { e.preventDefault(); const wo = T.work_order; if (wo.length) select(wo[(wo.indexOf(sel) + 1) % wo.length]); } });
(async () => { S = await api("/api/v3/session"); $("bucketBadge").textContent = S.bucket + " · " + S.round_id + "/" + S.pass_id; $("modeBadge").textContent = S.session_mode;
  const C0 = S.canonical; $("canonBanner").textContent = "CANONICAL PARTITION: " + C0.canonical_partition + "  ·  allowed source mosaics: " + C0.allowed_source_mosaics.join(", ")
    + "  ·  loaded: " + S.tile_source_mosaics.join(", ") + "  ·  manifest " + C0.manifest_version + " sha256 " + C0.sha256_short + "  ·  policy training: " + (C0.policy_training ? "YES" : "NO") + (C0.formal_analysis ? "" : "  ·  EXCLUDED FROM FORMAL ANALYSIS");
  document.querySelectorAll(".dev").forEach(x => x.classList.toggle("hidden", S.blinded)); document.querySelectorAll(".blind").forEach(x => x.classList.toggle("hidden", !S.blinded));
  $("blindBadge").classList.toggle("hidden", !S.blinded); $("policyBadge").textContent = S.blinded ? "policy hidden" : "policy " + S.policy.neural;
  if (S.blinded) { $("orderSel").value = "alpha"; $("orderSel").disabled = true; }
  $("help").textContent = S.blinded ? "Blinded: select a yellow COWC dot, press R and drag along the car (front→back), adjust, Enter. D duplicate dot · N not a vehicle · U uncertain · + add a missed vehicle · Tile complete when every car on the tile is boxed."
    : "A approve the shown (white) candidate · click a row to show an alternative · K keep original · M correct geometry · D duplicate · N not a vehicle · Q quarantine · + add missed vehicle · Tab next";
  $("sessInfo").textContent = S.records + " records · log " + S.log; await loadQueue(); if (tiles.length) openTile(tiles[0].tile_id); })();
