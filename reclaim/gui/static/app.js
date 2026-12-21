"use strict";
const TOKEN = new URLSearchParams(location.search).get("token") || "";
const $ = id => document.getElementById(id);
async function api(path, body) {
  const opt = {headers: {"X-Reclaim-Token": TOKEN}};
  if (body !== undefined) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  if (!r.ok) { let e; try { e = (await r.json()).error } catch (_) { e = r.status } throw new Error(e); }
  return (r.headers.get("Content-Type") || "").startsWith("application/json") ? r.json() : r.blob();
}
let samples = [], S = null, img = null, view = {zoom: 1, cx: 0, cy: 0}, manualObb = null, imgCache = {};
// ---------- active-time tracking (idle > 30 s excluded) ----------
let activeMs = 0, lastAct = Date.now();
function touch() { const now = Date.now(); const d = now - lastAct; if (d < 30000) activeMs += d; lastAct = now; }
["mousemove", "keydown", "wheel", "pointerdown", "input"].forEach(e => addEventListener(e, touch, {passive: true}));

function corners(o) { const [cx, cy, L, W, t] = o, c = Math.cos(t), s = Math.sin(t);
  const ux = c * L / 2, uy = s * L / 2, vx = -s * W / 2, vy = c * W / 2;
  return [[cx + ux + vx, cy + uy + vy], [cx - ux + vx, cy - uy + vy], [cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy]]; }
function toScreen(cv, x, y) { const k = view.zoom * cv.width / 512 * 4; return [(x - view.cx) * k + cv.width / 2, (y - view.cy) * k + cv.height / 2]; }
function fromScreen(cv, X, Y) { const k = view.zoom * cv.width / 512 * 4; return [(X - cv.width / 2) / k + view.cx, (Y - cv.height / 2) / k + view.cy]; }
function drawObb(ctx, cv, o, color, dashed, lw) {
  const p = corners(o).map(q => toScreen(cv, q[0], q[1]));
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw || 2.5; ctx.setLineDash(dashed ? [7, 5] : []);
  ctx.beginPath(); p.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath(); ctx.stroke(); ctx.restore(); }
function drawPt(ctx, cv, x, y) { const [X, Y] = toScreen(cv, x, y); ctx.fillStyle = "#facc15"; ctx.beginPath(); ctx.arc(X, Y, 4.5, 0, 7); ctx.fill(); }
function drawImg(ctx, cv) {
  ctx.imageSmoothingEnabled = false; ctx.fillStyle = "#7a7a7a"; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!img) return; const [x0, y0] = toScreen(cv, 0, 0), [x1, y1] = toScreen(cv, img.width, img.height);
  ctx.drawImage(img, x0, y0, x1 - x0, y1 - y0); }
function render() {
  if (!S) return;
  for (const side of ["L", "R"]) {
    const cv = $("cv" + side), ctx = cv.getContext("2d"); drawImg(ctx, cv);
    if ($("showNb").checked) S.neighbors.forEach(n => { const [X, Y] = toScreen(cv, n.point[0], n.point[1]); ctx.strokeStyle = "#e5e7eb"; ctx.beginPath(); ctx.arc(X, Y, 3, 0, 7); ctx.stroke(); });
    if (side === "L") drawObb(ctx, cv, S.original_obb, "#ef4444", true);
    else {
      const c = S.candidate;
      if (c && $("showMask").checked && c.mask_contour) { ctx.save(); ctx.fillStyle = "rgba(34,197,94,0.25)";
        c.mask_contour.forEach(poly => { ctx.beginPath(); poly.forEach((q, i) => { const [X, Y] = toScreen(cv, q[0], q[1]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.closePath(); ctx.fill(); }); ctx.restore(); }
      if (c) drawObb(ctx, cv, c.obb, "#22c55e", false);
      if (manualObb) drawObb(ctx, cv, manualObb, "#3b82f6", false, 2);
    }
    if ($("showPt").checked) drawPt(ctx, cv, S.point[0], S.point[1]);
  }
}
async function loadImage(tile, v) {
  const key = tile + "|" + v; if (imgCache[key]) return imgCache[key];
  const blob = await api("/api/image?tile=" + encodeURIComponent(tile) + "&view=" + v);
  const im = new Image(); im.src = URL.createObjectURL(blob); await im.decode(); imgCache[key] = im; return im; }
function resetView() { view = {zoom: 1, cx: S.point[0], cy: S.point[1]}; render(); }
function fmtPct(p) { return p == null ? "–" : (100 * p).toFixed(0) + "%"; }
async function loadSample(tile, obj) {
  $("msg").textContent = "Loading… (first repair on a tile runs the SAM encoder, ~5–15 s on CPU)";
  S = await api("/api/sample?tile=" + encodeURIComponent(tile) + "&obj=" + obj);
  img = await loadImage(tile, $("viewSel").value || "original");
  $("roundNo").textContent = S.round; $("policyBadge").textContent = S.policy_version; $("poolBadge").textContent = S.pool;
  $("statusChip").textContent = S.status; manualObb = null; $("manual").classList.add("hidden");
  document.querySelectorAll("input[name=dec]").forEach(r => r.checked = false);
  const d = S.diagnosis, c = S.candidate;
  $("diagText").textContent = d.suspected_failure === "None suspected" ? "No failure suspected — " + d.explanation + "." : "Suspected " + d.suspected_failure.toLowerCase() + " — " + d.explanation + ".";
  $("diagSeq").textContent = "Attempted repair: " + (S.tried.length ? S.tried.map(a => a).join(" → ") : "none") + (c ? "  |  current: " + c.steps.join(" → ") : "");
  const top = S.ranking[0];
  $("diagWhy").textContent = "Why this action: highest predicted repair success p\u03b8 under " + S.policy_version + " among untried procedures" +
    (c && c.p != null ? " (p\u03b8 = " + fmtPct(c.p) + ")" : "") + ". Label Refiner baseline source: " + S.baseline_source + (S.low_similarity ? ", low PerSAM similarity flag" : "") + ".";
  $("candMeta").textContent = c ? "(" + c.action + ", v" + S.candidate_version + ")" : "";
  $("altSel").innerHTML = S.ranking.map(r => '<option value="' + r.action + '">' + r.action + "  —  p\u03b8 " + fmtPct(r.p) + "  [" + r.status + "]" + (S.tried.includes(r.action) ? "  (tried)" : "") + "</option>").join("");
  $("priorExp").textContent = S.prior_experiences.length ? "Prior relevant experiences: " + S.prior_experiences.map(e => e.tile_id.split("__").pop() + " → " + e.decision + (e.action ? " (" + e.action + ")" : "") + (e.category ? ", " + e.category : "")).join("; ") : "Prior relevant experiences: none yet (memory is empty).";
  $("stopHint").textContent = S.stop_hint || "";
  $("catSel").innerHTML = S.failure_categories.map(x => "<option>" + x + "</option>").join("");
  const guess = S.failure_categories.find(x => x.toLowerCase() === d.suspected_failure.toLowerCase()); $("catSel").value = guess || "Other";
  $("msg").textContent = ""; activeMs = 0; lastAct = Date.now(); resetView();
}
function setManualFrom(o) {
  manualObb = o.slice(); const [cx, cy, L, W, t] = manualObb;
  $("mcx").min = cx - 20; $("mcx").max = cx + 20; $("mcx").value = cx; $("mcy").min = cy - 20; $("mcy").max = cy + 20; $("mcy").value = cy;
  $("mL").value = L; $("mW").value = W; $("mA").value = t * 180 / Math.PI; syncOut(); render(); }
function syncOut() { $("ocx").textContent = (+$("mcx").value).toFixed(1); $("ocy").textContent = (+$("mcy").value).toFixed(1);
  $("oL").textContent = (+$("mL").value).toFixed(1); $("oW").textContent = (+$("mW").value).toFixed(1); $("oA").textContent = (+$("mA").value).toFixed(1); }
["mcx", "mcy", "mL", "mW", "mA"].forEach(id => $(id).addEventListener("input", () => {
  manualObb = [+$("mcx").value, +$("mcy").value, +$("mL").value, +$("mW").value, +$("mA").value * Math.PI / 180]; syncOut(); render(); }));
document.querySelectorAll("input[name=dec]").forEach(r => r.addEventListener("change", () => {
  const m = r.value === "manual_correction" && r.checked; $("manual").classList.toggle("hidden", !m);
  if (m) setManualFrom(S.candidate ? S.candidate.obb : S.original_obb); else if (r.checked) { manualObb = null; render(); } }));
// ---------- zoom / pan / drag ----------
for (const side of ["L", "R"]) {
  const cv = $("cv" + side); let drag = null;
  cv.addEventListener("wheel", e => { e.preventDefault(); view.zoom *= e.deltaY < 0 ? 1.15 : 1 / 1.15; view.zoom = Math.max(0.15, Math.min(12, view.zoom)); render(); }, {passive: false});
  cv.addEventListener("pointerdown", e => { const r = cv.getBoundingClientRect(); const X = (e.clientX - r.left) * cv.width / r.width, Y = (e.clientY - r.top) * cv.height / r.height;
    drag = {X, Y, cx: view.cx, cy: view.cy, moveBox: side === "R" && manualObb != null}; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", e => { if (!drag) return; const r = cv.getBoundingClientRect(); const X = (e.clientX - r.left) * cv.width / r.width, Y = (e.clientY - r.top) * cv.height / r.height;
    if (drag.moveBox) { const [x, y] = fromScreen(cv, X, Y); manualObb[0] = x; manualObb[1] = y; $("mcx").value = x; $("mcy").value = y; syncOut(); }
    else { const k = view.zoom * cv.width / 512 * 4; view.cx = drag.cx - (X - drag.X) / k; view.cy = drag.cy - (Y - drag.Y) / k; } render(); });
  cv.addEventListener("pointerup", () => drag = null);
}
$("zoomIn").onclick = () => { view.zoom *= 1.25; render(); }; $("zoomOut").onclick = () => { view.zoom /= 1.25; render(); }; $("zoomReset").onclick = resetView;
["showPt", "showMask", "showNb"].forEach(id => $(id).addEventListener("change", render));
$("viewSel").addEventListener("change", async () => { img = await loadImage(S.tile_id, $("viewSel").value); render(); });
// ---------- navigation ----------
let tilesMeta = [];
let queueMode = {priority: false, flagged: false};
function vehMark(s) { if (s.status && s.status !== "unverified") return s.status;
  return (s.flagged ? "⚑ " : "") + (s.suspected_failure && s.suspected_failure !== "None suspected" ? s.suspected_failure : (s.flagged ? "flagged" : "ok")) +
    (queueMode.priority && s.priority_score != null ? " · prio " + s.priority_score.toFixed(3) : ""); }
function fillObjSel() { const t = $("tileSel").value; const objs = samples.filter(s => s.tile_id === t);
  $("objSel").innerHTML = objs.map(s => '<option value="' + s.obj + '">Vehicle ' + String(s.obj + 1).padStart(2, "0") + " · " + vehMark(s) + "</option>").join(""); }
function fillTileSel(keep) {
  $("tileSel").innerHTML = tilesMeta.map((m, i) => '<option value="' + m.tile_id + '">Image ' + String(i + 1).padStart(4, "0") + " · " + m.tile_id.split("__").slice(1).join(" ") +
    " · " + m.tile_flagged_count + "/" + m.tile_n_obj + " flagged, " + m.tile_suspected_count + " suspected" +
    (queueMode.priority ? " · prio " + m.tile_priority_score.toFixed(3) : "") + "</option>").join("");
  if (keep && tilesMeta.some(m => m.tile_id === keep)) $("tileSel").value = keep;
  fillObjSel();
}
async function refreshQueue(openFirst) {
  const keepT = $("tileSel").value, keepO = $("objSel").value;
  const r = await api("/api/samples?sort=" + (queueMode.priority ? "priority" : "alpha") + "&only_flagged=" + (queueMode.flagged ? "1" : "0"));
  samples = r.samples; tilesMeta = r.tiles || [];
  const nf = samples.filter(s => s.flagged).length;
  $("poolCounts").textContent = samples.length + " shown · " + nf + " flagged · " + tilesMeta.length + " tiles" + (r.diagnosed_pool ? " · diagnosed" : "");
  if (openFirst && samples.length) { fillTileSel(samples[0].tile_id); $("objSel").value = samples[0].obj; await loadSample(samples[0].tile_id, samples[0].obj); return; }
  fillTileSel(keepT);
  if (samples.some(s => s.tile_id === $("tileSel").value && String(s.obj) === String(keepO))) $("objSel").value = keepO;
}
$("tileSel").addEventListener("change", () => { fillObjSel(); const o = $("objSel"); loadSample($("tileSel").value, o.options.length ? +o.value : 0).catch(err); });
$("objSel").addEventListener("change", () => loadSample($("tileSel").value, +$("objSel").value).catch(err));
function step(d) { const o = $("objSel"); const i = Math.max(0, Math.min(o.options.length - 1, o.selectedIndex + d)); o.selectedIndex = i; loadSample($("tileSel").value, +o.value).catch(err); }
$("prevObj").onclick = () => step(-1); $("nextObj").onclick = () => step(1);
function err(e) { $("msg").textContent = "Error: " + e.message; $("msg").style.color = "#b91c1c"; }
$("runAlt").onclick = async () => { $("msg").style.color = ""; $("msg").textContent = "Running " + $("altSel").value + " live…";
  try { await api("/api/repair", {tile: S.tile_id, obj: S.obj, action: $("altSel").value}); await loadSample(S.tile_id, S.obj); } catch (e) { err(e); } };
$("fb").addEventListener("submit", async e => { e.preventDefault(); $("msg").style.color = "";
  const dec = (document.querySelector("input[name=dec]:checked") || {}).value; if (!dec) { $("msg").textContent = "Choose an option first."; return; }
  touch();
  const body = {tile: S.tile_id, obj: S.obj, decision: dec, failure_category: $("catSel").value, explanation: $("expl").value,
    flags: {missing_vehicle: $("flMissing").checked, duplicate: $("flDup").checked}, active_ms: activeMs, candidate_version: S.candidate_version};
  if (dec === "manual_correction") body.corrected_obb = manualObb;
  $("msg").textContent = dec === "request_repair" ? "Executing next repair procedure…" : dec === "manual_correction" ? "Scoring all K candidates against your box…" : "Saving…";
  try { const r = await api("/api/feedback", body); $("expl").value = ""; $("flMissing").checked = false; $("flDup").checked = false;
    const s = samples.find(x => x.tile_id === S.tile_id && x.obj === S.obj); if (s && r.status) s.status = r.status; fillObjSel(); $("objSel").value = S.obj;
    if (dec === "request_repair") await loadSample(S.tile_id, S.obj); else step(1);
    $("msg").textContent = "Saved" + (r.outcome_vector ? " — full outcome vector over " + Object.keys(r.outcome_vector).length + " candidates stored" : "") + "."; } catch (e2) { err(e2); } });
$("updPolicy").onclick = async () => { try { const r = await api("/api/policy/update", {}); $("msg").textContent = "Policy " + r.from + " → " + r.to + " (" + r.n_examples + " training signals)."; await loadSample(S.tile_id, S.obj); } catch (e) { err(e); } };
// ---------- dashboard ----------
$("tabWork").onclick = () => { $("work").classList.remove("hidden"); $("dash").classList.add("hidden"); $("tabWork").classList.add("active"); $("tabDash").classList.remove("active"); };
$("tabDash").onclick = async () => { $("dash").classList.remove("hidden"); $("work").classList.add("hidden"); $("tabDash").classList.add("active"); $("tabWork").classList.remove("active"); await loadDash(); };
async function loadDash() {
  const d = await api("/api/dashboard"); const sc = d.status_counts;
  const kp = [["Round", d.round], ["Policy", d.policy_version], ["Feedback items", d.n_experiences], ["Human cost (units)", d.human_cost_total],
    ["Verified", (sc.verified_repaired || 0) + (sc.verified_original || 0) + (sc.verified_corrected || 0)], ["Repaired (approved)", sc.verified_repaired || 0],
    ["Quarantined", sc.quarantined || 0], ["Tiles fully verified", d.tiles_fully_verified + " / " + d.n_tiles]];
  $("dashCards").innerHTML = kp.map(k => '<div class="kpi"><span class="small muted">' + k[0] + "</span><b>" + k[1] + "</b></div>").join("");
  $("dashCats").textContent = Object.keys(d.failure_categories).length ? Object.entries(d.failure_categories).sort((a, b) => b[1] - a[1]).map(x => x[0] + ": " + x[1]).join(" · ") : "No human feedback yet.";
  $("dashProc").innerHTML = "<tr><th>Condition | procedure</th><th>Success</th><th>Status</th></tr>" + d.procedures.map(p => "<tr><td>" + p.condition + " | " + p.action + "</td><td>" + p.successes + "/" + p.n + "</td><td>" + p.status + "</td></tr>").join("");
  $("dashVers").textContent = d.policy_versions.map(v => v.version + " (" + v.n_experiences + " exp)").join(" → ");
  $("rbSel").innerHTML = d.policy_versions.map(v => "<option>" + v.version + "</option>").join("");
  const cv = $("dashChart"), c = cv.getContext("2d"); c.clearRect(0, 0, cv.width, cv.height); const rs = d.round_stats;
  c.fillStyle = "#6b7280"; c.font = "12px sans-serif"; c.fillText("Approval rate of the agent's shown candidate, per round (higher = agent learned)", 6, 14);
  rs.forEach((r, i) => { const h = (r.approve_rate || 0) * 120, x = 20 + i * 60; c.fillStyle = "#22c55e"; c.fillRect(x, 150 - h, 36, h); c.fillStyle = "#374151"; c.fillText("R" + i + " " + fmtPct(r.approve_rate), x - 2, 150 - h - 4); });
  if (!rs.length) c.fillText("No completed rounds yet.", 20, 80);
}
$("rbBtn").onclick = async () => { try { const r = await api("/api/policy/rollback", {version: $("rbSel").value}); await loadDash(); } catch (e) { alert(e.message); } };
$("prioQ").addEventListener("change", () => { queueMode.priority = $("prioQ").checked; refreshQueue(queueMode.priority).catch(err); });
$("flagOnly").addEventListener("change", () => { queueMode.flagged = $("flagOnly").checked; refreshQueue(false).catch(err); });
$("diagPool").onclick = async () => { $("msg").textContent = "Diagnosing whole pool (lightweight, no SAM)…";
  try { const r = await api("/api/diagnose_pool", {}); queueMode.priority = true; $("prioQ").checked = true;
    $("msg").textContent = "Diagnosed " + r.objects_diagnosed + " vehicles in " + r.tiles_diagnosed + " tiles in " + r.runtime_s + " s (" + r.flagged_objects + " flagged).";
    await refreshQueue(true); } catch (e) { err(e); } };
// ---------- init ----------
(async () => {
  try {
    $("viewSel").innerHTML = ["original", "clahe", "percentile_norm", "adaptive_contrast", "gamma_correction", "local_contrast_norm", "denoise_bilateral", "edge_preserving", "gray_to_rgb_variants"].map(v => "<option>" + v + "</option>").join("");
    const st = await api("/api/state");
    queueMode.priority = !!st.startup_diagnose_pool;
    $("prioQ").checked = queueMode.priority;
    await refreshQueue(queueMode.priority);
    if (!queueMode.priority) { const tiles = [...new Set(samples.map(s => s.tile_id))]; await loadSample(tiles[0], 0); }
  } catch (e) { err(e); }
})();
