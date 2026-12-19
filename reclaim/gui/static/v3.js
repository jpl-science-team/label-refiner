"use strict";
// RECLAIM v3/v3.2 human verification. Records active interaction time per decision (idle gaps > 30 s excluded):
//   t_decide_ms = active time from selecting the vehicle to the decision (or to starting a geometry edit),
//   t_edit_ms   = active time spent editing geometry, active_ms = total.
// Blinded reference mode opens POINT-FREE (no COWC dots, no LR boxes, no proposals); toggling original COWC points
// for completeness auditing logs point_overlay_shown / point_overlay_hidden and tags pre/post-overlay boxes.
const TOKEN = new URLSearchParams(location.search).get("token") || "";
const $ = id => document.getElementById(id);
let busyPosts = 0;
function setBusy(on) {
  busyPosts = Math.max(0, busyPosts + (on ? 1 : -1)); const b = busyPosts > 0;
  document.body.classList.toggle("busy", b);
  document.querySelectorAll("button[data-d], #saveEdit, #completeTile, #addMissing, #nextTile, #startEdit, #startRef, #editBlindBox, button[data-rot]").forEach(btn => { btn.disabled = b; });
  updateNavLock();
  const el = $("busyBadge"); if (el) el.classList.toggle("hidden", !b);
}
// v3.3.6 navigation guard: sidebar tile rows are locked while a save/decision POST is in flight or a tile is loading,
// so a delayed save response can never land after the annotator has switched tiles.
let tileLoadInFlight = false;
function navLocked() { return busyPosts > 0 || tileLoadInFlight; }
function updateNavLock() {
  const locked = navLocked();
  document.querySelectorAll("#tileList li").forEach(li => { li.classList.toggle("navlocked", locked); li.setAttribute("aria-disabled", locked ? "true" : "false"); li.style.opacity = locked ? "0.5" : ""; li.style.pointerEvents = locked ? "none" : ""; });
}
const NAV_BUSY_MSG = "Wait for current save to finish before switching tiles";
const NAV_EDIT_MSG = "Save (Enter) or cancel (Esc) your current box before switching tiles";
// Returns true (and explains why) when switching to another tile must be refused.
function navBlocked(tid) {
  if (navLocked()) { msg(tileLoadInFlight && busyPosts === 0 ? "Wait for the current tile to finish loading before switching tiles" : NAV_BUSY_MSG, true); return true; }
  if (editKind !== null && T && tid !== T.tile_id) { msg(NAV_EDIT_MSG, true); return true; }
  return false;
}
// Async response identity: a tile-scoped response may update T only if no newer tile navigation started
// and the response belongs to the tile currently displayed.
function staleResponse(reqNavSeq, reqTileId, r) {
  if (reqNavSeq !== tileNavSeq) return true;
  if (reqTileId !== (T && T.tile_id)) return true;
  if (r && r.tile && r.tile.tile_id !== (T && T.tile_id)) return true;
  return false;
}
async function api(path, body) {
  const opt = {headers: {"X-Reclaim-Token": TOKEN}};
  const post = body !== undefined;
  if (post) { opt.body = body; setBusy(true); }
  try { return await apiInner(path, opt); } finally { if (post) setBusy(false); }
}
async function apiInner(path, opt) {
  if (opt.body !== undefined) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(opt.body); }
  const r = await fetch(path, opt);
  if (!r.ok) { let e; try { e = (await r.json()).error } catch (_) { e = r.status } throw new Error(e); }
  return (r.headers.get("Content-Type") || "").startsWith("application/json") ? r.json() : r.blob();
}
let S = null, tiles = [], T = null, img = null, sel = null, C = null, shownIdx = null, edit = null, editKind = null, zoom = 1;
let showRefPoints = false;
let openSeq = 0; let tileNavSeq = 0; let candSeq = 0;   // tileNavSeq: monotonic tile-navigation counter; responses captured under an older value are stale   // candidate request counter; a stale candidate response never overwrites a newer selection   // increments per openTile call; stale responses from an earlier click are ignored
// v3.3.1 non-overlapping interval timing state machine (monotonic performance.now()).
// Every millisecond of wall-clock time belongs to EXACTLY ONE of 4 mutually exclusive workflow buckets:
//   1. human_active (split into human_decision_ms vs human_editing_ms, never double-counted)
//   2. blocking_wait_ms (UI blocked awaiting /api/v3/candidates SAM computation)
//   3. system_overhead_ms (tile/image fetch & decode, queue refresh, save POST round-trips)
//   4. idle_break_ms (inactivity >= 30,000 ms or document hidden)
// Pending overhead/wait intervals are NEVER erased by select(), openTile(), or point-free saves;
// they are consumed ONLY when serialized into a confirmed save POST (or restored if the POST fails),
// and post-POST round-trip overhead accrues into pending.system_overhead_ms for the next event or flush.
const IDLE_THRESHOLD_MS = 30000;
const _tclk = {
  state: "system_overhead",
  stateStart: performance.now(),
  lastActivity: performance.now(),
  waitDepth: 0,
  overheadDepth: 0,
  pending: { human_decision_ms: 0, human_editing_ms: 0, blocking_wait_ms: 0, system_overhead_ms: 0, idle_break_ms: 0 },
  segmentWallStart: performance.now(),
};
function _desiredState() {
  if (_tclk.overheadDepth > 0) return "system_overhead";
  if (_tclk.waitDepth > 0) return "blocking_wait";
  if (document.hidden) return "idle";
  return editKind ? "human_editing" : "human_decision";
}
function _settleClock(now) {
  const t = now !== undefined ? now : performance.now();
  const dt = Math.max(0, t - _tclk.stateStart);
  if (dt > 0) {
    if (_tclk.state === "human_decision" || _tclk.state === "human_editing") {
      if (dt >= IDLE_THRESHOLD_MS) _tclk.pending.idle_break_ms += dt;
      else _tclk.pending[_tclk.state + "_ms"] += dt;
    } else if (_tclk.state === "idle") {
      _tclk.pending.idle_break_ms += dt;
    } else if (_tclk.state === "blocking_wait") {
      _tclk.pending.blocking_wait_ms += dt;
    } else {
      _tclk.pending.system_overhead_ms += dt;
    }
  }
  _tclk.stateStart = t;
  return t;
}
function _syncState(now) {
  const t = _settleClock(now);
  _tclk.state = _desiredState();
  return t;
}
function _enterOverhead() { _settleClock(); _tclk.overheadDepth++; _tclk.state = _desiredState(); }
function _leaveOverhead() { _settleClock(); _tclk.overheadDepth = Math.max(0, _tclk.overheadDepth - 1); _tclk.state = _desiredState(); }
function _enterBlockingWait() { _settleClock(); _tclk.waitDepth++; _tclk.state = _desiredState(); }
function _leaveBlockingWait() { _settleClock(); _tclk.waitDepth = Math.max(0, _tclk.waitDepth - 1); _tclk.state = _desiredState(); }
["mousemove", "keydown", "wheel", "pointerdown", "input"].forEach(e => addEventListener(e, () => {
  const now = performance.now();
  _settleClock(now);
  _tclk.lastActivity = now;
  _tclk.state = _desiredState();
}, {passive: true}));
document.addEventListener("visibilitychange", () => { _syncState(); });
const msg = (t, bad) => { $("msg").textContent = t; $("msg").style.color = bad ? "#fca5a5" : "#9ca3af"; };
const setTileLoading = (on, text) => { const el = $("tileLoading"); if (!el) return; if (text) $("tileLoadingText").textContent = text; el.classList.toggle("hidden", !on); };
const setCandStatus = (text) => { const el = $("candStatus"); if (!el) return; $("candStatusText").textContent = text || ""; el.classList.toggle("hidden", !text); };
function _consumeTiming() {
  const now = _settleClock();
  const p = _tclk.pending;
  const snap = {
    human_decision_ms: p.human_decision_ms,
    human_editing_ms: p.human_editing_ms,
    blocking_wait_ms: p.blocking_wait_ms,
    system_overhead_ms: p.system_overhead_ms,
    idle_break_ms: p.idle_break_ms,
    wall_elapsed_ms: Math.max(0, now - _tclk.segmentWallStart),
    _segmentWallStart: _tclk.segmentWallStart,
  };
  p.human_decision_ms = 0; p.human_editing_ms = 0; p.blocking_wait_ms = 0; p.system_overhead_ms = 0; p.idle_break_ms = 0;
  _tclk.segmentWallStart = now;
  return snap;
}
function _restoreTiming(snap) {
  const p = _tclk.pending;
  p.human_decision_ms += snap.human_decision_ms;
  p.human_editing_ms += snap.human_editing_ms;
  p.blocking_wait_ms += snap.blocking_wait_ms;
  p.system_overhead_ms += snap.system_overhead_ms;
  p.idle_break_ms += snap.idle_break_ms;
  // Restore the wall-clock segment start too, so wall_elapsed_ms of the failed attempt is not lost on retry.
  if (snap._segmentWallStart !== undefined) _tclk.segmentWallStart = snap._segmentWallStart;
}
function _formatTiming(snap) {
  const td = Math.round(snap.human_decision_ms * 100) / 100;
  const te = Math.round(snap.human_editing_ms * 100) / 100;
  const ta = Math.round((td + te) * 100) / 100;
  return {
    timing_schema: "v3.3",
    client_measured_post_overhead: true,
    human_decision_ms: td,
    human_editing_ms: te,
    human_active_ms: ta,
    t_decide_ms: td,
    t_edit_ms: te,
    active_ms: ta,
    blocking_wait_ms: Math.round(snap.blocking_wait_ms * 100) / 100,
    system_overhead_ms: Math.round(snap.system_overhead_ms * 100) / 100,
    idle_break_ms: Math.round(snap.idle_break_ms * 100) / 100,
    wall_elapsed_ms: Math.round(snap.wall_elapsed_ms * 100) / 100,
  };
}
async function postWithTiming(path, body) {
  const snap = _consumeTiming();
  body.timing = _formatTiming(snap);
  _enterOverhead();
  try {
    return await api(path, body);
  } catch (e) {
    _restoreTiming(snap);
    throw e;
  } finally {
    _leaveOverhead();
  }
}
async function flushPendingTiming(note) {
  if (!T) return null;
  _settleClock();
  const p = _tclk.pending;
  const total = p.human_decision_ms + p.human_editing_ms + p.blocking_wait_ms + p.system_overhead_ms + p.idle_break_ms;
  if (total < 1) return null;
  return await postWithTiming("/api/v3/session_event", {tile: T.tile_id, decision: "timing_flush", note: note || "flush"});
}
window.__reclaimFlushTiming = flushPendingTiming;
window.__reclaimTimingState = () => { _settleClock(); return {state: _tclk.state, pending: Object.assign({}, _tclk.pending)}; };
function corners(o) { const [cx, cy, L, W, t] = o, c = Math.cos(t), s = Math.sin(t), ux = c * L / 2, uy = s * L / 2, vx = -s * W / 2, vy = c * W / 2;
  return [[cx + ux + vx, cy + uy + vy], [cx - ux + vx, cy - uy + vy], [cx - ux - vx, cy - uy - vy], [cx + ux - vx, cy + uy - vy]]; }
function k() { return $("cv").width / Math.max(img ? img.width : 512, img ? img.height : 512) * zoom; }
function ctr() { if (zoom === 1 || sel === null || !T) return null; const o = T.objects.find(o => o.obj === sel); return o ? o.point : null; }
function toS(x, y) { const s = k(), c = ctr(), cv = $("cv"); return c ? [(x - c[0]) * s + cv.width / 2, (y - c[1]) * s + cv.height / 2] : [x * s, y * s]; }
function fromS(X, Y) { const s = k(), c = ctr(), cv = $("cv"); return c ? [(X - cv.width / 2) / s + c[0], (Y - cv.height / 2) / s + c[1]] : [X / s, Y / s]; }
function poly(ctx, o, col, dash, lw) { const p = corners(o).map(q => toS(q[0], q[1])); ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw || 2;
  ctx.setLineDash(dash ? [5, 4] : []); ctx.beginPath(); p.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath(); ctx.stroke(); ctx.restore(); }
const DEC_COL = {approve_candidate: "#22c55e", keep_original: "#22c55e", reject_candidate: "#f97316", manual_correction: "#06b6d4",
  manual_correction_added: "#06b6d4", reference_obb: "#06b6d4", mark_duplicate: "#a855f7", not_vehicle: "#a855f7", quarantine: "#a855f7", uncertain: "#eab308"};
function render() {
  const cv = $("cv"), ctx = cv.getContext("2d"); ctx.fillStyle = "#4b5563"; ctx.fillRect(0, 0, cv.width, cv.height); if (!T) return;
  if (img) { const [x0, y0] = toS(0, 0), [x1, y1] = toS(img.width, img.height); ctx.imageSmoothingEnabled = false; ctx.drawImage(img, x0, y0, x1 - x0, y1 - y0); }
  for (const o of T.objects) {
    const isSel = o.obj === sel;
    if (o.decision) { if (o.final_obb) poly(ctx, o.final_obb, DEC_COL[o.decision] || "#22c55e", false, isSel ? 3 : 1.8); }
    else if (!T.blinded) {
      if ($("showOrig").checked && o.original_obb) poly(ctx, o.original_obb, (o.f !== null && o.f !== undefined && o.f >= 0.5) ? "#ef4444" : "#f59e0b", false, isSel ? 3 : 1.6);
      if (!T.conventional && $("showProp").checked && o.proposed) poly(ctx, o.proposed.obb, "#22c55e", true, isSel ? 2.6 : 1.3);
    }
    // Point-free initial view in blinded mode: original COWC dots stay hidden until the annotator explicitly enables the audit overlay
    const hideDot = T.blinded && !showRefPoints && o.point_source !== "independent_unanchored" && o.point_source !== "human_added";
    if (!hideDot) {
      const [X, Y] = toS(o.point[0], o.point[1]);
      ctx.fillStyle = isSel ? "#ffffff" : (o.decision ? "#22c55e" : (o.point_source === "lr_obb_center" ? "#f97316" : "#facc15"));
      ctx.beginPath(); ctx.arc(X, Y, isSel ? 4.5 : 3, 0, 6.283); ctx.fill();
    }
  }
  if (C && shownIdx !== null && !T.blinded && !T.conventional) poly(ctx, C.obbs[shownIdx], "#ffffff", false, 2.8);
  if (edit) poly(ctx, edit, "#06b6d4", false, 3);
  if (edit && editKind) drawEditHandles(ctx);
}
// Blinded mode: the denominator T.n / t.n counts the hidden COWC points plus every drawn box, so "decided/n"
// inflates as boxes are added (0/7 -> 7/14) and leaks the hidden point count. Show the active saved-box count instead.
function blindedBoxCount(tile) {
  return tile.objects.filter(o => o.decision && o.final_obb && o.decision !== "not_vehicle" && o.decision !== "mark_duplicate" && o.decision !== "duplicate").length;
}
function boxWord(n) { return n + (n === 1 ? " box" : " boxes"); }
// Blinded mode: an object is selectable only if it is an active saved box (same definition as blindedBoxCount).
// Hidden COWC points (overlay off) and undecided/removed objects are never selectable via Tab, clicks or select().
function isActiveSavedBox(o) {
  return Boolean(o && o.decision && o.final_obb && o.decision !== "not_vehicle" && o.decision !== "mark_duplicate" && o.decision !== "duplicate");
}
function selectableObjects(tile) {
  if (!tile) return [];
  if (tile.blinded) return tile.objects.filter(isActiveSavedBox).map(o => o.obj);
  return tile.work_order;
}
function blindedSelectable(tile, i) {
  if (!tile || !tile.blinded) return true;
  const o = tile.objects.find(x => x.obj === i);
  if (!o) return false;
  if (isActiveSavedBox(o)) return true;
  // With the audit overlay ON, visible original COWC points may still be clicked for audit decisions (D/N);
  // M itself only ever edits active saved boxes (see startEdit). With the overlay OFF nothing else is selectable.
  return Boolean(showRefPoints);
}
function tileProgText(done) {
  if (T && T.blinded) return boxWord(blindedBoxCount(T)) + (done && T.complete ? " ✓" : "");
  return T.decided + "/" + T.n + (done && T.complete ? " ✓" : "");
}
function queueProgText(t) {
  if (S && S.blinded) {
    // Queue rows carry no per-object data; t.decided counts decided objects. For the open tile use its exact active boxes.
    const n = (T && T.blinded && T.tile_id === t.tile_id) ? blindedBoxCount(T) : (t.active_boxes !== undefined ? t.active_boxes : t.decided);
    return boxWord(n) + (t.complete ? " ✓" : "");
  }
  return t.decided + "/" + t.n + (t.complete ? " ✓" : "");
}
async function loadQueue() {
  _enterOverhead();
  try {
  const q = await api("/api/v3/tiles?order=" + encodeURIComponent($("orderSel").value)); tiles = q.tiles;
  $("qCount").textContent = tiles.filter(t => t.complete).length + "/" + tiles.length;
  const ol = $("tileList"); ol.innerHTML = "";
  for (const t of tiles) {
    const li = document.createElement("li"); li.className = (t.complete ? "done " : "") + (T && T.tile_id === t.tile_id ? "cur" : "");
    li.innerHTML = "<span class='n'>" + t.name + "</span><span class='s'>" + queueProgText(t) + "</span>";
    li.onclick = () => { if (navBlocked(t.tile_id)) return; openTile(t.tile_id); }; ol.appendChild(li);
  }
  } finally { _leaveOverhead(); }
  updateNavLock();
}
async function openTile(tid) {
  if (T && navBlocked(tid)) return;
  const navSeq = ++tileNavSeq;
  tileLoadInFlight = true; updateNavLock();
  try { await openTileGuarded(tid, navSeq); }
  finally { if (navSeq === tileNavSeq) { tileLoadInFlight = false; updateNavLock(); } }
}
async function openTileGuarded(tid, navSeq) {
  const seq = ++openSeq;
  const navSeqOfLoad = navSeq !== undefined ? navSeq : tileNavSeq;
  setTileLoading(true, "Loading tile\u2026");
  // v3.3.7 atomic tile navigation: nothing about the displayed tile (T, img, sel, overlay, edit/candidate state,
  // DOM labels) changes until BOTH the new tile metadata AND its decoded image are ready. If either fails, the
  // previous tile stays displayed and stays the annotation target.
  try { await openTileInner(tid, seq, navSeqOfLoad); }
  catch (e) {
    if (seq !== openSeq) return;
    setTileLoading(false);
    const why = e && e.message ? e.message : String(e);
    const prefix = e && e.tileImageError ? "Failed to load tile image: " : "Failed to load tile: ";
    msg(prefix + why + (T ? " - still on " + T.name + "; click the tile in the list to retry (Could not open tile)"
                         : " - no tile is loaded; click a tile in the list to retry"), true);
  }
}
function tileImageError(m) { const e = new Error(m); e.tileImageError = true; return e; }
// Fetch + decode a tile image into a detached Image that is NOT assigned to the displayed img.
async function loadTileImage(tid) {
  let b;
  try { b = await api("/api/v3/image?tile=" + encodeURIComponent(tid)); }
  catch (e) { throw tileImageError(e && e.message ? e.message : String(e)); }
  if (!(b instanceof Blob) || !b.type.startsWith("image/")) throw tileImageError("tile image request did not return an image");
  const url = URL.createObjectURL(b);
  const im = new Image();  // nextImg: detached image, committed only after metadata + decode succeed
  try {
    await new Promise((res, rej) => { im.onload = () => res();
      im.onerror = () => rej(tileImageError("tile image could not be decoded")); im.src = url; });
    if (typeof im.decode === "function") {
      try { await im.decode(); } catch (_) { throw tileImageError("tile image could not be decoded"); }
    }
  } finally { URL.revokeObjectURL(url); }
  if (!(im.naturalWidth > 0 && im.naturalHeight > 0)) throw tileImageError("tile image could not be decoded");
  return im;
}
async function openTileInner(tid, seq, navSeqOfLoad) {
  _enterOverhead();
  try {
  const nextTile = await api("/api/v3/tile?tile=" + encodeURIComponent(tid));
  if (seq !== openSeq || navSeqOfLoad !== tileNavSeq) return;
  const nextImg = await loadTileImage(tid);
  if (seq !== openSeq || navSeqOfLoad !== tileNavSeq) return;
  // Atomic commit: metadata and image both loaded and this navigation is still the newest one.
  T = nextTile; img = nextImg;
  edit = null; editKind = null; C = null; shownIdx = null; $("editBox").classList.add("hidden");
  if (T.blinded) {
    // Always open point-free unless already toggled ON in this session log (server field: overlay_visible)
    showRefPoints = Boolean(T.overlay_visible);
    $("toggleRefPoints").checked = showRefPoints;
  }
  $("tileName").textContent = T.name; $("tileProg").textContent = tileProgText(true);
  $("tileCond").textContent = T.imaging_condition;
  sel = T.blinded ? null : (T.work_order[0] !== undefined ? T.work_order[0] : (T.objects[0] ? T.objects[0].obj : null));
  await loadQueue(); if (seq !== openSeq) return; setTileLoading(false);
  } finally { _leaveOverhead(); }
  if (sel !== null) await select(sel); else { $("vTitle").textContent = T.blinded ? "(point-free)" : ""; $("vStatus").textContent = ""; $("vInfo").textContent = T.blinded ? "Point-free independent reference view. Press R to draw an independent box anywhere on the tile, or toggle COWC points after boxing to audit completeness." : ""; render(); }
}
async function select(i) {
  if (!T) return;
  if (T.blinded && !blindedSelectable(T, i)) { msg("Only saved boxes can be selected in blinded mode. Press R to draw a new box.", true); return; }
  const reqNavSeq = tileNavSeq, reqTileId = T.tile_id;
  sel = i; edit = null; editKind = null; _syncState(); $("editBox").classList.add("hidden"); C = null; shownIdx = null;
  const o = T.objects.find(x => x.obj === i); if (!o) return;
  $("vTitle").textContent = "#" + i + " (" + o.point_source + ")"; $("vStatus").textContent = o.decision || "undecided";
  $("vInfo").textContent = T.blinded ? ("phase: " + (o.annotation_phase || (showRefPoints ? "post_overlay_audit" : "pre_overlay_independent")))
    : ("baseline: " + o.baseline_source + (o.baseline_provenance ? " [" + o.baseline_provenance + "]" : "") + (o.f !== null && o.f !== undefined ? " · f=" + o.f : ""));
  render();
  if (!T.blinded && !T.conventional) {
    const cseq = ++candSeq; setCandStatus("Computing candidates (SAM)…");
    $("candTbl").innerHTML = "<tr><td>Computing candidates (SAM)… (first vehicle on a cold start can take ~20 s while SAM loads)</td></tr>";
    _enterBlockingWait();
    try { const cc = await api("/api/v3/candidates?tile=" + encodeURIComponent(T.tile_id) + "&obj=" + i); if (cseq !== candSeq || sel !== i || staleResponse(reqNavSeq, reqTileId, null)) return; C = cc; shownIdx = C.rank_neural[0]; drawCands(); render(); }
    catch (e) { if (cseq === candSeq) msg(e.message, true); }
    finally { _leaveBlockingWait(); if (cseq === candSeq) setCandStatus(""); }
  }
}
function drawCands() {
  const tb = $("candTbl"); tb.innerHTML = "<tr><th>#</th><th>Action</th><th>neural</th><th>log p</th><th>ok</th></tr>";
  C.rank_neural.forEach((idx, r) => {
    const tr = document.createElement("tr"); if (idx === shownIdx) tr.className = "sel";
    tr.innerHTML = "<td>" + (r + 1) + "</td><td>" + C.actions[idx] + "</td><td>" + C.scores_neural[idx].toFixed(2) + "</td><td>"
      + C.probs_logistic[idx].toFixed(2) + "</td><td>" + (C.ok[idx] ? "✓" : "·") + "</td>";
    tr.onclick = () => { shownIdx = idx; drawCands(); render(); }; tb.appendChild(tr);
  });
}
async function decide(d) {
  if (!T || sel === null || tileLoadInFlight) return;
  if (T.blinded && !blindedSelectable(T, sel)) { msg("Click a saved box first", true); return; }
  const reqNavSeq = tileNavSeq, reqTileId = T.tile_id;
  const body = {tile: T.tile_id, obj: sel, decision: d};
  if (d === "approve_candidate" && C && shownIdx !== null) body.action = C.actions[shownIdx];
  try {
    const r = await postWithTiming("/api/v3/decide", body);
    if (staleResponse(reqNavSeq, reqTileId, r)) { try { await loadQueue(); } catch (_) {} return; }
    T = r.tile; $("tileProg").textContent = tileProgText(false);
    msg("Logged " + d + " (seq " + r.seq + ")");
    if (T.work_order.length && !T.blinded) await select(T.work_order[0]); else { render(); await loadQueue(); }
  } catch (e) { msg(e.message, true); }
}
function startEdit(kind) {
  if (!T) return;
  if (S && S.protocol_arm === "binary_verification") { msg("Geometry editing is disabled in the binary_verification protocol arm.", true); return; }
  if (tileLoadInFlight) { msg("Wait for the current tile to finish loading", true); return; }
  _settleClock(); editKind = kind; _syncState();
  const o = sel !== null ? T.objects.find(x => x.obj === sel) : null;
  if (kind === "edit") {
    if (T.blinded && (sel === null || !isActiveSavedBox(o))) { editKind = null; _syncState(); msg("Click a saved box first, then press M to edit it", true); return; }
    if (sel === null || !o) { editKind = null; _syncState(); msg(T.blinded ? "Click a saved box first, then press M to edit it" : "Select a vehicle first, then press M to edit it", true); return; }
    const base = o.final_obb || (C && shownIdx !== null ? C.obbs[shownIdx] : o.original_obb);
    edit = base ? base.slice() : null;
  } else edit = null;
  $("editBox").classList.remove("hidden"); $("mode").textContent = kind === "add" ? "Drag along missed vehicle" : (kind === "indep_ref" ? "Drag along any vehicle (independent)" : "Drag along vehicle");
  showEditVals(); render();
}
function showEditVals() { $("editVals").textContent = edit ? (edit[2].toFixed(1) + " × " + edit[3].toFixed(1) + " px @ " + (((edit[4] * 180 / Math.PI) % 360 + 360) % 360).toFixed(1) + "°") : "drag from one end of the vehicle to the other"; }
async function saveEdit() {
  if (!edit) return msg("Drag along the car first", true);
  if (!T || tileLoadInFlight) return msg("Wait for the current tile to finish loading", true);
  const reqNavSeq = tileNavSeq, reqTileId = T.tile_id;
  const stale = r => staleResponse(reqNavSeq, reqTileId, r);
  try {
    if (editKind === "indep_ref") {
      const r = await postWithTiming("/api/v3/add_independent_ref", {tile: T.tile_id, obb: edit});
      if (stale(r)) { try { await loadQueue(); } catch (_) {} return; }
      T = r.tile; msg("Saved independent reference box #" + r.obj + " (" + r.annotation_phase + ")");
    } else if (editKind === "add") {
      const r = await postWithTiming("/api/v3/add_missing", {tile: T.tile_id, obb: edit});
      if (stale(r)) { try { await loadQueue(); } catch (_) {} return; }
      T = r.tile; msg("Added missing vehicle #" + r.obj);
    } else {
      const d = T.blinded ? "reference_obb" : "manual_correction";
      const r = await postWithTiming("/api/v3/decide", {tile: T.tile_id, obj: sel, decision: d, obb: edit});
      if (stale(r)) { try { await loadQueue(); } catch (_) {} return; }
      T = r.tile; msg("Saved " + d + " (seq " + r.seq + ")");
    }
    edit = null; editKind = null; _syncState(); $("editBox").classList.add("hidden"); $("mode").textContent = "";
    $("tileProg").textContent = tileProgText(false);
    if (!T.blinded && T.work_order.length) await select(T.work_order[0]); else { render(); await loadQueue(); }
  } catch (e) { msg(e.message, true); }
}
// ---- OBB editor: drag to place, then adjust with direct handles (move / rotate knob / 4 edge handles) ----
let drag = null;   // {mode: "create"|"move"|"rotate"|"lenF"|"lenB"|"widL"|"widR", p0, e0}
const HANDLE_R = 7;          // handle radius, canvas px
const ROT_STEM = 30;         // rotation knob distance beyond the front edge, canvas px
function editGeom() {
  const [cx, cy, L, W, t] = edit, c = Math.cos(t), sn = Math.sin(t);
  return {cx, cy, L, W, t, ux: c, uy: sn, vx: -sn, vy: c};
}
function editHandles() {
  const g = editGeom(), stem = ROT_STEM / k();
  const front = [g.cx + g.ux * g.L / 2, g.cy + g.uy * g.L / 2];
  return {lenF: front, lenB: [g.cx - g.ux * g.L / 2, g.cy - g.uy * g.L / 2],
          widL: [g.cx + g.vx * g.W / 2, g.cy + g.vy * g.W / 2], widR: [g.cx - g.vx * g.W / 2, g.cy - g.vy * g.W / 2],
          rotate: [front[0] + g.ux * stem, front[1] + g.uy * stem]};
}
function drawEditHandles(ctx) {
  const h = editHandles(), S = q => toS(q[0], q[1]);
  const f = S(h.lenF), rk = S(h.rotate);
  ctx.save();
  ctx.strokeStyle = "#f472b6"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(f[0], f[1]); ctx.lineTo(rk[0], rk[1]); ctx.stroke();
  ctx.fillStyle = "#f472b6"; ctx.beginPath(); ctx.arc(rk[0], rk[1], HANDLE_R + 1, 0, 6.283); ctx.fill();
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.stroke();
  for (const key of ["lenF", "lenB", "widL", "widR"]) {
    const [X, Y] = S(h[key]); ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#06b6d4"; ctx.lineWidth = 2;
    ctx.fillRect(X - HANDLE_R + 1, Y - HANDLE_R + 1, 2 * HANDLE_R - 2, 2 * HANDLE_R - 2); ctx.strokeRect(X - HANDLE_R + 1, Y - HANDLE_R + 1, 2 * HANDLE_R - 2, 2 * HANDLE_R - 2);
  }
  const g = editGeom(), [cX, cY] = toS(g.cx, g.cy);
  ctx.fillStyle = "#06b6d4"; ctx.beginPath(); ctx.arc(cX, cY, 3, 0, 6.283); ctx.fill();
  ctx.restore();
}
function insideObb(obb, p) {
  const [cx, cy, L, W, t] = obb, c = Math.cos(t), sn = Math.sin(t), dx = p[0] - cx, dy = p[1] - cy;
  return Math.abs(dx * c + dy * sn) <= L / 2 && Math.abs(-dx * sn + dy * c) <= W / 2;
}
function insideEdit(p) {
  const g = editGeom(), dx = p[0] - g.cx, dy = p[1] - g.cy;
  return Math.abs(dx * g.ux + dy * g.uy) <= g.L / 2 && Math.abs(dx * g.vx + dy * g.vy) <= g.W / 2;
}
function hitEditHandle(p) {
  if (!edit) return null;
  const h = editHandles(), [PX, PY] = toS(p[0], p[1]), tol = HANDLE_R + 5;
  for (const key of ["rotate", "lenF", "lenB", "widL", "widR"]) {
    const [X, Y] = toS(h[key][0], h[key][1]);
    if (Math.hypot(X - PX, Y - PY) <= tol) return key;
  }
  return insideEdit(p) ? "move" : null;
}
function canvasPoint(e) {
  const r = $("cv").getBoundingClientRect();
  return fromS((e.clientX - r.left) * $("cv").width / r.width, (e.clientY - r.top) * $("cv").height / r.height);
}
$("cv").onpointerdown = e => {
  if (!T || busyPosts > 0 || tileLoadInFlight) return;
  const p = canvasPoint(e);
  if (editKind) {
    const hit = hitEditHandle(p);
    drag = hit ? {mode: hit, p0: p, e0: edit.slice()} : {mode: "create", p0: p, e0: null};
    try { $("cv").setPointerCapture(e.pointerId); } catch (_) {}
    e.preventDefault(); return;
  }
  let best = null, bd = 18 / zoom;
  for (const o of T.objects) {
    if (T.blinded && !showRefPoints && o.point_source !== "independent_unanchored" && o.point_source !== "human_added") continue;
    const d = Math.hypot(o.point[0] - p[0], o.point[1] - p[1]); if (d < bd) { bd = d; best = o.obj; }
  }
  if (T.blinded) {
    // Clicking anywhere inside a saved box selects it (smallest containing box wins when boxes overlap)
    let bestArea = Infinity;
    for (const o of T.objects) {
      if (isActiveSavedBox(o) && insideObb(o.final_obb, p)) { const area = o.final_obb[2] * o.final_obb[3]; if (area < bestArea) { bestArea = area; best = o.obj; } }
    }
  }
  if (best !== null) select(best);
};
$("cv").onpointermove = e => {
  if (!drag || !editKind) { if (editKind && edit) { const h = hitEditHandle(canvasPoint(e)); $("cv").style.cursor = h === "rotate" ? "grab" : h === "move" ? "move" : h ? "pointer" : "crosshair"; } return; }
  const p = canvasPoint(e), m = drag.mode;
  if (m === "create") {
    const dx = p[0] - drag.p0[0], dy = p[1] - drag.p0[1];
    if (Math.hypot(dx, dy) < 3 / k()) return;            // ignore a click without a drag (keeps the current box)
    const L = Math.max(6, Math.hypot(dx, dy));
    const W = Math.max(4, Math.min(L * 0.45, 1.85 / T.gsd_m));
    edit = [(drag.p0[0] + p[0]) / 2, (drag.p0[1] + p[1]) / 2, L, W, Math.atan2(dy, dx)];
  } else {
    const e0 = drag.e0, [cx, cy, L, W, t] = e0, c = Math.cos(t), sn = Math.sin(t), ux = c, uy = sn, vx = -sn, vy = c;
    if (m === "move") edit = [cx + p[0] - drag.p0[0], cy + p[1] - drag.p0[1], L, W, t];
    else if (m === "rotate") {
      let a = Math.atan2(p[1] - cy, p[0] - cx);
      if (e.shiftKey) { const d = Math.PI / 180; a = Math.round(a / d) * d; }
      edit = [cx, cy, L, W, a];
    } else if (m === "lenF" || m === "lenB") {
      // resize length along the box axis, keeping the opposite edge fixed
      const sgn = m === "lenF" ? 1 : -1;
      const fixed = [cx - sgn * ux * L / 2, cy - sgn * uy * L / 2];
      const proj = ((p[0] - fixed[0]) * ux + (p[1] - fixed[1]) * uy) * sgn;
      const nL = Math.max(4, proj);
      edit = [fixed[0] + sgn * ux * nL / 2, fixed[1] + sgn * uy * nL / 2, nL, W, t];
    } else if (m === "widL" || m === "widR") {
      const sgn = m === "widL" ? 1 : -1;
      const fixed = [cx - sgn * vx * W / 2, cy - sgn * vy * W / 2];
      const proj = ((p[0] - fixed[0]) * vx + (p[1] - fixed[1]) * vy) * sgn;
      const nW = Math.max(2, proj);
      edit = [fixed[0] + sgn * vx * nW / 2, fixed[1] + sgn * vy * nW / 2, L, nW, t];
    }
  }
  showEditVals(); render();
};
function endDrag() { if (drag && drag.mode === "create" && edit) $("mode").textContent = "Adjust with handles, then Enter"; drag = null; }
addEventListener("pointerup", endDrag); addEventListener("pointercancel", endDrag);
$("orderSel").onchange = loadQueue; $("showOrig").onchange = render; $("showProp").onchange = render;
$("toggleRefPoints").onchange = async e => {
  if (!T || !T.blinded) return;
  const vis = Boolean(e.target.checked);
  if (tileLoadInFlight) { e.target.checked = showRefPoints; return; }
  const reqNavSeq = tileNavSeq, reqTileId = T.tile_id;
  try {
    const r = await postWithTiming("/api/v3/overlay_event", {tile: T.tile_id, visible: vis});
    if (staleResponse(reqNavSeq, reqTileId, r)) { try { await loadQueue(); } catch (_) {} return; }
    T = r.tile; showRefPoints = vis;
    msg((vis ? "Original COWC points shown for completeness audit" : "Original COWC points hidden") + " (logged seq " + r.seq + ", pre-overlay boxes: " + r.n_boxes_before_overlay + ")");
    render();
  } catch (err) { e.target.checked = showRefPoints; msg(err.message, true); }
};
$("zoom").oninput = e => { zoom = parseFloat(e.target.value); render(); };
document.querySelectorAll("button[data-d]").forEach(b => b.onclick = () => decide(b.dataset.d));
$("startEdit").onclick = () => startEdit("edit");
$("startRef").onclick = () => startEdit("indep_ref");   // R always adds a NEW independent box; editing a selected box is M only
$("editBlindBox").onclick = () => startEdit("edit");
$("addMissing").onclick = () => startEdit(T && T.blinded ? "indep_ref" : "add");
document.querySelectorAll("button[data-rot]").forEach(b => b.onclick = () => { if (!edit) return; edit[4] += parseFloat(b.dataset.rot) * Math.PI / 180; showEditVals(); render(); });
$("saveEdit").onclick = saveEdit; $("cancelEdit").onclick = () => { edit = null; editKind = null; _syncState(); $("editBox").classList.add("hidden"); $("mode").textContent = ""; render(); };
$("completeTile").onclick = async () => { if (!T || tileLoadInFlight) return; const reqNavSeq = tileNavSeq, reqTileId = T.tile_id; try { const r = await postWithTiming("/api/v3/complete_tile", {tile: T.tile_id, allow_point_free: Boolean(T && T.blinded)}); if (staleResponse(reqNavSeq, reqTileId, r)) { try { await loadQueue(); } catch (_) {} return; } T = r.tile; msg("Tile complete ✓"); await loadQueue(); } catch (e) { msg(e.message, true); } };
function nextUnfinishedTile() {
  if (!tiles.length) return null;
  const i = T ? tiles.findIndex(t => t.tile_id === T.tile_id) : -1, n = tiles.length;
  for (let step = 1; step <= n; step++) { const t = tiles[(i + step + n) % n]; if (!t.complete && (!T || t.tile_id !== T.tile_id)) return t; }
  return null;
}
async function goNextUnfinished() {
  try { await loadQueue(); } catch (e) { msg(e.message, true); return; }
  const t = nextUnfinishedTile();
  if (t) openTile(t.tile_id); else msg("All tiles in this session are complete!");
}
$("nextTile").onclick = () => goNextUnfinished();
addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if ((busyPosts > 0 || tileLoadInFlight) && e.key !== "Shift") return;   // a save/decision is in flight or a tile is loading: ignore repeated keys
  if (editKind) {
    if (e.key === "Enter") return saveEdit();
    if (e.key === "Escape") return $("cancelEdit").click();
    if (!edit) return;
    const s = e.shiftKey ? 0.5 : 2, a = e.shiftKey ? 0.02 : 0.08;
    if (e.key === "w" || e.key === "W") edit[2] += s; else if (e.key === "s" || e.key === "S") edit[2] = Math.max(4, edit[2] - s);
    else if (e.key === "z" || e.key === "Z") edit[3] += s; else if (e.key === "x" || e.key === "X") edit[3] = Math.max(3, edit[3] - s);
    else if (e.key === "q" || e.key === "Q") edit[4] -= a; else if (e.key === "e" || e.key === "E") edit[4] += a;
    else if (e.key === "ArrowUp") edit[1] -= (e.shiftKey ? s : 1); else if (e.key === "ArrowDown") edit[1] += (e.shiftKey ? s : 1);
    else if (e.key === "ArrowLeft") edit[0] -= (e.shiftKey ? s : 1); else if (e.key === "ArrowRight") edit[0] += (e.shiftKey ? s : 1);
    else if (e.key === "[") edit[4] -= (e.shiftKey ? 5 : 1) * Math.PI / 180; else if (e.key === "]") edit[4] += (e.shiftKey ? 5 : 1) * Math.PI / 180;
    else if (e.key === "a" || e.key === "A") edit[0] -= 1; else if (e.key === "d" || e.key === "D") edit[0] += 1; else return;
    e.preventDefault(); showEditVals(); render(); return;
  }
  const k = e.key.toLowerCase();
  if (T && T.blinded) {
    if (k === "r") return startEdit("indep_ref");   // never overwrite sel, even with COWC points shown
    if (k === "m") return startEdit("edit");
    if (k === "d") return decide("mark_duplicate"); if (k === "n") return decide("not_vehicle"); if (k === "u") return decide("uncertain");
  } else {
    if (k === "a" && !T.conventional) return decide("approve_candidate");
    if (k === "x" && S && S.protocol_arm === "binary_verification") return decide("reject_candidate");
    if (k === "k") return decide("keep_original");
    if (k === "m" && !(S && S.protocol_arm === "binary_verification")) return startEdit("edit");
    if (k === "d") return decide("mark_duplicate"); if (k === "n") return decide("not_vehicle"); if (k === "q") return decide("quarantine");
  }
  if (e.key === "+" || e.key === "=") return startEdit(T && T.blinded ? "indep_ref" : "add");
  if (e.key === "Tab" && T) { e.preventDefault(); const wo = selectableObjects(T); if (wo.length) select(wo[(wo.indexOf(sel) + 1) % wo.length]); else if (T.blinded) msg("No saved boxes to select yet. Press R to draw a box."); } });
(async () => { _enterOverhead(); try { S = await api("/api/v3/session"); $("bucketBadge").textContent = S.bucket + " · " + S.round_id + "/" + S.pass_id; $("modeBadge").textContent = S.session_mode;
  if (S.protocol_arm && S.protocol_arm !== "standard") { $("armBadge").textContent = "arm: " + S.protocol_arm + (S.arm_half ? " (half " + S.arm_half + ", session " + S.session_order_index + "/6, frozen v3_init)" : " (frozen v3_init)"); $("armBadge").classList.remove("hidden"); }
  const C0 = S.canonical; $("canonBanner").textContent = "CANONICAL PARTITION: " + C0.canonical_partition + "  ·  allowed source mosaics: " + C0.allowed_source_mosaics.join(", ")
    + "  ·  loaded: " + S.tile_source_mosaics.join(", ") + "  ·  manifest " + C0.manifest_version + " sha256 " + C0.sha256_short + "  ·  policy training: " + (C0.policy_training ? "YES" : "NO") + (C0.formal_analysis ? "" : "  ·  EXCLUDED FROM FORMAL ANALYSIS");
  document.querySelectorAll(".dev").forEach(x => x.classList.toggle("hidden", S.blinded)); document.querySelectorAll(".blind").forEach(x => x.classList.toggle("hidden", !S.blinded));
  if (S.conventional) { document.querySelectorAll(".prop-only").forEach(x => x.classList.add("hidden")); }
  if (S.protocol_arm === "binary_verification") { $("startEdit").classList.add("hidden"); $("rejectCand").classList.remove("hidden"); }
  $("blindBadge").classList.toggle("hidden", !S.blinded);
  $("policyBadge").textContent = S.blinded ? "policy hidden" : (S.conventional ? "conventional baseline (no RECLAIM)" : "policy " + S.policy.neural);
  if (S.blinded || S.conventional) { $("orderSel").value = "alpha"; $("orderSel").disabled = true; }
  $("help").textContent = S.blinded
    ? "Blinded point-free reference: press R and drag along each vehicle (front→back), adjust, Enter. Centers are NEVER anchored to COWC dots. To fix a saved box: click a saved box + M to adjust handles, N to remove. After boxing, optionally check 'Show original COWC points' for completeness audit (logged). Tile complete ✓ when done."
    : (S.conventional ? "Conventional inspection baseline (raw VS Label Refiner boxes, no RECLAIM ranking): K keep original · M correct geometry · D duplicate · N not a vehicle · Q quarantine · + add missed vehicle · Tab next"
      : (S.protocol_arm === "binary_verification" ? "Binary verification arm (geometry editing disabled): A approve shown · X reject candidate · K keep original · D duplicate · N not a vehicle · Q quarantine · Tab next"
        : "A approve the shown (white) candidate · click a row to show an alternative · K keep original · M correct geometry · D duplicate · N not a vehicle · Q quarantine · + add missed vehicle · Tab next"));
  $("sessInfo").textContent = S.records + " records" + (S.excluded_protocol_arm_tiles ? " · " + S.excluded_protocol_arm_tiles + " arm tiles excluded" : "") + " · log " + S.log; await loadQueue(); } finally { _leaveOverhead(); } if (tiles.length) await openTile(tiles[0].tile_id); else setTileLoading(false); })().catch(e => { setTileLoading(false); msg("Could not start session: " + (e && e.message ? e.message : e), true); });
