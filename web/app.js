/* SynthaCAD Multi-Page Studio + Fusion 360 Widget Logic */

let catalogItems = [];
let macroCatalog = [];
let currentDept = 'All';
let kitDrivers = {};
let kitOverrides = {};
let kitVisibility = {};
let kitAnimTimer = null;
let widgetKitDrivers = {};

let domainMode = 'auto';
let civilStacked = false;
let sketchBase64 = null;
let lastCivilPrompt = '2-floor 1800 sq ft house with 3 bedrooms, kitchen, dining hall, 2 bathrooms, balcony';
let lastIfcPath = null;
let lastPackResult = null;
let lastCaeTarget = { assembly_id: 'flanged_shaft_coupling', title: '6-Bolt Shaft Coupling', step_path: null, stl_path: null, material: 'Aluminum 6061-T6' };

let currentMeshes = [];
let camYaw = 0.72;
let camPitch = 0.45;
let camZoom = 1.0;

let prevFusionConnected = false;
let lastSeenStudioVersion = 0;
let pendingSyncDismissed = false;

const DEPT_LABELS = {
  All: 'All Kits',
  Mechanical: 'Machines & Parts',
  Civil: 'Buildings & Houses',
  Aeronautical: 'Flight & Space',
  Robotics: 'Vehicles & Robots',
  Biomedical: 'Medical',
  Thermal: 'Cooling & Tech',
};

function esc(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function setStatus(id, html, tone = '') {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = 'alert' + (tone ? ' ' + tone : '');
  el.innerHTML = html;
}

function autoSendEnabled() {
  const chk = document.getElementById('chk-auto-send');
  return chk ? chk.checked : true;
}

function downloadUrl(filePath) {
  return '/api/files/download?path=' + encodeURIComponent(filePath);
}

/* ================================================================
   MULTI-PAGE NAVIGATION
   ================================================================ */
function navigate(pageId) {
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + pageId));
  document.querySelectorAll('.nav-item').forEach(b => b.classList.toggle('active', b.dataset.page === pageId));
  if (location.hash !== '#' + pageId) {
    history.replaceState(null, '', '#' + pageId);
  }
  drawAllCanvases();
  if (pageId === 'fusion') refreshFusionDiagnostics();
}

function switchWidgetTab(tabId, btn) {
  document.querySelectorAll('.fw-tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.fw-pane').forEach(p => p.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const pane = document.getElementById('fw-pane-' + tabId);
  if (pane) pane.classList.add('active');
}

/* ================================================================
   3D CANVAS RENDERER (SHARED ACROSS ALL PAGES)
   ================================================================ */
function setupCanvasInteraction(canvas) {
  if (!canvas || canvas.dataset.orbitBound) return;
  canvas.dataset.orbitBound = '1';
  let drag = false, lx = 0, ly = 0;
  canvas.addEventListener('mousedown', e => { drag = true; lx = e.clientX; ly = e.clientY; canvas.style.cursor = 'grabbing'; });
  window.addEventListener('mouseup', () => { drag = false; canvas.style.cursor = 'grab'; });
  window.addEventListener('mousemove', e => {
    if (!drag) return;
    camYaw += (e.clientX - lx) * 0.012;
    camPitch = Math.max(-1.45, Math.min(1.45, camPitch + (e.clientY - ly) * 0.012));
    lx = e.clientX; ly = e.clientY;
    drawAllCanvases();
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    camZoom = Math.max(0.35, Math.min(3.5, camZoom * (e.deltaY > 0 ? 0.9 : 1.1)));
    drawAllCanvases();
  }, { passive: false });
}

function resetCameraView() {
  camYaw = 0.72;
  camPitch = 0.45;
  camZoom = 1.0;
  drawAllCanvases();
}

function drawMeshOnCanvas(canvas) {
  if (!canvas || canvas.offsetParent === null) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
  ctx.lineWidth = 1;
  for (let gx = 0; gx < W; gx += 32) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 0; gy < H; gy += 32) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  if (!currentMeshes || currentMeshes.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12.5px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Build any part, house, or kit to see the interactive 3D preview here', W / 2, H / 2);
    return;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  currentMeshes.forEach(m => {
    (m.vertices || []).forEach(v => {
      if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0];
      if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1];
      if (v[2] < minZ) minZ = v[2]; if (v[2] > maxZ) maxZ = v[2];
    });
  });
  if (!isFinite(minX)) return;

  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
  const span = Math.max(10, maxX - minX, maxY - minY, maxZ - minZ);
  const scale = (Math.min(W, H) * 0.72 / span) * camZoom;
  const cyaw = Math.cos(camYaw), syaw = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);

  const tris = [];
  currentMeshes.forEach(m => {
    const proj = (m.vertices || []).map(v => {
      const x0 = v[0] - cx, y0 = v[1] - cy, z0 = v[2] - cz;
      const x1 = x0 * cyaw - y0 * syaw;
      const y1 = x0 * syaw + y0 * cyaw;
      const y2 = y1 * cp - z0 * sp;
      const z2 = y1 * sp + z0 * cp;
      return [W / 2 + x1 * scale, H / 2 - z2 * scale, y2];
    });
    const col = m.color_rgb || [99, 102, 241];
    const faces = m.faces || [];
    const stride = faces.length > 14000 ? Math.ceil(faces.length / 10000) : 1;
    for (let i = 0; i < faces.length; i += stride) {
      const f = faces[i];
      const p0 = proj[f[0]], p1 = proj[f[1]], p2 = proj[f[2]];
      if (!p0 || !p1 || !p2) continue;
      const ax = p1[0] - p0[0], ay = p1[1] - p0[1];
      const bx = p2[0] - p0[0], by = p2[1] - p0[1];
      const nz = ax * by - ay * bx;
      if (nz >= 0) continue;
      const shade = 0.45 + 0.55 * Math.min(1.0, Math.abs(nz) / (Math.abs(ax * by) + Math.abs(ay * bx) + 80));
      const triCol = (m.face_colors && m.face_colors[i]) ? m.face_colors[i] : col;
      tris.push({
        z: (p0[2] + p1[2] + p2[2]) / 3,
        p0, p1, p2,
        r: Math.min(255, Math.round(triCol[0] * shade)),
        g: Math.min(255, Math.round(triCol[1] * shade)),
        b: Math.min(255, Math.round(triCol[2] * shade)),
      });
    }
  });
  tris.sort((a, b) => a.z - b.z);
  for (let i = 0; i < tris.length; i++) {
    const t = tris[i];
    ctx.beginPath();
    ctx.moveTo(t.p0[0], t.p0[1]);
    ctx.lineTo(t.p1[0], t.p1[1]);
    ctx.lineTo(t.p2[0], t.p2[1]);
    ctx.closePath();
    ctx.fillStyle = `rgb(${t.r},${t.g},${t.b})`;
    ctx.fill();
  }
}

function drawAllCanvases() {
  document.querySelectorAll('canvas.preview-canvas').forEach(c => {
    setupCanvasInteraction(c);
    drawMeshOnCanvas(c);
  });
}

/* ================================================================
   HEALTH, FUSION AUTO-LAUNCH & CROSS-SYNC
   ================================================================ */
async function checkStatus() {
  try {
    const r = await fetch('/api/ollama-status');
    const od = await r.json();
    const ok = od.status === 'ONLINE' && (od.vlm_ready || od.text_ready);
    const dot = document.getElementById('dot-ollama');
    const lab = document.getElementById('label-ollama');
    const sb = document.getElementById('sb-ollama');
    if (dot) dot.className = 'dot ' + (ok ? 'on' : 'warn');
    if (lab) lab.innerText = ok ? 'AI Helper: Ready' : 'AI Helper: Basic Mode';
    if (sb) sb.innerText = ok ? 'Ready' : 'Offline (Basic Rules)';
  } catch (_) {}

  try {
    const r = await fetch('/api/fusion-ping');
    const fd = await r.json();
    const on = fd.status === 'CONNECTED';
    const dot = document.getElementById('dot-fusion');
    const lab = document.getElementById('label-fusion');
    const sb = document.getElementById('sb-fusion');
    const topBtn = document.getElementById('btn-top-open-fusion');
    const hk = document.getElementById('home-kpi-fusion');
    const hs = document.getElementById('home-kpi-fusion-sub');
    const fwLabel = document.getElementById('fw-conn-label');

    if (dot) dot.className = 'dot ' + (on ? 'on' : 'warn');
    if (lab) lab.innerText = on ? 'Fusion 360: Connected' : 'Fusion 360: Not Open';
    if (sb) sb.innerText = on ? 'Connected' : 'Standby';
    if (hk) hk.innerText = on ? 'Connected' : 'Not Open';
    if (hs) hs.innerText = on ? 'Ready for instant 3D builds' : 'Click Open Fusion 360 above';
    if (fwLabel) fwLabel.innerText = on ? 'Linked' : 'Connecting...';
    if (topBtn) {
      topBtn.innerText = on ? 'Fusion Connected ✓' : 'Open Fusion 360';
      topBtn.className = on ? 'btn btn-good btn-sm' : 'btn btn-primary btn-sm';
    }

    if (on && !prevFusionConnected && !pendingSyncDismissed) {
      const latestRes = await fetch('/api/studio/latest');
      const latest = await latestRes.json();
      if (latest.has_model && latest.pending_fusion_sync) {
        const banner = document.getElementById('pending-sync-banner');
        const txt = document.getElementById('pending-sync-text');
        if (txt) txt.innerText = `"${latest.title}" was built while Fusion was closed — send it over now?`;
        if (banner) banner.classList.add('show');
      }
    }
    prevFusionConnected = on;
  } catch (_) {}

  // Keep Fusion Widget & Desktop synchronized
  try {
    const sr = await fetch('/api/studio/latest');
    const st = await sr.json();
    if (st.has_model) {
      const hm = document.getElementById('home-kpi-model');
      const sm = document.getElementById('sb-model');
      if (hm) hm.innerText = st.title || st.assembly_id;
      if (sm) sm.innerText = st.title || st.assembly_id;
      if (st.version !== lastSeenStudioVersion) {
        lastSeenStudioVersion = st.version;
        const fwCard = document.getElementById('fw-sync-card');
        const fwName = document.getElementById('fw-latest-name');
        if (fwCard && fwName) {
          fwCard.style.display = 'block';
          fwName.innerText = st.title || st.assembly_id;
        }
      }
    }
  } catch (_) {}
}

function dismissSyncBanner() {
  pendingSyncDismissed = true;
  const b = document.getElementById('pending-sync-banner');
  if (b) b.classList.remove('show');
}

async function openFusionFromUI() {
  setStatus('fusion-diag-box', 'Opening Autodesk Fusion 360... This takes 30 to 50 seconds on first launch.', 'warn');
  try {
    const res = await fetch('/api/fusion/launch', { method: 'POST' });
    const d = await res.json();
    setStatus('fusion-diag-box', esc(d.message || d.status), d.success ? 'good' : 'bad');
    if (document.getElementById('page-home')?.classList.contains('active')) {
      document.getElementById('home-kpi-fusion').innerText = d.status === 'ALREADY_CONNECTED' ? 'Connected' : 'Starting...';
      document.getElementById('home-kpi-fusion-sub').innerText = d.message || '';
    }
  } catch (err) {
    setStatus('fusion-diag-box', 'Could not launch Fusion: ' + esc(err), 'bad');
  }
}

async function syncLatestToFusion() {
  try {
    const res = await fetch('/api/fusion/sync-latest', { method: 'POST' });
    const d = await res.json();
    const ss = d.socket_status || {};
    dismissSyncBanner();
    setStatus('fusion-action-box', ss.success ? `✅ Sent "${esc(d.title)}" into Fusion 360!` : esc(ss.message || d.message || 'Fusion 360 is not open yet.'), ss.success ? 'good' : 'warn');
  } catch (err) {
    setStatus('fusion-action-box', 'Sync failed: ' + esc(err), 'bad');
  }
}

async function refreshFusionDiagnostics() {
  try {
    const res = await fetch('/api/fusion/setup-info');
    const info = await res.json();
    const tone = info.connected ? 'good' : (info.fusion_running ? 'warn' : 'bad');
    setStatus('fusion-diag-box', `<strong>${esc(info.state)}:</strong> ${esc(info.friendly_message)}`, tone);
    const pEl = document.getElementById('fusion-plugin-path');
    if (pEl) pEl.innerText = info.plugin_folder || '';
    const lEl = document.getElementById('fusion-log-box');
    if (lEl) lEl.innerText = (info.recent_addin_logs || []).length ? info.recent_addin_logs.join('\n') : 'No widget activity logged yet.';
  } catch (_) {}
}

/* ================================================================
   PAGE: CREATE BY TYPING
   ================================================================ */
function setDomain(mode, btn) {
  domainMode = mode;
  document.querySelectorAll('#create-domain-pills .pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const flipBtn = document.getElementById('btn-create-civil-flip');
  if (flipBtn) flipBtn.style.display = mode === 'civil' ? 'inline-flex' : 'none';
}

function quickPrompt(txt, dom, runRepair = false) {
  document.getElementById('prompt-input').value = txt;
  const btns = document.querySelectorAll('#create-domain-pills .pill');
  const idxMap = { auto: 0, mechanical: 1, civil: 2, aeronautical: 3 };
  setDomain(dom, btns[idxMap[dom] ?? 0]);
  if (dom === 'civil') { civilStacked = false; lastCivilPrompt = txt; }
  if (runRepair) {
    runSafeAutoFix();
  } else {
    runPromptBuild();
  }
}

function handleSketchUpload(ev) {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    sketchBase64 = rd.result.split(',')[1];
    document.getElementById('btn-sketch-toggle').innerText = '🖼️ Sketch Attached (' + f.name.slice(0, 16) + ')';
  };
  rd.readAsDataURL(f);
}

function fusionStatusPhrase(ss) {
  if (!ss) return 'Preview only';
  if (ss.success) return 'Shown live inside Fusion 360 ✓';
  return 'Preview ready (open Fusion 360 anytime to send)';
}

function applyBuiltPayload(data) {
  const ocp = data.ocp_validation || {};
  const asm = data.assembly || {};
  if (asm.assembly_id) {
    lastCaeTarget = {
      assembly_id: asm.assembly_id,
      title: asm.title || asm.assembly_id,
      step_path: (ocp.parts && ocp.parts[0] && ocp.parts[0].step_path) || ocp.assembly_step_path,
      stl_path: ocp.assembly_stl_path,
      material: (asm.parts && asm.parts[0] && asm.parts[0].material) || 'Aluminum 6061-T6',
    };
  }
  if (ocp.preview_mesh) {
    currentMeshes = ocp.preview_mesh;
    drawAllCanvases();
  }
  if (data.bim && data.bim.ifc_path) lastIfcPath = data.bim.ifc_path;

  // Update parts table
  const tbody = document.getElementById('create-parts-table');
  if (tbody && asm.parts) {
    const mMap = {};
    (ocp.parts || []).forEach(p => { mMap[p.part_id] = p; });
    tbody.innerHTML = asm.parts.map(pt => {
      const m = mMap[pt.part_id] || {};
      return `<tr><td><strong>${esc(pt.name)}</strong></td><td>1</td><td>${esc(pt.material || '')}${m.mass_g ? ' • ' + m.mass_g + 'g' : ''}</td></tr>`;
    }).join('');
  }
  const pill = document.getElementById('create-safety-pill');
  if (pill) pill.innerText = data.success ? `✓ Verified Safe (${(asm.parts || []).length} pieces, 0 overlaps)` : '⚠ Blocked by Safety Check';

  // Friendly telemetry card for Civil & Aero
  const tbox = document.getElementById('create-telemetry-box');
  if (tbox) {
    if (data.aero_physics) {
      const a = data.aero_physics;
      tbox.style.display = 'block';
      tbox.innerHTML = `<strong>✈️ Flight Performance Check:</strong> Lift/Drag: <strong>${a.lift_to_drag ?? '-'}</strong> • Stall Speed: <strong>${a.stall_speed_ms ?? '-'} m/s</strong> • Lift: <strong>${a.lift_n ?? '-'} N</strong> • Stability: <strong>${a.statically_stable ? 'Stable ✓' : 'Check Tail'}</strong>`;
    } else if (data.civil_plan) {
      const c = data.civil_plan;
      tbox.style.display = 'block';
      tbox.innerHTML = `<strong>🏢 Floorplan Summary (${c.stacked ? '3D Stacked' : 'Side-by-Side Flat'}):</strong> ${c.floors} floor(s) • ${c.total_built_up_area_sqft} sq.ft. • Est. Concrete: ${c.estimated_concrete_m3} m³ • Est. Steel: ${c.estimated_steel_tons} tons`;
    } else {
      tbox.style.display = 'none';
    }
  }
}

async function runPromptBuild() {
  const prompt = (document.getElementById('prompt-input').value || '').trim();
  if (!prompt) return;
  const btn = document.getElementById('btn-build-prompt');
  btn.disabled = true; btn.innerText = '⏳ Creating 3D Model...';
  setStatus('create-status-box', 'Designing shapes, checking that parts fit safely, and streaming to Fusion 360...', 'warn');
  try {
    const res = await fetch('/api/prompt-to-cad', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        domain: domainMode,
        stacked: domainMode === 'civil' ? civilStacked : null,
        export_files: true,
        include_preview_mesh: true,
        send_socket: autoSendEnabled(),
      }),
    });
    const d = await res.json();
    if (d.domain === 'civil') {
      lastCivilPrompt = prompt;
      civilStacked = !!d.stacked;
      document.getElementById('btn-create-civil-flip').style.display = 'inline-flex';
      document.getElementById('btn-create-civil-flip').innerText = civilStacked ? '🏢 Showing Stacked 3D (Click for Flat)' : '📐 Showing Flat Side-by-Side (Click to Stack)';
    }
    applyBuiltPayload(d);
    if (d.success) {
      setStatus('create-status-box', `✅ Created <strong>${esc(d.assembly?.title || prompt)}</strong> — ${fusionStatusPhrase(d.socket_status)}`, 'good');
    } else {
      setStatus('create-status-box', `🚫 Stopped by Safety Check: ${esc((d.ocp_validation?.errors || ['Invalid dimensions']).join(' '))}`, 'bad');
    }
    checkStatus();
  } catch (err) {
    setStatus('create-status-box', 'Error creating model: ' + esc(err), 'bad');
  } finally {
    btn.disabled = false; btn.innerText = '🚀 Create 3D Model';
  }
}

async function runSafeAutoFix() {
  const prompt = (document.getElementById('prompt-input').value || '').trim() || 'Create a flange with 85mm center bore inside 80mm flange od and 6 bolts';
  const btn = document.getElementById('btn-self-heal');
  btn.disabled = true; btn.innerText = '⏳ Checking & Fixing...';
  setStatus('create-status-box', 'Checking dimensions for safety errors and automatically repairing impossible sizes...', 'warn');
  try {
    const res = await fetch('/api/pipeline/autoloop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, run_fea: true, auto_lightweight: false, run_cam: false, run_vlm: false, send_socket: autoSendEnabled() }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    const steps = (d.iteration_log || []).map(x => `${x.stage} (${x.valid ? 'OK' : 'Fixed'})`).join(' → ');
    setStatus('create-status-box', d.success ? `🛡️ Auto-Fix Succeeded! Steps: ${esc(steps)}` : 'Could not auto-repair prompt.', d.success ? 'good' : 'bad');
    checkStatus();
  } catch (err) {
    setStatus('create-status-box', 'Auto-Fix Error: ' + esc(err), 'bad');
  } finally {
    btn.disabled = false; btn.innerText = '🛡️ Safety Check & Auto-Fix';
  }
}

async function flipCivilLayout() {
  civilStacked = !civilStacked;
  setStatus('create-status-box', civilStacked ? 'Stacking floors vertically...' : 'Laying floors side-by-side...', 'warn');
  try {
    const res = await fetch('/api/civil/build', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: lastCivilPrompt, stacked: civilStacked, export_ifc: true, export_files: true, include_preview_mesh: true, send_socket: autoSendEnabled() }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    const btn = document.getElementById('btn-create-civil-flip');
    if (btn) btn.innerText = civilStacked ? '🏢 Showing Stacked 3D (Click for Flat)' : '📐 Showing Flat Side-by-Side (Click to Stack)';
    setStatus('create-status-box', `✅ Updated layout to <strong>${civilStacked ? '3D Stacked House' : 'Flat Side-by-Side Floorplans'}</strong> — ${fusionStatusPhrase(d.socket_status)}`, 'good');
    checkStatus();
  } catch (err) {
    setStatus('create-status-box', 'Layout toggle error: ' + esc(err), 'bad');
  }
}

/* ================================================================
   PAGE: READY-MADE KITS
   ================================================================ */
async function loadKitsCatalog() {
  try {
    const res = await fetch('/api/assembly/catalog?include_extended=true');
    const data = await res.json();
    catalogItems = data.assemblies || [];
    const depts = ['All', ...(data.departments || [])];
    const pills = document.getElementById('kit-dept-pills');
    if (pills) {
      pills.innerHTML = depts.map(d =>
        `<button type="button" class="pill ${d === currentDept ? 'active' : ''}" onclick="filterKitDept('${d}', this)">${esc(DEPT_LABELS[d] || d)}</button>`
      ).join('');
    }
    populateKitSelects();
    document.getElementById('kit-status-chip').innerText = `${catalogItems.length} Kits Ready`;
    const hk = document.getElementById('home-kpi-kits');
    if (hk) hk.innerText = catalogItems.length;
  } catch (e) {
    console.error(e);
  }
}

function filterKitDept(dept, btn) {
  currentDept = dept;
  document.querySelectorAll('#kit-dept-pills .pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  populateKitSelects();
}

function populateKitSelects() {
  const filtered = currentDept === 'All' ? catalogItems : catalogItems.filter(a => a.department === currentDept);
  const sel = document.getElementById('kit-select');
  if (sel) {
    sel.innerHTML = filtered.map(a => `<option value="${a.assembly_id}">[${DEPT_LABELS[a.department] || a.department}] ${esc(a.title)} (${a.part_count} parts)</option>`).join('');
    onSelectKit(false);
  }
  const fsel = document.getElementById('fw-kit-select');
  if (fsel && !fsel.options.length) {
    fsel.innerHTML = catalogItems.map(a => `<option value="${a.assembly_id}">${esc(a.title)}</option>`).join('');
    widgetSelectKit();
  }
}

function onSelectKit(autoBuild = true) {
  const id = document.getElementById('kit-select').value;
  const meta = catalogItems.find(a => a.assembly_id === id);
  if (!meta) return;
  document.getElementById('kit-desc').innerText = meta.description || '';
  kitDrivers = { ...(meta.master_drivers || {}) };
  kitOverrides = {};
  kitVisibility = {};
  const box = document.getElementById('kit-sliders');
  box.innerHTML = (meta.driver_schema || []).map(f => {
    const val = kitDrivers[f.key] ?? f.default;
    return `<div class="slider-card">
      <div class="slider-top"><span>${esc(f.label)}</span><strong id="kdrv-${f.key}">${val} ${esc(f.unit)}</strong></div>
      <input type="range" min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"
        oninput="kitDrivers['${f.key}']=parseFloat(this.value);document.getElementById('kdrv-${f.key}').innerText=this.value+' ${esc(f.unit)}';"
        onchange="buildSelectedKit(true)" />
    </div>`;
  }).join('');
  if (autoBuild) buildSelectedKit(true);
}

async function buildSelectedKit(exportFiles = true) {
  const id = document.getElementById('kit-select').value;
  if (!id) return;
  const explodeF = (parseFloat(document.getElementById('kit-explode-range').value) || 0) / 100.0;
  const driveAng = parseFloat(document.getElementById('kit-angle-range').value) || 0;
  const btn = document.getElementById('btn-kit-build');
  btn.disabled = true; btn.innerText = '⏳ Building...';
  setStatus('kit-report-box', 'Building 3D pieces and checking clearance...', 'warn');
  try {
    const res = await fetch('/api/assembly/build', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        assembly_id: id,
        drivers: kitDrivers,
        part_overrides: kitOverrides,
        visibility: kitVisibility,
        explode_factor: explodeF,
        drive_angle_deg: driveAng,
        export_files: exportFiles,
        include_preview_mesh: true,
        send_socket: autoSendEnabled(),
      }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    const ocp = d.ocp_validation || {};
    const drawer = document.getElementById('kit-parts-list');
    if (drawer && d.assembly) {
      const mMap = {};
      (ocp.parts || []).forEach(pm => { mMap[pm.part_id] = pm; });
      drawer.innerHTML = (d.assembly.parts || []).map(pt => {
        const chk = pt.visible !== false ? 'checked' : '';
        const pm = mMap[pt.part_id] || {};
        return `<div style="display:flex;justify-content:space-between;align-items:center;background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:6px 10px;font-size:12.5px;">
          <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
            <input type="checkbox" ${chk} onchange="kitVisibility['${pt.part_id}']=this.checked;buildSelectedKit(true);" />
            <strong>${esc(pt.name)}</strong>
          </label>
          <span style="color:var(--good);font-family:var(--font-mono);font-size:11.5px;">${pm.mass_g !== undefined ? pm.mass_g + ' g' : 'Hidden'}</span>
        </div>`;
      }).join('');
    }
    setStatus('kit-report-box', d.success ? `✅ Ready: <strong>${esc(d.assembly?.title)}</strong> (${ocp.total_mass_g} g, 0 overlaps) — ${fusionStatusPhrase(d.socket_status)}` : `🚫 ${(ocp.errors || ['Blocked']).join(' | ')}`, d.success ? 'good' : 'bad');
    checkStatus();
  } catch (err) {
    setStatus('kit-report-box', 'Build error: ' + esc(err), 'bad');
  } finally {
    btn.disabled = false; btn.innerText = '⚙️ Build & Send to Fusion';
  }
}

function onKitAngleMove(val) {
  document.getElementById('kit-angle-val').innerText = val + '°';
  const id = document.getElementById('kit-select').value;
  if (['planetary_gear_train', 'piston_crank_slider'].includes(id)) {
    buildSelectedKit(false);
  } else {
    fetch('/api/assembly/drive', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ assembly_id: id, drivers: kitDrivers, drive_angle_deg: parseFloat(val) || 0, send_socket: autoSendEnabled() }),
    }).catch(() => {});
  }
}

function toggleKitAnimate() {
  const btn = document.getElementById('btn-kit-animate');
  if (kitAnimTimer) {
    clearInterval(kitAnimTimer); kitAnimTimer = null;
    btn.innerText = '▶ Animate Moving Parts';
    return;
  }
  btn.innerText = '⏹ Stop Motion';
  kitAnimTimer = setInterval(() => {
    const s = document.getElementById('kit-angle-range');
    const next = (parseFloat(s.value || 0) + 15) % 360;
    s.value = next;
    onKitAngleMove(next);
  }, 450);
}

/* ================================================================
   PAGE: HOUSES & ROOM PLANNER
   ================================================================ */
function toggleBuildingStacked() {
  buildCivilHouse(!civilStacked);
}

async function buildCivilHouse(stackedFlag) {
  civilStacked = !!stackedFlag;
  const sqft = parseFloat(document.getElementById('bldg-sqft').value) || 1800;
  const floors = parseInt(document.getElementById('bldg-floors').value) || 2;
  const beds = parseInt(document.getElementById('bldg-beds').value) || 3;
  const baths = parseInt(document.getElementById('bldg-baths').value) || 2;
  const balcony = document.getElementById('bldg-balcony').checked;

  document.getElementById('btn-bldg-mode').innerText = civilStacked ? 'Layout: 3D Stacked House (+Roof)' : 'Layout: Side-by-Side Floorplans (Flat)';
  setStatus('bldg-status', 'Designing room walls, doors, windows, and sending to Fusion 360...', 'warn');
  try {
    const res = await fetch('/api/civil/build', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        built_up_sqft: sqft, floors, bedrooms: beds, washrooms: baths, balcony,
        stacked: civilStacked, export_ifc: true, export_files: true, include_preview_mesh: true, send_socket: autoSendEnabled(),
      }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    const plan = d.civil_plan || {};
    document.getElementById('bldg-estimate').innerText = `Footprint: ${plan.width_m || '-'}m × ${plan.depth_m || '-'}m | Concrete: ${plan.estimated_concrete_m3 || '-'} m³ | Steel: ${plan.estimated_steel_tons || '-'} tons`;
    document.getElementById('bldg-rooms-table').innerHTML = (plan.room_schedule || []).map(r =>
      `<tr><td>Floor ${r.floor || 1}</td><td>${esc(r.room)}</td><td>${r.area_m2} m²</td></tr>`
    ).join('');
    if (d.bim && d.bim.ifc_path) {
      lastIfcPath = d.bim.ifc_path;
      document.getElementById('btn-bldg-ifc').style.display = 'inline-flex';
    }
    setStatus('bldg-status', `✅ Built ${floors}-Floor ${sqft} sq.ft. layout (${civilStacked ? '3D Stacked' : 'Side-by-Side Flat'}) — ${fusionStatusPhrase(d.socket_status)}`, 'good');
    checkStatus();
  } catch (err) {
    setStatus('bldg-status', 'Building error: ' + esc(err), 'bad');
  }
}

function downloadLastBuilding() {
  if (lastIfcPath) window.location.href = downloadUrl(lastIfcPath);
}

/* ================================================================
   PAGE: MODIFY & CUSTOM
   ================================================================ */
async function loadMacroCatalog() {
  try {
    const res = await fetch('/api/macro/catalog');
    const data = await res.json();
    macroCatalog = data.macros || [];
    const sel = document.getElementById('macro-select');
    if (sel) {
      sel.innerHTML = macroCatalog.map(m => `<option value="${m.macro_id}">${esc(m.title)}</option>`).join('');
      onSelectMacro();
    }
  } catch (_) {}
}

function onSelectMacro() {
  const id = document.getElementById('macro-select').value;
  const meta = macroCatalog.find(m => m.macro_id === id);
  if (!meta) return;
  const box = document.getElementById('macro-sliders');
  box.innerHTML = (meta.driver_schema || []).slice(0, 4).map(f =>
    `<div class="slider-card"><div class="slider-top"><span>${esc(f.label)}</span><strong>${f.default} ${esc(f.unit || '')}</strong></div></div>`
  ).join('');
}

async function buildSelectedMacro() {
  const id = document.getElementById('macro-select').value;
  setStatus('modify-status', 'Rebuilding model preset...', 'warn');
  try {
    const res = await fetch('/api/macro/build', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ macro_id: id, export_files: true, include_preview_mesh: true, send_socket: autoSendEnabled() }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    setStatus('modify-status', d.success ? `✅ Built ${esc(d.assembly?.title)} — ${fusionStatusPhrase(d.socket_status)}` : 'Build blocked.', d.success ? 'good' : 'bad');
  } catch (err) { setStatus('modify-status', 'Error: ' + esc(err), 'bad'); }
}

async function runMacroMorph() {
  const id = document.getElementById('macro-select').value;
  const prompt = document.getElementById('macro-chat-input').value;
  setStatus('modify-status', 'Applying your requested edits...', 'warn');
  try {
    const res = await fetch('/api/macro/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, current_macro_id: id, use_llm: false, export_files: true, include_preview_mesh: true, send_socket: autoSendEnabled() }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    setStatus('modify-status', d.success ? `✅ Updated ${esc(d.assembly?.title)} — ${fusionStatusPhrase(d.socket_status)}` : 'Update blocked.', d.success ? 'good' : 'bad');
  } catch (err) { setStatus('modify-status', 'Error: ' + esc(err), 'bad'); }
}

function quickCustom(txt) {
  document.getElementById('custom-obj-input').value = txt;
  runCustomComposer();
}

async function runCustomComposer() {
  const prompt = document.getElementById('custom-obj-input').value;
  setStatus('modify-status', 'Creating custom 3D shape...', 'warn');
  try {
    const res = await fetch('/api/macro/arbitrary', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, use_llm: false, export_files: true, include_preview_mesh: true, send_socket: autoSendEnabled() }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    setStatus('modify-status', d.success ? `✅ Built custom <strong>${esc(d.assembly?.title)}</strong> — ${fusionStatusPhrase(d.socket_status)}` : 'Blocked.', d.success ? 'good' : 'bad');
  } catch (err) { setStatus('modify-status', 'Error: ' + esc(err), 'bad'); }
}

/* ================================================================
   PAGE: STRENGTH & HEAT TEST
   ================================================================ */
async function checkStudioStatus() {
  try {
    const r = await fetch('/api/studio/status');
    const s = await r.json();
    const el = document.getElementById('test-engine-chip');
    if (el) el.innerText = `Mesh Engine: ${s.gmsh_available ? 'Ready ✓' : 'Check Setup'}`;
  } catch (_) {}
}

async function runStrengthOrHeat(mode) {
  const kitId = document.getElementById('test-kit-select').value;
  const partIdx = parseInt(document.getElementById('test-part-idx').value) || 0;
  const loadCase = document.getElementById('test-load-case').value;
  const forceN = parseFloat(document.getElementById('test-force-val').value) || 1200;
  setStatus('test-status-box', `Running ${mode === 'thermal' ? 'heat flow' : 'structural strength'} test and coloring Fusion 360...`, 'warn');
  try {
    const res = await fetch('/api/fea/analyze', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        assembly_id: kitId, part_index: partIdx, mode, load_case: loadCase,
        force_n: forceN, heat_watts: forceN / 10, send_socket: autoSendEnabled(),
      }),
    });
    const d = await res.json();
    const f = d.fea || {};
    if (f.preview_heatmap_mesh) {
      currentMeshes = [f.preview_heatmap_mesh];
      drawAllCanvases();
    }
    if (mode === 'thermal') {
      setStatus('test-status-box', `🌡️ Highest Temp: <strong>${f.max_temp_c ?? '-'} °C</strong> | Lowest: ${f.min_temp_c ?? '-'} °C — ${fusionStatusPhrase(d.socket_status)}`, 'good');
    } else {
      setStatus('test-status-box', `🔥 Safety Margin: <strong>${f.safety_factor ?? '-'}×</strong> | Peak Stress: ${f.max_von_mises_mpa ?? '-'} MPa (${f.fos_passed ? 'PASS ✓' : 'Overloaded'}) — ${fusionStatusPhrase(d.socket_status)}`, f.fos_passed ? 'good' : 'warn');
    }
  } catch (err) { setStatus('test-status-box', 'Test Error: ' + esc(err), 'bad'); }
}

async function runMakeLighter() {
  const kitId = document.getElementById('test-kit-select').value;
  const partIdx = parseInt(document.getElementById('test-part-idx').value) || 1;
  const loadCase = document.getElementById('test-load-case').value;
  const forceN = parseFloat(document.getElementById('test-force-val').value) || 800;
  setStatus('test-status-box', 'Finding low-stress zones and carving lightweight cutouts...', 'warn');
  try {
    const res = await fetch('/api/fea/lightweight', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ assembly_id: kitId, part_index: partIdx, load_case: loadCase, force_n: forceN, target_reduction_pct: 25, send_socket: autoSendEnabled() }),
    });
    const d = await res.json();
    const lw = d.lightweight || {};
    if (lw.preview_mesh) {
      currentMeshes = lw.preview_mesh;
      drawAllCanvases();
    }
    setStatus('test-status-box', d.success ? `🪶 Cut Weight by <strong>${lw.mass_reduction_pct}%</strong> safely (Safety Margin: ${lw.post_fos}×) — ${fusionStatusPhrase(d.socket_status)}` : 'Could not lighten selected piece cleanly.', d.success ? 'good' : 'warn');
  } catch (err) { setStatus('test-status-box', 'Weight reduction error: ' + esc(err), 'bad'); }
}

async function runStudioPhoto() {
  const kitId = document.getElementById('test-kit-select').value;
  setStatus('test-status-box', 'Rendering 360° turntable images...', 'warn');
  try {
    const res = await fetch('/api/studio/turntable', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ assembly_id: kitId }),
    });
    const d = await res.json();
    if (d.turntable_gif_data_uri) {
      document.getElementById('test-gif-img').src = d.turntable_gif_data_uri;
      document.getElementById('test-gif-img').style.display = 'block';
      document.getElementById('test-gif-empty').style.display = 'none';
    }
    setStatus('test-status-box', `🎬 360° Photo GIF Ready (${d.frames_rendered} angles)!`, 'good');
  } catch (err) { setStatus('test-status-box', 'Studio render error: ' + esc(err), 'bad'); }
}

/* ================================================================
   PAGE: DOWNLOADS & CUTTING
   ================================================================ */
async function buildDownloadPack() {
  const btn = document.getElementById('btn-export-pack');
  btn.disabled = true; btn.innerText = '⏳ Packaging Files...';
  setStatus('export-status-box', 'Generating 3D CAD, 3D printer files, cutting paths, and printable blueprint...', 'warn');
  try {
    const res = await fetch('/api/cam/bundle', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        assembly_id: lastCaeTarget.assembly_id || 'flanged_shaft_coupling',
        title: lastCaeTarget.title || 'SynthaCAD Part',
        step_path: lastCaeTarget.step_path,
        stl_path: lastCaeTarget.stl_path,
        material: lastCaeTarget.material,
        send_socket: autoSendEnabled(),
      }),
    });
    const d = await res.json();
    lastPackResult = d;
    const linksBox = document.getElementById('export-links');
    const buttons = [];
    if (d.bundle_zip_path) buttons.push(`<a class="btn btn-primary btn-sm" href="${downloadUrl(d.bundle_zip_path)}">⬇️ Complete Pack (.ZIP)</a>`);
    if (d.blueprint && d.blueprint.blueprint_pdf_path) buttons.push(`<a class="btn btn-sm" href="${downloadUrl(d.blueprint.blueprint_pdf_path)}">📄 2D Drawing (.PDF)</a>`);
    if (d.threemf_path) buttons.push(`<a class="btn btn-sm" href="${downloadUrl(d.threemf_path)}">🖨️ 3D Print Mesh (.3MF)</a>`);
    if (d.cam && d.cam.fdm_gcode_path) buttons.push(`<a class="btn btn-sm" href="${downloadUrl(d.cam.fdm_gcode_path)}">🧵 3D Printer Paths (.GCODE)</a>`);
    if (d.cam && d.cam.cnc_nc_path) buttons.push(`<a class="btn btn-sm" href="${downloadUrl(d.cam.cnc_nc_path)}">🛠️ Machine Cutting (.NC)</a>`);
    linksBox.innerHTML = buttons.join('');
    setStatus('export-status-box', `✅ Export Pack Created! ${fusionStatusPhrase(d.socket_status)}`, 'good');
  } catch (err) {
    setStatus('export-status-box', 'Export error: ' + esc(err), 'bad');
  } finally {
    btn.disabled = false; btn.innerText = '📦 Create & Download Full Pack';
  }
}

async function runQualityAudit() {
  const btn = document.getElementById('btn-run-audit');
  btn.disabled = true; btn.innerText = '⏳ Running 214 Checks (~70s)...';
  setStatus('audit-status-box', 'Testing 214 designs across every shape builder...', 'warn');
  try {
    const res = await fetch('/api/benchmark/run', { method: 'POST' });
    const d = await res.json();
    const m = d.empirical_metrics || {};
    setStatus('audit-status-box', `📊 Passed: <strong>${m.topological_validity_rate_tvr_pct}%</strong> valid | Zero overlaps: <strong>${m.zero_clash_rate_pct}%</strong> | Mistakes blocked: <strong>${m.crash_shield_interception_rate_pct}%</strong>`, 'good');
  } catch (err) {
    setStatus('audit-status-box', 'Audit error: ' + esc(err), 'bad');
  } finally {
    btn.disabled = false; btn.innerText = '📊 Run 214-Part Quality Audit';
  }
}

/* ================================================================
   FUSION VIEWPORT ACTIONS + COMPACT FUSION WIDGET (?ui=fusion)
   ================================================================ */
async function runFusionAction(action, params = {}) {
  setStatus('fusion-action-box', `Running effect inside Fusion 360...`, 'warn');
  setStatus('fw-effect-status', `Running ${action}...`, 'warn');
  try {
    const res = await fetch('/api/fusion/action', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, params }),
    });
    const d = await res.json();
    const s = d.socket_status || {};
    if (s.success) {
      setStatus('fusion-action-box', `✅ Done in Fusion 360: ${esc((s.fusion_reply && s.fusion_reply.status) || action)}`, 'good');
      setStatus('fw-effect-status', `✅ Applied in Fusion 360!`, 'good');
    } else {
      setStatus('fusion-action-box', 'Fusion 360 is not open yet. Click Open Fusion 360 above.', 'warn');
      setStatus('fw-effect-status', 'Waiting for Fusion 360 bridge.', 'warn');
    }
  } catch (err) {
    setStatus('fusion-action-box', 'Action error: ' + esc(err), 'bad');
  }
}

function widgetQuick(txt) {
  document.getElementById('fw-prompt').value = txt;
  widgetBuildPrompt();
}

async function widgetBuildPrompt() {
  const prompt = (document.getElementById('fw-prompt').value || '').trim();
  if (!prompt) return;
  const btn = document.getElementById('fw-btn-build');
  btn.disabled = true; btn.innerText = '⏳ Creating...';
  setStatus('fw-type-status', 'Building 3D model and streaming to Fusion...', 'warn');
  try {
    const res = await fetch('/api/prompt-to-cad', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, domain: 'auto', export_files: true, include_preview_mesh: false, send_socket: true }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    setStatus('fw-type-status', d.success ? `✅ Created <strong>${esc(d.assembly?.title || prompt)}</strong> in Fusion!` : '🚫 Safety check blocked invalid sizes.', d.success ? 'good' : 'bad');
    checkStatus();
  } catch (err) { setStatus('fw-type-status', 'Error: ' + esc(err), 'bad'); }
  finally { btn.disabled = false; btn.innerText = 'Create in Fusion'; }
}

async function widgetAutoFix() {
  const prompt = (document.getElementById('fw-prompt').value || '').trim() || 'Create a flange with 85mm center bore inside 80mm flange od and 6 bolts';
  setStatus('fw-type-status', 'Checking & fixing impossible dimensions...', 'warn');
  try {
    const res = await fetch('/api/pipeline/autoloop', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, run_fea: false, auto_lightweight: false, run_cam: false, run_vlm: false, send_socket: true }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    setStatus('fw-type-status', d.success ? '🛡️ Fixed and built safely inside Fusion!' : 'Could not auto-fix.', d.success ? 'good' : 'bad');
  } catch (err) { setStatus('fw-type-status', 'Error: ' + esc(err), 'bad'); }
}

function widgetSelectKit() {
  const id = document.getElementById('fw-kit-select').value;
  const meta = catalogItems.find(a => a.assembly_id === id);
  if (!meta) return;
  widgetKitDrivers = { ...(meta.master_drivers || {}) };
  document.getElementById('fw-btn-civil-flip').style.display = id === 'civil_floorplan' ? 'inline-flex' : 'none';
  document.getElementById('fw-kit-sliders').innerHTML = (meta.driver_schema || []).slice(0, 3).map(f => {
    const val = widgetKitDrivers[f.key] ?? f.default;
    return `<div class="slider-card">
      <div class="slider-top"><span>${esc(f.label)}</span><strong id="fwdrv-${f.key}">${val} ${esc(f.unit)}</strong></div>
      <input type="range" min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"
        oninput="widgetKitDrivers['${f.key}']=parseFloat(this.value);document.getElementById('fwdrv-${f.key}').innerText=this.value+' ${esc(f.unit)}';" />
    </div>`;
  }).join('');
}

async function widgetBuildKit() {
  const id = document.getElementById('fw-kit-select').value;
  const btn = document.getElementById('fw-btn-kit-build');
  btn.disabled = true; btn.innerText = '⏳ Building...';
  setStatus('fw-kit-status', 'Building kit in Fusion 360...', 'warn');
  try {
    const res = await fetch('/api/assembly/build', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ assembly_id: id, drivers: widgetKitDrivers, export_files: true, include_preview_mesh: false, send_socket: true }),
    });
    const d = await res.json();
    applyBuiltPayload(d);
    setStatus('fw-kit-status', d.success ? `✅ Built ${esc(d.assembly?.title)} in Fusion!` : 'Build blocked.', d.success ? 'good' : 'bad');
  } catch (err) { setStatus('fw-kit-status', 'Error: ' + esc(err), 'bad'); }
  finally { btn.disabled = false; btn.innerText = 'Build Kit in Fusion'; }
}

async function widgetEffect(kind) {
  setStatus('fw-effect-status', 'Applying effect in Fusion 360...', 'warn');
  try {
    let url = '/api/fea/analyze', body = { assembly_id: lastCaeTarget.assembly_id || 'flanged_shaft_coupling', part_index: 1, mode: 'structural', force_n: 1200, send_socket: true };
    if (kind === 'fea_heat') { url = '/api/fea/analyze'; body = { assembly_id: lastCaeTarget.assembly_id || 'skived_cpu_heatsink', part_index: 0, mode: 'thermal', heat_watts: 85, send_socket: true }; }
    else if (kind === 'lighter') { url = '/api/fea/lightweight'; body = { assembly_id: lastCaeTarget.assembly_id || 'flanged_shaft_coupling', part_index: 1, target_reduction_pct: 25, send_socket: true }; }
    else if (kind === 'cam') { url = '/api/cam/bundle'; body = { assembly_id: lastCaeTarget.assembly_id || 'flanged_shaft_coupling', send_socket: true }; }
    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const d = await res.json();
    setStatus('fw-effect-status', d.success ? '✅ Updated Fusion 360 viewport!' : 'Could not apply effect.', d.success ? 'good' : 'warn');
  } catch (err) { setStatus('fw-effect-status', 'Error: ' + esc(err), 'bad'); }
}

/* ================================================================
   BOOTSTRAP
   ================================================================ */
window.addEventListener('DOMContentLoaded', () => {
  const params = new URLSearchParams(window.location.search);
  if (params.get('ui') === 'fusion') {
    document.body.classList.add('fusion-sidebar');
  } else if (location.hash && document.getElementById('page-' + location.hash.slice(1))) {
    navigate(location.hash.slice(1));
  }
  loadKitsCatalog();
  loadMacroCatalog();
  checkStudioStatus();
  checkStatus();
  setInterval(checkStatus, 6000);
  drawAllCanvases();
});
