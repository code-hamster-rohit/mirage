// Mirage single-page app (vanilla JS, no external dependencies).
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const state = { config: null, clips: [], carts: [], preset: "quality", dirty: new Set(), charts: [] };

// Original reading passages of about 8-10 s each: one recording becomes one prompt, and F5-TTS clones best from
// prompts of 6-10 s (2-3 s clips gave a third of the multi-clip gain in the VCTK study). Mixed statements, questions
// and exclamations give the voice model your expressive range.
const PROMPTS = [
  "The old wooden bridge creaked as we crossed it at dawn. Below us the river was quiet and silver, and a bird began to sing.",
  "Could you tell me the way to the railway station? My train leaves at half past six, and I really don't want to miss it.",
  "We finally did it! After months of practice our team won the championship, and the whole town came out to celebrate.",
  "Honestly, the best part of any trip is the quiet morning before everyone wakes up, when the coffee is hot and the roads are empty.",
  "Please water the plants, feed the cat and lock the back door before you leave. I should be home around nine on Sunday.",
  "The new exhibit shows how ancient sailors used the stars to find their way across thousands of miles of open ocean.",
  "Wait, the concert was cancelled? I bought these tickets three months ago! Well, I suppose we'll find something else to do.",
  "A good cup of tea needs fresh water, a warm pot and a little patience. Let it steep for four minutes, then add some milk.",
  "When the power went out, the whole street gathered outside with candles, sharing stories and snacks until the lights came back.",
  "Do you remember the summer at the lake? We swam every afternoon, read on the jetty and watched the sunset turn the water orange.",
  "The recipe is simple: two cups of flour, one egg, a pinch of salt and enough milk for a smooth batter. Whisk it and let it rest.",
  "I'm so sorry I'm late! The traffic was terrible, my phone died, and then I realised I'd left my keys on the kitchen table.",
];

// ------------------------------------------------------------------ helpers
async function api(path, opts = {}, retried = false) {
  const res = await fetch(path, opts);
  if (res.status === 401 && !retried) { // server started with an API token: ask once, keep it in a same-site cookie
    const t = prompt("This Mirage server requires an access token:");
    if (t) { document.cookie = `mirage_token=${encodeURIComponent(t)}; path=/; SameSite=Strict`; return api(path, opts, true); }
  }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || j); } catch {}
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function pollJob(id, onProgress) {
  for (;;) {
    const j = await api(`/api/jobs/${id}`);
    if (onProgress) onProgress(j);
    if (j.status === "done") return j.result;
    if (j.status === "error") throw new Error(j.error || "The job failed");
    await sleep(450);
  }
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function toast(msg, ms = 2600) { const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.add("hidden"), ms); }
function fmt(v, d = 2) { return v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d); }
function rel(ts) {
  if (!ts) return "never";
  const d = ts * 1000 - Date.now(), a = Math.abs(d), m = 60e3, h = 60 * m;
  const s = a < h ? `${Math.round(a / m)} min` : a < 48 * h ? `${Math.round(a / h)} h` : `${Math.round(a / (24 * h))} d`;
  return d >= 0 ? `in ${s}` : `${s} ago`;
}
function setProgress(box, job) {
  box.classList.remove("hidden");
  $(".bar div", box).style.width = `${Math.round((job?.progress || 0) * 100)}%`;
  $(".stage", box).textContent = job?.stage || "Working…";
}
function showError(el, err) { el.textContent = err ? (err.message || String(err)) : ""; el.classList.toggle("hidden", !err); }

// ------------------------------------------------------------------ theme & tabs
(function initTheme() {
  const saved = localStorage.getItem("mirage-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme").onclick = () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("mirage-theme", document.documentElement.dataset.theme);
    redrawCharts();
  };
})();
function showTab(name) {
  $$(".tab").forEach((t) => { const on = t.dataset.tab === name; t.classList.toggle("active", on); t.setAttribute("aria-selected", on); });
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "voices") loadVoices();
  if (name === "speak") refreshVoiceSelect();
  redrawCharts();
}
$$(".tab").forEach((t) => (t.onclick = () => showTab(t.dataset.tab)));

// ------------------------------------------------------------------ status & config
async function pollHealth() {
  const pill = $("#status");
  for (;;) {
    try {
      const h = await api("/api/health");
      const ready = h.loaded.f5_tts && h.loaded.vocos;
      const dev = h.gpu ? `${h.gpu.replace("NVIDIA GeForce ", "")}` : h.device;
      pill.textContent = ready ? `Ready · ${dev}` : `Loading models · ${dev}`;
      pill.className = `pill ${ready ? "pill-good" : "pill-warn"}`;
      $("#version").textContent = `v${h.version}`;
      if (ready) return;
    } catch { pill.textContent = "Server unreachable"; pill.className = "pill pill-bad"; }
    await sleep(2000);
  }
}
async function loadConfig() {
  state.config = await api("/api/config");
  $("#consent-text").textContent = state.config.consent.statement;
  if (state.config.consent.spoken_required) { $("#spoken-flag").textContent = "required"; $("#spoken-flag").className = "badge badge-warn"; }
  updateSpokenText();
  setPreset(state.config.default_preset || state.preset);
  initAdvanced();
}

// ------------------------------------------------------------------ audio utils
let audioCtx;
function ctx() { return (audioCtx ||= new (window.AudioContext || window.webkitAudioContext)()); }
async function decodeMono(arrayBuffer) {
  const buf = await ctx().decodeAudioData(arrayBuffer.slice(0));
  const n = buf.length, out = new Float32Array(n);
  for (let c = 0; c < buf.numberOfChannels; c++) { const ch = buf.getChannelData(c); for (let i = 0; i < n; i++) out[i] += ch[i] / buf.numberOfChannels; }
  return { data: out, sampleRate: buf.sampleRate };
}
function encodeWav(data, sr) {
  const buf = new ArrayBuffer(44 + data.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + data.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, data.length * 2, true);
  for (let i = 0; i < data.length; i++) { const s = Math.max(-1, Math.min(1, data[i])); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
  return new Blob([buf], { type: "audio/wav" });
}
function drawWave(canvas, data) {
  const dpr = devicePixelRatio || 1, w = canvas.clientWidth || 300, h = canvas.clientHeight || 34;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--series-1").trim() || "#257de0";
  const step = Math.max(1, Math.floor(data.length / w));
  for (let x = 0; x < w; x++) {
    let peak = 0; for (let i = x * step; i < Math.min(data.length, (x + 1) * step); i++) peak = Math.max(peak, Math.abs(data[i]));
    const bh = Math.max(1, peak * h * 0.95); g.fillRect(x, (h - bh) / 2, 1, bh);
  }
}

// ------------------------------------------------------------------ clips
function updateBuildButton() {
  const ok = $("#consent-check").checked && state.clips.length > 0;
  $("#build-btn").disabled = !ok;
  $("#clip-count").textContent = `${state.clips.length} / 5 recommended`;
}
$("#consent-check").onchange = updateBuildButton;

async function addClip(blob, name) {
  const clip = { id: crypto.randomUUID(), name, blob, duration: null, data: null, transcript: "" };
  try {
    const { data, sampleRate } = await decodeMono(await blob.arrayBuffer());
    clip.data = data; clip.duration = data.length / sampleRate;
    clip.blob = encodeWav(data, sampleRate); // normalise every format to mono WAV in the browser
    clip.name = name.replace(/\.[^.]+$/, "") + ".wav";
  } catch { /* the server will try to decode it */ }
  clip.url = URL.createObjectURL(clip.blob);
  state.clips.push(clip);
  renderClips(); updateBuildButton();
}
function renderClips() {
  const ul = $("#clip-list"); ul.innerHTML = "";
  for (const c of state.clips) {
    const li = document.createElement("li"); li.className = "clip";
    const warn = c.duration !== null && (c.duration < 2 ? " · too short"
      : c.duration < 5 ? " · short: 6–10 s per clip clones best" : c.duration > 30 ? " · will be split" : "");
    li.innerHTML = `<button class="play" title="Play" aria-label="Play ${esc(c.name)}">▶</button>
      <div><div class="name">${esc(c.name)}</div><canvas></canvas>
      <div class="meta">${c.duration ? c.duration.toFixed(1) + " s" : "length unknown"}${warn || ""}
      · <button class="link small add-tr">${c.transcript ? "edit transcript" : "add transcript (optional)"}</button></div></div>
      <button class="btn btn-sm btn-danger" title="Remove">Remove</button>
      <textarea class="${c.transcript ? "" : "hidden"}" placeholder="Exact words spoken (leave empty to auto-transcribe)">${esc(c.transcript)}</textarea>`;
    const audio = new Audio(c.url);
    $(".play", li).onclick = () => { if (audio.paused) { audio.play(); $(".play", li).textContent = "❚❚"; } else { audio.pause(); $(".play", li).textContent = "▶"; } };
    audio.onended = () => ($(".play", li).textContent = "▶");
    $(".btn-danger", li).onclick = () => { URL.revokeObjectURL(c.url); state.clips = state.clips.filter((x) => x.id !== c.id); renderClips(); updateBuildButton(); };
    $(".add-tr", li).onclick = () => $("textarea", li).classList.toggle("hidden");
    $("textarea", li).oninput = (e) => (c.transcript = e.target.value);
    ul.appendChild(li);
    if (c.data) requestAnimationFrame(() => drawWave($("canvas", li), c.data));
  }
}
function wireDrop(zone, input, onFiles) {
  zone.onclick = (e) => { if (e.target.tagName !== "INPUT") input.click(); };
  zone.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  input.onchange = () => { onFiles([...input.files]); input.value = ""; };
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove("over"); onFiles([...e.dataTransfer.files]); };
}
wireDrop($("#dropzone"), $("#file-input"), async (files) => { for (const f of files) await addClip(f, f.name); }); // keep order
$("#browse").onclick = (e) => { e.stopPropagation(); $("#file-input").click(); };

// recorder (shared by reference clips and the spoken-consent recording)
let activeRec = null;
function makeRecorder({ button, label, time, level, idleText, maxSec, onBlob }) {
  button.onclick = async () => {
    if (activeRec && activeRec.button === button) { activeRec.mr.stop(); return; }
    if (activeRec) { toast("Finish the current recording first"); return; }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); }
    catch { toast("Microphone permission was denied"); return; }
    const mr = new MediaRecorder(stream), chunks = [];
    const an = ctx().createAnalyser(); ctx().createMediaStreamSource(stream).connect(an); an.fftSize = 1024;
    const buf = new Float32Array(an.fftSize), t0 = performance.now();
    activeRec = { mr, button }; button.classList.add("recording"); label.textContent = "Stop";
    const tick = () => {
      if (!activeRec || activeRec.mr !== mr) return;
      an.getFloatTimeDomainData(buf); let s = 0; for (const x of buf) s += x * x;
      level.style.width = `${Math.min(100, Math.sqrt(s / buf.length) * 400)}%`;
      const el = (performance.now() - t0) / 1000; time.textContent = `${el.toFixed(1)} s`;
      if (el > maxSec) mr.stop(); else requestAnimationFrame(tick);
    };
    mr.ondataavailable = (e) => chunks.push(e.data);
    mr.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop()); activeRec = null;
      button.classList.remove("recording"); label.textContent = idleText; level.style.width = "0";
      await onBlob(new Blob(chunks, { type: mr.mimeType }));
    };
    mr.start(); requestAnimationFrame(tick);
  };
}
let promptOrder = [];
function nextPrompt() { // shuffled cycle: no passage repeats until all have been offered
  if (!promptOrder.length) promptOrder = PROMPTS.map((_, i) => i).sort(() => Math.random() - 0.5);
  $("#read-prompt").textContent = PROMPTS[promptOrder.pop()];
}
$("#next-prompt").onclick = nextPrompt; nextPrompt();
makeRecorder({ button: $("#rec-btn"), label: $("#rec-label"), time: $("#rec-time"), level: $("#rec-level"),
  idleText: "Record", maxSec: 20, onBlob: async (blob) => {
    const n = state.clips.filter((c) => c.name.startsWith("recording")).length + 1;
    await addClip(blob, `recording-${n}`); nextPrompt();
  } });

// spoken consent
function updateSpokenText() {
  const tpl = state.config?.consent?.spoken_template || "I, {name}, confirm that this is my own voice and I consent to Mirage creating a synthetic copy of it.";
  $("#spoken-text").textContent = `“${tpl.replace("{name}", $("#voice-label").value.trim() || "your name")}”`;
}
$("#voice-label").addEventListener("input", updateSpokenText);
makeRecorder({ button: $("#consent-rec"), label: $("#consent-rec-label"), time: $("#consent-time"), level: $("#consent-level"),
  idleText: "Re-record consent", maxSec: 20, onBlob: async (blob) => {
    try { const { data, sampleRate } = await decodeMono(await blob.arrayBuffer()); state.consentClip = encodeWav(data, sampleRate);
      $("#consent-status").textContent = `Recorded (${(data.length / sampleRate).toFixed(1)} s) · verified when you build`; }
    catch { state.consentClip = blob; $("#consent-status").textContent = "Recorded"; }
  } });

// ------------------------------------------------------------------ build cartridge
$("#build-btn").onclick = async () => {
  const fd = new FormData();
  state.clips.forEach((c) => fd.append("files", c.blob, c.name));
  fd.append("consent", $("#consent-check").checked ? "true" : "false");
  fd.append("relationship", $("input[name=rel]:checked").value);
  fd.append("label", $("#voice-label").value.trim());
  fd.append("transcripts", JSON.stringify(state.clips.map((c) => c.transcript.trim() || null)));
  if (state.consentClip) fd.append("consent_audio", state.consentClip, "consent.wav");
  const prog = $("#build-progress"); showError($("#build-error"), null); $("#build-btn").disabled = true;
  $("#cartridge-view").innerHTML = "";
  try {
    const { job_id } = await api("/api/cartridges", { method: "POST", body: fd });
    const cart = await pollJob(job_id, (j) => setProgress(prog, j));
    state.clips.forEach((c) => URL.revokeObjectURL(c.url)); state.clips = []; renderClips();
    state.consentClip = null; $("#consent-status").textContent = "Not recorded";
    renderCartridge(cart, $("#cartridge-view"));
    state.preferVoice = cart.id;
    await refreshVoiceSelect(cart.id);
    toast("Voice cartridge ready. Uploaded audio was discarded.");
  } catch (e) { showError($("#build-error"), e); }
  finally { prog.classList.add("hidden"); updateBuildButton(); }
};

function renderCartridge(c, el) {
  const sub = c.subspace, f0 = c.f0;
  const warn = [...(c.frontend.warnings || [])].map((w) => `<li>${esc(w)}</li>`).join("");
  const rej = (c.frontend.rejected || []).map((r) => `<li><b>${esc(r.source)}</b>: ${esc(r.reason)}</li>`).join("");
  const cs = c.consent || {}, sp = cs.spoken;
  const consentBadge = cs.verification === "spoken-verified"
    ? `<span class="badge badge-good" title="Words and voice of the consent recording verified">✓ Consent verified by voice (${fmt(sp.similarity, 2)})</span>`
    : sp ? `<span class="badge badge-bad" title="${esc((sp.reasons || []).join("; "))}">Consent recording not verified</span>`
      : '<span class="badge badge-warn" title="Checkbox attestation only">Consent self-attested</span>';
  el.innerHTML = `<div class="card">
    <div class="row-between"><h2>${esc(c.label)} <span class="badge badge-good">✓ Voice ready</span></h2>
      <span>${consentBadge} <span class="badge badge-good" title="Uploads were processed in memory and released">Raw audio discarded</span></span></div>
    ${sp && !sp.verified ? `<div class="alert alert-warn">Consent recording: ${esc((sp.reasons || []).join("; "))}</div>` : ""}
    <div class="tiles">
      <div class="tile"><div class="label">Anchors</div><div class="value">${c.n_anchors}</div><div class="sub">clips used for conditioning</div></div>
      <div class="tile"><div class="label">Subspace rank r</div><div class="value">${sub.rank}</div><div class="sub">${esc(sub.rank_method)} · ${(sub.energy_captured * 100).toFixed(1)}% energy</div></div>
      <div class="tile"><div class="label">Pitch range</div><div class="value">${Math.round(f0.median_hz)} Hz</div><div class="sub">${Math.round(f0.lo_hz)}–${Math.round(f0.hi_hz)} Hz · σ ${fmt(f0.std_st, 1)} st</div></div>
      <div class="tile"><div class="label">Clip agreement</div><div class="value">${fmt(c.self_similarity, 2)}</div><div class="sub">mean ECAPA cosine between clips</div></div>
      <div class="tile"><div class="label">Cartridge size</div><div class="value">${c.size_kb} KB</div><div class="sub">expires ${rel(c.expires_at)}</div></div>
    </div>
    <table><thead><tr><th>#</th><th>Source</th><th class="num">Length</th><th class="num">SNR</th><th>Weight w<sub>k</sub></th><th class="num">F0</th><th class="num" title="Share of this clip's spectral variation not covered by the other clips">Adds</th><th>Transcript</th></tr></thead>
    <tbody>${c.anchors.map((a, i) => `<tr><td>${i + 1}</td><td>${esc(a.source)}${a.denoised ? ' <span class="badge badge-warn">denoised</span>' : ""}</td>
      <td class="num">${fmt(a.duration_sec, 1)} s</td><td class="num">${fmt(a.snr_db, 0)} dB</td>
      <td><span class="wbar"><div style="width:${Math.round(a.weight * 100)}%"></div></span>${Math.round(a.weight * 100)}%</td>
      <td class="num">${Math.round(a.f0.median_hz)} Hz</td>
      <td class="num">${a.novelty !== undefined && c.n_anchors > 1 ? Math.round(a.novelty * 100) + "%" : "–"}</td>
      <td><div class="transcript-edit"><input value="${esc(a.text)}" data-i="${i}" aria-label="Transcript ${i + 1}"><button class="btn btn-sm" data-save="${i}">Save</button></div>
      ${a.asr_confidence < 0.5 ? '<div class="small muted">Low ASR confidence: please check this transcript.</div>' : ""}</td></tr>`).join("")}</tbody></table>
    ${warn ? `<div class="alert alert-warn"><b>Notes</b><ul>${warn}</ul></div>` : ""}
    ${rej ? `<div class="alert alert-warn"><b>Not used</b><ul>${rej}</ul></div>` : ""}
    <div class="action-row"><button class="btn btn-primary" id="go-speak">Continue to Speak →</button></div></div>`;
  $$("[data-save]", el).forEach((b) => (b.onclick = async () => {
    const i = +b.dataset.save, text = $(`input[data-i="${i}"]`, el).value;
    try { const upd = await api(`/api/cartridges/${c.id}/anchors/${i}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) }); renderCartridge(upd, el); toast("Transcript saved"); }
    catch (e) { toast(e.message); }
  }));
  $("#go-speak", el).onclick = () => { state.preferVoice = c.id; showTab("speak"); };
}

// ------------------------------------------------------------------ speak
async function refreshVoiceSelect(selectId) {
  state.carts = await api("/api/cartridges");
  const sel = $("#voice-select"), prev = selectId || state.preferVoice || sel.value;
  sel.innerHTML = state.carts.length ? state.carts.map((c) => `<option value="${c.id}">${esc(c.label)} · ${c.n_anchors} clip${c.n_anchors > 1 ? "s" : ""}</option>`).join("")
    : '<option value="">No voices yet – create one first</option>';
  if (prev && state.carts.some((c) => c.id === prev)) sel.value = prev;
  updateSpeakButton();
  showPresetTakes();
}
$("#voice-select").addEventListener("change", () => { state.preferVoice = $("#voice-select").value; showPresetTakes(); });
function updateSpeakButton() {
  $("#speak-btn").disabled = !$("#voice-select").value || !$("#text").value.trim();
  const n = $("#text").value.length;
  $("#text-count").textContent = `${n} character${n === 1 ? "" : "s"}`;
  $("#text-est").textContent = n ? `≈ ${Math.max(1, Math.round(n / 14))} s of speech` : "";
}
$("#voice-select").onchange = updateSpeakButton;
$("#text").oninput = updateSpeakButton;
function setPreset(name) {
  state.preset = name;
  $$("#preset button").forEach((x) => x.classList.toggle("on", x.dataset.preset === name));
  showPresetTakes();
}
$$("#preset button").forEach((b) => (b.onclick = () => setPreset(b.dataset.preset)));
// best-of-N takes per chunk: shows the preset's value for the selected voice until the user moves the slider.
// Mirrors the engine: under the full schedule a take budget B allows at most B // anchors takes.
function presetTakes() {
  const p = state.config?.presets?.[state.preset] || {}, d = state.config?.defaults || {};
  let n = p.gate?.candidates ?? d.candidates ?? 1;
  const budget = p.gate?.take_budget ?? d.take_budget, cart =(state.carts || []).find((c) => c.id === $("#voice-select")?.value);
  if (budget && cart && (p.msfs?.anchor_schedule ?? d.anchor_schedule) === "full") n = Math.max(1, Math.min(n, Math.floor(budget / cart.n_anchors)));
  return n;
}
function showPresetTakes() {
  if (!state.config || state.dirty.has("candidates") || !$("#a-takes")) return;
  $("#a-takes").value = presetTakes(); $("#o-takes").textContent = $("#a-takes").value;
}

const ADV = [["a-nfe", "o-nfe", "nfe_steps", (v) => v], ["a-cfg", "o-cfg", "cfg_strength", (v) => (+v).toFixed(1)],
  ["a-speed", "o-speed", "speed", (v) => `${(+v).toFixed(2)}×`], ["a-steer", "o-steer", "steer_strength", (v) => (+v).toFixed(2)],
  ["a-final", "o-final", "steer_final", (v) => (+v).toFixed(2)], ["a-takes", "o-takes", "candidates", (v) => v]];
function initAdvanced() {
  const d = state.config.defaults;
  for (const [id, out, key, f] of ADV) {
    const el = $(`#${id}`); el.value = d[key]; $(`#${out}`).textContent = f(el.value);
    el.oninput = () => { $(`#${out}`).textContent = f(el.value); state.dirty.add(key); };
  }
  showPresetTakes();
  $("#a-mode").value = d.steer_mode; $("#a-mode").onchange = () => state.dirty.add("steer_mode");
  $("#a-sched").value = ""; $("#a-sched").onchange = () => state.dirty.add("anchor_schedule");
  $("#adv-reset").onclick = () => { state.dirty.clear(); initAdvanced(); $("#a-seed").value = ""; };
}
function advancedPayload() {
  const out = {};
  for (const [id, , key] of ADV) if (state.dirty.has(key)) out[key] = +$(`#${id}`).value;
  if (state.dirty.has("steer_mode")) out.steer_mode = $("#a-mode").value;
  if (state.dirty.has("anchor_schedule") && $("#a-sched").value) out.anchor_schedule = $("#a-sched").value;
  return out;
}
$("#speak-btn").onclick = async () => {
  const body = { cartridge_id: $("#voice-select").value, text: $("#text").value, preset: state.preset,
    gate: $("#gate").checked, advanced: advancedPayload(), seed: $("#a-seed").value ? +$("#a-seed").value : null };
  const prog = $("#speak-progress"); showError($("#speak-error"), null); $("#speak-btn").disabled = true;
  try {
    const { job_id } = await api("/api/synthesize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const res = await pollJob(job_id, (j) => setProgress(prog, j));
    renderSpeech(res);
  } catch (e) { showError($("#speak-error"), e); }
  finally { prog.classList.add("hidden"); updateSpeakButton(); }
};

function renderSpeech(res) {
  const r = res.report, m = r.metrics, wm = r.watermark;
  const gates = r.chunks.map((c) => c.gate).filter(Boolean);
  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  const sim = mean(gates.map((g) => g.sim).filter((x) => x !== null)) ?? r.identity?.mean;
  const wer = mean(gates.map((g) => g.wer).filter((x) => x !== null));
  const bestOf = r.params.best_of || 1;
  const retries = r.chunks.reduce((a, c) => a + Math.max(0, c.attempts - (c.best_of || 1)), 0);
  const el = $("#speak-result");
  el.innerHTML = `<div class="card">
    <div class="row-between"><h2>Generated speech</h2>${wm?.verified ? `<span class="badge badge-good">✓ Watermark verified · ${esc(wm.payload_hex)}</span>` : '<span class="badge badge-bad">Watermark not verified</span>'}</div>
    <div class="player"><audio controls src="${res.audio_url}"></audio>
      <a class="btn" href="${res.audio_url}" download>Download WAV</a><a class="btn" href="${res.manifest_url}" download>Provenance manifest</a></div>
    <div class="tiles">
      <div class="tile"><div class="label">Duration</div><div class="value">${fmt(m.duration_sec, 1)} s</div><div class="sub">${r.chunks.length} chunk${r.chunks.length > 1 ? "s" : ""}${bestOf > 1 ? ` · best of ${bestOf} takes` : ""}${retries ? ` · ${retries} retr${retries > 1 ? "ies" : "y"}` : ""}</div></div>
      <div class="tile"><div class="label">Real-time factor</div><div class="value">${fmt(m.rtf, 2)}</div><div class="sub">${fmt(m.compute_sec, 1)} s compute · ${m.forward_passes} passes</div></div>
      <div class="tile"><div class="label">Speaker similarity</div><div class="value">${fmt(sim, 3)}</div><div class="sub">ECAPA cosine to your voice</div></div>
      <div class="tile"><div class="label">Word error rate</div><div class="value">${wer === null ? "–" : (wer * 100).toFixed(1) + "%"}</div><div class="sub">${gates.length ? "Whisper round-trip check" : "gate off"}</div></div>
      <div class="tile"><div class="label">Peak GPU memory</div><div class="value">${m.peak_vram_mb > 0 ? Math.round(m.peak_vram_mb) + " MB" : "CPU run"}</div><div class="sub">${r.params.n_anchors} anchor${r.params.n_anchors > 1 ? "s" : ""} · ${esc(r.params.preset || "custom")}</div></div>
    </div>
    <div id="identity-chart"></div>
    <h3>Chunks</h3>
    <table><thead><tr><th>#</th><th>Text</th><th class="num">Length</th><th class="num" title="Which of the generated takes was kept">Take kept</th><th class="num">WER</th><th class="num">SIM</th><th class="num">F0</th><th class="num">Steering Δ</th></tr></thead>
    <tbody>${r.chunks.map((c) => `<tr><td>${c.index + 1}</td><td>${esc(c.text)}</td><td class="num">${fmt(c.seconds, 1)} s</td><td class="num">${c.attempts > 1 ? `${c.chosen_attempt + 1} of ${c.attempts}` : "1"}</td>
      <td class="num">${c.gate && c.gate.wer !== null ? (c.gate.wer * 100).toFixed(0) + "%" : "–"}</td><td class="num">${c.gate ? fmt(c.gate.sim, 3) : "–"}</td>
      <td class="num">${c.gate && c.gate.f0_median_hz ? Math.round(c.gate.f0_median_hz) + " Hz" : "–"}</td>
      <td class="num">${c.steering.active ? fmt(c.steering.final_correction_rms, 3) : "off"}</td></tr>`).join("")}</tbody></table>
    <div class="disclosure">${esc(r.disclosure)}</div></div>`;
  if (r.identity && r.identity.times.length >= 2) {
    lineChart($("#identity-chart"), { xs: r.identity.times, ys: r.identity.similarity, title: "Identity over time · ECAPA similarity per 3 s window",
      xLabel: "time (s)", fmtX: (v) => `${v.toFixed(1)} s`, fmtY: (v) => v.toFixed(3), yMin: Math.min(0.3, ...r.identity.similarity), yMax: 1 });
  }
}

// ------------------------------------------------------------------ verify
wireDrop($("#verify-drop"), $("#verify-input"), async (files) => {
  if (!files.length) return;
  const fd = new FormData(); fd.append("file", files[0], files[0].name);
  const prog = $("#verify-progress"); showError($("#verify-error"), null); $("#verify-result").innerHTML = "";
  try {
    const { job_id } = await api("/api/detect", { method: "POST", body: fd });
    const res = await pollJob(job_id, (j) => setProgress(prog, j));
    renderDetection(res, files[0].name);
  } catch (e) { showError($("#verify-error"), e); }
  finally { prog.classList.add("hidden"); }
});
$("#verify-browse").onclick = (e) => { e.stopPropagation(); $("#verify-input").click(); };
function renderDetection(res, name) {
  const w = res.watermark, el = $("#verify-result");
  el.innerHTML = `<div class="card"><div class="row-between"><h2>${esc(name)}</h2>
      ${w.detected ? '<span class="badge badge-good">✓ Mirage watermark detected</span>' : '<span class="badge badge-warn">No Mirage watermark found</span>'}</div>
    <div class="tiles">
      <div class="tile"><div class="label">Detection score</div><div class="value">${fmt(w.score, 3)}</div><div class="sub">${esc(w.backend)} · threshold ${w.threshold}</div></div>
      <div class="tile"><div class="label">Payload</div><div class="value mono">${w.detected ? esc(w.payload_hex) : "–"}</div><div class="sub">bit confidence ${fmt(w.bit_confidence, 2)}</div></div>
      <div class="tile"><div class="label">AI disclosure tag</div><div class="value">${res.disclosed_as_ai ? "Present" : "Absent"}</div><div class="sub">WAV metadata</div></div>
      <div class="tile"><div class="label">Duration</div><div class="value">${fmt(res.duration_sec, 1)} s</div><div class="sub">analysed</div></div>
    </div><div id="wm-chart"></div>
    ${res.metadata?.comment ? `<div class="disclosure">${esc(res.metadata.comment)}</div>` : ""}</div>`;
  if (w.curve && w.curve.length > 2) {
    const xs = w.curve.map((_, i) => i * w.curve_hop_sec);
    lineChart($("#wm-chart"), { xs, ys: w.curve, title: "Localised watermark presence", xLabel: "time (s)", yMin: 0, yMax: 1,
      fmtX: (v) => `${v.toFixed(1)} s`, fmtY: (v) => `${(v * 100).toFixed(0)}%`, area: true, refY: w.backend === "audioseal" ? 0.5 : null });
  }
}

// ------------------------------------------------------------------ voices
async function loadVoices() {
  const list = await api("/api/cartridges"), el = $("#voices-table");
  if (!list.length) { el.innerHTML = '<p class="muted">No voice cartridges yet.</p>'; return; }
  el.innerHTML = `<table><thead><tr><th>Name</th><th>Created</th><th>Expires</th><th class="num">Clips</th><th class="num">Size</th><th></th></tr></thead><tbody>
    ${list.map((c) => `<tr><td><b>${esc(c.label)}</b><div class="small muted mono">${c.id}</div></td><td>${rel(c.created_at)}</td><td>${rel(c.expires_at)}</td>
      <td class="num">${c.n_anchors}</td><td class="num">${c.size_kb} KB</td>
      <td style="text-align:right;white-space:nowrap"><button class="btn btn-sm" data-use="${c.id}">Use</button>
        <button class="btn btn-sm" data-show="${c.id}">Details</button>
        <a class="btn btn-sm" href="/api/cartridges/${c.id}/export">Export</a>
        <button class="btn btn-sm btn-danger" data-del="${c.id}">Delete</button></td></tr>`).join("")}</tbody></table><div id="voice-detail"></div>`;
  $$("[data-use]", el).forEach((b) => (b.onclick = () => { state.preferVoice = b.dataset.use; showTab("speak"); }));
  $$("[data-show]", el).forEach((b) => (b.onclick = async () => renderCartridge(await api(`/api/cartridges/${b.dataset.show}`), $("#voice-detail"))));
  $$("[data-del]", el).forEach((b) => (b.onclick = async () => {
    if (!confirm("Delete this voice cartridge? This permanently erases the voice data and cannot be undone.")) return;
    await api(`/api/cartridges/${b.dataset.del}`, { method: "DELETE" }); toast("Cartridge deleted and purged"); loadVoices();
  }));
}
$("#import-btn").onclick = () => $("#import-input").click();
$("#import-input").onchange = async () => {
  const f = $("#import-input").files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f, f.name);
  try { await api("/api/cartridges/import", { method: "POST", body: fd }); toast("Cartridge imported"); loadVoices(); }
  catch (e) { toast(e.message, 4000); }
  $("#import-input").value = "";
};

// ------------------------------------------------------------------ charts (SVG, hover crosshair + tooltip)
function redrawCharts() { state.charts = state.charts.filter((c) => document.body.contains(c.el)); state.charts.forEach((c) => c.draw()); }
addEventListener("resize", () => { clearTimeout(redrawCharts._t); redrawCharts._t = setTimeout(redrawCharts, 120); });
function lineChart(el, o) {
  const chart = { el, draw };
  state.charts.push(chart); draw();
  function draw() {
    const W = Math.max(320, el.clientWidth || 640), H = 230, m = { l: 46, r: 18, t: 30, b: 34 };
    const x0 = Math.min(...o.xs), x1 = Math.max(...o.xs), y0 = o.yMin ?? Math.min(...o.ys), y1 = o.yMax ?? Math.max(...o.ys);
    const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - ((v - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
    const ticks = [0, 1, 2, 3, 4].map((i) => y0 + ((y1 - y0) * i) / 4);
    const pts = o.xs.map((x, i) => `${X(x).toFixed(1)},${Y(o.ys[i]).toFixed(1)}`);
    const path = `M${pts.join("L")}`;
    const area = o.area ? `<path class="area" d="${path}L${X(x1)},${Y(y0)}L${X(x0)},${Y(y0)}Z"/>` : "";
    const xt = [0, 1, 2, 3, 4].map((i) => x0 + ((x1 - x0) * i) / 4);
    el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="${esc(o.title)}">
      <text class="title" x="${m.l}" y="16">${esc(o.title)}</text>
      <g class="grid">${ticks.map((t) => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/>`).join("")}</g>
      ${ticks.map((t) => `<text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${o.fmtY ? o.fmtY(t) : t.toFixed(2)}</text>`).join("")}
      ${xt.map((t) => `<text x="${X(t)}" y="${H - m.b + 16}" text-anchor="middle">${o.fmtX ? o.fmtX(t) : t.toFixed(1)}</text>`).join("")}
      <line class="baseline" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>
      ${o.refY !== null && o.refY !== undefined ? `<line class="ref" x1="${m.l}" x2="${W - m.r}" y1="${Y(o.refY)}" y2="${Y(o.refY)}"/>` : ""}
      ${area}<path class="series" d="${path}"/>
      <circle class="dot" cx="${X(o.xs.at(-1))}" cy="${Y(o.ys.at(-1))}" r="4"/>
      <line class="cross hidden" y1="${m.t}" y2="${H - m.b}"/><circle class="dot hover hidden" r="5"/>
      <rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/></svg>`;
    const svg = $("svg", el), cross = $(".cross", svg), hdot = $(".dot.hover", svg), tip = $("#chart-tip");
    $("rect", svg).onpointermove = (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      let best = 0; o.xs.forEach((x, i) => { if (Math.abs(X(x) - px) < Math.abs(X(o.xs[best]) - px)) best = i; });
      const cx = X(o.xs[best]), cy = Y(o.ys[best]);
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.classList.remove("hidden");
      hdot.setAttribute("cx", cx); hdot.setAttribute("cy", cy); hdot.classList.remove("hidden");
      tip.innerHTML = `<b>${o.fmtY ? o.fmtY(o.ys[best]) : o.ys[best]}</b> at ${o.fmtX ? o.fmtX(o.xs[best]) : o.xs[best]}`;
      tip.style.left = `${e.clientX + 12}px`; tip.style.top = `${e.clientY - 34}px`; tip.classList.remove("hidden");
    };
    $("rect", svg).onpointerleave = () => { cross.classList.add("hidden"); hdot.classList.add("hidden"); tip.classList.add("hidden"); };
  }
  return chart;
}

// ------------------------------------------------------------------ boot
loadConfig().catch((e) => toast(`Could not load configuration: ${e.message}`, 5000));
pollHealth();
refreshVoiceSelect().catch(() => {});
updateBuildButton();
