// Smart Parking - logika halaman (JavaScript biasa, tanpa library)

const COLORS = { empty: "#16a34a", occupied: "#dc2626", pending: "#f59e0b" };
const LABEL_ID = { empty: "Kosong", occupied: "Terisi" };

const el = (id) => document.getElementById(id);
const canvas = el("canvas");
const ctx = canvas.getContext("2d");

const state = {
  file: null,       // File asli yang diunggah
  image: null,      // HTMLImageElement
  slots: [],        // [{ box: [x, y, w, h], gt: "empty" | "occupied" | null }]
  result: null,     // respons /api/predict
  drawing: null,    // { x0, y0, x1, y1 } saat menggambar kotak
  modelsReady: false,
  metrics: {},      // hasil evaluasi test set per model (dari models/metrics.json)
};

function showModelInfo() {
  const m = state.metrics[el("modelSelect").value];
  el("modelInfo").textContent = m
    ? `Test set (${m.n_test.toLocaleString("id-ID")} slot): akurasi ${(m.accuracy * 100).toFixed(2)}%, ` +
      `F1 ${m.f1.toFixed(3)}, ROC-AUC ${m.roc_auc.toFixed(3)}`
    : "";
}
el("modelSelect").addEventListener("change", () => { showModelInfo(); state.result = null; render(); });

// ---------------------------------------------------------------------------
// Status model
// ---------------------------------------------------------------------------
async function loadStatus() {
  const status = el("status");
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const select = el("modelSelect");
    select.innerHTML = "";
    let anyLoaded = false;
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = m.loaded ? m.label : `${m.label} (belum tersedia)`;
      state.metrics[m.key] = m.test_metrics;
      opt.disabled = !m.loaded;
      select.appendChild(opt);
      if (m.loaded && !anyLoaded) { select.value = m.key; anyLoaded = true; }
    }
    state.modelsReady = anyLoaded;
    showModelInfo();
    const loaded = data.models.filter((m) => m.loaded).length;
    if (loaded === data.models.length) {
      status.className = "status status-ok";
      status.textContent = `${loaded} model siap · ${data.device.toUpperCase()}`;
    } else if (loaded > 0) {
      status.className = "status status-warn";
      status.textContent = `${loaded}/${data.models.length} model siap · ${data.device.toUpperCase()}`;
      status.title = data.models.filter((m) => !m.loaded).map((m) => m.error).join("\n");
    } else {
      status.className = "status status-warn";
      status.textContent = "Model belum ada di folder models/";
      status.title = data.models.map((m) => m.error).join("\n");
      showMessage("Letakkan file .pth hasil training di folder models/ lalu jalankan ulang server.", true);
    }
  } catch {
    status.className = "status status-warn";
    status.textContent = "Server tidak terjangkau";
  }
  updateControls();
}

// ---------------------------------------------------------------------------
// Unggah foto
// ---------------------------------------------------------------------------
function loadImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showMessage("File harus berupa gambar.", true);
    return Promise.resolve(false);
  }
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      if (state.image) URL.revokeObjectURL(state.image.src);
      state.file = file;
      state.image = img;
      state.slots = [];
      state.result = null;
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.hidden = false;
      el("placeholder").hidden = true;
      el("imageInfo").textContent = `${file.name} · ${img.naturalWidth}×${img.naturalHeight}px`;
      showMessage("");
      render();
      resolve(true);
    };
    img.onerror = () => { showMessage("Gambar tidak bisa dibaca.", true); resolve(false); };
    img.src = url;
  });
}

function applySlotData(data) {
  const raw = Array.isArray(data) ? data : data.slots;
  if (!Array.isArray(raw)) return false;
  const [sw, sh] = data.image_size || [canvas.width, canvas.height];
  const fx = canvas.width / sw, fy = canvas.height / sh;
  const labels = Array.isArray(data.labels) ? data.labels : [];
  state.slots = raw.map((b, i) => ({
    box: [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy],
    gt: labels[i] === "empty" || labels[i] === "occupied" ? labels[i] : null,
  }));
  slotsChanged();
  return true;
}

el("sampleBtn").addEventListener("click", async () => {
  try {
    const [imgRes, slotRes] = await Promise.all([
      fetch("/static/sample/pklot_sample.jpg"), fetch("/static/sample/pklot_sample.json")]);
    if (!imgRes.ok || !slotRes.ok) throw new Error();
    const file = new File([await imgRes.blob()], "pklot_sample.jpg", { type: "image/jpeg" });
    const data = await slotRes.json();
    if (await loadImageFile(file) && applySlotData(data)) {
      showMessage(`Foto contoh dari test set PKLot dengan ${state.slots.length} slot. Klik Analisis.`);
    }
  } catch {
    showMessage("Foto contoh tidak ditemukan di static/sample/.", true);
  }
});

el("imageInput").addEventListener("change", (e) => loadImageFile(e.target.files[0]));

const dropzone = el("dropzone");
["dragenter", "dragover"].forEach((t) =>
  dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) =>
  dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => loadImageFile(e.dataTransfer.files[0]));

// ---------------------------------------------------------------------------
// Menggambar slot di canvas
// ---------------------------------------------------------------------------
function toImageCoords(evt) {
  const rect = canvas.getBoundingClientRect();
  const x = (evt.clientX - rect.left) * (canvas.width / rect.width);
  const y = (evt.clientY - rect.top) * (canvas.height / rect.height);
  return [Math.min(Math.max(x, 0), canvas.width), Math.min(Math.max(y, 0), canvas.height)];
}

function slotAt(x, y) {
  for (let i = state.slots.length - 1; i >= 0; i--) {
    const [bx, by, bw, bh] = state.slots[i].box;
    if (x >= bx && x <= bx + bw && y >= by && y <= by + bh) return i;
  }
  return -1;
}

function slotsChanged() {
  state.result = null;
  render();
}

canvas.addEventListener("mousedown", (e) => {
  if (e.button !== 0 || !state.image) return;
  const [x, y] = toImageCoords(e);
  state.drawing = { x0: x, y0: y, x1: x, y1: y };
});

window.addEventListener("mousemove", (e) => {
  if (!state.image) return;
  if (state.drawing) {
    const [x, y] = toImageCoords(e);
    state.drawing.x1 = x;
    state.drawing.y1 = y;
    render();
  } else if (e.target === canvas) {
    showHover(...toImageCoords(e));
  }
});

window.addEventListener("mouseup", () => {
  const d = state.drawing;
  if (!d) return;
  state.drawing = null;
  const x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1);
  const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
  const minSize = Math.max(4, canvas.width / 200);
  if (w >= minSize && h >= minSize) {
    state.slots.push({ box: [x, y, w, h], gt: null });
    slotsChanged();
  } else {
    render();
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && state.drawing) { state.drawing = null; render(); }
});

canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  const idx = slotAt(...toImageCoords(e));
  if (idx >= 0) {
    state.slots.splice(idx, 1);
    slotsChanged();
  }
});

canvas.addEventListener("mouseleave", () => { el("hoverInfo").textContent = ""; });

function showHover(x, y) {
  const info = el("hoverInfo");
  const idx = slotAt(x, y);
  if (idx < 0) { info.textContent = ""; return; }
  const r = state.result && state.result.mode === "slots" ? state.result.slots[idx] : null;
  info.textContent = r
    ? `Slot #${idx + 1}: ${LABEL_ID[r.label]} (${(r.confidence * 100).toFixed(1)}%)`
    : `Slot #${idx + 1} · klik kanan untuk hapus`;
}

// ---------------------------------------------------------------------------
// Render
// ---------------------------------------------------------------------------
function drawBox(box, color, text, dashed, lw) {
  const [x, y, w, h] = box;
  ctx.save();
  ctx.lineWidth = lw;
  ctx.strokeStyle = color;
  ctx.fillStyle = color + "33";
  if (dashed) ctx.setLineDash([lw * 3, lw * 2]);
  ctx.fillRect(x, y, w, h);
  ctx.strokeRect(x, y, w, h);
  ctx.setLineDash([]);
  if (text) {
    const size = Math.max(10, Math.min(h * 0.4, w * 0.5, canvas.width / 40));
    ctx.font = `bold ${size}px "Segoe UI", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = Math.max(2, size / 5);
    ctx.strokeStyle = "rgba(0,0,0,0.7)";
    ctx.strokeText(text, x + w / 2, y + h / 2);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + w / 2, y + h / 2);
  }
  ctx.restore();
}

function render() {
  updateControls();
  updateSummary();
  if (!state.image) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.image, 0, 0);
  const lw = Math.max(2, canvas.width / 400);
  const res = state.result;

  if (res && res.mode === "whole_image") {
    const r = res.slots[0];
    const inset = lw * 2;
    drawBox([inset, inset, canvas.width - inset * 2, canvas.height - inset * 2],
      COLORS[r.label], `${LABEL_ID[r.label]} ${(r.confidence * 100).toFixed(0)}%`, false, lw * 2);
  }

  state.slots.forEach((s, i) => {
    const r = res && res.mode === "slots" ? res.slots[i] : null;
    const color = r ? COLORS[r.label] : COLORS.pending;
    drawBox(s.box, color, String(i + 1), !r, lw);
  });

  const d = state.drawing;
  if (d) {
    drawBox([Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0)],
      "#38bdf8", "", true, lw);
  }
}

function updateControls() {
  el("slotCount").textContent = state.slots.length;
  el("undoBtn").disabled = state.slots.length === 0;
  el("clearBtn").disabled = state.slots.length === 0;
  el("saveSlotsBtn").disabled = state.slots.length === 0;
  el("analyzeBtn").disabled = !state.image || !state.modelsReady;
}

function updateSummary() {
  const res = state.result;
  el("emptyCount").textContent = res ? res.empty : "–";
  el("occupiedCount").textContent = res ? res.occupied : "–";
  el("totalCount").textContent = res ? res.total : (state.slots.length || "–");

  const gtCard = el("gtCard");
  const withGt = res && res.mode === "slots"
    ? state.slots.map((s, i) => [s.gt, res.slots[i].label]).filter(([gt]) => gt)
    : [];
  gtCard.hidden = withGt.length === 0;
  if (withGt.length) {
    const match = withGt.filter(([gt, pred]) => gt === pred).length;
    el("gtValue").textContent = `${match}/${withGt.length} (${((match / withGt.length) * 100).toFixed(1)}%)`;
  }

  const detail = el("detail");
  const body = el("detailBody");
  body.innerHTML = "";
  detail.hidden = !res;
  if (!res) return;
  res.slots.forEach((r, i) => {
    const gt = res.mode === "slots" ? state.slots[i].gt : null;
    const tr = document.createElement("tr");
    const cells = [
      [String(i + 1)],
      [LABEL_ID[r.label], r.label],
      [`${(r.confidence * 100).toFixed(1)}%`],
      [r.prob_occupied.toFixed(3)],
      [gt ? LABEL_ID[gt] : "–", gt && gt !== r.label ? "mismatch" : ""],
      [`[${r.box.map((v) => Math.round(v)).join(", ")}]`],
    ];
    for (const [text, cls] of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      if (cls) td.className = cls;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  });
}

function showMessage(text, isError = false) {
  const m = el("message");
  m.textContent = text;
  m.className = "message" + (text ? (isError ? " error" : " ok") : "");
}

// ---------------------------------------------------------------------------
// Tombol slot: hapus, simpan, muat, COCO
// ---------------------------------------------------------------------------
el("undoBtn").addEventListener("click", () => { state.slots.pop(); slotsChanged(); });
el("clearBtn").addEventListener("click", () => { state.slots = []; slotsChanged(); });

el("saveSlotsBtn").addEventListener("click", () => {
  const data = {
    image_size: [canvas.width, canvas.height],
    slots: state.slots.map((s) => s.box.map((v) => Math.round(v * 10) / 10)),
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "slots.json";
  a.click();
  URL.revokeObjectURL(a.href);
});

async function readJsonFile(input) {
  const file = input.files[0];
  input.value = "";
  if (!file) return null;
  try {
    return { name: file.name, data: JSON.parse(await file.text()) };
  } catch {
    showMessage(`${file.name} bukan file JSON yang valid.`, true);
    return null;
  }
}

el("slotsInput").addEventListener("change", async (e) => {
  if (!requireImage()) { e.target.value = ""; return; }
  const json = await readJsonFile(e.target);
  if (!json) return;
  if (!applySlotData(json.data)) { showMessage("Format slot tidak dikenali.", true); return; }
  showMessage(`${state.slots.length} slot dimuat dari ${json.name}.`);
});

function gtFromCategory(name) {
  const n = (name || "").toLowerCase();
  if (n.includes("empty") || n.includes("kosong") || n.includes("free")) return "empty";
  if (n.includes("occupied") || n.includes("terisi") || n.includes("full")) return "occupied";
  return null;
}

el("cocoInput").addEventListener("change", async (e) => {
  if (!requireImage()) { e.target.value = ""; return; }
  const json = await readJsonFile(e.target);
  if (!json) return;
  const coco = json.data;
  if (!Array.isArray(coco.images) || !Array.isArray(coco.annotations)) {
    showMessage("File ini bukan anotasi COCO (tidak ada 'images' dan 'annotations').", true);
    return;
  }
  const name = state.file.name.toLowerCase();
  const baseName = (p) => p.split(/[\\/]/).pop().toLowerCase();
  const entry = coco.images.find((im) => baseName(im.file_name) === name);
  if (!entry) {
    showMessage(`Foto "${state.file.name}" tidak ditemukan di anotasi (${coco.images.length} foto). Unggah foto dari folder dataset yang sama.`, true);
    return;
  }
  const cats = Object.fromEntries((coco.categories || []).map((c) => [c.id, c.name]));
  const fx = canvas.width / (entry.width || canvas.width);
  const fy = canvas.height / (entry.height || canvas.height);
  state.slots = coco.annotations
    .filter((a) => a.image_id === entry.id && Array.isArray(a.bbox))
    .map((a) => ({
      box: [a.bbox[0] * fx, a.bbox[1] * fy, a.bbox[2] * fx, a.bbox[3] * fy],
      gt: gtFromCategory(cats[a.category_id]),
    }))
    .filter((s) => s.box[2] >= 2 && s.box[3] >= 2);
  showMessage(`${state.slots.length} slot diambil dari anotasi COCO.`);
  slotsChanged();
});

function requireImage() {
  if (state.image) return true;
  showMessage("Unggah foto dulu sebelum memuat slot.", true);
  return false;
}

// ---------------------------------------------------------------------------
// Analisis
// ---------------------------------------------------------------------------
el("analyzeBtn").addEventListener("click", async () => {
  const btn = el("analyzeBtn");
  btn.disabled = true;
  btn.textContent = "Menganalisis…";
  showMessage("");
  try {
    const form = new FormData();
    form.append("image", state.file);
    form.append("model", el("modelSelect").value);
    if (state.slots.length) {
      form.append("slots", JSON.stringify(state.slots.map((s) => s.box)));
    }
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json().catch(() => ({ error: `Server error ${res.status}` }));
    if (!res.ok) throw new Error(data.error || `Server error ${res.status}`);
    state.result = data;
    showMessage(data.mode === "whole_image"
      ? `Seluruh foto: ${LABEL_ID[data.slots[0].label]} (${data.model}).`
      : `${data.empty} dari ${data.total} slot tersedia (${data.model}).`);
    render();
  } catch (err) {
    showMessage(err.message, true);
  } finally {
    btn.textContent = "Analisis";
    updateControls();
  }
});

loadStatus();
