import { TRANSLATIONS } from "./i18n.js";

const CLASS_ORDER = ["Benign", "Early", "Pre", "Pro"];
const STATIC_CFG = window.__STATIC_CONFIG__ || null;

const state = {
  lang: localStorage.getItem("leukemia_demo_lang") || "en",
  files: [],            // File[] currently queued for upload
  filePreviewUrls: [],  // object URLs for chips
  results: [],          // prediction JSON objects from backend or ONNX Web
  activeIndex: 0,       // currently viewed result index
  gradcamMode: "overlay", // 'overlay' | 'side'
  heatmapOpacity: 50,   // 0..100
  modelInfo: null,
  health: null,
  loadPct: null,
  busy: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function t(key, vars = {}) {
  const dict = TRANSLATIONS[state.lang] || TRANSLATIONS.en;
  let str = dict[key] ?? TRANSLATIONS.en[key] ?? key;
  for (const [k, v] of Object.entries(vars)) {
    str = str.replaceAll(`{${k}}`, String(v));
  }
  return str;
}

function classLabel(cls) {
  const dict = TRANSLATIONS[state.lang] || TRANSLATIONS.en;
  return (dict.class_names && dict.class_names[cls]) || cls;
}

function pct(val, digits = 1) {
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

function applyTranslations() {
  document.documentElement.lang = state.lang;
  $$("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });

  $$(".lang-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === state.lang);
  });

  updateAnalyzeButton();
  renderHealthStatus();
  if (state.results.length > 0) {
    renderBatchHeader();
    renderActiveResult();
  }
  if (state.modelInfo) {
    renderEvaluationTab();
  }
}

/* ---------- Health & Model Info ---------- */
async function fetchHealth() {
  if (STATIC_CFG) {
    state.health = { status: "loading", model_loaded: false, device: "wasm" };
    renderHealthStatus();
    try {
      const { loadBrowserModel } = await import("./client_inference.js");
      await loadBrowserModel(STATIC_CFG.modelUrl, (p) => {
        state.loadPct = p;
        renderHealthStatus();
      });
      state.loadPct = 100;
      state.health = { status: "ok", model_loaded: true, device: "web-onnx" };
    } catch (err) {
      state.health = { status: "degraded", model_loaded: false, error: err.message };
    }
    renderHealthStatus();
    return;
  }

  try {
    const res = await fetch("/api/health");
    state.health = await res.json();
  } catch {
    state.health = { status: "degraded", model_loaded: false };
  }
  renderHealthStatus();
}

function renderHealthStatus() {
  const pill = $("#status-pill");
  const text = $("#status-text");
  if (!state.health) return;

  pill.classList.remove("ready", "degraded");
  if (state.health.model_loaded) {
    pill.classList.add("ready");
    const dev = (state.health.device || "cpu").toUpperCase();
    text.textContent = `${t("status_ready")} · ResNet50 (${dev})`;
  } else if (state.health.status === "loading") {
    const suffix = state.loadPct !== null ? ` ${state.loadPct}%` : "";
    text.textContent = `${t("status_loading")}${suffix}`;
  } else {
    pill.classList.add("degraded");
    text.textContent = t("status_degraded");
  }
}

async function fetchModelInfo() {
  try {
    const url = STATIC_CFG ? STATIC_CFG.modelInfoUrl : "/api/model-info";
    const res = await fetch(url);
    if (!res.ok) return;
    state.modelInfo = await res.json();
    renderEvaluationTab();
  } catch {
    // Non-fatal; inference still works
  }
}

/* ---------- File Queue Management ---------- */
function addFiles(fileList) {
  const maxBatch = state.modelInfo?.limits?.max_batch_size || 12;
  const incoming = Array.from(fileList).filter((f) => f.type.startsWith("image/") || /\.(jpg|jpeg|png|bmp|tif|tiff|webp)$/i.test(f.name));
  if (!incoming.length) return;

  const remaining = Math.max(0, maxBatch - state.files.length);
  const accepted = incoming.slice(0, remaining);
  accepted.forEach((file) => {
    state.files.push(file);
    state.filePreviewUrls.push(URL.createObjectURL(file));
  });
  hideError();
  renderFileChips();
  updateAnalyzeButton();
}

function removeFile(idx) {
  URL.revokeObjectURL(state.filePreviewUrls[idx]);
  state.files.splice(idx, 1);
  state.filePreviewUrls.splice(idx, 1);
  renderFileChips();
  updateAnalyzeButton();
}

function clearAll() {
  state.filePreviewUrls.forEach((u) => URL.revokeObjectURL(u));
  state.files = [];
  state.filePreviewUrls = [];
  state.results = [];
  state.activeIndex = 0;
  $("#file-input").value = "";
  hideError();
  renderFileChips();
  updateAnalyzeButton();
  $("#results-panel").classList.add("hidden");
  $("#empty-state").classList.remove("hidden");
}

function renderFileChips() {
  const wrap = $("#file-chips");
  wrap.innerHTML = "";
  state.files.forEach((file, idx) => {
    const chip = document.createElement("div");
    chip.className = "file-chip";

    const img = document.createElement("img");
    img.src = state.filePreviewUrls[idx];
    img.alt = file.name;

    const name = document.createElement("span");
    name.textContent = file.name;
    name.title = file.name;

    const del = document.createElement("button");
    del.type = "button";
    del.textContent = "×";
    del.setAttribute("aria-label", `Remove ${file.name}`);
    del.addEventListener("click", () => removeFile(idx));

    chip.append(img, name, del);
    wrap.appendChild(chip);
  });
}

function updateAnalyzeButton() {
  const btn = $("#btn-analyze");
  const clearBtn = $("#btn-clear");
  const label = $("#btn-analyze-label");
  btn.disabled = state.busy || state.files.length === 0;
  clearBtn.disabled = state.busy || (state.files.length === 0 && state.results.length === 0);

  if (state.busy) {
    label.innerHTML = `<span class="spinner"></span> ${t("btn_analyzing")}`;
  } else if (state.files.length > 1) {
    label.textContent = t("btn_analyze_many", { n: state.files.length });
  } else {
    label.textContent = t("btn_analyze");
  }
}

function showError(msg) {
  const box = $("#error-box");
  box.textContent = msg;
  box.classList.add("visible");
}

function hideError() {
  const box = $("#error-box");
  box.textContent = "";
  box.classList.remove("visible");
}

/* ---------- Inference Calls ---------- */
async function runAnalysis() {
  if (!state.files.length || state.busy) return;
  state.busy = true;
  hideError();
  updateAnalyzeButton();

  const includeGradcam = $("#opt-gradcam").checked;

  try {
    if (STATIC_CFG) {
      const { predictFileInBrowser } = await import("./client_inference.js");
      const results = [];
      const errors = [];
      for (let i = 0; i < state.files.length; i++) {
        const f = state.files[i];
        try {
          const out = await predictFileInBrowser(f, STATIC_CFG.modelUrl, {
            includeGradcam,
            onProgress: (p) => {
              state.loadPct = p;
              renderHealthStatus();
            },
          });
          out._sourceFile = f;
          results.push(out);
        } catch (err) {
          errors.push(`${f.name}: ${err.message}`);
        }
      }
      if (errors.length) showError(errors.join(" | "));
      if (!results.length) throw new Error(t("err_generic"));
      state.results = results;
      state.health = { status: "ok", model_loaded: true, device: "web-onnx" };
      renderHealthStatus();
    } else if (state.files.length === 1) {
      const fd = new FormData();
      fd.append("file", state.files[0]);
      fd.append("include_gradcam", String(includeGradcam));

      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || t("err_generic"));

      data._sourceFile = state.files[0];
      state.results = [data];
    } else {
      const fd = new FormData();
      state.files.forEach((f) => fd.append("files", f));
      fd.append("include_gradcam", String(includeGradcam));

      const res = await fetch("/api/predict/batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || t("err_generic"));

      if (data.errors?.length) {
        const msg = data.errors.map((e) => `${e.filename}: ${e.error}`).join(" | ");
        showError(msg);
      }
      if (!data.results?.length) {
        throw new Error(t("err_generic"));
      }
      state.results = data.results.map((r) => ({
        ...r,
        _sourceFile: state.files[r.index] || null,
      }));
    }

    state.activeIndex = 0;
    $("#empty-state").classList.add("hidden");
    $("#results-panel").classList.remove("hidden");
    renderBatchHeader();
    renderActiveResult();
  } catch (err) {
    showError(err.message || t("err_generic"));
  } finally {
    state.busy = false;
    updateAnalyzeButton();
    if (!STATIC_CFG) fetchHealth();
  }
}

async function recomputeGradcamForClass(targetClass) {
  const item = state.results[state.activeIndex];
  if (!item || state.busy) return;

  // Instant 0 ms swap when all 4 Grad-CAM maps are already cached (static ONNX mode)
  if (item._allCams) {
    const key = targetClass || item.predicted_class;
    if (item._allCams[key]) {
      item.gradcam = item._allCams[key];
      renderActiveResult();
      return;
    }
  }
  if (!item._sourceFile) return;

  state.busy = true;
  updateAnalyzeButton();
  try {
    const fd = new FormData();
    fd.append("file", item._sourceFile);
    fd.append("include_gradcam", "true");
    if (targetClass) fd.append("gradcam_class", targetClass);

    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || t("err_generic"));

    data._sourceFile = item._sourceFile;
    state.results[state.activeIndex] = data;
    renderActiveResult();
  } catch (err) {
    showError(err.message || t("err_generic"));
  } finally {
    state.busy = false;
    updateAnalyzeButton();
  }
}

/* ---------- Result Rendering ---------- */
function renderBatchHeader() {
  const pillsWrap = $("#batch-summary-pills");
  const strip = $("#thumb-strip");

  const malCount = state.results.filter((r) => r.is_malignant).length;
  const benCount = state.results.length - malCount;
  const revCount = state.results.filter((r) => r.review?.needs_review).length;

  pillsWrap.innerHTML = `
    <span class="mini-pill">${t("queue_title", { n: state.results.length })}</span>
    <span class="mini-pill malignant">${t("batch_malignant")}: ${malCount}</span>
    <span class="mini-pill benign">${t("batch_benign")}: ${benCount}</span>
    <span class="mini-pill review">${t("batch_review")}: ${revCount}</span>
  `;

  if (state.results.length > 1) {
    strip.classList.remove("hidden");
    strip.innerHTML = "";
    state.results.forEach((r, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `thumb-item${idx === state.activeIndex ? " active" : ""}`;
      btn.innerHTML = `
        <img src="${r.original_preview}" alt="${r.filename}" />
        <div class="thumb-item-label">${r.predicted_class}</div>
        <div class="thumb-item-score">${pct(r.confidence, 1)}${r.review.needs_review ? " · ⚠" : ""}</div>
      `;
      btn.addEventListener("click", () => {
        state.activeIndex = idx;
        renderBatchHeader();
        renderActiveResult();
      });
      strip.appendChild(btn);
    });
  } else {
    strip.classList.add("hidden");
  }
}

function renderActiveResult() {
  const r = state.results[state.activeIndex];
  if (!r) return;

  // Verdict Header
  const tag = $("#verdict-tag");
  tag.className = `verdict-class-tag ${r.is_malignant ? "malignant" : "benign"}`;
  tag.textContent = r.is_malignant ? t("verdict_malignant") : t("verdict_benign");

  $("#verdict-headline").textContent = classLabel(r.predicted_class);
  $("#verdict-filename").textContent = r.filename || "";

  $("#kpi-score").textContent = pct(r.confidence, 2);
  $("#kpi-margin").textContent = pct(r.review.margin, 2);
  $("#kpi-latency").textContent = `${r.latency_ms} ms`;
  $("#kpi-resolution").textContent = r.diagnostics
    ? `${r.diagnostics.original_width}×${r.diagnostics.original_height}`
    : "224×224";

  // Review Callout
  const callout = $("#review-callout");
  const thrPct = Math.round(r.review.confidence_threshold * 100);
  const marginPct = Math.round(r.review.margin_threshold * 100);

  if (r.review.needs_review) {
    callout.className = "review-callout needs-review";
    const items = r.review.reasons
      .map((code) => {
        const key = `reason_${code}`;
        return `<li>${t(key, {
          thr: thrPct,
          margin: marginPct,
          runner: classLabel(r.review.runner_up_class),
        })}</li>`;
      })
      .join("");
    callout.innerHTML = `<strong>⚠ ${t("review_title")}</strong><ul>${items}</ul>`;
  } else {
    callout.className = "review-callout";
    callout.innerHTML = `<strong>✓ ${t("review_ok_title")}</strong><span>${t("review_ok_desc", {
      thr: thrPct,
      margin: marginPct,
    })}</span>`;
  }

  // Input Diagnostic Warnings
  const diagWrap = $("#diag-warnings");
  diagWrap.innerHTML = "";
  (r.diagnostics?.warnings || []).forEach((w) => {
    const div = document.createElement("div");
    div.className = "diag-pill";
    div.textContent = `ℹ ${t(`warn_${w}`)}`;
    diagWrap.appendChild(div);
  });

  // Probability Bars
  $("#probs-thr-legend").textContent = t("probs_threshold_label", { thr: thrPct });
  const probList = $("#prob-list");
  probList.innerHTML = "";
  CLASS_ORDER.forEach((cls) => {
    const val = r.probabilities[cls] ?? 0;
    const isPred = cls === r.predicted_class;
    const fillClass = cls === "Benign" ? "benign" : "malignant";

    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-name${isPred ? " predicted" : ""}">${classLabel(cls)}</div>
      <div class="prob-track" title="${pct(val, 2)}">
        <div class="prob-fill ${fillClass}" style="width: ${(val * 100).toFixed(2)}%;"></div>
        <div class="prob-threshold-line" style="left: ${thrPct}%;" title="${t("probs_threshold_label", { thr: thrPct })}"></div>
      </div>
      <div class="prob-val">${pct(val, 2)}</div>
    `;
    probList.appendChild(row);
  });

  $("#binary-row-scores").innerHTML = `
    <span><strong>${t("probs_binary_benign")}:</strong> ${pct(r.binary_summary.benign_score, 1)}</span>
    <span><strong>${t("probs_binary_malignant")}:</strong> ${pct(r.binary_summary.malignant_score, 1)}</span>
  `;

  // Grad-CAM Section
  renderGradcam(r);
}

function renderGradcam(r) {
  const disabledMsg = $("#gradcam-disabled-msg");
  const content = $("#gradcam-content");
  const classWrap = $("#gradcam-class-wrap");
  const modeToggle = $("#gradcam-mode-toggle");

  if (!r.gradcam) {
    disabledMsg.classList.remove("hidden");
    content.classList.add("hidden");
    classWrap.classList.add("hidden");
    modeToggle.classList.add("hidden");
    return;
  }

  disabledMsg.classList.add("hidden");
  content.classList.remove("hidden");
  classWrap.classList.toggle("hidden", !r._sourceFile);
  modeToggle.classList.remove("hidden");

  const select = $("#gradcam-class-select");
  select.value = r.gradcam.explained_class === r.predicted_class ? "" : r.gradcam.explained_class;

  const stage = $("#gradcam-stage");
  stage.className = `gradcam-stage${state.gradcamMode === "side" ? " side-by-side" : ""}`;
  const opacityNorm = (state.heatmapOpacity / 100).toFixed(2);
  const explainedLabel = classLabel(r.gradcam.explained_class);

  if (state.gradcamMode === "side") {
    stage.innerHTML = `
      <div class="gradcam-frame">
        <div class="gradcam-canvas-box">
          <img src="${r.gradcam.original_preview}" alt="Original 224x224" />
        </div>
        <div class="gradcam-caption">${t("gradcam_original_label")}</div>
      </div>
      <div class="gradcam-frame">
        <div class="gradcam-canvas-box">
          <img src="${r.gradcam.original_preview}" alt="Base" />
          <img id="gradcam-heat-layer" src="${r.gradcam.heatmap_image}" alt="Grad-CAM heatmap" style="opacity: ${opacityNorm};" />
        </div>
        <div class="gradcam-caption">${t("gradcam_overlay_label", { cls: explainedLabel })}</div>
      </div>
    `;
  } else {
    stage.innerHTML = `
      <div class="gradcam-frame">
        <div class="gradcam-canvas-box">
          <img src="${r.gradcam.original_preview}" alt="Original 224x224" />
          <img id="gradcam-heat-layer" src="${r.gradcam.heatmap_image}" alt="Grad-CAM heatmap" style="opacity: ${opacityNorm};" />
        </div>
        <div class="gradcam-caption">${t("gradcam_overlay_label", { cls: explainedLabel })}</div>
      </div>
    `;
  }

  $("#corner-meta").innerHTML = `
    <span><strong>${t("gradcam_corner_ratio")}:</strong> <code>${r.gradcam.corner_ratio.toFixed(2)}×</code></span>
    <span style="color:var(--text-subtle);">${t("gradcam_caveat")}</span>
  `;
}

/* ---------- Export Utilities ---------- */
function exportJSON() {
  const clean = state.results.map(({ _sourceFile, _allCams, original_preview, gradcam, ...rest }) => ({
    ...rest,
    gradcam_corner_ratio: gradcam?.corner_ratio ?? null,
    gradcam_explained_class: gradcam?.explained_class ?? null,
  }));
  const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
  downloadBlob(blob, "leukemia_predictions.json");
}

function exportCSV() {
  const header = [
    "filename",
    "predicted_class",
    "is_malignant",
    "confidence",
    "margin",
    "needs_review",
    "p_Benign",
    "p_Early",
    "p_Pre",
    "p_Pro",
    "corner_ratio",
    "latency_ms",
  ];
  const rows = state.results.map((r) => [
    JSON.stringify(r.filename || ""),
    r.predicted_class,
    r.is_malignant,
    r.confidence,
    r.review.margin,
    r.review.needs_review,
    r.probabilities.Benign,
    r.probabilities.Early,
    r.probabilities.Pre,
    r.probabilities.Pro,
    r.gradcam?.corner_ratio ?? "",
    r.latency_ms,
  ]);
  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  downloadBlob(new Blob([csv], { type: "text/csv;charset=utf-8;" }), "leukemia_predictions.csv");
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

/* ---------- Evaluation & Transparency Tab ---------- */
function renderEvaluationTab() {
  const info = state.modelInfo;
  if (!info) return;

  // 4-Model Table
  const tbody = $("#models-tbody");
  tbody.innerHTML = "";
  (info.comparison || []).forEach((m) => {
    const tr = document.createElement("tr");
    if (m.is_demo_model) tr.className = "highlight-row";
    tr.innerHTML = `
      <td>${m.display_name}</td>
      <td>${m.val ? m.val.accuracy.toFixed(4) : "—"}</td>
      <td>${m.test ? m.test.accuracy.toFixed(4) : "—"}</td>
      <td>${m.test ? m.test.macro_f1.toFixed(4) : "—"}</td>
      <td>${m.test ? m.test.roc_auc.toFixed(4) : "—"}</td>
      <td>${m.test ? m.test.errors : "—"}</td>
      <td>${m.test ? m.test.sensitivity.toFixed(4) : "—"}</td>
      <td>${m.test ? m.test.specificity.toFixed(4) : "—"}</td>
    `;
    tbody.appendChild(tr);
  });

  // Threshold Card
  const thr = info.review_threshold;
  if (thr) {
    $("#eval-threshold-desc").textContent = t("eval_threshold_desc", { n_val: thr.n_val_images });
    $("#thr-val-errors").textContent = `${thr.n_val_errors} / ${thr.n_val_images}`;
    $("#thr-max-err").textContent = pct(thr.max_error_confidence, 2);
    $("#thr-caught").textContent = `${thr.val_errors_caught} / ${thr.n_val_errors} (${pct(thr.val_error_capture_rate, 0)})`;
    $("#thr-rate").textContent = `${thr.val_total_flagged} / ${thr.n_val_images} (${pct(thr.val_review_rate, 1)})`;
  }

  // Dataset Split Table
  const dsTbody = $("#dataset-tbody");
  dsTbody.innerHTML = "";
  const splits = info.dataset?.splits || {};
  ["Benign", "Early", "Pre", "Pro", "Total"].forEach((k) => {
    const row = splits[k];
    if (!row) return;
    const tr = document.createElement("tr");
    if (k === "Total") tr.className = "highlight-row";
    tr.innerHTML = `
      <td>${k === "Total" ? "Total" : classLabel(k)}</td>
      <td>${row.total.toLocaleString()}</td>
      <td>${row.train.toLocaleString()}</td>
      <td>${row.val.toLocaleString()}</td>
      <td>${row.test.toLocaleString()}</td>
    `;
    dsTbody.appendChild(tr);
  });

  // Occlusion Table
  const occTbody = $("#occlusion-tbody");
  occTbody.innerHTML = "";
  (info.occlusion_val || []).forEach((row) => {
    const tr = document.createElement("tr");
    if (row.mask === "br") tr.className = "highlight-row";
    tr.innerHTML = `
      <td><code>${row.mask}</code></td>
      <td>${Number(row.accuracy).toFixed(4)}</td>
      <td>${row.changed_predictions}</td>
      <td>${row.newly_wrong}</td>
      <td>${row.newly_right}</td>
    `;
    occTbody.appendChild(tr);
  });

  // Figures Gallery
  const figGrid = $("#figures-grid");
  figGrid.innerHTML = "";
  const order = [
    "test_confusion_matrix",
    "test_roc_curve",
    "training_curves",
    "gradcam_samples",
    "gradcam_errors",
  ];
  order.forEach((key) => {
    const url = info.artifacts?.[key];
    if (!url) return;
    const caption = t(`fig_${key}`);
    const fig = document.createElement("figure");
    fig.className = "figure-card";
    fig.style.margin = "0";
    fig.innerHTML = `
      <img src="${url}" alt="${caption}" loading="lazy" />
      <figcaption>${caption}</figcaption>
    `;
    fig.addEventListener("click", () => openLightbox(url, caption));
    figGrid.appendChild(fig);
  });

  // Limitations
  const limList = $("#limitations-list");
  limList.innerHTML = "";
  const items = (TRANSLATIONS[state.lang] || TRANSLATIONS.en).limitations || [];
  items.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    limList.appendChild(li);
  });
}

function openLightbox(url, caption) {
  $("#lightbox-img").src = url;
  $("#lightbox-caption").textContent = caption;
  $("#lightbox").classList.add("open");
}

function closeLightbox() {
  $("#lightbox").classList.remove("open");
}

/* ---------- Event Listeners ---------- */
function bindEvents() {
  // Tabs
  const activateTab = (target) => {
    $$(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
  };
  $$(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.tab));
  });
  $("#btn-jump-limitations").addEventListener("click", () => {
    activateTab("evaluation");
    $("#limitations-section")?.scrollIntoView({ behavior: "smooth" });
  });

  // Language switcher
  $$(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lang = btn.dataset.lang;
      localStorage.setItem("leukemia_demo_lang", state.lang);
      applyTranslations();
    });
  });

  // Dropzone
  const dz = $("#dropzone");
  const input = $("#file-input");
  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", (e) => addFiles(e.target.files));

  ["dragenter", "dragover"].forEach((evt) =>
    dz.addEventListener(evt, (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dz.addEventListener(evt, (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
    })
  );
  dz.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));

  // Clipboard paste
  window.addEventListener("paste", (e) => {
    const files = Array.from(e.clipboardData?.items || [])
      .filter((i) => i.kind === "file" && i.type.startsWith("image/"))
      .map((i) => i.getAsFile())
      .filter(Boolean);
    if (files.length) addFiles(files);
  });

  // Buttons
  $("#btn-analyze").addEventListener("click", runAnalysis);
  $("#btn-clear").addEventListener("click", clearAll);
  $("#btn-export-json").addEventListener("click", exportJSON);
  $("#btn-export-csv").addEventListener("click", exportCSV);

  // Grad-CAM controls
  $("#gradcam-mode-toggle").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-mode]");
    if (!btn) return;
    state.gradcamMode = btn.dataset.mode;
    $$("#gradcam-mode-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.results[state.activeIndex]) renderGradcam(state.results[state.activeIndex]);
  });

  $("#opacity-slider").addEventListener("input", (e) => {
    state.heatmapOpacity = Number(e.target.value);
    $("#opacity-value").textContent = `${state.heatmapOpacity}%`;
    const layer = $("#gradcam-heat-layer");
    if (layer) layer.style.opacity = (state.heatmapOpacity / 100).toFixed(2);
  });

  $("#gradcam-class-select").addEventListener("change", (e) => {
    recomputeGradcamForClass(e.target.value || null);
  });

  // Lightbox
  $("#lightbox-close").addEventListener("click", closeLightbox);
  $("#lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") closeLightbox();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });
}

bindEvents();
applyTranslations();
fetchHealth();
fetchModelInfo();
