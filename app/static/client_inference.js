/**
 * Browser-side ResNet50 + exact Grad-CAM inference via ONNX Runtime Web.
 * Used when deployed on a static host (e.g. Hugging Face Static Spaces / GitHub Pages).
 * Produces numerically equivalent logits (< 1e-5) and layer4 Grad-CAM maps to PyTorch best.pt.
 */

const CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"];
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const IMG_SIZE = 224;
const CORNER = 34;
const CONFIDENCE_THRESHOLD = 0.60;
const MARGIN_THRESHOLD = 0.20;
const CACHE_NAME = "leukemia-all-resnet50-v1";

let sessionPromise = null;

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Matplotlib-compatible Jet colormap RGB [0..255] for scalar t in [0, 1]. */
function jetColor(t) {
  const r = clamp01(1.5 - Math.abs(4 * t - 3));
  const g = clamp01(1.5 - Math.abs(4 * t - 2));
  const b = clamp01(1.5 - Math.abs(4 * t - 1));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

async function fetchModelBufferWithProgress(url, onProgress) {
  // Use Cache API if available so repeat visits load instantly
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        onProgress?.(100);
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {
      // Ignore cache errors (e.g. opaque/incognito restrictions)
    }
  }

  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) {
    throw new Error(`Failed to download model (${resp.status} ${resp.statusText})`);
  }

  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress?.(100);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(Math.min(99, Math.round((loaded / total) * 100)));
  }

  const full = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    full.set(c, offset);
    offset += c.byteLength;
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(full.buffer.slice(0), {
          headers: { "Content-Type": "application/octet-stream" },
        })
      );
    } catch {
      // Non-fatal if cache quota exceeded
    }
  }

  onProgress?.(100);
  return full;
}

export async function loadBrowserModel(modelUrl, onProgress) {
  if (sessionPromise) return sessionPromise;

  sessionPromise = (async () => {
    const ort = window.ort;
    if (!ort) {
      throw new Error("ONNX Runtime Web failed to load.");
    }
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    // Single-threaded WASM works reliably in all iframes without COOP/COEP headers
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const modelBytes = await fetchModelBufferWithProgress(modelUrl, onProgress);
    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return session;
  })().catch((err) => {
    sessionPromise = null;
    throw err;
  });

  return sessionPromise;
}

function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not decode image: ${file.name}`));
    };
    img.src = url;
  });
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - maxVal);
    sum += exps[i];
  }
  return Array.from(exps, (v) => v / sum);
}

function renderCamToDataUri(camSlice) {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(IMG_SIZE, IMG_SIZE);
  const d = imgData.data;

  for (let i = 0; i < IMG_SIZE * IMG_SIZE; i++) {
    const [r, g, b] = jetColor(camSlice[i]);
    const p = i * 4;
    d[p] = r;
    d[p + 1] = g;
    d[p + 2] = b;
    d[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL("image/png");
}

function computeCornerRatio(camSlice) {
  let totalSum = 0;
  let cornerSum = 0;
  const start = IMG_SIZE - CORNER;
  for (let y = 0; y < IMG_SIZE; y++) {
    const rowOff = y * IMG_SIZE;
    for (let x = 0; x < IMG_SIZE; x++) {
      const v = camSlice[rowOff + x];
      totalSum += v;
      if (y >= start && x >= start) cornerSum += v;
    }
  }
  const meanAll = totalSum / (IMG_SIZE * IMG_SIZE);
  const meanCorner = cornerSum / (CORNER * CORNER);
  return Number((meanCorner / (meanAll + 1e-8)).toFixed(3));
}

function evaluateReview(probsDict, predClass) {
  const ordered = Object.entries(probsDict).sort((a, b) => b[1] - a[1]);
  const [, top1Prob] = ordered[0];
  const [top2Cls, top2Prob] = ordered[1];
  const margin = top1Prob - top2Prob;

  const reasons = [];
  if (top1Prob < CONFIDENCE_THRESHOLD) reasons.push("low_confidence");
  if (margin < MARGIN_THRESHOLD) reasons.push("narrow_margin");
  if (predClass === "Benign" && (probsDict.Early || 0) >= 0.15) {
    reasons.push("benign_with_elevated_early_score");
  }

  return {
    needs_review: reasons.length > 0,
    confidence: Number(top1Prob.toFixed(4)),
    runner_up_class: top2Cls,
    runner_up_confidence: Number(top2Prob.toFixed(4)),
    margin: Number(margin.toFixed(4)),
    reasons,
    confidence_threshold: CONFIDENCE_THRESHOLD,
    margin_threshold: MARGIN_THRESHOLD,
  };
}

export async function predictFileInBrowser(file, modelUrl, { includeGradcam = true, gradcamClass = null, onProgress } = {}) {
  const session = await loadBrowserModel(modelUrl, onProgress);
  const t0 = performance.now();

  const img = await loadImageElement(file);
  const origW = img.naturalWidth || img.width;
  const origH = img.naturalHeight || img.height;
  if (origW < 16 || origH < 16) {
    throw new Error(`Image dimensions (${origW}x${origH}) are too small; minimum is 16x16.`);
  }

  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);

  const originalPreview = canvas.toDataURL("image/png");
  const rgba = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;

  // Build NCHW Float32 tensor with exact ImageNet normalization + check grayscale
  const plane = IMG_SIZE * IMG_SIZE;
  const tensorData = new Float32Array(3 * plane);
  let isGray = true;
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    if (isGray && (r !== g || g !== b)) isGray = false;
    tensorData[i] = (r / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    tensorData[plane + i] = (g / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    tensorData[2 * plane + i] = (b / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }

  const inputTensor = new window.ort.Tensor("float32", tensorData, [1, 3, IMG_SIZE, IMG_SIZE]);
  const outputs = await session.run({ input: inputTensor });
  const logits = outputs.logits.data;
  const camsAll = outputs.cams.data; // (1, 4, 224, 224)

  const probsArr = softmax(logits);
  const probsDict = {};
  let predIdx = 0;
  for (let i = 0; i < CLASS_NAMES.length; i++) {
    probsDict[CLASS_NAMES[i]] = Number(probsArr[i].toFixed(6));
    if (probsArr[i] > probsArr[predIdx]) predIdx = i;
  }

  const predClass = CLASS_NAMES[predIdx];
  const review = evaluateReview(probsDict, predClass);

  // Cache all 4 class Grad-CAM slices on the result so switching target class is instant
  let gradcam = null;
  let allCams = null;
  if (includeGradcam) {
    allCams = {};
    for (let c = 0; c < CLASS_NAMES.length; c++) {
      const slice = camsAll.subarray(c * plane, (c + 1) * plane);
      allCams[CLASS_NAMES[c]] = {
        original_preview: originalPreview,
        heatmap_image: renderCamToDataUri(slice),
        corner_ratio: computeCornerRatio(slice),
        explained_class: CLASS_NAMES[c],
        target_layer: "layer4",
      };
    }
    const chosen = gradcamClass && allCams[gradcamClass] ? gradcamClass : predClass;
    gradcam = allCams[chosen];
  }

  const aspect = Math.max(origW, origH) / Math.max(Math.min(origW, origH), 1);
  const warnings = [];
  if (isGray) warnings.push("grayscale_input");
  if (aspect > 2.2) warnings.push("unusual_aspect_ratio");
  if (origW < 100 || origH < 100) warnings.push("low_resolution_input");

  const latencyMs = Number((performance.now() - t0).toFixed(2));
  const pBenign = probsArr[0];

  return {
    filename: file.name,
    predicted_class: predClass,
    predicted_index: predIdx,
    is_malignant: predClass !== "Benign",
    confidence: Number(probsArr[predIdx].toFixed(4)),
    probabilities: probsDict,
    binary_summary: {
      benign_score: Number(pBenign.toFixed(4)),
      malignant_score: Number((1.0 - pBenign).toFixed(4)),
    },
    review,
    original_preview: originalPreview,
    gradcam,
    _allCams: allCams,
    diagnostics: {
      original_width: origW,
      original_height: origH,
      original_mode: isGray ? "L" : "RGB",
      aspect_ratio: Number(aspect.toFixed(3)),
      warnings,
    },
    latency_ms: latencyMs,
  };
}
