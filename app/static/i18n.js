/**
 * Bilingual translations (English / Bahasa Indonesia) for the Leukemia ALL Research Demo.
 * All medical disclaimers, limitations, and statistical notes strictly reflect the team handoff.
 */
export const TRANSLATIONS = {
  en: {
    brand_title: "Leukemia ALL Subtype Classifier",
    brand_subtitle: "ResNet50 Research Prototype · Peripheral Blood Smear Analysis",
    tab_inference: "Inference & Grad-CAM",
    tab_evaluation: "Evaluation & Transparency",
    status_ready: "Model Ready",
    status_loading: "Checking Model…",
    status_degraded: "Weights Unavailable",

    disclaimer_badge: "Research Prototype Only",
    disclaimer_text:
      "Not a clinical diagnostic tool. Trained on 224×224 peripheral blood smear images from a single hospital source (89 patients). External clinical validation is required before any medical use.",

    upload_title: "Blood Smear Image Input",
    upload_subtitle: "Upload one or up to 12 microscopy images (JPG, PNG, BMP, TIFF, WebP · max 10 MB each)",
    dropzone_prompt: "Drag & drop blood smear image(s) here",
    dropzone_hint: "or click to browse · you can also paste from clipboard (Ctrl+V)",
    option_gradcam: "Compute Grad-CAM attention heatmap (ResNet50 layer4)",
    btn_analyze: "Analyze Image",
    btn_analyze_many: "Analyze {n} Images",
    btn_analyzing: "Running Inference…",
    btn_clear: "Clear",

    scope_title: "Expected Input Domain & OOD Notice",
    scope_body:
      "This ResNet50 model was trained strictly on Original RGB peripheral blood smear images resized to 224×224 px (Kaggle mehradaria/leukemia). Everyday photos, segmented masks, or images from different microscopes/stains are out-of-distribution (OOD) and may yield unreliable scores.",

    empty_title: "Ready for Peripheral Blood Smear Analysis",
    empty_desc:
      "Upload a microscopy image on the left to inspect all four class softmax scores, the validation-calibrated manual review gate, and an interactive ResNet50 Grad-CAM heatmap.",
    step_1_title: "1. Preprocess",
    step_1_desc: "RGB conversion, 224×224 resize, ImageNet normalization.",
    step_2_title: "2. ResNet50 Inference",
    step_2_desc: "4-class softmax across Benign, Early Pre-B, Pre-B, and Pro-B.",
    step_3_title: "3. Val-Calibrated Review Gate",
    step_3_desc: "Flags low-confidence or narrow-margin predictions for manual review.",
    step_4_title: "4. Grad-CAM Inspection",
    step_4_desc: "Interactive layer4 activation overlay + bottom-right corner ratio.",

    queue_title: "Analyzed Batch ({n})",
    export_json: "Export JSON",
    export_csv: "Export CSV",
    batch_malignant: "Malignant",
    batch_benign: "Benign",
    batch_review: "Needs Review",

    verdict_malignant: "Malignant Subtype",
    verdict_benign: "Benign (Non-Malignant)",
    verdict_top_score: "Top Softmax Score",
    verdict_margin: "Top-1 / Top-2 Margin",
    verdict_latency: "Latency",
    verdict_resolution: "Original Size",

    review_title: "Manual Hematologist Review Recommended",
    review_ok_title: "Above Validation Review Threshold",
    review_ok_desc:
      "Top softmax score ≥ {thr}% and margin ≥ {margin}%. Still requires clinical confirmation; model outputs are not diagnostic.",
    reason_low_confidence: "Top softmax score is below the validation-derived threshold ({thr}%).",
    reason_narrow_margin: "Small gap between top-1 and runner-up class ({runner}, margin < {margin}%).",
    reason_benign_with_elevated_early_score:
      "Benign predicted with elevated Early Pre-B score (≥ 15%). Historically, Early Pre-B misclassified as Benign is the primary clinically critical error mode.",

    warn_grayscale_input: "Input image is grayscale; model expects RGB stained blood smears.",
    warn_unusual_aspect_ratio: "Unusual aspect ratio detected; resizing to 224×224 may distort cell morphology.",
    warn_low_resolution_input: "Low input resolution (< 100 px) may reduce cellular detail.",

    probs_title: "All-Class Softmax Scores",
    probs_threshold_label: "Val Review Threshold ({thr}%)",
    probs_binary_benign: "Benign Score",
    probs_binary_malignant: "Combined Malignant Score",
    probs_uncalibrated_note:
      "Important: Training used label smoothing (0.1), which compresses peak softmax values. Treat these as uncalibrated model scores, not calibrated clinical probabilities.",

    gradcam_title: "Grad-CAM Visual Attention (ResNet50 · layer4)",
    gradcam_disabled: "Grad-CAM was disabled for this inference run.",
    gradcam_mode_overlay: "Interactive Overlay",
    gradcam_mode_side: "Side-by-Side",
    gradcam_opacity: "Heatmap Opacity",
    gradcam_explain_class: "Explain Class:",
    gradcam_explain_predicted: "Predicted Class",
    gradcam_original_label: "Preprocessed Input (224×224)",
    gradcam_overlay_label: "Grad-CAM Overlay ({cls})",
    gradcam_corner_ratio: "Bottom-Right Corner Ratio:",
    gradcam_corner_help: "1.00× = average attention; checks whether heat concentrates on scale-bar corner.",
    gradcam_caveat:
      "Grad-CAM heatmaps are indicative visual cues showing salient spatial regions, not proof of biological understanding or diagnostic reasoning.",

    class_names: {
      Benign: "Benign (Hematogones)",
      Early: "Early Pre-B ALL",
      Pre: "Pre-B ALL",
      Pro: "Pro-B ALL",
    },

    // Evaluation & Transparency tab
    eval_intro_title: "Model Evaluation & Scientific Transparency",
    eval_intro_desc:
      "Every metric and figure below is loaded directly from the repository's committed run artifacts (runs/). No numbers are fabricated or tuned on the test split.",
    eval_models_title: "Four-Model Benchmark (Final Test n = 469 · Validation n = 477)",
    eval_stat_note:
      "Statistical interpretation: Differences between models are only 1–5 images on the test set with overlapping 95% confidence intervals, and rankings shift between validation and test. Do not claim any single model is strictly best. ResNet50 was selected for the demo for its strong performance and clean convolutional Grad-CAM resolution.",
    col_model: "Model",
    col_val_acc: "Val Acc",
    col_test_acc: "Test Acc",
    col_test_f1: "Test Macro-F1",
    col_test_auc: "Test AUC",
    col_test_err: "Errors (of 469)",
    col_test_sens: "Malignant Sens.",
    col_test_spec: "Benign Spec.",

    eval_threshold_title: "Validation-Calibrated Review Threshold",
    eval_threshold_desc:
      "Derived strictly from runs/resnet50/eval_val/predictions.csv (n = {n_val}), never from the test split.",
    eval_thr_errors: "Validation Errors",
    eval_thr_max_err: "Highest Error Confidence",
    eval_thr_caught: "Errors Caught at Cutoff",
    eval_thr_rate: "Overall Val Review Rate",

    eval_dataset_title: "Dataset & Cluster-Based Split (30 Clusters / Class)",
    eval_dataset_desc:
      "Kaggle mehradaria/leukemia (Original RGB, 3,256 images, 89 reported patients, no patient IDs). Whole ImageNet-ResNet50 embedding clusters were assigned to train/val/test (seed 177) to reduce patient leakage.",
    col_class: "Class",
    col_total: "Total",
    col_train: "Train",
    col_val: "Val",
    col_test: "Test",

    eval_occlusion_title: "Corner-Occlusion Sanity Check (ResNet50 · Val n = 477)",
    eval_occlusion_desc:
      "Masking the bottom-right corner (34×34 px where scale bars appear) changed 1 prediction vs 0–4 in control corners (tl, tr, bl), showing no special reliance on the scale-bar marker itself. Overall image style/staining cannot yet be ruled out.",
    col_mask: "Masked Corner",
    col_occ_acc: "Accuracy",
    col_occ_changed: "Changed Preds",
    col_occ_wrong: "Newly Wrong",
    col_occ_right: "Newly Right",

    eval_figures_title: "Committed Evaluation Figures (ResNet50)",
    fig_test_confusion_matrix: "Final Test Confusion Matrix (n = 469)",
    fig_test_roc_curve: "Final Test ROC Curves (One-vs-Rest)",
    fig_training_curves: "Two-Stage Transfer Learning Curves",
    fig_gradcam_samples: "Validation Grad-CAM — Correct Samples",
    fig_gradcam_errors: "Validation Grad-CAM — Misclassified Cases",

    eval_limitations_title: "Mandatory Limitations & Clinical Scope",
    limitations: [
      "Single-hospital dataset (89 reported patients): high test accuracy does not prove generalization to new patients, hospitals, staining protocols, or microscopes.",
      "Cluster-based splitting approximates patient-level splitting; cross-split similarity decreased (centered NN similarity ~0.81 → ~0.77), but zero patient leakage is not guaranteed.",
      "Very high accuracy across all four architectures (including a small from-scratch Custom CNN) suggests the task may be relatively clean or contain shared non-biological visual cues not yet exhausted by grayscale/color ablation.",
      "Benign test support is small (n = 67), so specificity carries wider statistical uncertainty (95% lower bound ~0.946 for 67/67).",
      "Not a diagnostic medical device: intended strictly for academic research and educational demonstration; clinical deployment requires prospective external validation.",
    ],

    err_generic: "Analysis failed. Please check that the file is a valid image.",
  },

  id: {
    brand_title: "Klasifikasi Subtipe Leukemia ALL",
    brand_subtitle: "Prototipe Riset ResNet50 · Analisis Citra Apusan Darah Tepi",
    tab_inference: "Inferensi & Grad-CAM",
    tab_evaluation: "Evaluasi & Transparansi",
    status_ready: "Model Siap",
    status_loading: "Memeriksa Model…",
    status_degraded: "Bobot Tidak Tersedia",

    disclaimer_badge: "Khusus Prototipe Riset",
    disclaimer_text:
      "Bukan alat diagnosis klinis. Model dilatih pada citra apusan darah tepi 224×224 dari satu rumah sakit (89 pasien). Validasi klinis dan data eksternal wajib dilakukan sebelum penggunaan medis.",

    upload_title: "Input Citra Apusan Darah",
    upload_subtitle: "Unggah 1 hingga 12 citra mikroskop (JPG, PNG, BMP, TIFF, WebP · maks. 10 MB/file)",
    dropzone_prompt: "Seret & lepaskan citra apusan darah di sini",
    dropzone_hint: "atau klik untuk memilih file · dapat juga tempel dari clipboard (Ctrl+V)",
    option_gradcam: "Hitung peta panas Grad-CAM (ResNet50 layer4)",
    btn_analyze: "Analisis Citra",
    btn_analyze_many: "Analisis {n} Citra",
    btn_analyzing: "Menjalankan Inferensi…",
    btn_clear: "Bersihkan",

    scope_title: "Domain Masukan & Peringatan Out-of-Distribution",
    scope_body:
      "Model ResNet50 ini dilatih khusus pada citra RGB Original apusan darah tepi 224×224 px (Kaggle mehradaria/leukemia). Foto biasa, citra tersegmentasi, atau gambar dari mikroskop/pewarnaan berbeda berada di luar distribusi (OOD) dan hasilnya tidak dapat diandalkan.",

    empty_title: "Siap Menganalisis Citra Apusan Darah Tepi",
    empty_desc:
      "Unggah citra mikroskop di sebelah kiri untuk melihat skor softmax keempat kelas, penanda tinjauan manual berbasis validasi, dan visualisasi interaktif Grad-CAM ResNet50.",
    step_1_title: "1. Prapemrosesan",
    step_1_desc: "Konversi RGB, ubah ukuran 224×224, normalisasi ImageNet.",
    step_2_title: "2. Inferensi ResNet50",
    step_2_desc: "Skor softmax 4 kelas: Benign, Early Pre-B, Pre-B, dan Pro-B.",
    step_3_title: "3. Ambang Tinjauan (Val)",
    step_3_desc: "Menandai prediksi berkeyakinan rendah atau selisih tipis untuk ditinjau.",
    step_4_title: "4. Inspeksi Grad-CAM",
    step_4_desc: "Overlay aktivasi layer4 interaktif + rasio perhatian pojok kanan bawah.",

    queue_title: "Batch Dianalisis ({n})",
    export_json: "Unduh JSON",
    export_csv: "Unduh CSV",
    batch_malignant: "Ganas",
    batch_benign: "Jinak",
    batch_review: "Perlu Ditinjau",

    verdict_malignant: "Subtipe Ganas (Malignant)",
    verdict_benign: "Jinak (Benign / Non-Ganas)",
    verdict_top_score: "Skor Softmax Tertinggi",
    verdict_margin: "Selisih Top-1 / Top-2",
    verdict_latency: "Latensi",
    verdict_resolution: "Resolusi Asli",

    review_title: "Perlu Ditinjau Manual oleh Tenaga Ahli",
    review_ok_title: "Di Atas Ambang Tinjauan Validasi",
    review_ok_desc:
      "Skor softmax tertinggi ≥ {thr}% dan selisih ≥ {margin}%. Tetap wajib dikonfirmasi secara klinis; hasil model bukan diagnosis.",
    reason_low_confidence: "Skor softmax tertinggi di bawah ambang yang ditetapkan dari split validasi ({thr}%).",
    reason_narrow_margin: "Selisih skor kelas teratas dan kedua terlalu dekat ({runner}, selisih < {margin}%).",
    reason_benign_with_elevated_early_score:
      "Diprediksi Benign namun skor Early Pre-B cukup tinggi (≥ 15%). Secara klinis, Early Pre-B terbaca Benign adalah kesalahan paling berisiko pada evaluasi.",

    warn_grayscale_input: "Citra masukan berupa grayscale; model dilatih pada apusan darah RGB berwarna.",
    warn_unusual_aspect_ratio: "Rasio aspek tidak biasa; pengubahan ukuran ke 224×224 dapat mendistorsi bentuk sel.",
    warn_low_resolution_input: "Resolusi citra rendah (< 100 px) dapat mengurangi detail morfologi sel.",

    probs_title: "Skor Softmax Keempat Kelas",
    probs_threshold_label: "Ambang Tinjauan Val ({thr}%)",
    probs_binary_benign: "Skor Jinak (Benign)",
    probs_binary_malignant: "Skor Ganas Gabungan",
    probs_uncalibrated_note:
      "Catatan penting: Training menggunakan label smoothing (0,1) yang menekan nilai softmax maksimum. Angka ini adalah skor model yang belum terkalibrasi, bukan probabilitas klinis terkalibrasi.",

    gradcam_title: "Visualisasi Perhatian Grad-CAM (ResNet50 · layer4)",
    gradcam_disabled: "Grad-CAM dinonaktifkan pada proses inferensi ini.",
    gradcam_mode_overlay: "Overlay Interaktif",
    gradcam_mode_side: "Berdampingan",
    gradcam_opacity: "Opasitas Peta Panas",
    gradcam_explain_class: "Jelaskan Kelas:",
    gradcam_explain_predicted: "Kelas Prediksi",
    gradcam_original_label: "Citra Prapemrosesan (224×224)",
    gradcam_overlay_label: "Overlay Grad-CAM ({cls})",
    gradcam_corner_ratio: "Rasio Pojok Kanan-Bawah:",
    gradcam_corner_help: "1,00× = perhatian rata-rata; mengecek apakah panas terpusat di pojok penanda skala.",
    gradcam_caveat:
      "Peta panas Grad-CAM bersifat indikatif untuk melihat area spasial yang diperhatikan jaringan, bukan bukti pemahaman biologis atau dasar diagnosis.",

    class_names: {
      Benign: "Benign (Hematogones)",
      Early: "Early Pre-B ALL",
      Pre: "Pre-B ALL",
      Pro: "Pro-B ALL",
    },

    // Evaluation & Transparency tab
    eval_intro_title: "Evaluasi Model & Transparansi Ilmiah",
    eval_intro_desc:
      "Seluruh metrik dan grafik di bawah dibaca langsung dari berkas hasil run di repositori (runs/). Tidak ada angka yang direkayasa atau disetel dari test set.",
    eval_models_title: "Perbandingan 4 Model (Final Test n = 469 · Validasi n = 477)",
    eval_stat_note:
      "Interpretasi statistik: Selisih antar model hanya 1–5 gambar pada test set dengan rentang kepercayaan 95% yang tumpang tindih, dan peringkat berubah antara validasi dan test. Jangan menyimpulkan satu model 'terbaik'. ResNet50 dipilih untuk demo karena kinerja kuat dan resolusi Grad-CAM konvolusional yang jelas.",
    col_model: "Model",
    col_val_acc: "Akurasi Val",
    col_test_acc: "Akurasi Test",
    col_test_f1: "Macro-F1 Test",
    col_test_auc: "AUC Test",
    col_test_err: "Salah (dari 469)",
    col_test_sens: "Sensitivitas Ganas",
    col_test_spec: "Spesifisitas Benign",

    eval_threshold_title: "Ambang Tinjauan Berbasis Validasi",
    eval_threshold_desc:
      "Ditetapkan ketat dari runs/resnet50/eval_val/predictions.csv (n = {n_val}), BUKAN dari test set.",
    eval_thr_errors: "Kesalahan di Val",
    eval_thr_max_err: "Keyakinan Tertinggi Kesalahan",
    eval_thr_caught: "Kesalahan Tertangkap Ambang",
    eval_thr_rate: "Rasio Tinjauan Val",

    eval_dataset_title: "Dataset & Split per Kluster (30 Kluster / Kelas)",
    eval_dataset_desc:
      "Kaggle mehradaria/leukemia (citra RGB Original, 3.256 citra, 89 pasien menurut dokumentasi, tanpa ID pasien). Seluruh kluster embedding ResNet50 ImageNet dibagi ke train/val/test (seed 177) untuk menekan kebocoran pasien.",
    col_class: "Kelas",
    col_total: "Total",
    col_train: "Train",
    col_val: "Val",
    col_test: "Test",

    eval_occlusion_title: "Tes Penutupan Pojok (ResNet50 · Val n = 477)",
    eval_occlusion_desc:
      "Menutup pojok kanan bawah (34×34 px lokasi penanda skala) hanya mengubah 1 prediksi dibandingkan 0–4 pada pojok kontrol (tl, tr, bl), sehingga tidak ada bukti model bergantung pada penanda skala itu sendiri. Pengaruh gaya citra keseluruhan (latar/pewarnaan) belum dapat dikesampingkan.",
    col_mask: "Pojok Ditutup",
    col_occ_acc: "Akurasi",
    col_occ_changed: "Prediksi Berubah",
    col_occ_wrong: "Menjadi Salah",
    col_occ_right: "Menjadi Benar",

    eval_figures_title: "Bukti Visual Evaluasi (ResNet50)",
    fig_test_confusion_matrix: "Confusion Matrix Final Test (n = 469)",
    fig_test_roc_curve: "Kurva ROC Final Test (One-vs-Rest)",
    fig_training_curves: "Kurva Training Transfer Learning Dua Tahap",
    fig_gradcam_samples: "Grad-CAM Validasi — Contoh Benar",
    fig_gradcam_errors: "Grad-CAM Validasi — Kasus Salah Klasifikasi",

    eval_limitations_title: "Limitasi Wajib & Batasan Klinis",
    limitations: [
      "Dataset berasal dari satu rumah sakit (89 pasien); akurasi tinggi bukan bukti generalisasi ke pasien, rumah sakit, pewarnaan, atau mikroskop baru.",
      "Split per kluster hanya mendekati split per pasien; kemiripan val/test ke train turun (kemiripan terpusat ~0,81 → ~0,77), namun kebocoran tidak dijamin nol.",
      "Akurasi sangat tinggi di keempat arsitektur (termasuk Custom CNN kecil dari nol) mengisyaratkan tugas relatif bersih atau terdapat petunjuk visual non-biologis yang belum diuji tuntas (tes grayscale/warna belum dilakukan).",
      "Jumlah sampel Benign pada test set terbatas (n = 67), sehingga spesifisitas memiliki ketidakpastian statistik lebih lebar (batas bawah 95% ~0,946 untuk 67/67).",
      "Bukan alat diagnosis medis: ditujukan murni sebagai alat bantu riset dan demonstrasi akademik; penerapan klinis memerlukan validasi prospektif eksternal.",
    ],

    err_generic: "Analisis gagal. Pastikan berkas yang diunggah adalah citra yang valid.",
  },
};
