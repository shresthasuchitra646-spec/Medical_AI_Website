/* ==================================================================
   prediction.js
   Handles the upload form, calls /api/predict to run the model
   server-side, renders the result, and wires up the PDF download
   via /api/download-report.
   ================================================================== */

(function () {
  "use strict";

  const form = document.getElementById("predictForm");
  const datasetSel = document.getElementById("predDataset");
  const modelSel = document.getElementById("predModel");
  const optimizerSel = document.getElementById("predOptimizer");

  const uploadZone = document.getElementById("uploadZone");
  const fileInput = document.getElementById("fileInput");
  const fileNameLabel = document.getElementById("fileNameLabel");

  const predictBtn = document.getElementById("predictBtn");
  const predictError = document.getElementById("predictError");

  const emptyState = document.getElementById("predEmptyState");
  const loadingState = document.getElementById("predLoadingState");
  const resultWrap = document.getElementById("predResult");

  const downloadBtn = document.getElementById("downloadBtn");

  let lastResult = null; // remembers the most recent prediction for the download button

  // ---- upload zone interactions ----
  uploadZone.addEventListener("click", () => fileInput.click());

  ["dragenter", "dragover"].forEach((evt) =>
    uploadZone.addEventListener(evt, (e) => {
      e.preventDefault();
      uploadZone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    uploadZone.addEventListener(evt, (e) => {
      e.preventDefault();
      uploadZone.classList.remove("dragover");
    })
  );
  uploadZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      updateFileLabel();
    }
  });
  fileInput.addEventListener("change", updateFileLabel);

  function updateFileLabel() {
    fileNameLabel.textContent = fileInput.files.length ? `Selected: ${fileInput.files[0].name}` : "";
  }

  // ---- formatting helper (same convention as dashboard.js) ----
  function formatPercent(value) {
    if (value === null || value === undefined || value === "") return "N/A";
    const num = Number(value);
    if (Number.isNaN(num)) return String(value);
    const pct = num <= 1.5 ? num * 100 : num;
    return pct.toFixed(2) + "%";
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function showError(message) {
    predictError.textContent = message;
    predictError.classList.remove("d-none");
  }
  function clearError() {
    predictError.classList.add("d-none");
    predictError.textContent = "";
  }

  // ---- submit: run prediction ----
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    clearError();

    if (!datasetSel.value || !modelSel.value || !optimizerSel.value) {
      showError("Please select a dataset, model and optimizer.");
      return;
    }
    if (!fileInput.files.length) {
      showError("Please choose an X-ray image to upload.");
      return;
    }

    const formData = new FormData();
    formData.append("dataset", datasetSel.value);
    formData.append("model", modelSel.value);
    formData.append("optimizer", optimizerSel.value);
    formData.append("image", fileInput.files[0]);

    predictBtn.disabled = true;
    emptyState.classList.add("d-none");
    resultWrap.classList.add("d-none");
    loadingState.classList.remove("d-none");

    fetch("/api/predict", { method: "POST", body: formData })
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        predictBtn.disabled = false;
        loadingState.classList.add("d-none");

        if (!ok) {
          emptyState.classList.remove("d-none");
          showError(data.error || "Prediction failed.");
          return;
        }
        lastResult = data;
        renderResult(data);
        resultWrap.classList.remove("d-none");
      })
      .catch(() => {
        predictBtn.disabled = false;
        loadingState.classList.add("d-none");
        emptyState.classList.remove("d-none");
        showError("Could not reach the server. Is the Flask app running?");
      });
  });

  function renderResult(data) {
    document.getElementById("resultImage").src = data.image_url;

    const pill = document.getElementById("resultPill");
    const isNormal = /normal/i.test(data.prediction);
    pill.textContent = data.prediction;
    pill.classList.toggle("is-positive", !isNormal);

    document.getElementById("confidenceFill").style.width = `${data.confidence}%`;
    document.getElementById("confidenceText").textContent = `${data.confidence}%`;

    document.getElementById("predMetricAccuracy").textContent = formatPercent(data.metrics.accuracy);
    document.getElementById("predMetricPrecision").textContent = formatPercent(data.metrics.precision);
    document.getElementById("predMetricRecall").textContent = formatPercent(data.metrics.recall);
    document.getElementById("predMetricF1").textContent = formatPercent(data.metrics.f1_score);

    const body = document.getElementById("predClassificationReportBody");
    body.innerHTML = "";
    if (!data.classification_report || data.classification_report.length === 0) {
      body.innerHTML = '<tr><td colspan="5" class="text-mist text-center">No classification_report.txt found.</td></tr>';
    } else {
      data.classification_report.forEach((row) => {
        const tr = document.createElement("tr");
        if (row.label === "accuracy") {
          tr.classList.add("row-accuracy");
          tr.innerHTML = `<td>Accuracy</td><td>&mdash;</td><td>&mdash;</td><td>${formatPercent(row.value)}</td><td>${row.support || ""}</td>`;
        } else {
          tr.innerHTML = `<td>${escapeHtml(row.label)}</td><td>${formatPercent(row.precision)}</td><td>${formatPercent(row.recall)}</td><td>${formatPercent(row.f1_score)}</td><td>${row.support || ""}</td>`;
        }
        body.appendChild(tr);
      });
    }
  }

  // ---- download PDF report ----
  downloadBtn.addEventListener("click", () => {
    if (!lastResult) return;

    const formData = new FormData();
    formData.append("dataset", datasetSel.value);
    formData.append("model", modelSel.value);
    formData.append("optimizer", optimizerSel.value);
    formData.append("prediction", lastResult.prediction);
    formData.append("confidence", lastResult.confidence);
    formData.append("image_filename", lastResult.image_filename);

    downloadBtn.disabled = true;
    downloadBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin me-2"></i>Preparing&hellip;';

    fetch("/api/download-report", { method: "POST", body: formData })
      .then((res) => {
        if (!res.ok) throw new Error("Report generation failed.");
        return res.blob();
      })
      .then((blob) => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "prediction_report.pdf";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      })
      .catch(() => showError("Could not generate the PDF report."))
      .finally(() => {
        downloadBtn.disabled = false;
        downloadBtn.innerHTML = '<i class="fa-solid fa-download me-2"></i>Download Result';
      });
  });
})();
