/* ==================================================================
   dashboard.js
   Talks to the Flask JSON APIs (/api/results, /api/best-combo,
   /api/optimizer-comparison) and fills in the Dashboard page.
   No build step, no framework — plain fetch() + DOM updates.
   ================================================================== */

(function () {
  "use strict";

  // ---- element references ----
  const selDataset = document.getElementById("selDataset");
  const selModel = document.getElementById("selModel");
  const selOptimizer = document.getElementById("selOptimizer");

  const emptyState = document.getElementById("dashEmptyState");
  const loadingState = document.getElementById("dashLoadingState");
  const errorState = document.getElementById("dashErrorState");
  const errorText = document.getElementById("dashErrorText");
  const resultsWrap = document.getElementById("dashResults");

  const bestBanner = document.getElementById("bestComboBanner");
  const bestComboText = document.getElementById("bestComboText");

  const optWrap = document.getElementById("optimizerComparisonWrap");
  const optHead = document.getElementById("optimizerComparisonHead");
  const optBody = document.getElementById("optimizerComparisonBody");
  const optEmpty = document.getElementById("optimizerComparisonEmpty");

  const imageSectionTemplate = document.getElementById("imageSectionTemplate");
  const scanFrameTemplate = document.getElementById("scanFrameTemplate");

  // Friendly display order + titles for each image group key from the backend
  const SECTION_TITLES = {
    training: "Training Accuracy / Loss Curves",
    confusion: "Confusion Matrix",
    roc: "ROC Curve",
    pr: "Precision-Recall Curve",
    misclassified: "Misclassified Cases",
    gradcam: "Grad-CAM Visualizations",
    other: "Other Saved Files",
  };
  const SECTION_ICONS = {
    training: "fa-chart-line",
    confusion: "fa-table-cells",
    roc: "fa-chart-area",
    pr: "fa-chart-area",
    misclassified: "fa-circle-exclamation",
    gradcam: "fa-fire",
    other: "fa-folder-open",
  };

  // ---- small formatting helpers ----
  // Metrics may arrive as a 0-1 fraction (0.934) or already as a
  // percentage (93.4) depending on how the CSV was saved — handle both.
  function formatPercent(value) {
    if (value === null || value === undefined || value === "") return "N/A";
    const num = Number(value);
    if (Number.isNaN(num)) return String(value);
    const pct = num <= 1.5 ? num * 100 : num;
    return pct.toFixed(2) + "%";
  }

  function showOnly(stateEl) {
    [emptyState, loadingState, errorState, resultsWrap].forEach((el) => el.classList.add("d-none"));
    stateEl.classList.remove("d-none");
  }

  // ---- main: load combo results ----
  function maybeLoadResults() {
    const dataset = selDataset.value;
    const model = selModel.value;
    const optimizer = selOptimizer.value;
    if (!dataset || !model || !optimizer) return;

    showOnly(loadingState);

    fetch(`/api/results?dataset=${encodeURIComponent(dataset)}&model=${encodeURIComponent(model)}&optimizer=${encodeURIComponent(optimizer)}`)
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        if (!ok) {
          errorText.textContent = data.error || "Something went wrong loading results.";
          showOnly(errorState);
          return;
        }
        renderResults(data);
        showOnly(resultsWrap);
      })
      .catch(() => {
        errorText.textContent = "Could not reach the server. Is the Flask app running?";
        showOnly(errorState);
      });
  }

  function renderResults(data) {
    // Metric cards
    document.getElementById("metricAccuracy").textContent = formatPercent(data.metrics.accuracy);
    document.getElementById("metricPrecision").textContent = formatPercent(data.metrics.precision);
    document.getElementById("metricRecall").textContent = formatPercent(data.metrics.recall);
    document.getElementById("metricF1").textContent = formatPercent(data.metrics.f1_score);

    // Classification report table
    const body = document.getElementById("classificationReportBody");
    body.innerHTML = "";
    if (!data.classification_report || data.classification_report.length === 0) {
      body.innerHTML = '<tr><td colspan="5" class="text-mist text-center">No classification_report.txt found for this combination.</td></tr>';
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

    // Error analysis
    const errWrap = document.getElementById("errorAnalysisWrap");
    if (data.error_analysis) {
      document.getElementById("errorAnalysisText").textContent = data.error_analysis;
      errWrap.classList.remove("d-none");
    } else {
      errWrap.classList.add("d-none");
    }

    // Image sections
    const container = document.getElementById("imageSections");
    container.innerHTML = "";
    Object.keys(SECTION_TITLES).forEach((key) => {
      const images = data.images[key];
      if (!images || images.length === 0) return;

      const sectionNode = imageSectionTemplate.content.cloneNode(true);
      sectionNode.querySelector(".section-title").innerHTML =
        `<i class="fa-solid ${SECTION_ICONS[key]} me-2 text-scan"></i>${SECTION_TITLES[key]}`;
      const grid = sectionNode.querySelector(".image-grid");

      images.forEach((img) => {
        const frameNode = scanFrameTemplate.content.cloneNode(true);
        const imgEl = frameNode.querySelector("img");
        imgEl.src = img.url;
        imgEl.alt = img.label;
        frameNode.querySelector("figcaption").textContent = img.label;
        grid.appendChild(frameNode);
      });

      container.appendChild(sectionNode);
    });
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // ---- best combo banner ----
  function loadBestCombo() {
    const dataset = selDataset.value;
    if (!dataset) {
      bestBanner.classList.add("d-none");
      return;
    }
    fetch(`/api/best-combo?dataset=${encodeURIComponent(dataset)}`)
      .then((res) => res.json())
      .then((data) => {
        if (!data.best) {
          bestBanner.classList.add("d-none");
          return;
        }
        bestComboText.textContent =
          `${data.best.model} + ${data.best.optimizer} — ${formatPercent(data.best.accuracy)} accuracy on ${dataset}`;
        bestBanner.classList.remove("d-none");
      })
      .catch(() => bestBanner.classList.add("d-none"));
  }

  // ---- optimizer comparison table ----
  function loadOptimizerComparison() {
    const dataset = selDataset.value;
    const model = selModel.value;
    if (!dataset || !model) {
      optWrap.classList.add("d-none");
      return;
    }
    optWrap.classList.remove("d-none");

    fetch(`/api/optimizer-comparison?dataset=${encodeURIComponent(dataset)}&model=${encodeURIComponent(model)}`)
      .then((res) => res.json())
      .then((data) => {
        const rows = data.rows || [];
        if (rows.length === 0) {
          optEmpty.classList.remove("d-none");
          optHead.innerHTML = "";
          optBody.innerHTML = "";
          return;
        }
        optEmpty.classList.add("d-none");

        // Build the header straight from whatever columns the CSV actually has.
        const columns = Object.keys(rows[0]);
        optHead.innerHTML = columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");

        // Try to find a column that looks like "accuracy" to highlight the best row.
        const accuracyCol = columns.find((c) => c.toLowerCase().includes("acc"));
        let bestIdx = -1;
        let bestVal = -Infinity;
        rows.forEach((row, i) => {
          if (!accuracyCol) return;
          const val = Number(row[accuracyCol]);
          if (!Number.isNaN(val) && val > bestVal) {
            bestVal = val;
            bestIdx = i;
          }
        });

        optBody.innerHTML = rows
          .map((row, i) => {
            const cells = columns
              .map((c) => {
                const raw = row[c];
                const isNumeric = raw !== "" && !Number.isNaN(Number(raw)) && c !== columns[0];
                return `<td>${isNumeric ? formatPercent(raw) : escapeHtml(String(raw))}</td>`;
              })
              .join("");
            return `<tr class="${i === bestIdx ? "row-accuracy" : ""}">${cells}</tr>`;
          })
          .join("");
      })
      .catch(() => {
        optEmpty.classList.remove("d-none");
      });
  }

  // ---- wire up events ----
  selDataset.addEventListener("change", () => {
    loadBestCombo();
    loadOptimizerComparison();
    maybeLoadResults();
  });
  selModel.addEventListener("change", () => {
    loadOptimizerComparison();
    maybeLoadResults();
  });
  selOptimizer.addEventListener("change", maybeLoadResults);
})();
