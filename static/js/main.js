(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const chartColors = ["#20a895", "#59c8bd", "#7d9de5", "#a48be4", "#e7ae65", "#e1788c"];

  function toast(message, kind = "") {
    const region = $("#toast-region");
    if (!region) return;
    const item = document.createElement("div");
    item.className = `toast ${kind}`;
    item.textContent = message;
    region.append(item);
    window.setTimeout(() => item.remove(), 4200);
  }

  async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error(`The server returned an unreadable response (${response.status}).`);
    }
    if (!response.ok) {
      const error = new Error(payload.error || payload.message || `Request failed (${response.status}).`);
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  function renderBarChart(canvas, labels, values, colors, horizontal = true) {
    if (!canvas || typeof Chart === "undefined") return null;
    return new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [{
          data: values,
          backgroundColor: colors,
          borderRadius: 4,
          borderSkipped: false,
          barThickness: "flex",
          maxBarThickness: 18,
        }],
      },
      options: {
        indexAxis: horizontal ? "y" : "x",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#102b3c",
            padding: 10,
            titleFont: { family: "Manrope", size: 10 },
            bodyFont: { family: "DM Mono", size: 9 },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            grid: { color: "#edf1f2", drawBorder: false },
            ticks: { color: "#829198", font: { family: "DM Mono", size: 8 } },
          },
          y: {
            grid: { display: false, drawBorder: false },
            ticks: { color: "#657b85", font: { family: "Manrope", size: 9 } },
          },
        },
      },
    });
  }

  function initPredictionAndStructurePage() {
    const form = $("#pdb-upload-form");
    if (!form) return;

    const fileInput = $("#pdb-file");
    const dropzone = $("#pdb-dropzone");
    const button = $("#pdb-predict-button");
    const uploadError = $("#pdb-upload-error");
    const resultSection = $("#pdb-results");
    const maxFileSize = 10 * 1024 * 1024;
    const extensions = [".pdb", ".ent", ".cif", ".mmcif"];

    let requestVersion = 0;
    let viewer = null;
    let initialViewerView = null;
    let structureText = "";
    let structureFormat = "pdb";
    let compositionChart = null;
    let bFactorChart = null;
    let reportPayload = null;

    const setText = (id, value) => {
      const element = document.getElementById(id);
      if (element) element.textContent = value;
    };
    const supported = (file) => extensions.some((ext) => file.name.toLowerCase().endsWith(ext));
    const showUploadError = (text) => {
      uploadError.textContent = text;
      uploadError.hidden = false;
    };
    const formatCount = (value) => (
      Number.isFinite(value) ? Number(value).toLocaleString() : "N/A"
    );
    const formatMetric = (value, digits = 2) => (
      Number.isFinite(value) ? Number(value).toFixed(digits) : "N/A"
    );
    const resetButton = () => {
      button.innerHTML = '<i class="fa-solid fa-flask"></i> Predict Protein';
    };

    const selectFile = (file) => {
      uploadError.hidden = true;
      resultSection.hidden = true;
      button.disabled = true;
      if (!file) return;
      setText("pdb-file-label", file.name);
      if (!supported(file)) {
        setText("pdb-file-subtitle", "Choose .pdb, .ent, .cif or .mmcif");
        showUploadError("Supported structure formats are .pdb, .ent, .cif and .mmcif.");
        return;
      }
      if (!file.size) {
        setText("pdb-file-subtitle", "This file is empty");
        showUploadError("The selected protein structure file is empty.");
        return;
      }
      if (file.size > maxFileSize) {
        setText("pdb-file-subtitle", "File exceeds the 10 MB limit");
        showUploadError("The protein structure file exceeds the 10 MB upload limit.");
        return;
      }
      setText("pdb-file-subtitle", `${(file.size / 1024).toFixed(1)} KB · ready`);
      button.disabled = false;
    };

    fileInput.addEventListener("change", () => {
      requestVersion += 1;
      selectFile(fileInput.files[0]);
      resetButton();
    });
    ["dragenter", "dragover"].forEach((name) => dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag-over");
    }));
    ["dragleave", "drop"].forEach((name) => dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag-over");
      if (name === "drop" && event.dataTransfer.files.length) {
        fileInput.files = event.dataTransfer.files;
        fileInput.dispatchEvent(new Event("change"));
      }
    }));

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      uploadError.hidden = true;
      const file = fileInput.files[0];
      if (!file) {
        showUploadError("Choose a protein structure file before starting.");
        return;
      }
      if (!supported(file)) {
        showUploadError("Supported structure formats are .pdb, .ent, .cif and .mmcif.");
        return;
      }
      if (!file.size || file.size > maxFileSize) {
        showUploadError(!file.size
          ? "The selected protein structure file is empty."
          : "The protein structure file exceeds the 10 MB upload limit.");
        return;
      }

      const version = ++requestVersion;
      reportPayload = null;
      button.disabled = true;
      button.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Predicting…';
      resultSection.hidden = true;

      try {
        const formData = new FormData();
        formData.append("file", file);
        const payload = await requestJson("/api/pdb/analyze", { method: "POST", body: formData });
        if (version !== requestVersion) return;
        validateAnalysisPayload(payload);
        structureText = await file.text();
        structureFormat = /\.(cif|mmcif)$/i.test(file.name) ? "cif" : "pdb";
        renderPredictionResult(payload);
        renderStructureInfo(payload);
        reportPayload = payload;
        resultSection.hidden = false;
        await new Promise((resolve) => requestAnimationFrame(resolve));
        renderPdbCharts(payload.analysis);
        initializeViewer();
        resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
      } catch (error) {
        if (version === requestVersion) showUploadError(error.message);
      } finally {
        if (version === requestVersion) {
          button.disabled = false;
          resetButton();
        }
      }
    });

    function validateAnalysisPayload(payload) {
      const result = payload && payload.analysis;
      if (
        !payload
        || typeof payload.filename !== "string"
        || !Number.isFinite(payload.file_size)
        || !result
        || !Array.isArray(result.chains)
        || !Array.isArray(result.chain_ids)
        || !result.alpha_carbon_coordinates
        || !Array.isArray(result.alpha_carbon_coordinates.items)
        || !result.b_factor_statistics
        || !result.occupancy_statistics
        || !result.residues
        || !Array.isArray(result.residues.items)
      ) {
        throw new Error("The server returned an incomplete structure-analysis response.");
      }
    }

    function renderPredictionResult(payload) {
      const status = payload?.classification;
      const pill = $("#prediction-status-pill");
      setText("result-filename", payload?.filename || "N/A");

      if (!status || typeof status !== "object") {
        setText("prediction-class-heading", "Prediction unavailable");
        setText("result-predicted-class", "Not available");
        setText("prediction-message", "The server did not return model status. Restart app.py and try again.");
        if (pill) {
          pill.textContent = "UNAVAILABLE";
          pill.className = "pill pill-neutral";
        }
        return;
      }

      if (status.model_loaded && status.prediction_available && status.predicted_class) {
        setText("prediction-class-heading", status.predicted_class);
        setText("result-predicted-class", status.predicted_class);
        setText(
          "prediction-message",
          `ProPedia exact-record prediction using ${status.record_id || "the matching dataset record"} and the saved 69-feature Random Forest and imputer.`,
        );
        if (pill) {
          pill.textContent = "PREDICTED";
          pill.className = "pill pill-success";
        }
        toast(`Predicted classification: ${status.predicted_class}`, "success");
        return;
      }

      setText("prediction-class-heading", "Prediction unavailable");
      setText("result-predicted-class", "Not available");
      setText(
        "prediction-message",
        status.message
          || "No exact ProPedia record matched this PDB ID and chain pair; no prediction was made.",
      );
      if (pill) {
        pill.textContent = status.status === "no_match" ? "NO EXACT MATCH" : (status.model_loaded ? "NO PREDICTION" : "MODEL ERROR");
        pill.className = "pill pill-neutral";
      }
    }

    function renderStructureInfo(payload) {
      const result = payload.analysis;
      setText("pdb-result-filename", `Protein Structure Information — ${payload.filename}`);
      setText("pdb-result-scope", `Structure metrics: first model · total atoms: all models · ${formatCount(payload.file_size)} bytes`);
      setText("pdb-id", result.pdb_id || "N/A");
      setText("pdb-resolution", Number.isFinite(result.resolution) ? `${Number(result.resolution).toFixed(2)} Å` : "N/A");
      setText("pdb-method", result.structure_method || "N/A");
      setText("pdb-header-class", result.classification || "N/A");
      setText("pdb-deposition-date", result.deposition_date || "N/A");
      setText("pdb-title", result.title || "N/A");
      setText("pdb-sequence-length", formatCount(result.sequence_length));
      setText("pdb-chain-count", formatCount(result.protein_chain_count));
      setText("pdb-chain-ids", result.chain_ids.length ? result.chain_ids.join(", ") : "N/A");
      const chainCountMessage = $("#pdb-chain-count-message");
      chainCountMessage.hidden = !result.chain_information_message;
      chainCountMessage.textContent = result.chain_information_message || "";
      setText("pdb-residue-count", formatCount(result.total_residue_count));
      setText("pdb-atom-count", formatCount(result.total_atom_count));
      setText("pdb-molecular-weight", Number.isFinite(result.total_molecular_weight_da)
        ? `${Number(result.total_molecular_weight_da).toLocaleString(undefined, { maximumFractionDigits: 1 })} Da`
        : "N/A");
      setText("pdb-alpha-carbon-count", formatCount(result.alpha_carbon_coordinates.total_count));
      setText("pdb-backbone-coverage", Number.isFinite(result.backbone_completeness_percent)
        ? `${formatCount(result.complete_backbone_residue_count)} / ${formatCount(result.total_residue_count)} (${Number(result.backbone_completeness_percent).toFixed(1)}%)`
        : "N/A");
      setText("pdb-mean-bfactor", formatMetric(result.b_factor_statistics.mean));
      setText("pdb-bfactor-range", result.b_factor_statistics.count
        ? `${formatMetric(result.b_factor_statistics.min)}–${formatMetric(result.b_factor_statistics.max)} Å² · ${formatCount(result.b_factor_statistics.count)} atoms`
        : "N/A");
      setText("pdb-mean-occupancy", formatMetric(result.occupancy_statistics.mean, 3));
      setText("pdb-occupancy-range", result.occupancy_statistics.count
        ? `${formatMetric(result.occupancy_statistics.min, 3)}–${formatMetric(result.occupancy_statistics.max, 3)} · ${formatCount(result.occupancy_statistics.count)} atoms`
        : "N/A");
      setText("pdb-partial-occupancy", result.occupancy_statistics.count
        ? `${formatCount(result.partial_occupancy_atom_count)} / ${formatCount(result.occupancy_statistics.count)}`
        : "N/A");

      $("#pdb-chain-list").replaceChildren(...result.chains.map((chain) => {
        const card = document.createElement("section");
        card.className = "pdb-chain-card";
        const header = document.createElement("div");
        header.className = "pdb-chain-head";
        const name = document.createElement("b");
        name.className = "pdb-chain-name";
        name.textContent = `CHAIN ${chain.display_id}`;
        const count = document.createElement("span");
        count.className = "pdb-chain-residues";
        count.textContent = `Sequence length ${formatCount(chain.sequence_length)}`;
        const sequence = document.createElement("pre");
        sequence.className = "pdb-sequence";
        sequence.textContent = chain.sequence;
        const mass = document.createElement("p");
        mass.className = "pdb-chain-mass";
        mass.textContent = `Theoretical molecular weight: ${Number.isFinite(chain.molecular_weight_da)
          ? `${Number(chain.molecular_weight_da).toLocaleString(undefined, { maximumFractionDigits: 1 })} Da`
          : "N/A"}`;
        const properties = document.createElement("dl");
        properties.className = "pdb-sequence-properties";
        const propertyLabels = {
          isoelectric_point: "Isoelectric point",
          gravy: "GRAVY",
          instability_index: "Instability index",
          aromaticity: "Aromaticity",
        };
        Object.entries(propertyLabels).forEach(([key, label]) => {
          const term = document.createElement("dt");
          term.textContent = label;
          const value = document.createElement("dd");
          value.textContent = formatMetric(chain.sequence_properties?.[key], 3);
          properties.append(term, value);
        });
        header.append(name, count);
        card.append(header, sequence, mass, properties);
        return card;
      }));
      renderAlphaCarbonTable(result.alpha_carbon_coordinates);
    }

    function renderPdbCharts(result) {
      const standard = "ACDEFGHIKLMNPQRSTVWY".split("");
      const composition = Object.fromEntries(standard.map((aa) => [aa, 0]));
      const other = {};
      result.chains.forEach((chain) => {
        Object.entries(chain.amino_acid_composition.counts).forEach(([aa, count]) => {
          if (Object.prototype.hasOwnProperty.call(composition, aa)) {
            composition[aa] += count;
          } else {
            other[aa] = (other[aa] || 0) + count;
          }
        });
      });

      if (compositionChart) compositionChart.destroy();
      const counts = $("#pdb-composition-counts");
      counts.replaceChildren(...standard.map((aa) => {
        const term = document.createElement("dt");
        term.textContent = aa;
        const amount = document.createElement("dd");
        amount.textContent = formatCount(composition[aa]);
        const item = document.createElement("div");
        item.append(term, amount);
        return item;
      }));
      compositionChart = renderBarChart(
        $("#pdb-composition-chart"),
        standard,
        standard.map((aa) => composition[aa]),
        standard.map((_, index) => chartColors[index % chartColors.length]),
        false,
      );
      $("#pdb-composition-chart").hidden = !compositionChart;
      $("#pdb-composition-counts").hidden = false;
      $("#pdb-composition-empty").hidden = Boolean(compositionChart);
      setText("pdb-composition-empty", "The amino-acid chart could not be loaded.");
      const otherEntries = Object.entries(other).sort((a, b) => a[0].localeCompare(b[0]));
      setText("pdb-other-amino-acids", otherEntries.length
        ? `Non-standard or unknown residues: ${otherEntries.map(([name, count]) => `${name} ${formatCount(count)}`).join(" · ")}`
        : "");
      $("#pdb-other-amino-acids").hidden = !otherEntries.length;

      const rows = result.residues.items.filter((residue) => Number.isFinite(residue.mean_b_factor));
      if (bFactorChart) bFactorChart.destroy();
      const canvas = $("#pdb-bfactor-chart");
      const empty = $("#pdb-bfactor-empty");
      if (rows.length && typeof Chart !== "undefined") {
        canvas.hidden = false;
        empty.hidden = true;
        bFactorChart = new Chart(canvas, {
          type: "line",
          data: {
            labels: rows.map((r) => `${r.display_chain_id}:${r.residue_number}${r.insertion_code || ""}`),
            datasets: [{
              data: rows.map((r) => r.mean_b_factor),
              borderColor: "#20a895",
              backgroundColor: "rgba(32, 168, 149, .13)",
              pointRadius: 1,
              borderWidth: 1.5,
              fill: true,
              tension: 0.2,
            }],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { ticks: { maxTicksLimit: 10, color: "#7f9298" }, grid: { display: false } },
              y: { ticks: { color: "#7f9298" }, grid: { color: "#edf1f2" } },
            },
          },
        });
      } else {
        canvas.hidden = true;
        empty.hidden = false;
        empty.textContent = rows.length
          ? "The B-factor chart could not be loaded."
          : "B-factor data is not available for this structure.";
      }
      setText("pdb-bfactor-note", result.residues.truncated
        ? `Showing B-factors for ${formatCount(rows.length)} of ${formatCount(result.residues.total_count)} returned residues.`
        : `${formatCount(rows.length)} residues with available B-factor data.`);
    }

    function renderAlphaCarbonTable(coordinates) {
      const body = $("#pdb-ca-table");
      const rows = coordinates.items.slice(0, 200).map((position) => {
        const row = document.createElement("tr");
        [
          position.display_chain_id,
          `${position.residue_number}${position.insertion_code || ""}`,
          position.amino_acid,
          Number(position.x).toFixed(3),
          Number(position.y).toFixed(3),
          Number(position.z).toFixed(3),
        ].forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = String(value);
          row.append(cell);
        });
        return row;
      });
      body.replaceChildren(...rows);
      setText("pdb-ca-table-summary", coordinates.total_count
        ? `Showing ${formatCount(rows.length)} / ${formatCount(coordinates.total_count)}`
        : "N/A");
      $("#pdb-ca-table-wrap").hidden = rows.length === 0;
      $("#pdb-ca-empty").hidden = rows.length > 0;
      setText("pdb-ca-empty", coordinates.total_count
        ? "Alpha-carbon coordinates are not included in the returned detail."
        : "No alpha-carbon coordinates were available.");
    }

    function initializeViewer() {
      const viewerError = $("#viewer-error");
      viewerError.hidden = true;
      if (!window.$3Dmol) {
        viewerError.textContent = "3Dmol.js could not be loaded. Check the browser's internet connection and reload.";
        viewerError.hidden = false;
        return;
      }
      try {
        if (!viewer) {
          viewer = window.$3Dmol.createViewer($("#pdb-viewer"), {
            backgroundColor: "#091b2b",
            antialias: true,
            // Keep navigation explicit: primary drag rotates, right drag pans,
            // and the wheel zooms (with equivalent touch gestures on mobile).
            mouseControls: "3dmol",
          });
        } else {
          viewer.removeAllModels();
        }
        initialViewerView = null;
        viewer.addModel(structureText, structureFormat);
        // Use the uploaded atom coordinates with a perspective camera so depth
        // remains apparent for elongated structures as well as compact proteins.
        if (typeof viewer.setProjection === "function") viewer.setProjection("perspective");
        applyViewerStyle("cartoon");
        viewer.zoomTo();
        viewer.render();
        viewer.resize();
        requestAnimationFrame(() => {
          if (!viewer) return;
          viewer.resize();
          viewer.zoomTo();
          viewer.render();
          initialViewerView = typeof viewer.getView === "function" ? viewer.getView() : null;
        });
      } catch (error) {
        viewerError.textContent = `The structure was parsed, but the 3D viewer could not render it: ${error.message}`;
        viewerError.hidden = false;
      }
    }

    function applyViewerStyle(styleName) {
      if (!viewer) return;
      const styles = {
        cartoon: { cartoon: { color: "spectrum", style: "oval", thickness: 0.7 } },
        stick: { stick: { radius: 0.18, colorscheme: "Jmol" } },
        sphere: { sphere: { scale: 0.3, colorscheme: "Jmol" } },
      };
      viewer.setStyle({}, styles[styleName]);
      viewer.render();
      document.querySelectorAll("[data-protein-style]").forEach((styleButton) => {
        styleButton.classList.toggle("active", styleButton.dataset.proteinStyle === styleName);
      });
    }

    document.querySelectorAll("[data-protein-style]").forEach((styleButton) => {
      styleButton.addEventListener("click", () => applyViewerStyle(styleButton.dataset.proteinStyle));
    });
    $("#viewer-reset").addEventListener("click", () => {
      if (!viewer) return;
      if (initialViewerView && typeof viewer.setView === "function") {
        viewer.setView(initialViewerView);
      } else {
        viewer.zoomTo();
      }
      viewer.render();
    });
    if ("ResizeObserver" in window) {
      const observer = new ResizeObserver(() => {
        if (viewer) viewer.resize();
      });
      observer.observe($("#pdb-viewer"));
    }

  }

  initPredictionAndStructurePage();
})();
