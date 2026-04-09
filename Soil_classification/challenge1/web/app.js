const imageInput = document.getElementById("imageInput");
const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");
const preview = document.getElementById("preview");
const statusEl = document.getElementById("status");

const resultCard = document.getElementById("resultCard");
const predLabel = document.getElementById("predLabel");
const predConf = document.getElementById("predConf");
const probsEl = document.getElementById("probs");

function setStatus(message, isError = false) {
  statusEl.textContent = message || "";
  statusEl.classList.toggle("error", Boolean(isError));
}

function setButtonsEnabled(hasFile) {
  predictBtn.disabled = !hasFile;
  clearBtn.disabled = !hasFile;
}

function clearUI() {
  imageInput.value = "";
  preview.removeAttribute("src");
  preview.alt = "Selected image preview";
  setButtonsEnabled(false);
  setStatus("");
  resultCard.classList.add("hidden");
  predLabel.textContent = "—";
  predConf.textContent = "—";
  probsEl.innerHTML = "";
}

function pct(x) {
  return `${(x * 100).toFixed(2)}%`;
}

function renderProbabilities(probabilities) {
  const entries = Object.entries(probabilities || {});
  entries.sort((a, b) => b[1] - a[1]);

  probsEl.innerHTML = "";
  for (const [label, value] of entries) {
    const row = document.createElement("div");
    row.className = "barRow";

    const l = document.createElement("div");
    l.className = "barLabel";
    l.textContent = label;

    const outer = document.createElement("div");
    outer.className = "barOuter";
    const inner = document.createElement("div");
    inner.className = "barInner";
    inner.style.width = `${Math.max(0, Math.min(100, value * 100))}%`;
    outer.appendChild(inner);

    const v = document.createElement("div");
    v.className = "barVal";
    v.textContent = pct(value);

    row.appendChild(l);
    row.appendChild(outer);
    row.appendChild(v);

    probsEl.appendChild(row);
  }
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) {
    clearUI();
    return;
  }

  setButtonsEnabled(true);
  setStatus("");
  resultCard.classList.add("hidden");

  const url = URL.createObjectURL(file);
  preview.src = url;
  preview.alt = file.name;
});

clearBtn.addEventListener("click", () => {
  clearUI();
});

predictBtn.addEventListener("click", async () => {
  const file = imageInput.files?.[0];
  if (!file) return;

  predictBtn.disabled = true;
  setStatus("Running model…");

  try {
    const form = new FormData();
    form.append("file", file, file.name);

    const res = await fetch("/predict", {
      method: "POST",
      body: form,
    });

    const payload = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = payload?.detail || `Request failed (${res.status})`;
      throw new Error(msg);
    }

    predLabel.textContent = payload.predicted_label ?? "—";
    predConf.textContent = payload.confidence != null ? pct(payload.confidence) : "—";
    renderProbabilities(payload.probabilities);
    resultCard.classList.remove("hidden");
    setStatus("Done.");
  } catch (e) {
    setStatus(e?.message || "Prediction failed.", true);
  } finally {
    setButtonsEnabled(true);
  }
});

clearUI();

