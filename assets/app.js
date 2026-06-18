const state = {
  mlp: null,
  cnn: null,
  seq: null,
  page: "dashboard",
  selectedCnnModel: null,
  selectedTranslation: 0,
};

const format = (value) => Number(value ?? 0).toFixed(4);
const percent = (value) => `${Math.max(2, Math.min(100, Number(value ?? 0) * 100))}%`;

async function loadJson(path) {
  const response = await fetch(`${path}?t=${Date.now()}`);
  if (!response.ok) {
    throw new Error(`Impossible de charger ${path}`);
  }
  return response.json();
}

function bestBy(items, key, ascending = false) {
  const sorted = [...items].sort((a, b) => Number(b[key]) - Number(a[key]));
  return ascending ? sorted.at(-1) : sorted[0];
}

function metricCard(label, value) {
  return `
    <article class="metric-card">
      <span class="metric-label">${label}</span>
      <span class="metric-value">${value}</span>
    </article>
  `;
}

function barRow(label, value, scale = 1) {
  const width = percent(Number(value) / scale);
  return `
    <div class="bar-row">
      <div class="bar-meta">
        <span>${label}</span>
        <strong>${format(value)}</strong>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width: ${width}"></div>
      </div>
    </div>
  `;
}

function renderGlobalSummary() {
  const bestMlp = bestBy(state.mlp.experiments, "f1");
  const bestCnn = bestBy(state.cnn.experiments, "accuracy");
  const bestLm = bestBy(state.seq.language_models, "perplexity", true);
  const translations = state.seq.seq2seq.decoding_examples.length;

  document.querySelector("#global-summary").innerHTML = [
    metricCard("Meilleur MLP", `${bestMlp.architecture} / ${bestMlp.initialization}`),
    metricCard("F1 MLP", format(bestMlp.f1)),
    metricCard("Meilleur CNN", bestCnn.model),
    metricCard("Accuracy CNN", format(bestCnn.accuracy)),
    metricCard("Meilleur modèle séquentiel", bestLm.model.toUpperCase()),
    metricCard("Perplexité min.", format(bestLm.perplexity)),
    metricCard("Exemples Seq2Seq", translations),
    metricCard("Device", state.mlp.device || state.cnn.device || state.seq.device || "CPU"),
  ].join("");
}

function getFilteredMlpExperiments() {
  const architecture = document.querySelector("#mlp-architecture-filter").value;
  const sortKey = document.querySelector("#mlp-sort").value;
  return state.mlp.experiments
    .filter((item) => architecture === "all" || item.architecture === architecture)
    .sort((a, b) => Number(b[sortKey]) - Number(a[sortKey]));
}

function renderMlp() {
  const experiments = getFilteredMlpExperiments();
  const best = bestBy(experiments, "f1");

  document.querySelector("#mlp-summary").innerHTML = [
    metricCard("Dataset", state.mlp.dataset || "Wine Quality"),
    metricCard("Meilleur F1", format(best.f1)),
    metricCard("Architecture", best.architecture),
    metricCard("Initialisation", best.initialization),
  ].join("");

  document.querySelector("#mlp-bars").innerHTML = experiments
    .map((item) => barRow(`${item.architecture} / ${item.initialization}`, item.f1))
    .join("");

  document.querySelector("#mlp-table").innerHTML = experiments
    .map(
      (item) => `
        <tr class="${item === best ? "highlight" : ""}">
          <td>${item.architecture}</td>
          <td>${item.initialization}</td>
          <td>${format(item.accuracy)}</td>
          <td>${format(item.precision)}</td>
          <td>${format(item.recall)}</td>
          <td>${format(item.f1)}</td>
        </tr>
      `,
    )
    .join("");
}

function renderCnn() {
  const metric = document.querySelector("#cnn-metric").value;
  const best = bestBy(state.cnn.experiments, metric);
  const selected =
    state.cnn.experiments.find((item) => item.model === state.selectedCnnModel) || best;
  state.selectedCnnModel = selected.model;

  document.querySelector("#cnn-summary").innerHTML = [
    metricCard("Dataset", state.cnn.dataset || "CIFAR-10"),
    metricCard(`Meilleure ${metric}`, format(best[metric])),
    metricCard("Modèle gagnant", best.model),
    metricCard("F1-score", format(best.f1)),
  ].join("");

  document.querySelector("#cnn-model-cards").innerHTML = state.cnn.experiments
    .map(
      (item) => `
        <button class="model-card ${item.model === selected.model ? "active" : ""}" data-model="${item.model}" type="button">
          <strong>${item.model}</strong>
          <span>${metric} : ${format(item[metric])}</span>
        </button>
      `,
    )
    .join("");

  document.querySelector("#cnn-detail").innerHTML = `
    <h3>Détail du modèle : ${selected.model}</h3>
    <div class="detail-grid">
      <div class="detail-pill"><span>Accuracy</span><strong>${format(selected.accuracy)}</strong></div>
      <div class="detail-pill"><span>Precision</span><strong>${format(selected.precision)}</strong></div>
      <div class="detail-pill"><span>Recall</span><strong>${format(selected.recall)}</strong></div>
      <div class="detail-pill"><span>F1-score</span><strong>${format(selected.f1)}</strong></div>
    </div>
  `;

  document.querySelectorAll(".model-card").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedCnnModel = button.dataset.model;
      renderCnn();
    });
  });
}

function renderSequences() {
  const maxPerplexity = Math.max(...state.seq.language_models.map((item) => item.perplexity));

  document.querySelector("#language-bars").innerHTML = state.seq.language_models
    .map((item) => barRow(item.model.toUpperCase(), item.perplexity, maxPerplexity))
    .join("");

  document.querySelector("#language-table").innerHTML = state.seq.language_models
    .map(
      (item) => `
        <tr>
          <td>${item.model.toUpperCase()}</td>
          <td>${format(item.final_loss)}</td>
          <td>${format(item.perplexity)}</td>
        </tr>
      `,
    )
    .join("");

  const examples = state.seq.seq2seq.decoding_examples;
  const select = document.querySelector("#translation-select");
  select.innerHTML = examples
    .map((item, index) => `<option value="${index}">${item.source}</option>`)
    .join("");
  select.value = String(state.selectedTranslation);

  renderTranslationFocus();
}

function renderTranslationFocus() {
  const examples = state.seq.seq2seq.decoding_examples;
  const selected = examples[state.selectedTranslation] || examples[0];

  document.querySelector("#translation-focus").innerHTML = `
    <strong>${selected.source}</strong>
    <span>Référence : ${selected.reference}</span>
    <span>Décodage glouton : ${selected.greedy}</span>
    <span>Beam search : ${selected.beam_search}</span>
    <span>BLEU greedy : ${format(selected.bleu_greedy)} | BLEU beam : ${format(selected.bleu_beam_search)}</span>
  `;

  document.querySelector("#translation-list").innerHTML = examples
    .map(
      (item, index) => `
        <article class="translation-item ${index === state.selectedTranslation ? "active" : ""}" data-index="${index}">
          <strong>${item.source}</strong>
          <span>${item.greedy}</span>
        </article>
      `,
    )
    .join("");

  document.querySelectorAll(".translation-item").forEach((item) => {
    item.addEventListener("click", () => {
      state.selectedTranslation = Number(item.dataset.index);
      document.querySelector("#translation-select").value = String(state.selectedTranslation);
      renderTranslationFocus();
    });
  });
}

function showPage(page, updateHash = true) {
  const validPages = ["dashboard", "mlp", "cnn", "seq"];
  const nextPage = validPages.includes(page) ? page : "dashboard";
  state.page = nextPage;
  document.body.dataset.page = nextPage;

  document.querySelectorAll(".page").forEach((section) => {
    section.classList.toggle("active", section.id === nextPage);
  });

  document.querySelectorAll("[data-page-link]").forEach((link) => {
    link.classList.toggle("active", link.dataset.pageLink === nextPage);
  });

  if (updateHash) {
    history.replaceState(null, "", `#${nextPage}`);
  }

  window.scrollTo({ top: 0, behavior: "smooth" });
}

function bindEvents() {
  document.querySelector("#mlp-architecture-filter").addEventListener("change", renderMlp);
  document.querySelector("#mlp-sort").addEventListener("change", renderMlp);
  document.querySelector("#cnn-metric").addEventListener("change", renderCnn);
  document.querySelector("#translation-select").addEventListener("change", (event) => {
    state.selectedTranslation = Number(event.target.value);
    renderTranslationFocus();
  });
  document.querySelector("#refresh-button").addEventListener("click", init);
  document.querySelector("#bottom-refresh-button").addEventListener("click", init);

  document.querySelectorAll("[data-page-link]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      showPage(button.dataset.pageLink);
    });
  });

  window.addEventListener("hashchange", () => {
    showPage(window.location.hash.replace("#", ""), false);
  });
}

function renderAll() {
  renderGlobalSummary();
  renderMlp();
  renderCnn();
  renderSequences();
}

async function init() {
  try {
    const [mlp, cnn, seq] = await Promise.all([
      loadJson("results/metrics/mlp_metrics.json"),
      loadJson("results/metrics/cnn_metrics.json"),
      loadJson("results/metrics/rnn_seq2seq_metrics.json"),
    ]);

    state.mlp = mlp;
    state.cnn = cnn;
    state.seq = seq;
    renderAll();
  } catch (error) {
    console.error(error);
    document.body.insertAdjacentHTML(
      "afterbegin",
      `<div style="background:#7f1d1d;color:white;padding:12px;text-align:center">
        Erreur de chargement des métriques. Lance d'abord les scripts Python du projet.
      </div>`,
    );
  }
}

bindEvents();
showPage(window.location.hash.replace("#", "") || "dashboard", false);
init();
