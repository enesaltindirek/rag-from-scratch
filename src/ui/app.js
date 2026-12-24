// Kullanıcı, doküman ve model metinleri sayfaya yalnızca metin düğümü olarak eklenir;
// HTML dizesi üreten hiçbir DOM arayüzü kullanılmaz.
// İstekler yalnızca sayfa açılışında ve kullanıcı eyleminde gider; otomatik tekrar yoktur.

const $ = (selector) => document.querySelector(selector);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

const formatNumber = (value, digits = 3) =>
  typeof value === "number"
    ? value.toLocaleString("tr-TR", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
        roundingMode: "halfEven", // Python raporlarıyla aynı yuvarlama (0,8125 -> 0,812)
      })
    : "–";
const formatCount = (value) => (typeof value === "number" ? value.toLocaleString("tr-TR") : "–");
const formatSeconds = (ms) => `${formatNumber(ms / 1000, 1)} sn`;

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(0, "Sunucuya ulaşılamadı. Sunucunun çalıştığını kontrol et.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).join(" ")
      : detail || `Sunucu hatası (${response.status}).`;
    throw new ApiError(response.status, message);
  }
  return body;
}

// --- Bölümler ---

let evalLoaded = false;

function showView(name) {
  for (const button of document.querySelectorAll("[data-view]")) {
    if (button.dataset.view === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  $("#view-chat").hidden = name !== "chat";
  $("#view-eval").hidden = name !== "eval";
  toggleSide(false);
  if (name === "eval" && !evalLoaded) loadEval();
}

function toggleSide(open) {
  $(".layout").classList.toggle("side-open", open);
  $("#toggle-side").setAttribute("aria-expanded", String(open));
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => showView(button.dataset.view));
}
$("#toggle-side").addEventListener("click", () =>
  toggleSide(!$(".layout").classList.contains("side-open")),
);

// --- Sistem durumu ---

let uploadLimits = null;

async function loadHealth() {
  const list = $("#health");
  const button = $("#refresh-health");
  button.disabled = true;
  try {
    const health = await api("/api/health");
    uploadLimits = health.upload;
    $("#file-input").accept = uploadLimits.extensions.join(",");
    $("#upload-limits").textContent =
      `${uploadLimits.extensions.map((ext) => ext.slice(1).toUpperCase()).join(", ")}, en fazla ${formatNumber(uploadLimits.max_mb, 0)} MB`;
    const rows = [
      ["Ollama", health.embedder.reachable ? "Hazır" : "Ulaşılamıyor", health.embedder.reachable],
      ["Embedding", health.embedder.model],
      ["Cevap modeli", health.llm.model],
      ["LLM ayarı", health.llm.configured ? "Anahtar tanımlı" : "Anahtar eksik", health.llm.configured],
      ["VECTOR_STORE", health.index.vector_store],
      ["İndeks", `${formatCount(health.index.documents)} doküman, ${formatCount(health.index.chunks)} parça`],
    ];
    if (health.llm.provider !== "gemini") rows[3] = ["LLM sağlayıcı", health.llm.provider];
    list.replaceChildren(
      ...rows.flatMap(([label, value, ok]) => [
        el("dt", {}, label),
        el("dd", { class: ok === undefined ? "" : ok ? "ok-text" : "warn-text" }, value),
      ]),
    );
  } catch (error) {
    list.replaceChildren(el("dt", {}, "Durum"), el("dd", { class: "error-text" }, error.message));
  } finally {
    button.disabled = false;
  }
}
$("#refresh-health").addEventListener("click", loadHealth);

// --- Dokümanlar ---

async function loadDocuments() {
  const list = $("#documents");
  try {
    const documents = await api("/api/documents");
    list.replaceChildren(
      ...(documents.length
        ? documents.map(documentRow)
        : [el("li", { class: "muted" }, "İndekste doküman yok. Soru sormak için bir dosya yükle.")]),
    );
  } catch (error) {
    list.replaceChildren(el("li", { class: "error-text" }, error.message));
  }
}

function documentRow(doc) {
  return el(
    "li",
    {},
    el("span", { class: "name" }, doc.source),
    el(
      "button",
      { type: "button", class: "quiet danger", "aria-label": `${doc.source} dokümanını sil`, onclick: () => deleteDocument(doc) },
      "Sil",
    ),
    el("span", { class: "muted" }, `${formatCount(doc.pages)} sayfa, ${formatCount(doc.chunks)} parça`),
  );
}

function logUpload(text, kind = "") {
  const row = el("li", { class: kind }, text);
  const log = $("#upload-log");
  log.prepend(row);
  while (log.children.length > 5) log.lastChild.remove();
  return row;
}

function confirmDelete(doc) {
  const dialog = $("#delete-dialog");
  $("#delete-text").textContent = doc.uploaded
    ? `"${doc.source}" indeksten çıkarılır ve yüklenen dosya kalıcı olarak silinir.`
    : `"${doc.source}" yalnızca indeksten çıkarılır; dosyanın kendisi (ör. data/docs/ içindeki) silinmez. Geri eklemek için aynı dosyayı yeniden yükleyebilirsin.`;
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) =>
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "delete"), { once: true }),
  );
}

async function deleteDocument(doc) {
  if (!(await confirmDelete(doc))) return;
  try {
    await api(`/api/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
    logUpload(`${doc.source}: indeksten çıkarıldı.`, "ok");
  } catch (error) {
    logUpload(`${doc.source}: silinemedi. ${error.message}`, "error");
  }
  await Promise.all([loadDocuments(), loadHealth()]);
}

async function uploadOne(file) {
  if (uploadLimits && file.size > uploadLimits.max_mb * 1024 * 1024) {
    logUpload(`${file.name}: ${formatNumber(uploadLimits.max_mb, 0)} MB sınırını aşıyor.`, "error");
    return;
  }
  const row = logUpload(`${file.name}: yükleniyor ve indeksleniyor…`);
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await api("/api/documents/upload", { method: "POST", body: form });
    const outcome =
      result.status === "unchanged"
        ? `bu içerik zaten indekste ("${result.document.source}").`
        : `eklendi, ${formatCount(result.document.chunks)} parça.`;
    row.textContent = [`${file.name}: ${outcome}`, ...result.warnings].join(" ");
    row.className = "ok";
  } catch (error) {
    row.textContent =
      error.status === 409
        ? `${file.name}: yüklenmedi. Aynı adda ama farklı içerikte bir doküman var. Değiştirmek için önce eskisini listeden sil ya da yeni dosyanın adını değiştir.`
        : `${file.name}: yüklenmedi. ${error.message}`;
    row.className = "error";
  }
}

let uploading = false;

async function uploadFiles(files) {
  if (uploading || !files.length) return;
  uploading = true;
  $("#file-input").disabled = true;
  try {
    for (const file of files) await uploadOne(file); // sunucu indekslemeyi zaten sırayla yapar
  } finally {
    uploading = false;
    $("#file-input").disabled = false;
    $("#file-input").value = "";
  }
  await Promise.all([loadDocuments(), loadHealth()]);
}

$("#file-input").addEventListener("change", (event) => uploadFiles([...event.target.files]));
const dropzone = $("#dropzone");
for (const type of ["dragover", "dragleave", "drop"]) {
  // Alan dışına bırakılan dosyanın sayfanın yerine açılmasını da önler
  window.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.toggle("over", type === "dragover" && dropzone.contains(event.target));
  });
}
dropzone.addEventListener("drop", (event) => uploadFiles([...event.dataTransfer.files]));

// --- Cevap gösterimi ---

const INLINE = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\[[^[\],]+, s\.\d+\])/;

function inlineNodes(text, onCite) {
  return text.split(INLINE).map((part) => {
    if (/^\*\*.+\*\*$/.test(part)) return el("strong", {}, part.slice(2, -2));
    if (/^`.+`$/.test(part)) return el("code", {}, part.slice(1, -1));
    const cite = part.match(/^\[(.+), s\.(\d+)\]$/);
    return (cite && onCite(cite[1], Number(cite[2]))) || part;
  });
}

function answerNodes(text, onCite) {
  const nodes = [];
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    if (bullet) {
      if (nodes.at(-1)?.tagName !== "UL") nodes.push(el("ul"));
      nodes.at(-1).append(el("li", {}, ...inlineNodes(bullet[1], onCite)));
    } else if (line.trim()) {
      nodes.push(el("p", {}, ...inlineNodes(line, onCite)));
    }
  }
  return nodes;
}

const SCORES = [
  ["Re-rank", "rerank_score", 4],
  ["Dense", "dense_score", 4],
  ["BM25", "bm25_score", 2],
  ["RRF", "rrf_score", 4],
];

function sourceRow(chunk, index, cited) {
  const main = SCORES.find(([, key]) => chunk[key] !== null); // skoru yoksa komşu parçadır
  return el(
    "details",
    { class: "source" },
    el(
      "summary",
      {},
      el("span", { class: "muted" }, String(index + 1)),
      el(
        "span",
        { class: "where" },
        `${chunk.source}, s. ${chunk.page}`,
        chunk.section ? el("span", { class: "muted" }, ` ${chunk.section}`) : null,
        cited ? el("span", { class: "cited" }, " Atıf verilen sayfa") : null,
      ),
      el("span", { class: "score" }, main ? `${main[0]} ${formatNumber(chunk[main[1]], main[2])}` : "Ek parça"),
    ),
    el(
      "div",
      { class: "source-body" },
      el(
        "dl",
        { class: "scores" },
        ...SCORES.map(([label, key, digits]) =>
          el("div", {}, el("dt", {}, label), el("dd", {}, formatNumber(chunk[key], digits))),
        ),
      ),
      el("p", { class: "source-text" }, chunk.text),
    ),
  );
}

const STOP_REASONS = {
  sufficient: "bağlam yeterli bulundu",
  max_searches: "arama sınırına ulaşıldı",
  max_grades: "kontrol sınırına ulaşıldı",
  no_new_chunks: "yeni arama yeni parça getirmedi",
  no_new_queries: "denenecek yeni sorgu kalmadı",
  grade_unparsable: "yeterlilik kararı okunamadı",
};

function stepText(step) {
  switch (step.node) {
    case "retrieve":
      return step.gate_passed
        ? `Arama: "${step.query}". ${step.new_chunk_ids.length} yeni parça.${step.neighbor_chunk_ids?.length ? ` Çevresinden ${step.neighbor_chunk_ids.length} komşu parça eklendi.` : ""}`
        : `Arama: "${step.query}". Skor 1. katman eşiğinin altında kaldı.`;
    case "grade":
      if (step.sufficient === null) return "Yeterlilik kontrolü: karar okunamadı.";
      if (step.sufficient) return "Yeterlilik kontrolü: bağlam yeterli.";
      return `Yeterlilik kontrolü: eksik var. ${step.missing}`;
    case "refuse":
      return "LLM çağrılmadan reddedildi.";
    case "generate":
      return `Cevap adımı: ${step.chunks} parça kullanıldı (${STOP_REASONS[step.stop_reason] ?? step.stop_reason}). ${step.refused ? "Model reddetti." : "Cevap üretildi."}`;
    default:
      return step.node;
  }
}

function resultNodes(result) {
  const isCitedPage = (chunk) =>
    result.citations.some((c) => c.source === chunk.source && c.page === chunk.page);
  const rows = result.chunks.map((chunk, i) => sourceRow(chunk, i, isCitedPage(chunk)));
  const sources = el(
    "details",
    { class: "fold" },
    el("summary", {}, `Getirilen parçalar (${rows.length})`),
    el("div", { class: "sources" }, ...rows),
  );

  const onCite = (source, page) => {
    if (!result.citations.some((c) => c.source === source && c.page === page)) return null;
    const reveal = () => {
      sources.open = true;
      const matches = rows.filter(
        (_, i) => result.chunks[i].source === source && result.chunks[i].page === page,
      );
      rows.forEach((row) => (row.open = matches.includes(row)));
      matches[0]?.scrollIntoView({ block: "nearest" });
      matches[0]?.querySelector("summary").focus({ preventScroll: true });
    };
    return el(
      "button",
      { type: "button", class: "cite", title: `${source}, sayfa ${page}`, onclick: reveal },
      el("span", { class: "file" }, source),
      el("span", { class: "page" }, `s. ${page}`),
    );
  };

  const { usage } = result;
  const nodes = [];
  if (result.refused) {
    nodes.push(
      el(
        "div",
        { class: "notice" },
        el("strong", {}, `${result.refusal_layer}. katman reddi`),
        el("span", {}, result.answer),
        el(
          "span",
          { class: "muted" },
          result.refusal_layer === 1
            ? "En iyi arama skoru güven eşiğinin altında kaldı, LLM çağrılmadı."
            : "Parçalar bulundu ama model cevabı içlerinde bulamadı.",
        ),
      ),
    );
  } else {
    nodes.push(el("div", { class: "answer" }, ...answerNodes(result.answer, onCite)));
  }
  if (result.unverified_citations.length) {
    nodes.push(
      el(
        "p",
        { class: "warn-text" },
        `Getirilen parçalarda karşılığı olmayan ${result.unverified_citations.length} atıf cevaptan çıkarıldı: ${result.unverified_citations.join(" ")}`,
      ),
    );
  }

  const stat = (label, value) => el("span", {}, `${label} `, el("b", {}, value));
  nodes.push(
    el(
      "div",
      { class: "stats" },
      stat("Yöntem", result.agent ? "Agent" : "Normal RAG"),
      stat("LLM çağrısı", formatCount(usage.llm_calls)),
      ...(usage.llm_calls
        ? [
            stat("Model", usage.model),
            stat("Token", `${formatCount(usage.prompt_tokens)} girdi, ${formatCount(usage.output_tokens)} çıktı, ${formatCount(usage.thinking_tokens)} düşünme`),
            stat("LLM süresi", formatSeconds(usage.llm_latency_ms)),
          ]
        : []),
      stat("Toplam süre", formatSeconds(usage.total_ms)),
    ),
  );
  if (result.agent) {
    nodes.push(
      el(
        "details",
        { class: "fold", open: "" },
        el("summary", {}, `Agent adımları (${result.agent.trace.length})`),
        el("ol", { class: "steps" }, ...result.agent.trace.map((step) => el("li", {}, el("span", {}, stepText(step))))),
      ),
    );
  }
  nodes.push(sources);
  return nodes;
}

// --- Soru gönderme ---

const composer = $("#composer");
const question = $("#question");

function updateEngineHint() {
  $("#engine-hint").textContent =
    composer.elements.engine.value === "agent"
      ? "Eksik kısımları ayrı ayrı arar. Soru başına en fazla 3 LLM çağrısı."
      : "Bir kez arar. Soru başına en fazla 1 LLM çağrısı.";
}
composer.addEventListener("change", updateEngineHint);

question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    composer.requestSubmit();
  }
});

let asking = false;

composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (asking || !text) return;
  asking = true;
  $("#send").disabled = true;
  $("#intro")?.remove();

  const fields = composer.elements;
  const body = {
    question: text,
    agentic: fields.engine.value === "agent",
    mode: fields.mode.value,
    reranker: fields.reranker.value,
    top_k: fields.top_k.value ? Number(fields.top_k.value) : null,
    thinking: fields.thinking.value || null,
  };

  const status = el("p", { class: "muted", role: "status" }, "Aranıyor ve cevaplanıyor…");
  const turn = el("article", { class: "turn" }, el("h3", { class: "turn-question" }, text), status);
  $("#messages").append(turn);
  turn.scrollIntoView({ block: "start" });
  question.value = "";

  try {
    const result = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    status.replaceWith(...resultNodes(result));
  } catch (error) {
    status.replaceWith(
      el("div", { class: "notice error", role: "alert" }, el("strong", {}, "Cevap alınamadı"), el("span", {}, error.message)),
    );
    if (!question.value) question.value = text; // yeniden göndermek kullanıcının kararı
  } finally {
    asking = false;
    $("#send").disabled = false;
    question.focus({ preventScroll: true });
  }
});

// --- Ölçüm ---

// columns: [başlık, tür]; tür "num" sağa hizalar, "long" geniş metin sütunudur
function table(caption, columns, rows) {
  return el(
    "div",
    { class: "table-wrap" },
    el(
      "table",
      {},
      el("caption", {}, caption),
      el("thead", {}, el("tr", {}, ...columns.map(([label, kind]) => el("th", { scope: "col", class: kind ?? "" }, label)))),
      el(
        "tbody",
        {},
        ...rows.map((row) =>
          el(
            "tr",
            {},
            ...row.map((value, i) =>
              i === 0 ? el("th", { scope: "row" }, value) : el("td", { class: columns[i][1] ?? "" }, value),
            ),
          ),
        ),
      ),
    ),
  );
}

const experiment = (title, ...children) => el("section", { class: "experiment" }, el("h3", {}, title), ...children);
const note = (text) => el("p", { class: "muted" }, text);

const METHODS = { dense: "Dense", bm25: "BM25", hybrid: "Hybrid", "hybrid+onnx": "Hybrid + ONNX re-ranker" };
const CATEGORIES = {
  A_en_technical: "İngilizce teknik",
  B_en_conceptual: "İngilizce kavramsal",
  C_tr_crosslingual: "Türkçe soru",
  D_two_part_synthesis: "İki parçalı sentez",
  E1_out_of_corpus: "Korpus dışı",
  E2_domain_adjacent: "Alana yakın",
};
const OUTCOMES = {
  no_error_detected: "Hata saptanmadı",
  partial_retrieval: "Kısmi arama",
  retrieval_miss: "Arama kaçırdı",
  false_refusal: "Yanlış ret",
  faithfulness_error: "Dayanaksız cevap",
  unscored: "Puanlanmadı",
  layer1: "1. katman reddi",
  layer2: "2. katman reddi",
  answered: "Cevap üretti",
};
const RAGAS = {
  faithfulness: "Faithfulness",
  answer_relevancy: "Answer relevancy",
  context_precision: "Context precision",
  context_recall: "Context recall",
};
const SPLITS = { calibration: "Kalibrasyon", held_out: "Ayrılmış" };
const label = (names, key) => names[key] ?? key;
const num = (text) => [text, "num"];

const retrievalCells = (row) => [
  `${row.hits}/${row.n}`,
  formatNumber(row.mrr_at_k),
  formatNumber(row.recall_at_k),
];

function retrievalSections(report) {
  const sizes = Object.keys(report.configs).sort((a, b) => a - b);
  const main = report.configs["512"] ?? report.configs[sizes[0]];
  const k = report.top_k;
  const categories = Object.keys(Object.values(main.by_category)[0] ?? {});
  return [
    experiment(
      "Deney 1: Parça boyutu",
      table(
        `Hybrid + ONNX re-ranker, ${report.answerable} soru`,
        [["Parça boyutu"], num("Parça sayısı"), num(`Hit@${k}`), num(`MRR@${k}`), num(`Recall@${k}`)],
        sizes.map((size) => {
          const config = report.configs[size];
          return [size, formatCount(config.chunks), ...retrievalCells(config.summary["hybrid+onnx"])];
        }),
      ),
    ),
    experiment(
      "Deney 2: Arama yöntemi",
      table(
        `Parça boyutu ${main.chunk_size}, ${report.answerable} soru`,
        [["Yöntem"], num(`Hit@${k}`), num(`MRR@${k}`), num(`Recall@${k}`)],
        Object.entries(main.summary).map(([method, row]) => [label(METHODS, method), ...retrievalCells(row)]),
      ),
      table(
        `Soru türüne göre Recall@${k}`,
        [["Yöntem"], ...categories.map((c) => num(label(CATEGORIES, c)))],
        Object.entries(main.by_category).map(([method, rows]) => [
          label(METHODS, method),
          ...categories.map((c) => formatNumber(rows[c]?.recall_at_k, 2)),
        ]),
      ),
    ),
  ];
}

function generationSections(report) {
  const { summary, records } = report;
  const answerable = records.filter((r) => !r.is_trap);
  const traps = records.filter((r) => r.is_trap);
  const trapIds = [...new Set(traps.map((r) => r.id))];
  const trapRun = (id, reranker) => traps.find((r) => r.id === id && r.reranker === reranker);
  const metricNames = Object.keys(summary.metrics);

  const otherModels = Object.keys(report.logged_attempts_all_runs?.by_model ?? {}).filter((m) => m !== report.model);
  const notes = [
    `Üretici ve judge aynı model: ${report.model}. Puanlar bu yüzden iyimser olabilir.`,
    report.relevancy_strictness ? `answer_relevancy, strictness=${report.relevancy_strictness} ile hesaplandı.` : "",
    otherModels.length ? `Önceki denemelerde ${otherModels.join(", ")} kullanıldı; bu puanlar ona ait değil.` : "",
  ];
  return [
    experiment(
      "Deney 3: Hata kaynağı ve reddetme",
      report.completed < report.planned
        ? note(`Koşu eksik: ${report.completed}/${report.planned} görev tamamlandı.`)
        : null,
      table(
        "Cevaplanabilir sorularda sonuç",
        [["Sonuç"], num("Soru")],
        Object.entries(summary.error_sources).map(([key, count]) => [label(OUTCOMES, key), formatCount(count)]),
      ),
      note("“Hata saptanmadı” cevabın doğru olduğunu garanti etmez; doğruluk ayrıca ölçülmedi."),
      table(
        "Tuzak sorular",
        [["Re-ranker"], ["Bölüm"], num("1. katman reddi"), num("2. katman reddi"), num("Cevap üretti")],
        Object.entries(summary.traps).flatMap(([reranker, splits]) =>
          Object.entries(splits).map(([split, counts]) => [
            reranker === "none" ? "Kapalı" : "ONNX",
            label(SPLITS, split),
            ...["layer1", "layer2", "answered"].map((key) => formatCount(counts[key] ?? 0)),
          ]),
        ),
      ),
      table(
        "Tuzak soru ayrıntısı",
        [["No"], ["Soru", "long"], ["Tür"], num("ONNX skoru"), ["ONNX açık"], num("Dense skoru"), ["ONNX kapalı"]],
        trapIds.map((id) => {
          const onnx = trapRun(id, "onnx");
          const none = trapRun(id, "none");
          const any = onnx ?? none;
          return [
            id,
            any.question,
            label(CATEGORIES, any.category),
            formatNumber(onnx?.gate_scores.rerank),
            onnx ? label(OUTCOMES, onnx.outcome) : "–",
            formatNumber(none?.gate_scores.dense),
            none ? label(OUTCOMES, none.outcome) : "–",
          ];
        }),
      ),
    ),
    experiment(
      "Ragas",
      note(notes.filter(Boolean).join(" ")),
      table(
        "Ortalamalar",
        [["Metrik"], num("Ortalama"), num("Soru")],
        metricNames.map((name) => [
          label(RAGAS, name),
          formatNumber(summary.metrics[name].mean),
          formatCount(summary.metrics[name].n),
        ]),
      ),
      table(
        "Soru bazında",
        [["No"], ["Soru", "long"], ["Sonuç"], num("Sayfa recall"), ...metricNames.map((n) => num(label(RAGAS, n)))],
        answerable.map((r) => [
          r.id,
          r.question,
          label(OUTCOMES, r.outcome),
          formatNumber(r.page_recall, 2),
          ...metricNames.map((name) => formatNumber(r.metrics[name], 2)),
        ]),
      ),
    ),
  ];
}

async function loadEval() {
  const body = $("#eval-body");
  const button = $("#refresh-eval");
  button.disabled = true;
  try {
    const { retrieval, generation } = await api("/api/eval/latest");
    body.replaceChildren(
      ...(retrieval ? retrievalSections(retrieval) : [note("Deney 1 ve 2 raporu yok. Üretmek için: python -m eval.run_eval")]),
      ...(generation ? generationSections(generation) : [note("Deney 3 ve Ragas raporu yok. Üretmek için: python -m eval.run_ragas --scope core (Gemini çağrısı yapar)")]),
    );
    evalLoaded = true;
  } catch (error) {
    body.replaceChildren(el("p", { class: "error-text" }, error.message));
  } finally {
    button.disabled = false;
  }
}
$("#refresh-eval").addEventListener("click", loadEval);

// --- Açılış ---

updateEngineHint();
loadHealth();
loadDocuments();
