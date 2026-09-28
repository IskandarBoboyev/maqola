/**
 * Asosiy SPA mantiqi (Vanilla JS, CDN yo'q).
 *
 * - Chap panel: 4 ta AI xizmati (Xulosa / Transkripsiya / Tarjima / OCR) va papka tanlash
 * - Papkalar qo'shish / o'chirish
 * - Hujjatlar kartasi: chap — asl matn, o'ng — xulosa / tarjima / transkripsiya
 * - Infinite scroll + WebSocket orqali real-time qo'shilish
 */
(() => {
  "use strict";

  const PAGE = 12;
  const HOME_PAGE = 20;
  const PERIOD_LABELS = {
    day: "Bugun",
    week: "Shu hafta",
    month: "Shu oy",
    year: "Shu yil",
  };
  const VIEWS = ["home", "pipeline", "flow", "chat", "studio"];
  const FLOW_STAGES = [
    { id: "queued", label: "Fayl keldi", hint: "Navbat" },
    { id: "extract", label: "O‘qish", hint: "OCR / ASR" },
    { id: "summarize", label: "Xulosa", hint: "Xulosa API" },
    { id: "translate", label: "Tarjima", hint: "Tarjima API" },
    { id: "done", label: "Natija", hint: "Tayyor" },
  ];
  const COUNTRIES = [
    { key: "kz", label: "Qozogʻiston" },
    { key: "uz", label: "Oʻzbekiston" },
    { key: "tj", label: "Tojikiston" },
    { key: "kg", label: "Qirgʻiziston" },
    { key: "af", label: "Afgʻoniston" },
    { key: "tm", label: "Turkmaniston" },
  ];
  const state = {
    view: "home",
    country: "uz",
    period: "day",
    chartOpen: false,
    offset: 0,
    total: 0,
    loading: false,
    hasMore: true,
    docs: new Map(),
    openSummaries: new Set(),
    collapsedCards: new Set(), // docId — asl+tarjima birga yopiladi
    settings: {},
    countries: COUNTRIES,
    folders: [],
    asrModels: [],
    workers: [],
    modelPanelOpen: false,
    modelPanelId: "",
    flow: { items: [], active: null, columns: {}, selectedId: 0 },
    homeCountry: "",
    homeStats: {},
    /* Davlat tugmasida joriy ishlanayotgan fayl */
    homeBusy: {},
    home: {
      offset: 0,
      loading: false,
      hasMore: false,
      ids: new Set(),
      groups: [],
    },
    rag: { documents: 0, chunks: 0, by_country: {} },
    aiModal: { open: false, service: "", country: "", lang: "auto" },
    aiLangs: {},
    localSttUrl: "",
    countryLive: {},
    chatBusy: false,
  };

  // Har bir xulosa uchun bitta ovoz: urls — tayyor blob, pending — sintez navbati,
  // current — hozir yangrayotgan element (karta qayta chizilsa ham eslab qolinadi).
  const tts = { urls: new Map(), pending: new Set(), current: null };

  const SERVICE_CHIPS = [
    { service: "summarization", worker: "gemma", label: "Xulosa", localPort: "8001", localModel: "gemma-4" },
    { service: "transcription", worker: "seamless", label: "Transkripsiya", localPort: "8006", localModel: "seamless-m4t-v2" },
    { service: "translation", worker: "nllb", label: "Tarjima", localPort: "8003", localModel: "nllb-200" },
    { service: "ocr", worker: "surya", label: "Matn ajratish", localPort: "8004", localModel: "surya" },
  ];

  const MODEL_CONTROL_ROWS = [
    ...SERVICE_CHIPS.map((s) => ({
      id: s.worker,
      label: s.label,
      service: s.service,
    })),
    { id: "tts", label: "Ovoz", service: "" },
    { id: "embed", label: "Qidiruv", service: "" },
  ];

  function preferLocalAi() {
    if (state.settings && typeof state.settings.ai_prefer_local === "boolean") {
      return state.settings.ai_prefer_local;
    }
    return true;
  }

  function activeCountryServiceCfg(service) {
    return countryServiceCfg(state.country, service);
  }

  function workerForConfiguredService(service, cfg) {
    const ep = String((cfg && cfg.endpoint) || "");
    const model = String((cfg && cfg.model) || "").toLowerCase();
    if (service === "summarization") return "gemma";
    if (service === "transcription") return "seamless";
    if (service === "ocr") return "surya";
    if (service === "translation") {
      if (model.includes("translategemma") || /:8005(?:\/|$)/.test(ep)) return "translategemma";
      return "nllb";
    }
    const spec = SERVICE_CHIPS.find((s) => s.service === service);
    return (spec && spec.worker) || "";
  }

  function selectedTranslateWorker() {
    const cfg = activeCountryServiceCfg("translation");
    const fromCfg = workerForConfiguredService("translation", cfg);
    if (fromCfg) return fromCfg;
    const key = String((state.settings && state.settings.llm_translate_model) || "nllb-200").toLowerCase();
    return key.startsWith("translategemma") ? "translategemma" : "nllb";
  }

  const $ = (id) => document.getElementById(id);
  const on = (el, ev, fn) => {
    if (el) el.addEventListener(ev, fn);
  };
  const feed = $("feed");
  const empty = $("empty-state");
  const sentinel = $("sentinel");
  const pillDevice = $("pill-device");
  const pillQueue = $("pill-queue");
  const sidebarBtn = $("btn-sidebar");
  const sidebar = $("sidebar");
  const SIDEBAR_KEY = "sidebar_open";
  const THEME_KEY = "ui_theme";
  const CHAT_KEY = "rag_chat_history";
  const COUNTRY_KEY = "ui_country";
  const CHAT_LIMIT = 80;
  const CHAT_SESSION_LIMIT = 20;
  const DROPDOWNS = [];
  const NOT_CONFIGURED_MSG =
    "Ushbu xizmatdan foydalanish uchun avval Sozlamalar bo'limida API kiriting";
  const AI_SERVICES = [
    {
      id: "summarization",
      label: "Xulosa",
      icon: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 6h14M5 12h10M5 18h7"/></svg>',
    },
    {
      id: "transcription",
      label: "Transkripsiya",
      icon: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>',
    },
    {
      id: "translation",
      label: "Tarjima",
      icon: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h9M8 6c0 6-4 10-6 12M12 6c0 4-1.5 7-4 9"/><path d="M14 13h7l-3.5 8h-2L14 13Z"/></svg>',
    },
    {
      id: "ocr",
      label: "Matn ajratish",
      icon: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="5" width="16" height="14" rx="2"/><path d="M8 15l2.2-3 2 2.2L15 11l3 4"/></svg>',
    },
  ];
  const pickerState = {
    path: "",
    parent: null,
    country: "",
    watched: new Set(),
    entries: [],
    dirsOnly: true,
    mode: "local", // local | lan (ichki: yo‘l turi — UI da rejim yo‘q)
    lanHost: "",
    lanUser: "",
    lanPass: "",
    unc: "",
    selectedPath: "",
    selecting: false,
  };

  /* ---------- API ---------- */

  async function api(path, options) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        detail = body.detail || JSON.stringify(body);
      } catch (_) {
        /* ignore */
      }
      throw new Error(detail);
    }
    if (res.status === 204) return null;
    return res.json();
  }

  /* ---------- Holat paneli ---------- */

  function formatBytes(n) {
    if (!n && n !== 0) return "—";
    const units = ["B", "KB", "MB", "GB"];
    let i = 0;
    let v = Number(n);
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function formatWhen(iso) {
    if (!iso) return "";
    try {
      const d = new Date(iso);
      return d.toLocaleString("uz-UZ", {
        hour: "2-digit",
        minute: "2-digit",
        day: "2-digit",
        month: "2-digit",
      });
    } catch (_) {
      return iso;
    }
  }

  function renderStatus(data) {
    const dev = data.device || {};
    const q = data.queue || {};
    if (dev.device || dev.name) {
      pillDevice.textContent = `${(dev.device || "cpu").toUpperCase()} · ${dev.name || ""} · ${dev.memory_gb || "?"} GB`;
    }
    if (q && (q.total != null || q.pending != null)) {
      const pending = (q.pending || 0) + (q.processing || 0);
      pillQueue.textContent = pending
        ? `Navbat: ${q.pending || 0} kutmoqda / ${q.processing || 0} ishlanmoqda`
        : `Jami: ${q.total || 0}`;
      pillQueue.classList.toggle("pill-busy", pending > 0);
      const stopBtn = $("btn-stop-queue");
      if (stopBtn) stopBtn.hidden = pending <= 0;
    }
    if (data.workers) renderWorkers(data.workers);
    else {
      paintCountryChips();
      paintOfflinePill();
    }
  }

  function setModelPanelOpen(open, workerId) {
    const root = $("model-health");
    const panel = $("model-health-panel");
    if (!root || !panel) return;
    if (workerId) state.modelPanelId = workerId;
    state.modelPanelOpen = !!open;
    panel.hidden = !state.modelPanelOpen;
    root.classList.toggle("is-open", state.modelPanelOpen);
    root.querySelectorAll(".model-chip").forEach((chip) => {
      const match = state.modelPanelOpen && chip.getAttribute("data-worker") === state.modelPanelId;
      chip.classList.toggle("is-open", match);
    });
    if (state.modelPanelOpen) renderWorkerPanel();
  }

  function setModelsModalOpen(open) {
    const modal = $("models-modal");
    const btn = $("btn-offline");
    if (!modal) return false;
    state.modelsModalOpen = !!open;
    if (open) {
      modal.hidden = false;
      modal.removeAttribute("hidden");
      modal.classList.add("is-open");
    } else {
      modal.hidden = true;
      modal.setAttribute("hidden", "");
      modal.classList.remove("is-open");
      setModelPanelOpen(false);
    }
    if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (!open) return true;
    if (state.workers && state.workers.length) renderWorkers(state.workers);
    else {
      paintCountryChips();
      paintOfflinePill();
    }
    return true;
  }

  function openModelsModalFromUi(e) {
    if (e) {
      e.preventDefault();
      e.stopPropagation();
    }
    DROPDOWNS.forEach((id) => setDropdownOpen(id, false));
    setModelsModalOpen(true);
    renderModelControlList();
    api("/api/models/health")
      .then((data) => {
        renderWorkers(data.workers || []);
        return probeCountryConnections();
      })
      .catch(() => {});
  }

  // Inline/HTML onclick va boshqa skriptlar uchun
  window.openModelsModal = openModelsModalFromUi;

  function paintOfflinePill() {
    const btn = $("btn-offline");
    if (!btn) return;
    const workers = state.workers || [];
    btn.classList.remove("is-live", "is-down", "is-unknown");
    if (!workers.length) {
      btn.classList.add("is-unknown");
      btn.title = "Modellar holati hali noma’lum — bosib oching";
      return;
    }
    let down = 0;
    let up = 0;
    MODEL_CONTROL_ROWS.forEach((row) => {
      let id = row.id;
      if (row.service) {
        const cfg = activeCountryServiceCfg(row.service);
        id = workerForConfiguredService(row.service, cfg) || row.id;
      }
      const w = workerById(id);
      if (!w) {
        down += 1;
        return;
      }
      if (w.state === "live" || w.state === "listening" || w.ready || w.listening) up += 1;
      else down += 1;
    });
    if (down > 0) {
      btn.classList.add("is-down");
      btn.title = `${down} model ishlamayapti — bosib ishga tushiring`;
    } else if (up > 0) {
      btn.classList.add("is-live");
      btn.title = "Barcha modellar ishlayapti";
    } else {
      btn.classList.add("is-unknown");
      btn.title = "Modellar holati";
    }
  }

  function renderModelControlList() {
    const list = $("model-control-list");
    if (!list) return;
    const html = MODEL_CONTROL_ROWS.map((row) => {
      let workerId = row.id;
      if (row.service) {
        const cfg = activeCountryServiceCfg(row.service);
        workerId = workerForConfiguredService(row.service, cfg) || row.id;
      }
      const w = workerById(workerId);
      const running = !!(w && (w.ready || w.listening || w.state === "live" || w.state === "listening"));
      const stateCls = w ? `is-${w.state || "unknown"}` : "is-down";
      const stateLabel = w
        ? w.state_label || (running ? "Ishlayapti" : "O‘chiq")
        : "O‘chiq";
      const metaBits = [
        w && w.port ? `:${w.port}` : "",
        w && w.device ? w.device : "",
        w && w.backend ? w.backend : "",
        running ? "xotirada" : "ishlamayapti",
      ].filter(Boolean);
      const openCls =
        state.modelPanelOpen && state.modelPanelId === workerId ? " is-open" : "";
      const startDisabled = running ? " disabled" : "";
      const stopDisabled = running ? "" : " disabled";
      return `
        <div class="model-row ${stateCls}${openCls}" data-worker="${escapeHtml(workerId)}"${
          row.service ? ` data-service="${escapeHtml(row.service)}"` : ""
        }>
          <button type="button" class="model-row-main" data-worker-select="${escapeHtml(workerId)}">
            <span class="model-dot" aria-hidden="true"></span>
            <span class="model-row-text">
              <strong>${escapeHtml(row.label)}</strong>
              <span>${escapeHtml(stateLabel)}${metaBits.length ? ` · ${escapeHtml(metaBits.join(" · "))}` : ""}</span>
            </span>
          </button>
          <div class="model-row-actions">
            <button type="button" class="btn btn-primary btn-tiny" data-worker-start="${escapeHtml(
              workerId
            )}"${startDisabled}>Ishga tushirish</button>
            <button type="button" class="btn btn-tiny btn-stop" data-worker-stop="${escapeHtml(
              workerId
            )}"${stopDisabled}>To‘xtatish</button>
          </div>
        </div>`;
    }).join("");
    list.innerHTML = html;
  }

  function toggleModelPanel(workerId) {
    if (state.modelPanelOpen && state.modelPanelId === workerId) {
      setModelPanelOpen(false);
      return;
    }
    setModelPanelOpen(true, workerId);
  }

  const CHIP_TITLES = {
    gemma: "Xulosa",
    seamless: "Transkripsiya",
    nllb: "Tarjima",
    translategemma: "Tarjima",
    surya: "Matn ajratish",
    tts: "Ovoz",
    embed: "Qidiruv",
  };

  function chipTitle(w) {
    return CHIP_TITLES[w && w.id] || "Transkripsiya";
  }

  function workerIsUp(id) {
    const w = workerById(id);
    return !!(w && (w.state === "live" || w.state === "listening" || w.ready || w.listening));
  }

  function isLocalEndpoint(url) {
    return /127\.0\.0\.1|localhost/i.test(String(url || ""));
  }

  function countryServiceOk(service) {
    const live = ((state.countryLive || {})[state.country] || {})[service];
    if (typeof live === "boolean") return live;
    if (live && typeof live.ok === "boolean") return live.ok;
    const cfg = activeCountryServiceCfg(service);
    if (service === "ocr" && !cfg.endpoint) return workerIsUp("surya");
    if (isLocalEndpoint(cfg.endpoint) || (!cfg.endpoint && preferLocalAi())) {
      return workerIsUp(workerForConfiguredService(service, cfg));
    }
    const row = (((state.settings || {}).ai_country_status || {})[state.country] || {})[service] || {};
    if (typeof row.ok === "boolean") return row.ok;
    return !!(row.ready || row.configured);
  }

  function syncServiceChipWorkers() {
    const root = $("model-health");
    if (!root) return;
    SERVICE_CHIPS.forEach((spec) => {
      const cfg = activeCountryServiceCfg(spec.service);
      const worker = workerForConfiguredService(spec.service, cfg) || spec.worker;
      const chip =
        root.querySelector(`[data-service="${spec.service}"]`) ||
        (spec.service === "translation" ? $("chip-translate") : null);
      if (chip) chip.setAttribute("data-worker", worker);
    });
  }

  function paintCountryChips() {
    const root = $("model-health");
    if (!root) return;
    syncServiceChipWorkers();
    const cLabel = countryLabel(state.country);
    SERVICE_CHIPS.forEach((spec) => {
      const cfg = activeCountryServiceCfg(spec.service);
      const worker = workerForConfiguredService(spec.service, cfg) || spec.worker;
      const chip =
        root.querySelector(`[data-service="${spec.service}"]`) ||
        (spec.service === "translation" ? $("chip-translate") : root.querySelector(`[data-worker="${worker}"]`));
      if (!chip) return;
      chip.setAttribute("data-worker", worker);
      const ok = countryServiceOk(spec.service);
      chip.classList.remove("is-live", "is-listening", "is-down", "is-weights_missing", "is-unknown");
      chip.classList.add(ok ? "is-live" : "is-down");
      const text = chip.querySelector(".model-chip-text");
      if (text) text.textContent = spec.label;
      const modelBit = cfg.model ? ` · ${cfg.model}` : "";
      chip.title = `${cLabel} · ${spec.label}${modelBit}: ${ok ? "Ishlayapti" : "Ishlamayapti"}`;
    });
  }

  async function probeCountryConnections() {
    const country = state.country;
    const services = ((state.settings && state.settings.ai_country_services) || {})[country] || {};
    const results = {};
    await Promise.all(
      ["summarization", "transcription", "translation", "ocr"].map(async (sid) => {
        const cfg = services[sid] || {};
        const worker = workerForConfiguredService(sid, cfg);
        if (!cfg.endpoint && !cfg.api_key) {
          results[sid] = preferLocalAi() ? workerIsUp(worker || (sid === "ocr" ? "surya" : "")) : false;
          return;
        }
        if (isLocalEndpoint(cfg.endpoint)) {
          results[sid] = workerIsUp(worker);
          return;
        }
        try {
          const res = await api("/api/ai/test", {
            method: "POST",
            body: JSON.stringify({ service: sid, ...cfg }),
          });
          results[sid] = !!res.ok;
        } catch (_) {
          results[sid] = false;
        }
      })
    );
    state.countryLive = state.countryLive || {};
    state.countryLive[country] = results;
    paintCountryChips();
    paintOfflinePill();
    renderCountryFiles();
  }

  function paintChip(chip, w) {
    if (!chip || !w) return;
    chip.setAttribute("data-worker", w.id);
    chip.classList.remove("is-live", "is-listening", "is-down", "is-weights_missing", "is-unknown");
    chip.classList.add(`is-${w.state || "unknown"}`);
    const shown = chipTitle(w);
    const text = chip.querySelector(".model-chip-text");
    if (text) text.textContent = shown;
    chip.title = `${shown}: ${w.state_label || "noma’lum"}`;
  }

  function renderWorkers(workers) {
    const root = $("model-health");
    state.workers = workers;
    if (root) {
      paintCountryChips();
      // Ovoz va Qidiruv chiplari davlat sozlamalariga bog'liq emas — to'g'ridan-to'g'ri worker holati
      paintChip(root.querySelector('[data-worker="tts"]'), workerById("tts"));
      paintChip(root.querySelector('[data-worker="embed"]'), workerById("embed"));
    }
    renderModelControlList();
    paintOfflinePill();
    paintOptionStates();
    if (state.modelPanelOpen) renderWorkerPanel();
  }

  function renderWorkerPanel() {
    const panel = $("model-health-panel");
    if (!panel) return;
    const w = (state.workers || []).find((x) => x.id === state.modelPanelId);
    if (!w) {
      panel.innerHTML = "<p class=\"hint\">Model holati topilmadi.</p>";
      return;
    }
    const running = !!(w.ready || w.listening);
    const meta = [
      `Port ${w.port}`,
      w.ready ? "xotirada" : w.listening ? "server ochiq" : "ulanish yo‘q",
      w.disk_ready ? "diskda bor" : "diskda yo‘q",
      w.backend || "",
      w.device || "",
    ]
      .filter(Boolean)
      .join(" · ");
    const shown = chipTitle(w);
    panel.innerHTML = `
      <div class="model-health-head">
        <strong>${escapeHtml(shown)}</strong>
        <button type="button" class="btn btn-tiny" id="btn-model-refresh">Tekshirish</button>
      </div>
      <article class="model-health-card is-${escapeHtml(w.state || "unknown")}">
        <h3><span class="model-dot"></span>${escapeHtml(shown)} — ${escapeHtml(w.state_label || "")}</h3>
        <p>${escapeHtml(w.role || "")}</p>
        <div class="model-health-meta">${escapeHtml(meta)}</div>
        <p>${escapeHtml(w.hint || "")}</p>
        ${w.error && w.state !== "live" ? `<p>${escapeHtml(w.error)}</p>` : ""}
      </article>
      <div class="model-health-actions">
        <button type="button" class="btn btn-primary btn-tiny" data-worker-start="${escapeHtml(w.id)}"${
          running ? " disabled" : ""
        }>Ishga tushirish</button>
        <button type="button" class="btn btn-tiny btn-stop" data-worker-stop="${escapeHtml(w.id)}"${
          running ? "" : " disabled"
        }>To‘xtatish</button>
      </div>
    `;
  }

  async function startRequiredWorkers() {
    const btn = $("btn-models-start-all");
    if (btn) {
      btn.disabled = true;
      btn.classList.add("is-busy");
      btn.textContent = "Ishga tushirilmoqda…";
    }
    toast("Asosiy modellar ishga tushirilmoqda (bir necha daqiqa olishi mumkin)…", "warn");
    try {
      const data = await api("/api/models/start-required", { method: "POST" });
      if (data.workers && data.workers.length) {
        const next = (state.workers || []).slice();
        data.workers.forEach((w) => {
          if (!w || !w.id) return;
          const idx = next.findIndex((x) => x.id === w.id);
          if (idx >= 0) next[idx] = w;
          else next.push(w);
        });
        renderWorkers(next);
      }
      const health = await api("/api/models/health");
      renderWorkers(health.workers || []);
      await probeCountryConnections();
      const failed = (data.results || []).filter((r) => !r.ok);
      if (data.ok) {
        toast(`Barcha asosiy modellar tayyor (${data.started}/${data.total})`, "ok");
      } else if (failed.length) {
        const msg = failed
          .map((r) => `${r.id}: ${r.error || "ochilmadi"}`)
          .join("\n");
        toast(`${data.started || 0}/${data.total} model ochildi`, "warn");
        alert(msg);
      } else {
        toast("Modellar ishga tushirish yakunlandi", "ok");
      }
    } catch (err) {
      alert(err.message || "Modellar ishga tushmadi");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.classList.remove("is-busy");
        btn.textContent = "Barchasini ishga tushirish";
      }
    }
  }

  async function controlWorker(id, action) {
    const sel = action === "start" ? `[data-worker-start="${id}"]` : `[data-worker-stop="${id}"]`;
    const btn = document.querySelector(sel);
    if (btn) {
      btn.disabled = true;
      btn.textContent = action === "start" ? "Ishga tushmoqda…" : "To‘xtatilmoqda…";
    }
    try {
      const data = await api(`/api/models/${encodeURIComponent(id)}/${action}`, { method: "POST" });
      if (data.worker) {
        const next = (state.workers || []).slice();
        const idx = next.findIndex((x) => x.id === id);
        if (idx >= 0) next[idx] = data.worker;
        else next.push(data.worker);
        renderWorkers(next);
      }
      if (action === "start" && data.ok === false) {
        const msg = data.error || (data.worker && data.worker.error) || "Model ishga tushmadi";
        toast(msg, "err");
        alert(msg);
        return;
      }
      if (action === "start") {
        // Model yuklanishi uzoq — holatni qayta tekshiramiz
        toast(`${id}: ishga tushirilmoqda…`, "warn");
        for (let i = 0; i < 24; i += 1) {
          await new Promise((r) => setTimeout(r, 5000));
          try {
            const health = await api("/api/models/health");
            const workers = health.workers || [];
            renderWorkers(workers);
            const w = workers.find((x) => x.id === id);
            if (w && (w.ready || w.listening)) {
              toast(`${chipTitle(w) || id}: ${w.state_label || "ishlayapti"}`, "ok");
              break;
            }
            if (w && w.state === "down" && i >= 2) {
              // jarayon yiqilgan bo‘lishi mumkin
              const err = w.error || w.hint || "Model ochilmadi";
              if (/illegal instruction|refused|yiqil/i.test(String(err))) {
                toast(err, "err");
                break;
              }
            }
          } catch (_) {
            /* ignore transient */
          }
        }
      }
      await probeCountryConnections();
    } catch (err) {
      alert(err.message || "Amal bajarilmadi.");
      renderWorkers(state.workers || []);
    }
  }

  function countryLabel(key) {
    const found = (state.countries || COUNTRIES).find((c) => c.key === key);
    return found ? found.label : key || "—";
  }

  function renderCountryTabs() {
    const countries = state.countries || COUNTRIES;
    const html = countries
      .map(
        (c) =>
          `<button type="button" class="nav-btn${
            c.key === state.country ? " is-active" : ""
          }" data-country="${c.key}">${escapeHtml(c.label)}</button>`
      )
      .join("");
    const chat = $("chat-countries");
    const pipe = $("pipeline-countries");
    if (chat) chat.innerHTML = html;
    if (pipe) pipe.innerHTML = html;
  }

  function folderAiOptions() {
    return (
      (state.settings && state.settings.ai_folder_options) || {
        summarization: [{ value: "", label: "Umumiy sozlama" }],
        transcription: [{ value: "", label: "Umumiy sozlama" }],
        translation: [{ value: "", label: "Umumiy sozlama" }],
        ocr: [{ value: "", label: "Umumiy sozlama" }],
      }
    );
  }

  function aiSelectOptions(options, selected) {
    const list = options && options.length ? options : [{ value: "", label: "Umumiy sozlama" }];
    const values = new Set(list.map((o) => String(o.value)));
    const extra =
      selected && !values.has(String(selected))
        ? `<option value="${escapeHtml(selected)}" selected>${escapeHtml(selected)}</option>`
        : "";
    return (
      extra +
      list
        .map((o) => {
          const sel = String(o.value) === String(selected || "") ? " selected" : "";
          return `<option value="${escapeHtml(o.value)}"${sel}>${escapeHtml(o.label)}</option>`;
        })
        .join("")
    );
  }

  function countryServiceStatus(country, serviceId) {
    const live = ((state.countryLive || {})[country] || {})[serviceId];
    if (typeof live === "boolean") return live;
    if (live && typeof live.ok === "boolean") return live.ok;
    const map = (state.settings && state.settings.ai_country_status) || {};
    const row = (map[country] || {})[serviceId] || {};
    if (serviceId === "ocr") {
      const cfg = (((state.settings || {}).ai_country_services || {})[country] || {}).ocr || {};
      if (isLocalEndpoint(cfg.endpoint)) {
        const w = workerById("surya");
        return !!(w && (w.state === "live" || w.state === "listening" || w.ready || w.listening));
      }
      return !!(row.configured || row.ready || row.ok || cfg.endpoint);
    }
    return !!(row.configured || row.ready || row.ok);
  }

  function countryAiRows(countryKey) {
    return `<div class="country-ai-grid">${AI_SERVICES.map((svc) => {
      const on = countryServiceStatus(countryKey, svc.id);
      const label = on ? "Sozlangan" : "Sozlanmagan";
      return `<button type="button" class="ai-service-card${on ? " is-on" : " is-off"}" data-ai-service="${svc.id}" data-ai-country="${countryKey}">
        <span class="ai-service-card-top">
          <span class="ai-service-icon">${svc.icon}</span>
          <span class="ai-badge${on ? " is-on" : " is-off"}">${label}</span>
        </span>
        <span class="ai-service-name">${escapeHtml(svc.label)}</span>
      </button>`;
    }).join("")}</div>`;
  }

  function renderCountryFiles() {
    const list = $("country-file-list");
    if (!list) return;
    const byCountry = {};
    (state.folders || []).forEach((f) => {
      if (f.country) byCountry[f.country] = f;
    });
    list.innerHTML = (state.countries || COUNTRIES)
      .map((c) => {
        const f = byCountry[c.key];
        const path = f ? f.path : "";
        const shortPath = path
          ? path.replace(/^.*\/(Obyekt\/.*)$/i, "$1").replace(/^.*\/(watched_folders\/.*)$/i, "$1")
          : "";
        const pathHtml = path
          ? `<code class="country-path" title="${escapeHtml(path)}">${escapeHtml(shortPath || path)}</code>`
          : `<span class="country-path is-empty">Server papkasi tanlanmagan</span>`;
        const removeBtn = f
          ? `<button type="button" class="btn btn-tiny" data-unwatch="${f.id}" title="Kuzatuvdan olib tashlash">Olib tashlash</button>`
          : "";
        return `<li>
          <div class="row">
            <strong>${escapeHtml(c.label)}</strong>
            <span class="country-path-actions">
              <button type="button" class="btn btn-tiny btn-primary" data-pick-country="${c.key}">${path ? "O‘zgartirish" : "Server papkasi"}</button>
              ${removeBtn}
            </span>
          </div>
          ${pathHtml}
          ${countryAiRows(c.key)}
        </li>`;
      })
      .join("");
    const resume = state.resumeWatch
      ? `<li><button type="button" class="btn btn-tiny btn-primary" data-resume-watch="1">«${escapeHtml(
          state.resumeWatch.name || "Papka"
        )}» kuzatuvini davom ettirish</button></li>`
      : "";
    list.innerHTML = resume + list.innerHTML;
    const n = Object.keys(byCountry).length;
    const filesValue = $("files-value");
    if (filesValue) filesValue.textContent = n ? `${n} / 6 davlat` : "Davlat bo‘yicha tanlang";
    const current = byCountry[state.country];
    const bar = $("pipeline-file-path");
    if (bar) {
      bar.textContent = current
        ? current.path
        : `${countryLabel(state.country)} uchun papka tanlanmagan`;
      bar.title = current ? current.path : "";
    }
  }

  function renderHomeCountryTabs() {
    /* Kirish UI endi yon kartalar orqali — eski tablar yashirin. */
    renderHomeDeviceCards();
  }

  function homePeaceIconHtml() {
    return `<img class="home-device-icon" src="/static/img/home-peace-icon.png?v=2" alt="" width="16" height="16" draggable="false" />`;
  }

  function homeFileTypeSvg(type) {
    /* AI xizmat iconlari bilan bir xil stroke uslubi (viewBox 24) */
    const t = String(type || "other").toLowerCase();
    const paths = {
      pdf: '<path d="M7 3h7l5 5v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/>',
      docx: '<path d="M7 3h7l5 5v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/><path d="M14 3v5h5"/><path d="M9 14l2 4 2-4M15 14v4"/>',
      text: '<path d="M5 6h14M5 12h10M5 18h7"/>',
      image:
        '<rect x="4" y="5" width="16" height="14" rx="2"/><path d="M8 15l2.2-3 2 2.2L15 11l3 4"/>',
      audio:
        '<path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
      video:
        '<rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10l5-3v10l-5-3z"/>',
      other:
        '<path d="M7 3h7l5 5v13a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/><path d="M14 3v5h5"/>',
    };
    const d = paths[t] || paths.other;
    return `<svg class="home-device-icon-svg" viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true">${d}</svg>`;
  }

  function homeDeviceIconHtml(fileType) {
    if (fileType) return homeFileTypeSvg(fileType);
    return homePeaceIconHtml();
  }

  function homeBusyFor(countryKey) {
    return state.homeBusy[countryKey] || null;
  }

  function homeStageLabel(stage) {
    const hit = FLOW_STAGES.find((s) => s.id === stage);
    if (hit) return hit.label;
    if (stage === "error") return "Xato";
    return "Ishlanmoqda";
  }

  function noteHomeDocActivity(doc) {
    if (!doc || !doc.country) return;
    const key = String(doc.country);
    const stage = flowStageOf(doc);
    const status = String(doc.status || "");
    const active =
      status === "pending" ||
      status === "processing" ||
      (status !== "done" && status !== "error" && stage !== "done");
    if (active) {
      state.homeBusy[key] = {
        id: Number(doc.id),
        file_type: doc.file_type || "other",
        stage,
        status,
        filename: doc.filename || "",
      };
      syncRegionMapBusy();
      return;
    }
    const cur = state.homeBusy[key];
    if (cur && Number(cur.id) === Number(doc.id)) {
      state.homeBusy[key] = {
        ...cur,
        stage: status === "error" ? "error" : "done",
        status,
        finishing: true,
      };
      syncRegionMapBusy();
      window.setTimeout(() => {
        const now = state.homeBusy[key];
        if (now && Number(now.id) === Number(doc.id) && now.finishing) {
          delete state.homeBusy[key];
          renderHomeDeviceCards();
          syncRegionMapBusy();
          requestAnimationFrame(() => updateHomeSignals());
        }
      }, 1600);
    }
  }

  function homeBriefFor(group) {
    const items = (group && group.items) || [];
    const doc = items[0];
    if (!doc) return { text: "Hali maʼlumot kelmagan.", empty: true, when: "" };
      const text = clipText(doc.summary || doc.translation_uz || doc.filename || "", 160);
    return {
      text: text || "Xulosa matni hali yoʻq.",
      empty: !text,
      when: formatWhen(doc.updated_at || doc.created_at),
      count: group.total || items.length || 0,
    };
  }

  function homeDeviceCardHtml(country, group, count, side) {
    const brief = homeBriefFor(group);
    const busy = homeBusyFor(country.key);
    const live = Number(count) > 0 || (group && (group.items || []).length > 0) || !!busy;
    const active = state.homeCountry === country.key;
    const busyCls = busy
      ? ` is-busy${busy.finishing ? " is-busy-done" : ""}${busy.stage === "error" ? " is-busy-error" : ""}`
      : "";
    const stageText = busy
      ? busy.finishing && busy.stage === "done"
        ? "Tayyor"
        : homeStageLabel(busy.stage)
      : "";
    const titleExtra = busy && busy.filename ? ` · ${busy.filename}` : "";
    const lineText = busy
      ? clipText(busy.filename || stageText || "Ishlanmoqda", 42)
      : clipText(brief.text || "", 42);
    const statusBit = stageText || brief.when || "";
    const fileBadge = busy
      ? `<span class="home-device-file-badge" aria-hidden="true" title="${escapeHtml(
          stageText || "Ishlanmoqda"
        )}">${homeFileTypeSvg(busy.file_type || "other")}</span>`
      : "";
    return `<button type="button" class="home-device-card${active ? " is-active" : ""}${
      live ? " is-live" : ""
    }${busyCls}" data-home-country="${escapeHtml(country.key)}" data-home-side="${side}" title="${escapeHtml(
      (country.label || "") + titleExtra
    )}">
      <span class="home-device-led" aria-hidden="true"></span>
      <span class="home-device-sweep" aria-hidden="true"></span>
      ${fileBadge}
      <span class="home-device-node" aria-hidden="true">
        ${homePeaceIconHtml()}
      </span>
      <span class="home-device-body">
        <span class="home-device-name">${escapeHtml(country.label)}</span>
        <span class="home-device-meta">
          <span class="home-device-count"><b>${Number(count) || brief.count || 0}</b> ta fayl</span>
          ${
            statusBit
              ? `<span class="home-device-status${stageText ? " is-stage" : ""}">${escapeHtml(
                  statusBit
                )}</span>`
              : ""
          }
        </span>
        <span class="home-device-line${brief.empty && !busy ? " is-empty" : ""}">${escapeHtml(
          lineText || " "
        )}</span>
      </span>
    </button>`;
  }

  function homeCountrySides() {
    const byKey = Object.fromEntries((state.countries || COUNTRIES).map((c) => [c.key, c]));
    /* Logo ikki tomoni: chap / o‘ng */
    const leftKeys = ["uz", "kz", "tj"];
    const rightKeys = ["kg", "af", "tm"];
    return {
      left: leftKeys.map((k) => byKey[k]).filter(Boolean),
      right: rightKeys.map((k) => byKey[k]).filter(Boolean),
    };
  }

  function renderHomeDeviceCards() {
    const groups = state.home.groups || [];
    const byKey = Object.fromEntries(groups.map((g) => [g.key, g]));
    const { left, right } = homeCountrySides();
    const leftEl = $("home-col-left");
    const rightEl = $("home-col-right");
    if (leftEl) {
      leftEl.innerHTML = left
        .map((c) => homeDeviceCardHtml(c, byKey[c.key], state.homeStats[c.key] || 0, "left"))
        .join("");
    }
    if (rightEl) {
      rightEl.innerHTML = right
        .map((c) => homeDeviceCardHtml(c, byKey[c.key], state.homeStats[c.key] || 0, "right"))
        .join("");
    }
    const title = $("home-detail-title");
    if (title) {
      const period = PERIOD_LABELS[state.period] || PERIOD_LABELS.day;
      if (state.homeCountry) {
        title.textContent = `${countryLabel(state.homeCountry)} · ${period}`;
      } else {
        title.textContent = `Barcha davlatlar · ${period}`;
      }
    }
    const allBtn = $("btn-home-all");
    if (allBtn) allBtn.hidden = !state.homeCountry;
    const chartTitle = $("home-chart-title");
    if (chartTitle) {
      const period = PERIOD_LABELS[state.period] || PERIOD_LABELS.day;
      chartTitle.textContent = state.homeCountry
        ? `${countryLabel(state.homeCountry)} · diagramma`
        : `Barcha davlatlar · ${period}`;
    }
    syncRegionMapBusy();
  }

  const countryMapCache = new Map();

  async function loadCountryMapSvg(code) {
    if (countryMapCache.has(code)) return countryMapCache.get(code);
    const res = await fetch(`/static/img/maps/${code}.svg?v=3`);
    if (!res.ok) throw new Error("map");
    const raw = await res.text();
    countryMapCache.set(code, raw);
    return raw;
  }

  async function loadRegionMapSvg() {
    const key = "region";
    if (countryMapCache.has(key)) return countryMapCache.get(key);
    const res = await fetch(`/static/img/maps/region.svg?v=2`);
    if (!res.ok) throw new Error("region");
    const raw = await res.text();
    countryMapCache.set(key, raw);
    return raw;
  }

  function mountCountryMap(host, code, scope) {
    if (!host) return;
    if (host.dataset.mapCode === code && host.querySelector("svg")) return;
    host.dataset.pendingMap = code;
    const gid = `m${scope}${code}`;
    loadCountryMapSvg(code)
      .then((raw) => {
        if (host.dataset.pendingMap !== code) return;
        host.innerHTML = raw.replaceAll("__GID__", gid);
        host.dataset.mapCode = code;
      })
      .catch(() => {
        if (host.dataset.pendingMap !== code) return;
        host.innerHTML = "";
        delete host.dataset.mapCode;
      });
  }

  function highlightRegionMap(host, code) {
    if (!host) return;
    host.querySelectorAll(".country-region").forEach((g) => {
      const on = !!code && g.getAttribute("data-country") === code;
      g.classList.toggle("is-active", on);
      g.setAttribute("aria-pressed", on ? "true" : "false");
    });
    syncRegionMapBusy(host);
  }

  function syncRegionMapBusy(host) {
    const el = host || $("home-country-map-center");
    if (!el) return;
    el.querySelectorAll(".country-region").forEach((g) => {
      const code = g.getAttribute("data-country") || "";
      const busy = homeBusyFor(code);
      const processing = !!(busy && !busy.finishing);
      g.classList.toggle("is-processing", processing);
    });
  }

  function fitRegionMapViewBox(host) {
    if (!host) return;
    const svg = host.querySelector("svg.home-region-map");
    if (!svg || svg.dataset.fitted === "1") return;
    /* Region atrofidagi bo‘sh joyni qisqartirish — CSS scale hitsiz */
    svg.setAttribute("viewBox", "55 215 880 575");
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    svg.dataset.fitted = "1";
  }

  function enhanceRegionMapExtrude(host) {
    if (!host || host.dataset.extrudeReady === "1") return;
    const svg = host.querySelector("svg.home-region-map");
    if (!svg) return;
    host.querySelectorAll(".country-region").forEach((g) => {
      const fill = g.querySelector(".cr-fill");
      if (!fill || g.querySelector(".cr-extrude")) return;
      const extrude = fill.cloneNode(true);
      extrude.removeAttribute("fill");
      extrude.classList.remove("cr-fill");
      extrude.classList.add("cr-extrude");
      g.insertBefore(extrude, fill);
    });
    host.dataset.extrudeReady = "1";
  }

  function onRegionCountryActivate(e) {
    const g = e.currentTarget;
    if (!g || !g.classList.contains("country-region")) return;
    if (e.type === "keydown" && e.key !== "Enter" && e.key !== " ") return;
    if (e.type === "keydown") e.preventDefault();
    e.stopPropagation();
    const code = g.getAttribute("data-country") || "";
    if (!code) return;
    setHomeCountry(code);
  }

  function wireRegionMapButtons(host) {
    if (!host) return;
    host.querySelectorAll(".country-region").forEach((g) => {
      const code = g.getAttribute("data-country") || "";
      g.setAttribute("role", "button");
      g.setAttribute("tabindex", "0");
      g.setAttribute("aria-label", countryLabel(code));
      if (!g.hasAttribute("aria-pressed")) g.setAttribute("aria-pressed", "false");
      if (g.dataset.mapWired === "1") return;
      g.dataset.mapWired = "1";
      g.addEventListener("click", onRegionCountryActivate);
      g.addEventListener("keydown", onRegionCountryActivate);
    });
  }

  function mountHomeRegionPane(host, gid, activeCode) {
    if (!host) return;
    if (host.dataset.mapCode === "region" && host.querySelector("svg")) {
      fitRegionMapViewBox(host);
      enhanceRegionMapExtrude(host);
      wireRegionMapButtons(host);
      highlightRegionMap(host, activeCode);
      return;
    }
    host.dataset.pendingMap = "region";
    loadRegionMapSvg()
      .then((raw) => {
        if (host.dataset.pendingMap !== "region") return;
        host.innerHTML = raw.replaceAll("__GID__", gid);
        host.dataset.mapCode = "region";
        delete host.dataset.extrudeReady;
        fitRegionMapViewBox(host);
        enhanceRegionMapExtrude(host);
        wireRegionMapButtons(host);
        highlightRegionMap(host, activeCode);
      })
      .catch(() => {
        if (host.dataset.pendingMap !== "region") return;
        host.innerHTML = "";
        delete host.dataset.mapCode;
        delete host.dataset.extrudeReady;
      });
  }

  function homeSideForCountry(code) {
    if (!code) return "";
    return "center";
  }

  function updateHomeRegionMaps() {
    const view = $("view-home");
    const code = state.homeCountry || "";
    if (view) {
      if (code) view.setAttribute("data-home-country", code);
      else view.removeAttribute("data-home-country");
      view.setAttribute("data-home-side", "center");
    }
    /* Markazdagi katta xarita — tanlangan davlat ajratiladi */
    mountHomeRegionPane($("home-country-map-center"), "homeC", code);
  }

  function updateCountryGlass(key, scope) {
    /* Pipeline yakka xarita — Kirish region xaritasi alohida */
    if (scope === "home") {
      updateHomeRegionMaps();
      return;
    }
    const code = String(key || "").trim();
    const ok = ["kz", "uz", "tj", "kg", "af", "tm"].includes(code);
    const wrap = $("pipeline-country-glass");
    const host = $("pipeline-country-map");
    const view = $("view-pipeline");
    if (!wrap || !host) return;
    if (!ok) {
      wrap.hidden = true;
      wrap.setAttribute("aria-hidden", "true");
      host.innerHTML = "";
      delete host.dataset.mapCode;
      delete host.dataset.pendingMap;
      if (view) view.removeAttribute("data-pipeline-country");
      return;
    }
    wrap.hidden = false;
    wrap.setAttribute("aria-hidden", "false");
    if (view) view.setAttribute("data-pipeline-country", code);
    mountCountryMap(host, code, "pipeline");
  }

  function updateHomeCountryGlass() {
    updateHomeRegionMaps();
  }

  function syncHomeDetailVisibility() {
    const view = $("view-home");
    if (view) view.classList.toggle("has-home-detail", true);
    const detail = $("home-detail");
    if (detail) detail.classList.add("is-open");
  }

  function renderHomeGroups(groups) {
    const grid = $("home-grid");
    if (!grid) return;
    renderHomeDeviceCards();
    updateHomeRegionMaps();
    syncHomeDetailVisibility();
    const filtered = state.homeCountry
      ? (groups || []).filter((g) => g.key === state.homeCountry)
      : groups || [];
    state.home.ids = new Set();
    const parts = [];
    filtered.forEach((g) => {
      const items = g.items || [];
      items.forEach((doc) => {
        if (doc && doc.id) state.home.ids.add(doc.id);
      });
      if (!items.length && !state.homeCountry) return;
      const tiles = items.length
        ? `<div class="home-grid-inner">${items.map((doc) => homeTileHtml(doc)).join("")}</div>`
        : `<p class="home-group-empty">Bu davrda hali xulosa yo‘q.</p>`;
      parts.push(`
        <section class="home-group" data-home-group="${escapeHtml(g.key)}">
          <div class="home-group-head">
            <h3>${escapeHtml(g.label)}</h3>
            <span>${g.total || items.length || 0} ta fayl</span>
          </div>
          ${tiles}
        </section>`);
    });
    grid.innerHTML = parts.join("");
    const sk = $("home-skeleton");
    if (sk) sk.hidden = true;
    const empty = $("home-empty");
    if (empty) empty.hidden = state.home.ids.size > 0 || (!!state.homeCountry && parts.length > 0);
    requestAnimationFrame(() => updateHomeSignals());
  }

  function setHomeCountry(key) {
    const code = key || "";
    state.homeCountry = code;
    if (code) setCountry(code);
    syncHomeDetailVisibility();
    renderHomeCountryTabs();
    renderHomeGroups(state.home.groups || []);
    loadCountryStats();
    updateHomeRegionMaps();
    requestAnimationFrame(() => updateHomeSignals());
  }

  function renderCountryStats(data) {
    const items = data.countries || [];
    state.homeStats = Object.fromEntries(items.map((c) => [c.key, c.count || 0]));
    state._lastCountryStats = items;
    renderHomeDeviceCards();
    const list = $("stat-list");
    if (list) {
      list.innerHTML = items
        .map(
          (c) => `<button type="button" class="stat-card${
            c.key === state.homeCountry ? " is-active" : ""
          }" data-home-country="${c.key}"><span>${escapeHtml(c.label)}</span><strong>${c.count}</strong></button>`
        )
        .join("");
    }
    const chart = $("stat-chart");
    if (chart) chart.hidden = true;
    const chartBtn = $("btn-stats-chart");
    if (chartBtn) chartBtn.classList.toggle("is-active", state.chartOpen);
  }

  function renderHomeChartCountries(items) {
    const chart = $("home-stat-chart");
    const meta = $("home-stat-meta");
    if (!chart) return;
    chart.classList.remove("is-types");
    let all = Array.isArray(items) ? items : state._lastCountryStats || [];
    if (!all.length) {
      all = (state.countries || COUNTRIES).map((c) => ({
        key: c.key,
        label: c.label,
        count: state.homeStats[c.key] || 0,
      }));
    }
    const max = Math.max(1, ...all.map((c) => Number(c.count) || 0));
    const total = all.reduce((s, c) => s + (Number(c.count) || 0), 0);
    chart.innerHTML = all
      .map((c) => {
        const count = Number(c.count) || 0;
        const h = Math.max(10, Math.round((count / max) * 100));
        return `<button type="button" class="home-stat-bar" data-home-country="${escapeHtml(
          c.key
        )}" title="${escapeHtml(c.label)}: ${count}">
          <span class="home-stat-bar-track">
            <span class="home-stat-bar-fill" style="height:${h}%"></span>
          </span>
          <span class="home-stat-bar-label">${escapeHtml(c.label.slice(0, 6))}<br><b>${count}</b></span>
        </button>`;
      })
      .join("");
    if (meta) {
      meta.innerHTML = `
        <div class="home-stat-kpi"><span>Davlatlar</span><strong>${all.length}</strong></div>
        <div class="home-stat-kpi"><span>Jami fayl</span><strong>${total}</strong></div>
        <div class="home-stat-kpi"><span>Maks.</span><strong>${max}</strong></div>`;
    }
  }

  function renderHomeChartTypes(data) {
    const chart = $("home-stat-chart");
    const meta = $("home-stat-meta");
    if (!chart) return;
    chart.classList.add("is-types");
    const types = (data && data.types) || [];
    const max = Math.max(1, ...types.map((t) => Number(t.count) || 0));
    const total = Number(data.total) || types.reduce((s, t) => s + (Number(t.count) || 0), 0);
    const ragTotal = Number(data.in_rag) || types.reduce((s, t) => s + (Number(t.in_rag) || 0), 0);
    chart.innerHTML = types
      .map((t) => {
        const count = Number(t.count) || 0;
        const rag = Math.min(count, Number(t.in_rag) || 0);
        const h = Math.max(count ? 12 : 8, Math.round((count / max) * 100));
        const ragH = count ? Math.max(rag ? 8 : 0, Math.round((rag / count) * 100)) : 0;
        return `<div class="home-stat-bar is-type" title="${escapeHtml(t.label)}: ${count} ta · bazada ${rag}">
          <span class="home-stat-bar-track">
            <span class="home-stat-bar-fill is-total" style="height:${h}%">
              <span class="home-stat-bar-fill is-rag" style="height:${ragH}%"></span>
            </span>
          </span>
          <span class="home-stat-bar-label">${escapeHtml(t.label)}<br><b>${count}</b>${
            rag ? `<small>·${rag}</small>` : ""
          }</span>
        </div>`;
      })
      .join("");
    if (meta) {
      meta.innerHTML = `
        <div class="home-stat-kpi"><span>Fayllar</span><strong>${total}</strong></div>
        <div class="home-stat-kpi"><span>Bazada</span><strong>${ragTotal}</strong></div>
        <div class="home-stat-kpi"><span>Turlar</span><strong>${types.length}</strong></div>
        <div class="home-stat-legend">
          <span class="leg-total">Jami tur</span>
          <span class="leg-rag">Bazaga yuklangan</span>
        </div>`;
    }
  }

  async function refreshHomeChart() {
    const chartTitle = $("home-chart-title");
    const period = PERIOD_LABELS[state.period] || PERIOD_LABELS.day;
    if (!state.homeCountry) {
      if (chartTitle) chartTitle.textContent = `Barcha davlatlar · ${period}`;
      renderHomeChartCountries(state._lastCountryStats || []);
      return;
    }
    if (chartTitle) {
      chartTitle.textContent = `${countryLabel(state.homeCountry)} · fayl turlari`;
    }
    try {
      const data = await api(
        `/api/stats/countries/${encodeURIComponent(state.homeCountry)}?period=${state.period}`
      );
      state._lastTypeStats = data;
      renderHomeChartTypes(data);
    } catch (_) {
      renderHomeChartTypes({
        types: ["pdf", "audio", "image", "docx", "text", "video"].map((k) => ({
          key: k,
          label: fileKindLabel(k),
          count: 0,
          in_rag: 0,
        })),
        total: 0,
        in_rag: 0,
      });
    }
  }

  async function loadCountryStats() {
    try {
      const data = await api(`/api/stats/countries?period=${state.period}`);
      renderCountryStats(data);
    } catch (_) {
      /* ignore */
    }
    await refreshHomeChart();
    requestAnimationFrame(() => updateHomeSignals());
  }

  function updateCountryChrome() {
    renderCountryTabs();
    renderCountryFiles();
    const label = countryLabel(state.country);
    const title = $("pipeline-country-title");
    if (title) title.textContent = label;
    const emptyP = empty && empty.querySelector("p");
    if (emptyP) {
      emptyP.textContent = `${label} uchun hali qayta ishlangan fayl yo‘q. Chapdan shu davlat uchun fayl qo‘shing.`;
    }
    const hint = document.querySelector("#view-chat .hint");
    paintCountryChips();
    if (hint) {
      const rag = (state.rag && state.rag.by_country && state.rag.by_country[state.country]) || {};
      const n = Number(rag.documents || 0);
      hint.textContent = n
        ? `Javob ${label} bazasidan olinadi (${n} ta hujjat).`
        : `Javob ${label} bazasidan olinadi. Bu davlatda hali «Bazaga yozish» qilinmagan.`;
    }
  }

  function emptyChatStore() {
    return { v: 2, sessions: [], active: {} };
  }

  function chatId() {
    return `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
  }

  function chatTitleFromMessages(list) {
    const first = (list || []).find((m) => m && m.role === "user" && m.text);
    const t = String((first && first.text) || "")
      .trim()
      .replace(/\s+/g, " ");
    if (!t) return "Yangi chat";
    return t.length > 42 ? `${t.slice(0, 40)}…` : t;
  }

  function migrateChatStore(raw) {
    if (raw && raw.v === 2 && Array.isArray(raw.sessions)) {
      return {
        v: 2,
        sessions: raw.sessions.filter((s) => s && s.id),
        active: raw.active && typeof raw.active === "object" ? raw.active : {},
      };
    }
    const store = emptyChatStore();
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return store;
    Object.keys(raw).forEach((country) => {
      const list = raw[country];
      if (!Array.isArray(list) || !list.length) return;
      const id = chatId();
      store.sessions.push({
        id,
        country,
        title: chatTitleFromMessages(list),
        updatedAt: Date.now(),
        messages: list,
      });
      store.active[country] = id;
    });
    return store;
  }

  function readChatStore() {
    try {
      const raw = localStorage.getItem(CHAT_KEY);
      const data = raw ? JSON.parse(raw) : {};
      return migrateChatStore(data && typeof data === "object" ? data : {});
    } catch (_) {
      return emptyChatStore();
    }
  }

  function writeChatStore(store) {
    try {
      localStorage.setItem(CHAT_KEY, JSON.stringify(store));
    } catch (_) {
      /* ignore */
    }
  }

  function countryChatSessions(country) {
    const key = country || state.country;
    return readChatStore()
      .sessions.filter((s) => s.country === key)
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  }

  function ensureChatSession(country) {
    const key = country || state.country;
    const store = readChatStore();
    const activeId = store.active[key];
    let sess =
      store.sessions.find((s) => s.id === activeId && s.country === key) ||
      store.sessions
        .filter((s) => s.country === key)
        .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))[0];
    if (!sess) {
      sess = {
        id: chatId(),
        country: key,
        title: "Yangi chat",
        updatedAt: Date.now(),
        messages: [],
      };
      store.sessions.unshift(sess);
    }
    store.active[key] = sess.id;
    writeChatStore(store);
    return sess;
  }

  function chatHistory(country) {
    const sess = ensureChatSession(country);
    return Array.isArray(sess.messages) ? sess.messages : [];
  }

  function pushChatMessage(role, text, sources) {
    const country = state.country;
    const store = readChatStore();
    const id = store.active[country];
    let sess = store.sessions.find((s) => s.id === id && s.country === country);
    if (!sess) {
      sess = {
        id: chatId(),
        country,
        title: "Yangi chat",
        updatedAt: Date.now(),
        messages: [],
      };
      store.sessions.unshift(sess);
      store.active[country] = sess.id;
    }
    sess.messages = Array.isArray(sess.messages) ? sess.messages.slice() : [];
    sess.messages.push({
      role,
      text: String(text || ""),
      sources: Array.isArray(sources) ? sources.filter(Boolean).slice(0, 8) : [],
    });
    sess.messages = sess.messages.slice(-CHAT_LIMIT);
    sess.updatedAt = Date.now();
    if (role === "user") sess.title = chatTitleFromMessages(sess.messages);
    const others = store.sessions.filter((s) => s.country !== country || s.id === sess.id);
    const rest = store.sessions
      .filter((s) => s.country === country && s.id !== sess.id)
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))
      .slice(0, CHAT_SESSION_LIMIT - 1);
    store.sessions = others.concat(rest);
    writeChatStore(store);
  }

  function startNewChat() {
    if (state.chatBusy) return;
    const country = state.country;
    const store = readChatStore();
    const current = store.sessions.find(
      (s) => s.id === store.active[country] && s.country === country
    );
    if (current && !(current.messages || []).length) {
      renderChatHistory();
      return;
    }
    const sess = {
      id: chatId(),
      country,
      title: "Yangi chat",
      updatedAt: Date.now(),
      messages: [],
    };
    store.sessions.unshift(sess);
    store.active[country] = sess.id;
    writeChatStore(store);
    renderChatHistory();
    const input = $("chat-input");
    if (input) input.focus();
  }

  function deleteChatSession(id) {
    if (state.chatBusy) return;
    const country = state.country;
    const store = readChatStore();
    const target = store.sessions.find((s) => s.id === id && s.country === country);
    if (!target) return;
    const hasMsgs = (target.messages || []).length > 0;
    if (hasMsgs && !confirm("Shu suhbatni o‘chirasizmi?")) return;
    const wasActive = store.active[country] === id;
    store.sessions = store.sessions.filter((s) => !(s.country === country && s.id === id));
    if (wasActive) {
      const next = store.sessions
        .filter((s) => s.country === country)
        .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))[0];
      if (next) store.active[country] = next.id;
      else delete store.active[country];
    }
    writeChatStore(store);
    ensureChatSession(country);
    renderChatHistory();
  }

  function openChatSession(id) {
    if (state.chatBusy) return;
    const country = state.country;
    const store = readChatStore();
    const sess = store.sessions.find((s) => s.id === id && s.country === country);
    if (!sess) return;
    store.active[country] = sess.id;
    writeChatStore(store);
    renderChatHistory();
  }

  function chatWelcomeHtml() {
    const label = countryLabel(state.country);
    return `<div class="chat-bubble bot">${escapeHtml(
      label
    )} bo‘yicha savol bering. Pipeline da «Bazaga yozish» orqali shu davlat bazasiga yozilgan matnlar ishlatiladi.</div>`;
  }

  function chatMessageHtml(msg) {
    if (!msg || !msg.text) return "";
    if (msg.role === "user") {
      return `<div class="chat-bubble user">${escapeHtml(msg.text)}</div>`;
    }
    const names = [...new Set((msg.sources || []).filter(Boolean))];
    const src = names.length
      ? `<p class="chat-sources">Manba: ${escapeHtml(names.join(", "))}</p>`
      : "";
    return `<div class="chat-bubble bot">${formatChatReply(msg.text)}${src}</div>`;
  }

  function formatChatWhen(ts) {
    const n = Number(ts) || 0;
    if (!n) return "";
    try {
      return new Date(n).toLocaleString("uz-UZ", {
        day: "2-digit",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch (_) {
      return "";
    }
  }

  function renderChatSessions() {
    const box = $("chat-sessions");
    if (!box) return;
    const sessions = countryChatSessions(state.country);
    const activeId = (readChatStore().active || {})[state.country];
    const titleEl = $("chat-active-title");
    const active = sessions.find((s) => s.id === activeId);
    if (titleEl) titleEl.textContent = (active && active.title) || "RAG chat";
    if (!sessions.length) {
      box.innerHTML = `<p class="chat-sessions-empty">Hali suhbat yo‘q. «Yangi chat» bosing.</p>`;
      return;
    }
    box.innerHTML = sessions
      .map((s) => {
        const title = escapeHtml(s.title || "Yangi chat");
        const when = escapeHtml(formatChatWhen(s.updatedAt));
        const activeCls = s.id === activeId ? " is-active" : "";
        const sid = escapeHtml(s.id);
        return `<div class="chat-session-item${activeCls}" role="listitem">
          <button type="button" class="chat-session-open" data-chat-open="${sid}" title="${title}">
            <span class="chat-session-title">${title}</span>
            ${when ? `<span class="chat-session-meta">${when}</span>` : ""}
          </button>
          <button type="button" class="chat-session-delete" data-chat-delete="${sid}" title="O‘chirish" aria-label="O‘chirish">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/><path d="M10 11v6M14 11v6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>
          </button>
        </div>`;
      })
      .join("");
  }

  function renderChatHistory() {
    const box = $("chat-messages");
    if (!box) return;
    const items = chatHistory(state.country);
    box.innerHTML = items.length ? items.map(chatMessageHtml).join("") : chatWelcomeHtml();
    box.scrollTop = box.scrollHeight;
    renderChatSessions();
  }

  function setCountry(key, reload) {
    if (!key) return;
    const changed = key !== state.country;
    state.country = key;
    try {
      localStorage.setItem(COUNTRY_KEY, key);
    } catch (_) {
      /* ignore */
    }
    updateCountryChrome();
    updateCountryGlass(key, "pipeline");
    if (changed) {
      renderChatHistory();
      probeCountryConnections();
    }
    if (reload !== false) resetPipelineFeed();
  }

  function resetPipelineFeed() {
    state.docs.clear();
    stopSpeech();
    if (feed) feed.innerHTML = "";
    state.offset = 0;
    state.hasMore = true;
    state.loading = false;
    loadPage();
  }

  function fillSelect(select, entries, current) {
    select.innerHTML = "";
    for (const [value, label] of entries) {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      if (value === current) opt.selected = true;
      select.appendChild(opt);
    }
  }

  function setDropdownOpen(id, open) {
    const root = $(id);
    if (!root) return;
    const trigger = root.querySelector(".dropdown-trigger");
    const panel = root.querySelector(".dropdown-panel");
    root.classList.toggle("is-open", open);
    if (panel) panel.hidden = !open;
    if (trigger) trigger.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function toggleDropdown(id) {
    const el = $(id);
    if (!el) return;
    const willOpen = !el.classList.contains("is-open");
    DROPDOWNS.forEach((other) => setDropdownOpen(other, other === id && willOpen));
    if (willOpen) setModelPanelOpen(false);
    if (willOpen && id === "dd-files") {
      refreshFolders().catch(() => {});
    }
  }

  function workerIdForModel(key, kind) {
    const k = String(key || "").toLowerCase();
    if (kind === "translate") return k.startsWith("translategemma") ? "translategemma" : "nllb";
    if (kind === "asr") return "seamless";
    if (kind === "ocr") return k === "surya" ? "surya" : "gemma";
    return "gemma";
  }

  function workerById(id) {
    return (state.workers || []).find((w) => w.id === id) || null;
  }

  function paintOptionStates() {
    document.querySelectorAll(".option-btn[data-worker-ref]").forEach((btn) => {
      const w = workerById(btn.getAttribute("data-worker-ref"));
      const ready = !btn.disabled;
      const st = (w && w.state) || (ready ? "unknown" : "weights_missing");
      btn.classList.remove("is-live", "is-listening", "is-down", "is-weights_missing", "is-unknown");
      btn.classList.add(`is-${st}`);
      const hint = btn.querySelector("small");
      if (hint && w && w.state_label) {
        const extra = ready ? btn.getAttribute("data-backend") || "" : "diskda yo‘q";
        hint.textContent = extra ? `${w.state_label} · ${extra}` : w.state_label;
      }
    });
  }

  function fillOptionList(list, models, current, attr, kind) {
    list.innerHTML = "";
    if (!models.length) {
      list.innerHTML = `<div class="picker-empty">Tizimda model topilmadi</div>`;
      return;
    }
    for (const m of models) {
      const btn = document.createElement("button");
      btn.type = "button";
      const workerId = workerIdForModel(m.key, kind);
      btn.className = "option-btn" + (m.key === current ? " is-current" : "");
      btn.disabled = !m.ready;
      btn.setAttribute(attr, m.key);
      btn.setAttribute("data-worker-ref", workerId);
      btn.setAttribute("data-backend", m.ready ? m.backend || "lokal" : "");
      btn.innerHTML = `<span class="option-head"><span class="model-dot" aria-hidden="true"></span><span>${escapeHtml(
        m.label
      )}</span></span><small>${
        m.ready ? escapeHtml(m.backend || "lokal") : "diskda yo‘q"
      }</small>`;
      list.appendChild(btn);
    }
    paintOptionStates();
  }

  function currentLabel(models, key, fallback) {
    const found = (models || []).find((m) => m.key === key);
    if (found) return found.ready ? found.label : `${found.label} (yo‘q)`;
    return fallback;
  }

  async function loadStatus() {
    const data = await api("/api/status");
    state.settings = data.settings || {};
    state.localSttUrl = data.local_stt_url || "";
    state.rag = data.rag || { documents: 0, chunks: 0, by_country: {} };
    if (data.countries && data.countries.length) state.countries = data.countries;
    renderStatus(data);
    renderCountryTabs();
    updateCountryChrome();
    state.asrModels = data.asr_models || [];
    state.aiLangs = data.settings?.ai_languages || data.asr_languages || {};
    renderAiServiceCards();
    renderCountryFiles();
    return data;
  }

  async function saveSettings(patch) {
    state.settings = await api("/api/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
    renderAiServiceCards();
    renderCountryFiles();
    return state.settings;
  }

  /* ---------- AI sozlamalari ---------- */

  function aiServices() {
    return (state.settings && state.settings.ai_services) || {};
  }

  function aiStatusMap() {
    return (state.settings && state.settings.ai_status) || {};
  }

  function serviceConfigured(id) {
    const st = aiStatusMap()[id];
    if (st && typeof st.configured === "boolean") return st.configured;
    const cfg = aiServices()[id];
    if (id === "transcription") {
      const langs = (cfg && cfg.languages) || {};
      return Object.values(langs).some((item) => item && String(item.api_key || "").trim());
    }
    return !!(cfg && String(cfg.api_key || "").trim());
  }

  function countryServices() {
    return (state.settings && state.settings.ai_country_services) || {};
  }

  function countryServiceCfg(country, serviceId) {
    const bundle = countryServices()[country] || {};
    return bundle[serviceId] || { endpoint: "", api_key: "", model: "" };
  }

  function renderAiServiceCards() {
    renderCountryFiles();
  }

  function toast(message, kind) {
    const stack = $("toast-stack");
    if (!stack || !message) return;
    const el = document.createElement("div");
    el.className = `toast is-${kind || "warn"}`;
    el.textContent = message;
    stack.appendChild(el);
    window.setTimeout(() => {
      el.remove();
    }, 5600);
  }

  function notifyIfUnconfigured(doc) {
    const msg = String((doc && doc.error_message) || "");
    if (doc && doc.status === "error" && msg.includes("Sozlamalar bo'limida API")) {
      toast(NOT_CONFIGURED_MSG, "warn");
    }
  }

  const SPEAKER_ICON =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5 6.5 9H3v6h3.5L11 19V5Z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/></svg>';
  const SPEAK_TITLE = "Xulosani ovozli o‘qish";
  const SPEAK_BUSY_TITLE = "Ovoz tayyorlanmoqda…";

  const EYE_OPEN =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/></svg>';
  const EYE_OFF =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3l18 18"/><path d="M10.6 10.6A3 3 0 0 0 12 15a3 3 0 0 0 2.4-4.4"/><path d="M6.1 6.1C3.7 7.7 2 12 2 12s4 7 10 7c2 0 3.8-.6 5.3-1.5M9.5 5.2A11 11 0 0 1 12 5c6 0 10 7 10 7a18 18 0 0 1-3.2 4.1"/></svg>';

  function fieldHtml(id, label, value, attrs) {
    return `<label class="field">
      <span>${escapeHtml(label)}</span>
      <input id="${id}" type="text" value="${escapeHtml(value || "")}" ${attrs || ""} />
    </label>`;
  }

  function secretFieldHtml(id, label, value) {
    return `<label class="field">
      <span>${escapeHtml(label)}</span>
      <div class="secret-field">
        <input id="${id}" type="password" autocomplete="off" value="${escapeHtml(value || "")}" placeholder="sk-… yoki mahalliy kalit" />
        <button type="button" class="btn btn-eye" id="${id}-toggle" aria-label="Kalitni ko‘rsatish">${EYE_OPEN}</button>
      </div>
    </label>`;
  }

  function transcriptionLangCfg(code) {
    const langs = (aiServices().transcription && aiServices().transcription.languages) || {};
    return langs[code] || { endpoint: "", api_key: "", model: "" };
  }

  function renderAiModalBody() {
    const body = $("ai-modal-body");
    const svc = state.aiModal.service;
    const country = state.aiModal.country;
    if (!body || !svc) return;
    let cfg = { ...countryServiceCfg(country, svc) };
    const presets = ((state.settings || {}).ai_connection_presets || {})[svc] || {};
    const localPreset = presets.local || {};
    const lanPreset = presets.lan || {};
    /* Default: loyihadagi lokal model tanlangan tursin */
    if ((!cfg.endpoint || !cfg.model) && preferLocalAi() && localPreset.endpoint) {
      cfg = {
        ...cfg,
        endpoint: cfg.endpoint || localPreset.endpoint || "",
        model: cfg.model || localPreset.model || defaultModelForService(svc, localPreset),
      };
    }
    const mode = detectConnMode(cfg.endpoint, localPreset.endpoint);
    let extra = "";
    if (svc === "summarization") {
      extra = fieldHtml(
        "ai-context",
        "Context limit (token / belgi)",
        cfg.context_limit || "8192",
        'inputmode="numeric"'
      );
    } else if (svc === "translation") {
      const srcDefault = country === "tj" ? "tgk_Cyrl" : "auto";
      const tgtDefault = country === "tj" ? "uzn_Latn" : "uz";
      extra = `${fieldHtml("ai-source", "Source language", cfg.source_lang || srcDefault, country === "tj" ? 'placeholder="tgk_Cyrl"' : 'placeholder="auto, eng_Latn, rus_Cyrl…"')}
        ${fieldHtml("ai-target", "Target language", cfg.target_lang || tgtDefault, 'placeholder="uzn_Latn"')}`;
    } else if (svc === "ocr") {
      extra = `<label class="field">
        <span>Vision parametrlari</span>
        <textarea id="ai-vision" rows="3" placeholder="Masalan: dpi=300, languages=uz+ru+en">${escapeHtml(
          cfg.vision_params || ""
        )}</textarea>
      </label>`;
    }
    const parsed = parseEndpointParts(cfg.endpoint, lanPreset);
    const sttLang =
      { uz: "uz", kz: "ru", tj: "ru", kg: "ru", tm: "ru", af: "en" }[country] || "uz";
    const modelPlaceholder = defaultModelForService(svc, localPreset) || "model";
    const hint =
      svc === "summarization"
        ? "Default: Shu kompyuter · Xulosa xizmati (8001). IP/LAN: tashqi API."
        : svc === "transcription"
          ? "Default: Shu kompyuter · Transkripsiya (8006). IP/LAN: tashqi STT."
          : svc === "translation"
            ? "Default: Shu kompyuter · Tarjima (8003). IP/LAN: tashqi API."
            : "Default: Shu kompyuter · Matn ajratish (8004).";
    body.innerHTML = `
      <p class="hint">${escapeHtml(hint)}</p>
      <div class="ai-conn-modes" role="group" aria-label="Ulanish turi">
        <button type="button" class="btn btn-tiny ai-conn-mode${mode === "local" ? " is-active" : ""}" data-conn-mode="local">Shu kompyuter</button>
        <button type="button" class="btn btn-tiny ai-conn-mode${mode === "ip" ? " is-active" : ""}" data-conn-mode="ip">IP / LAN</button>
      </div>
      <div class="ai-conn-ip${mode === "ip" ? "" : " is-collapsed"}" id="ai-conn-ip">
        <div class="ai-conn-ip-grid">
          ${fieldHtml("ai-host", "IP manzil", parsed.host, 'placeholder="192.168.1.88" inputmode="decimal"')}
          ${fieldHtml("ai-port", "Port", parsed.port, `placeholder="${escapeHtml(defaultLanPortForService(svc))}" inputmode="numeric"`)}
        </div>
        <button type="button" class="btn btn-tiny" id="btn-ai-apply-ip">IP dan URL yasash</button>
      </div>
      ${fieldHtml("ai-endpoint", "API endpoint URL", cfg.endpoint, `placeholder="${escapeHtml(
        localPreset.endpoint || `http://127.0.0.1:${defaultLocalPortForService(svc)}`
      )}"`)}
      ${fieldHtml(
        "ai-model",
        "Model nomi",
        cfg.model,
        `placeholder="${escapeHtml(modelPlaceholder)}"`
      )}
      ${secretFieldHtml("ai-key", "API kalit (ixtiyoriy)", cfg.api_key)}
      ${extra}
      <input type="hidden" id="ai-conn-stt-lang" value="${escapeHtml(sttLang)}" />
      <input type="hidden" id="ai-conn-svc" value="${escapeHtml(svc)}" />
    `;
    bindAiConnModeButtons(localPreset, lanPreset);
  }

  function detectConnMode(endpoint, localEndpoint) {
    const ep = String(endpoint || "").trim();
    if (!ep) return preferLocalAi() ? "local" : "ip";
    if (isLocalEndpoint(ep)) return "local";
    const local = String(localEndpoint || "").trim();
    if (local && ep.replace(/\/$/, "") === local.replace(/\/$/, "")) return "local";
    return "ip";
  }

  function parseEndpointParts(endpoint, lanPreset) {
    const fallbackHost = (lanPreset && lanPreset.host) || "192.168.1.88";
    const fallbackPort = (lanPreset && lanPreset.port) || defaultLanPortForService(state.aiModal.service);
    const raw = String(endpoint || "").trim();
    if (!raw) return { host: fallbackHost, port: fallbackPort };
    try {
      const u = new URL(raw.includes("://") ? raw : `http://${raw}`);
      return {
        host: u.hostname || fallbackHost,
        port: u.port || fallbackPort,
      };
    } catch (_) {
      return { host: fallbackHost, port: fallbackPort };
    }
  }

  function buildEndpointFromIp(svc, host, port, sttLang) {
    const h = String(host || "")
      .trim()
      .replace(/^https?:\/\//i, "")
      .split("/")[0]
      .split(":")[0];
    if (!h) return "";
    const p = String(port || "").trim() || defaultLanPortForService(svc);
    if (svc === "transcription") {
      const lang = sttLang || "uz";
      return `http://${h}:${p}/v1/${lang}/audio/transcriptions`;
    }
    return `http://${h}:${p}`;
  }

  function defaultLanPortForService(svc) {
    if (svc === "transcription") return "8001";
    if (svc === "ocr") return "8004";
    if (svc === "summarization" || svc === "translation") return "11434";
    return "8001";
  }

  function defaultLocalPortForService(svc) {
    const spec = SERVICE_CHIPS.find((s) => s.service === svc);
    return (spec && spec.localPort) || "8001";
  }

  function defaultPortForService(svc) {
    return preferLocalAi() ? defaultLocalPortForService(svc) : defaultLanPortForService(svc);
  }

  function defaultModelForService(svc, preset) {
    if (preset && preset.model) return preset.model;
    const spec = SERVICE_CHIPS.find((s) => s.service === svc);
    if (spec && spec.localModel) return spec.localModel;
    if (svc === "summarization") return "gemma-4";
    if (svc === "transcription") return "seamless-m4t-v2";
    if (svc === "translation") return "nllb-200";
    if (svc === "ocr") return "surya";
    return "";
  }

  function setConnModeActive(mode) {
    document.querySelectorAll(".ai-conn-mode").forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-conn-mode") === mode);
    });
    const box = $("ai-conn-ip");
    if (box) box.classList.toggle("is-collapsed", mode !== "ip");
  }

  function bindAiConnModeButtons(localPreset, lanPreset) {
    document.querySelectorAll(".ai-conn-mode").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-conn-mode");
        const svc = ($("ai-conn-svc") && $("ai-conn-svc").value) || state.aiModal.service;
        setConnModeActive(mode);
        if (mode === "local") {
          if ($("ai-endpoint")) $("ai-endpoint").value = localPreset.endpoint || "";
          if ($("ai-model")) $("ai-model").value = defaultModelForService(svc, localPreset);
          if ($("ai-key")) $("ai-key").value = "";
          toast("Shu kompyuterdagi model ulandi — Saqlash ni bosing", "ok");
          return;
        }
        const host = (lanPreset && lanPreset.host) || "192.168.1.88";
        const port = (lanPreset && lanPreset.port) || defaultLanPortForService(svc);
        if ($("ai-host")) $("ai-host").value = host;
        if ($("ai-port")) $("ai-port").value = port;
        const sttLang = ($("ai-conn-stt-lang") && $("ai-conn-stt-lang").value) || "uz";
        const url = buildEndpointFromIp(svc, host, port, sttLang);
        if ($("ai-endpoint")) $("ai-endpoint").value = url;
        if ($("ai-model")) {
          $("ai-model").value = defaultModelForService(svc, lanPreset);
        }
        if ($("ai-host")) $("ai-host").focus();
      });
    });
    const apply = $("btn-ai-apply-ip");
    if (apply) {
      apply.addEventListener("click", () => {
        const svc = ($("ai-conn-svc") && $("ai-conn-svc").value) || state.aiModal.service;
        const host = ($("ai-host") && $("ai-host").value.trim()) || "";
        const port = ($("ai-port") && $("ai-port").value.trim()) || defaultLanPortForService(svc);
        const sttLang = ($("ai-conn-stt-lang") && $("ai-conn-stt-lang").value) || "uz";
        if (!host) {
          toast("IP manzilni kiriting", "warn");
          return;
        }
        const url = buildEndpointFromIp(svc, host, port, sttLang);
        if ($("ai-endpoint")) $("ai-endpoint").value = url;
        setConnModeActive("ip");
        toast("URL tayyor — Saqlash yoki Ulanishni tekshirish", "ok");
      });
    }
  }

  function localSttUrl() {
    const presets = ((state.settings || {}).ai_connection_presets || {}).transcription || {};
    return (presets.local && presets.local.endpoint) || state.localSttUrl || "http://127.0.0.1:8006";
  }

  function bindSttPickButtons() {
    /* Eski STT tugmalari — endi umumiy Shu kompyuter / IP orqali */
  }

  function setAiModalOpen(open, service, country) {
    const modal = $("ai-settings-modal");
    if (!modal) return;
    state.aiModal.open = !!open;
    if (service) state.aiModal.service = service;
    if (country) state.aiModal.country = country;
    modal.hidden = !open;
    const meta = AI_SERVICES.find((s) => s.id === state.aiModal.service);
    const cLabel = countryLabel(state.aiModal.country);
    if ($("ai-modal-title")) {
      $("ai-modal-title").textContent = meta
        ? `${cLabel} · ${meta.label}`
        : "AI xizmati";
    }
    const msg = $("ai-test-msg");
    if (msg) {
      msg.hidden = true;
      msg.textContent = "";
      msg.className = "ai-test-msg";
    }
    if (open) renderAiModalBody();
  }

  function readModalEndpointFields() {
    return {
      endpoint: ($("ai-endpoint") && $("ai-endpoint").value.trim()) || "",
      api_key: ($("ai-key") && $("ai-key").value.trim()) || "",
      model: ($("ai-model") && $("ai-model").value.trim()) || "",
    };
  }

  function collectAiModalPatch() {
    const svc = state.aiModal.service;
    const base = readModalEndpointFields();
    if (base.endpoint) base.endpoint = normalizeAiEndpoint(base.endpoint);
    if (svc === "summarization") {
      base.context_limit = ($("ai-context") && $("ai-context").value.trim()) || "8192";
    } else if (svc === "translation") {
      const country = state.aiModal.country;
      base.source_lang = ($("ai-source") && $("ai-source").value.trim()) || (country === "tj" ? "tgk_Cyrl" : "auto");
      base.target_lang = ($("ai-target") && $("ai-target").value.trim()) || (country === "tj" ? "uzn_Latn" : "uz");
      if (/^(tg|tj|tgk|tojik|tajik|tgk_cyrl)$/i.test(base.source_lang)) {
        base.source_lang = "tgk_Cyrl";
      }
      if (/^(tg|tj|tgk|tojik|tajik|tgk_cyrl)$/i.test(base.target_lang)) {
        base.target_lang = "tgk_Cyrl";
      }
      if (/translate\.deepcore\.uz/i.test(base.endpoint) && /^(uz|uzb|uzbek)$/i.test(base.target_lang)) {
        base.target_lang = "uzn_Latn";
      }
    } else if (svc === "ocr") {
      base.vision_params = ($("ai-vision") && $("ai-vision").value.trim()) || "";
    }
    return { [svc]: base };
  }

  async function saveAiModal() {
    const country = state.aiModal.country;
    if (!country) {
      toast("Avval davlatni tanlang", "warn");
      return;
    }
    const patch = { ai_country_services: { [country]: collectAiModalPatch() } };
    const btn = $("btn-ai-save");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Saqlanmoqda…";
    }
    try {
      await saveSettings(patch);
      toast("Sozlamalar saqlandi", "ok");
      setAiModalOpen(false);
      paintCountryChips();
      probeCountryConnections();
    } catch (err) {
      toast(err.message || "Saqlanmadi", "err");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Saqlash";
      }
    }
  }

  function isDeepcoreSttUrl(url) {
    const u = String(url || "").trim().toLowerCase();
    return u.includes("deepcore.uz") && (u.includes("/audio/transcriptions") || u.includes("/transcribe"));
  }

  function normalizeDeepcoreEndpoint(url) {
    const raw = String(url || "").trim().replace(/\/docs\/?$/, "").replace(/\/$/, "");
    if (!isDeepcoreSttUrl(raw)) return raw;
    return raw
      .replace(/\/v1\/(?!uz\/|en\/|ru\/)[a-z]{2,3}\/audio\/transcriptions/i, "/v1/uz/audio/transcriptions")
      .replace(/\/transcribe\/(?!en$|ru$)[a-z]{2,3}$/i, "/transcribe");
  }

  function normalizeAiEndpoint(url) {
    let raw = String(url || "").trim().replace(/#.*$/, "");
    raw = raw.replace(/\/api\/tags\/?$/i, "").replace(/\/docs\/?$/, "").replace(/\/$/, "");
    return normalizeDeepcoreEndpoint(raw);
  }

  async function testAiConnection() {
    const fields = readModalEndpointFields();
    if (fields.endpoint) {
      const before = fields.endpoint.trim();
      fields.endpoint = normalizeAiEndpoint(before);
      if (fields.endpoint !== before.replace(/\/docs\/?$/, "").replace(/\/$/, "") && $("ai-endpoint")) {
        $("ai-endpoint").value = fields.endpoint;
      }
    }
    const msg = $("ai-test-msg");
    const btn = $("btn-ai-test");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Tekshirilmoqda…";
    }
    try {
      const res = await api("/api/ai/test", {
        method: "POST",
        body: JSON.stringify({
          service: state.aiModal.service,
          language: state.aiModal.lang || "auto",
          ...fields,
        }),
      });
      if (msg) {
        msg.hidden = false;
        msg.className = `ai-test-msg ${res.ok ? "is-ok" : "is-err"}`;
        msg.textContent = res.ok
          ? `${res.message}${res.latency_ms != null ? ` · ${res.latency_ms} ms` : ""}`
          : res.message || "Ulanib bo‘lmadi";
      }
      toast(res.ok ? "Ulanish muvaffaqiyatli" : res.message || "Ulanib bo‘lmadi", res.ok ? "ok" : "err");
    } catch (err) {
      const raw = err.message || "Ulanib bo‘lmadi";
      const is404 = /404|not found/i.test(raw);
      if (isDeepcoreSttUrl(fields.endpoint)) {
        const okText = "Deepcore manzili to‘g‘ri. Saqlash ni bosing.";
        if (msg) {
          msg.hidden = false;
          msg.className = "ai-test-msg is-ok";
          msg.textContent = okText;
        }
        toast(okText, "ok");
      } else {
        if (msg) {
          msg.hidden = false;
          msg.className = "ai-test-msg is-err";
          msg.textContent = is404
            ? "Server yangi sozlamani ko‘rmayapti. UI ni qayta ishga tushiring (start_workers.sh)."
            : raw;
        }
        toast(is404 ? "Serverni qayta ishga tushiring" : raw, "err");
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Ulanishni tekshirish";
      }
    }
  }

  /* ---------- Kartalar ---------- */

  function fileKindLabel(type) {
    const map = {
      pdf: "PDF",
      docx: "DOCX",
      text: "MATN",
      image: "RASM",
      audio: "AUDIO",
      video: "VIDEO",
    };
    return map[type] || (type || "FAYL").toUpperCase();
  }

  function statusLabel(status, stage) {
    const stageMap = {
      queued: "navbatda",
      extract: "o‘qilmoqda (OCR/ASR)",
      summarize: "xulosa yozilmoqda",
      translate: "tarjima qilinmoqda",
      done: "tayyor",
      error: "xato",
    };
    if (status === "processing" && stage && stageMap[stage]) {
      return stageMap[stage];
    }
    if (status === "pending") {
      return stageMap.queued;
    }
    const map = {
      pending: "navbatda",
      processing: "qayta ishlanmoqda",
      done: "tayyor",
      error: "xato",
    };
    return map[status] || status;
  }

  function docStatusLabel(doc) {
    return statusLabel(doc && doc.status, doc && doc.pipeline_stage);
  }

  function textOrPlaceholder(text, placeholder) {
    if (text && String(text).trim()) return escapeHtml(text);
    return `<span class="prose muted">${escapeHtml(placeholder)}</span>`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeAttr(str) {
    return escapeHtml(str).replace(/'/g, "&#39;");
  }

  function formatInlineMd(html) {
    return html.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
  }

  function formatChatReply(text) {
    const raw = String(text || "").replace(/\r\n/g, "\n").trim();
    if (!raw) return "";
    const out = [];
    let list = [];
    const flushList = () => {
      if (!list.length) return;
      out.push(
        `<ul class="chat-list">${list
          .map((item) => `<li>${formatInlineMd(escapeHtml(item))}</li>`)
          .join("")}</ul>`
      );
      list = [];
    };
    raw.split("\n").forEach((line) => {
      const heading = line.match(/^[ \t]*\*\*(.+?)\*\*[ \t]*:?[ \t]*$/);
      const bullet = line.match(/^[ \t]*[-*•]\s+(.+)$/);
      if (heading) {
        flushList();
        const label = heading[1].replace(/:+$/, "").trim();
        out.push(`<strong class="chat-heading">${escapeHtml(label)}</strong>`);
        return;
      }
      if (bullet) {
        list.push(bullet[1].trim());
        return;
      }
      flushList();
      if (!line.trim()) {
        if (out.length && out[out.length - 1] !== "") out.push("");
        return;
      }
      out.push(formatInlineMd(escapeHtml(line)));
    });
    flushList();
    return out.join("\n");
  }

  function clipText(text, n) {
    const s = String(text || "").replace(/\s+/g, " ").trim();
    if (!s) return "";
    return s.length > n ? `${s.slice(0, n).trim()}…` : s;
  }

  function homeTileHtml(doc) {
    const summary = clipText(doc.summary || doc.translation_uz || "", 280);
    const kind = fileKindLabel(doc.file_type);
    return `
      <button type="button" class="home-tile" data-open-doc="${doc.id}" data-doc-country="${escapeHtml(doc.country || "")}" id="home-${doc.id}">
        <h3 title="${escapeHtml(doc.filename || "")}">${escapeHtml(doc.filename || "")}</h3>
        <p class="meta">${escapeHtml(countryLabel(doc.country))} · ${kind} · ${formatWhen(doc.updated_at || doc.created_at)}</p>
        <pre class="prose">${
          summary
            ? escapeHtml(summary)
            : `<span class="prose muted">${
                doc.status === "done" ? "Xulosa yo‘q." : docStatusLabel(doc)
              }</span>`
        }</pre>
      </button>`;
  }

  function upsertHomeTile(doc) {
    if (!doc || !doc.id) return;
    loadHomePage().catch(() => {});
  }

  async function loadHomePage() {
    const h = state.home;
    const period = state.period || "day";
    h.seq = (h.seq || 0) + 1;
    const seq = h.seq;
    h.loading = true;
    const sk = $("home-skeleton");
    const emptyHome = $("home-empty");
    if (sk && !h.ids.size) {
      sk.hidden = false;
      if (emptyHome) emptyHome.hidden = true;
    }
    try {
      const data = await api(
        `/api/documents/home?limit=${HOME_PAGE}&period=${encodeURIComponent(period)}`
      );
      if (seq !== h.seq) return;
      h.groups = data.countries || [];
      (h.groups || []).forEach((g) => {
        const items = g.items || [];
        const busyDoc =
          items.find((d) => d.status === "processing" || d.status === "pending") ||
          items.find((d) => {
            const st = String(d.status || "");
            const stage = flowStageOf(d);
            return st !== "done" && st !== "error" && stage !== "done";
          });
        if (busyDoc) noteHomeDocActivity(busyDoc);
      });
      renderHomeCountryTabs();
      renderHomeGroups(h.groups);
    } catch (err) {
      console.error(err);
      if (seq !== h.seq) return;
      if (sk) sk.hidden = true;
      if (emptyHome && !h.ids.size) emptyHome.hidden = false;
    } finally {
      if (seq !== h.seq) return;
      h.loading = false;
      if (sk && h.ids.size) sk.hidden = true;
      requestAnimationFrame(() => updateHomeSignals());
    }
  }

  function setView(name) {
    const view = VIEWS.includes(name) ? name : "home";
    state.view = view;
    document.querySelector(".app").setAttribute("data-view", view);
    VIEWS.forEach((v) => {
      const el = $(`view-${v}`);
      if (el) el.hidden = v !== view;
    });
    document.querySelectorAll(".app-nav [data-view]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-view") === view);
    });
    if (view !== "pipeline") setSidebarOpen(false);
    if (view === "flow") refreshFlow().catch(() => {});
    if (view === "home") {
      updateHomeRegionMaps();
      requestAnimationFrame(() => updateHomeSignals());
    }
    if (view === "pipeline") {
      updateCountryGlass(state.country, "pipeline");
    }
    if (view === "studio" && window.AIWorkspace && typeof window.AIWorkspace.setModule === "function") {
      window.AIWorkspace.setModule("home");
    }
    if (location.hash.replace("#", "") !== view) {
      history.replaceState(null, "", `#${view}`);
    }
  }

  function homeSvgPoint(viewRect, el, anchor) {
    if (!el || !viewRect.width || !viewRect.height) return null;
    const r = el.getBoundingClientRect();
    if (!r.width && !r.height) return null;
    let x = r.left + r.width / 2;
    let y = r.top + r.height / 2;
    if (anchor === "left") x = r.left + 10;
    if (anchor === "right") x = r.right - 10;
    if (anchor === "top") y = r.top + 10;
    if (anchor === "bottom") y = r.bottom - 8;
    if (anchor === "br") {
      x = r.right - 12;
      y = r.bottom - 12;
    }
    if (anchor === "bl") {
      x = r.left + 12;
      y = r.bottom - 12;
    }
    if (anchor === "tr") {
      x = r.right - 12;
      y = r.top + 12;
    }
    return {
      x: ((x - viewRect.left) / viewRect.width) * 1000,
      y: ((y - viewRect.top) / viewRect.height) * 700,
    };
  }

  function homeCurve(from, to) {
    const mx = (from.x + to.x) / 2;
    const my = (from.y + to.y) / 2;
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const nx = -dy * 0.18;
    const ny = dx * 0.18;
    const c1x = from.x + dx * 0.35 + nx;
    const c1y = from.y + dy * 0.35 + ny;
    const c2x = from.x + dx * 0.65 - nx * 0.4;
    const c2y = from.y + dy * 0.65 - ny * 0.4;
    return `M ${from.x.toFixed(1)} ${from.y.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${to.x.toFixed(1)} ${to.y.toFixed(1)}`;
  }

  function updateHomeSignals() {
    const view = $("view-home");
    const svg = $("home-signal-net");
    const pathsG = $("home-signal-paths");
    const anchorsG = $("home-signal-anchors");
    const core = view && view.querySelector(".home-holo-core");
    if (!view || view.hidden || !svg || !pathsG || !anchorsG || !core) return;

    const vr = view.getBoundingClientRect();
    const corePt = homeSvgPoint(vr, core, "center");
    if (!corePt) return;

    const sources = [];
    const push = (el, anchor, soft) => {
      const p = homeSvgPoint(vr, el, anchor);
      if (p) sources.push({ p, soft: !!soft });
    };

    view.querySelectorAll(".home-device-card").forEach((card, i) => {
      const side = card.closest(".home-col-left") ? "right" : "left";
      push(card.querySelector(".home-device-node") || card, side, i % 2 === 1);
    });
    view.querySelectorAll(".home-machine").forEach((m) => {
      push(m, "center", true);
    });

    const uniq = [];
    sources.forEach((s) => {
      if (uniq.some((u) => Math.hypot(u.p.x - s.p.x, u.p.y - s.p.y) < 16)) return;
      uniq.push(s);
    });

    svg.setAttribute("viewBox", "0 0 1000 700");

    /* Joyida yangilash — animatsiya qayta boshlanmasin */
    const NS = "http://www.w3.org/2000/svg";
    let bases = pathsG.querySelectorAll(".sig-base");
    let flows = pathsG.querySelectorAll(".sig-flow");
    let dots = anchorsG.querySelectorAll(".sig-anchor");
    const needPaths = uniq.length;
    const needDots = uniq.length + 1;

    if (bases.length !== needPaths || flows.length !== needPaths) {
      pathsG.textContent = "";
      for (let i = 0; i < needPaths; i += 1) {
        const base = document.createElementNS(NS, "path");
        base.setAttribute("class", "sig-base");
        pathsG.appendChild(base);
        const flow = document.createElementNS(NS, "path");
        flow.setAttribute("class", "sig-flow");
        flow.style.animationDelay = `${(-i * 0.85).toFixed(2)}s`;
        flow.style.animationDuration = `${(2.8 + (i % 3) * 0.55).toFixed(2)}s`;
        pathsG.appendChild(flow);
      }
      bases = pathsG.querySelectorAll(".sig-base");
      flows = pathsG.querySelectorAll(".sig-flow");
    }

    if (dots.length !== needDots) {
      anchorsG.textContent = "";
      for (let i = 0; i < needDots; i += 1) {
        const c = document.createElementNS(NS, "circle");
        c.setAttribute("class", "sig-anchor");
        c.style.animationDelay = `${(-(i * 0.35 + 0.2)).toFixed(2)}s`;
        anchorsG.appendChild(c);
      }
      dots = anchorsG.querySelectorAll(".sig-anchor");
    }

    uniq.forEach((s, i) => {
      const d = homeCurve(s.p, corePt);
      bases[i].setAttribute("d", d);
      flows[i].setAttribute("d", d);
      dots[i].setAttribute("cx", s.p.x.toFixed(1));
      dots[i].setAttribute("cy", s.p.y.toFixed(1));
      dots[i].setAttribute("r", s.soft ? "2.3" : "3.1");
    });
    const coreDot = dots[uniq.length];
    if (coreDot) {
      coreDot.setAttribute("cx", corePt.x.toFixed(1));
      coreDot.setAttribute("cy", corePt.y.toFixed(1));
      coreDot.setAttribute("r", "4.8");
    }
  }

  function flowStageOf(doc) {
    return doc && doc.pipeline_stage ? doc.pipeline_stage : "queued";
  }

  function flowStageIndex(id) {
    const i = FLOW_STAGES.findIndex((s) => s.id === id);
    return i < 0 ? -1 : i;
  }

  function renderFlow(data) {
    const stages = data.stages || FLOW_STAGES;
    const columns = data.columns || {};
    const items = data.items || [];
    const active = data.active || null;
    const prevId = Number(state.flow.selectedId || 0);
    const selected =
      items.find((d) => Number(d.id) === prevId) ||
      active ||
      items.find((d) => d.status === "processing") ||
      items[0] ||
      null;
    state.flow = {
      items,
      active,
      columns,
      selectedId: selected ? Number(selected.id) : 0,
    };

    const stateLabel = (st) =>
      st === "done"
        ? "o‘tdi"
        : st === "current"
          ? "hozir"
          : st === "error"
            ? "xato"
            : "kutilmoqda";

    const filesEl = $("flow-files");
    if (filesEl) {
      filesEl.innerHTML = items.length
        ? items
            .slice(0, 24)
            .map((doc) => {
              const sel = selected && Number(selected.id) === Number(doc.id);
              const err = doc.status === "error";
              const busy = doc.status === "processing" || doc.status === "pending";
              const stage = stages.find((s) => s.id === flowStageOf(doc));
              return `<button type="button" class="flow-file${sel ? " is-current" : ""}${
                err ? " is-error" : ""
              }${busy ? " is-busy" : ""}" data-flow-select="${doc.id}">
                <span class="flow-file-led" aria-hidden="true"></span>
                <strong title="${escapeHtml(doc.filename || "")}">${escapeHtml(doc.filename || "")}</strong>
                <span>${escapeHtml(countryLabel(doc.country))} · ${escapeHtml(
                  stage ? stage.label : docStatusLabel(doc)
                )}</span>
              </button>`;
            })
            .join("")
        : `<div class="flow-empty hint">Hali fayl yo‘q. Papkaga tushsa, shu yerda yo‘li ochiladi.</div>`;
    }

    const steps = (selected && selected.flow_steps) || [];
    const stepById = Object.fromEntries(steps.map((s) => [s.id, s]));
    const track = $("flow-track");
    if (track) {
      track.innerHTML = stages
        .map((s, idx) => {
          const st = stepById[s.id] || {};
          const count = (columns[s.id] || []).length;
          const state = st.state || "wait";
          return `<li class="flow-node is-${state}">
            <span class="flow-orb"><span class="flow-orb-n">${idx + 1}</span></span>
            <strong>${escapeHtml(s.label)}</strong>
            <small>${escapeHtml(s.hint || "")}</small>
            <span class="flow-count" title="Shu bosqichdagi fayllar">${count}</span>
          </li>`;
        })
        .join("");
    }

    const banner = $("flow-active");
    if (banner) {
      if (selected) {
        const busy = selected.status === "processing" || selected.status === "pending";
        banner.classList.toggle("is-busy", busy);
        banner.classList.toggle("is-error", selected.status === "error");
        banner.classList.toggle("is-done", selected.status === "done");
        const stageMeta = stages.find((s) => s.id === flowStageOf(selected));
        banner.innerHTML = `<div class="flow-active-sweep" aria-hidden="true"></div>
          <div class="flow-active-body">
            <div class="flow-active-top">
              <h3>${escapeHtml(selected.filename || "Fayl")}</h3>
              <span class="flow-active-badge">${escapeHtml(docStatusLabel(selected))}</span>
            </div>
            <p>${escapeHtml(countryLabel(selected.country))} · ${fileKindLabel(
              selected.file_type
            )} · ${formatBytes(selected.file_size)} · ${escapeHtml(
              stageMeta ? stageMeta.label : docStatusLabel(selected)
            )}</p>
          </div>`;
      } else {
        banner.classList.remove("is-busy", "is-error", "is-done");
        banner.innerHTML = `<div class="flow-active-body"><p>Hozir ish ketmayapti. Papkaga fayl tushsa, barcha bosqichlar shu yerda yuradi.</p></div>`;
      }
    }

    const journey = $("flow-journey");
    if (journey) {
      if (!selected) {
        journey.innerHTML = `<div class="flow-empty hint">Fayl tanlang — har bir bosqich matni shu yerda ochiladi.</div>`;
      } else {
        journey.innerHTML = stages
          .map((s, idx) => {
            const st = stepById[s.id] || { state: "wait", preview: "", empty: "" };
            const state = st.state || "wait";
            const body = st.preview
              ? escapeHtml(st.preview)
              : `<span class="prose muted">${escapeHtml(st.empty || "Kutilmoqda")}</span>`;
            return `<section class="flow-step is-${escapeHtml(state)}">
              <header>
                <span class="flow-step-n">${idx + 1}</span>
                <div class="flow-step-meta">
                  <h3>${escapeHtml(s.label)}</h3>
                  <small>${escapeHtml(s.hint || "")} · ${stateLabel(state)}</small>
                </div>
              </header>
              <pre class="prose">${body}</pre>
            </section>`;
          })
          .join("");
      }
    }
  }

  async function refreshFlow() {
    const data = await api("/api/pipeline/live");
    renderFlow(data);
    return data;
  }

  function ragFooter(doc) {
    const hasText = Boolean(String(doc.original_text || doc.transcription || "").trim());
    if (!hasText) return "";
    const indexed = Boolean(doc.in_rag);
    return `
      <div class="card-footer">
        <button
          type="button"
          class="btn btn-primary btn-tiny"
          data-index-rag="${doc.id}"
          title="${indexed ? "RAG bazasini yangilash" : "Yaxshi ma’lumotni RAG bazasiga yozish"}"
        >${indexed ? "Bazada ✓" : "Bazaga yozish"}</button>
      </div>`;
  }

  function cardHtml(doc) {
    const kind = fileKindLabel(doc.file_type);
    const iconClass =
      doc.file_type === "audio" || doc.file_type === "video"
        ? "is-audio"
        : doc.file_type === "image"
          ? "is-image"
          : doc.file_type === "pdf"
            ? "is-pdf"
            : "";

    const busy = doc.status === "processing" || doc.status === "pending";
    const processing = busy
      ? `<div class="processing-row"><span class="spinner"></span> ${
          doc.status === "processing" ? "Model ishlamoqda…" : "Navbatda."
        } <button type="button" class="btn btn-tiny btn-stop" data-stop-queue="1">To‘xtatish</button></div>`
      : "";

    const err = doc.status === "error" && doc.error_message
      ? `<div class="err-box">${escapeHtml(doc.error_message)}</div>`
      : "";

    const isMedia = doc.file_type === "audio" || doc.file_type === "video";
    const leftPending = isMedia
      ? "Navbatda. Audio eshitilishi bilan matn yoziladi."
      : "Navbatda. Fayl tushishi bilan matn ajratiladi.";
    const leftEmpty = isMedia
      ? "Transkripsiya hozircha yo‘q."
      : "Asl matn hozircha yo‘q.";

    const leftTitle = isMedia ? "Transkripsiya" : "Asl matn";
    const bodyCollapsed = state.collapsedCards.has(Number(doc.id));

    const chevronSvg = `<svg class="card-chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const trashSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/><path d="M10 11v6M14 11v6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>`;

    const leftBody =
      doc.status === "pending"
        ? `<p class="prose muted">${leftPending}</p>`
        : `<pre class="prose">${textOrPlaceholder(doc.original_text, leftEmpty)}</pre>`;

    const rightBody =
      doc.status === "done" || doc.translation_uz
        ? `<pre class="prose">${textOrPlaceholder(doc.translation_uz, "Tarjima hozircha yo‘q.")}</pre>`
        : `<p class="prose muted">O‘zbekcha tarjima shu yerda, asl tuzilmada chiqadi.</p>`;

    const summaryOpen = state.openSummaries.has(Number(doc.id));
    const summaryFoot = String(doc.summary || "").trim()
      ? `<div class="summary-foot">
           <div class="speak-slot" data-speak-slot="${doc.id}" hidden></div>
           <button
             type="button"
             class="btn-speak"
             data-speak="${doc.id}"
             title="${SPEAK_TITLE}"
             aria-label="${SPEAK_TITLE}"
           >${SPEAKER_ICON}</button>
         </div>`
      : "";
    const summaryBlock =
      doc.status === "pending"
        ? ""
        : `
      <details class="summary-fold"${summaryOpen ? " open" : ""}>
        <summary>
          <span class="summary-arrow" aria-hidden="true"></span>
          Xulosa
        </summary>
        <pre class="prose">${textOrPlaceholder(doc.summary, "Xulosa hozircha yo‘q.")}</pre>
        ${summaryFoot}
      </details>`;

    return `
      <article class="card${bodyCollapsed ? " is-collapsed" : ""}" data-id="${doc.id}" id="doc-${doc.id}">
        <div class="card-head">
          <div class="card-title">
            <span class="file-icon ${iconClass}">${kind.slice(0, 4)}</span>
            <div>
              <h3 title="${escapeHtml(doc.filepath || "")}">${escapeHtml(doc.filename || "")}</h3>
              <p class="meta">${kind} · ${formatBytes(doc.file_size)} · ${formatWhen(doc.updated_at || doc.created_at)}${
                doc.model_used ? ` · ${escapeHtml(doc.model_used)}` : ""
              }</p>
            </div>
          </div>
          <div class="card-actions">
            <span class="badge ${escapeHtml(doc.status || "")}">${escapeHtml(docStatusLabel(doc))}</span>
            <button type="button" class="btn btn-tiny" data-reprocess="${doc.id}">Qayta</button>
            <button
              type="button"
              class="btn-col-icon"
              data-card-toggle="${doc.id}"
              title="${bodyCollapsed ? "Pastga ochish" : "Yuqoriga yopish"}"
              aria-label="${bodyCollapsed ? "Ochish" : "Yopish"}"
              aria-expanded="${bodyCollapsed ? "false" : "true"}"
            >${chevronSvg}</button>
            <button
              type="button"
              class="btn-col-icon btn-col-delete"
              data-doc-delete="${doc.id}"
              title="Hujjatni o‘chirish"
              aria-label="O‘chirish"
            >${trashSvg}</button>
          </div>
        </div>
        ${err}
        ${processing}
        <div class="card-body">
          <section class="col" data-col-side="left">
            <h4>${leftTitle}</h4>
            <div class="col-body">${leftBody}</div>
          </section>
          <section class="col" data-col-side="right">
            <h4>O‘zbekcha tarjima</h4>
            <div class="col-body">${rightBody}</div>
          </section>
        </div>
        ${summaryBlock}
        ${ragFooter(doc)}
      </article>
    `;
  }

  function rememberSummaryFold(card) {
    if (!card) return;
    const fold = card.querySelector(".summary-fold");
    const id = Number(card.dataset.id);
    if (!id) return;
    if (fold && fold.open) state.openSummaries.add(id);
    else state.openSummaries.delete(id);
  }

  function cardFingerprint(doc) {
    return [
      doc.status,
      doc.error_message || "",
      doc.original_text || "",
      doc.translation_uz || "",
      doc.summary || "",
      doc.in_rag ? "1" : "0",
      doc.filename || "",
      doc.file_size || "",
      doc.model_used || "",
      doc.updated_at || "",
    ].join("\x1e");
  }

  function upsertCard(doc) {
    if (!doc || !doc.id) return;
    if (state.country && (doc.country || "") !== state.country) {
      const stale = document.getElementById(`doc-${doc.id}`);
      if (stale) stale.remove();
      state.docs.delete(doc.id);
      state.openSummaries.delete(Number(doc.id));
      forgetSpeech(Number(doc.id));
      syncEmpty();
      return;
    }
    const existing = document.getElementById(`doc-${doc.id}`);
    rememberSummaryFold(existing);
    const prev = state.docs.get(doc.id);
    state.docs.set(doc.id, doc);
    if (prev && (prev.summary || "") !== (doc.summary || "")) {
      forgetSpeech(Number(doc.id));
    }
    if ((!prev || prev.error_message !== doc.error_message) && doc.status === "error") {
      notifyIfUnconfigured(doc);
    }
    if (existing && prev && cardFingerprint(prev) === cardFingerprint(doc)) {
      return;
    }
    const wrap = document.createElement("div");
    wrap.innerHTML = cardHtml(doc).trim();
    const node = wrap.firstElementChild;
    if (existing) {
      existing.replaceWith(node);
      restoreSpeakPlayer(node);
      syncEmpty();
      return;
    }
    // ID o'sish tartibida (yuqorida eski, pastda yangi)
    const cards = [...feed.querySelectorAll(".card")];
    const next = cards.find((c) => Number(c.dataset.id) > Number(doc.id));
    if (next) feed.insertBefore(node, next);
    else feed.appendChild(node);
    restoreSpeakPlayer(node);
    syncEmpty();
  }

  function removeCard(docId) {
    const id = Number(docId);
    if (!id) return;
    const el = document.getElementById(`doc-${id}`);
    if (el) el.remove();
    const home = document.getElementById(`home-${id}`);
    if (home) home.remove();
    state.docs.delete(id);
    state.openSummaries.delete(id);
    state.collapsedCards.delete(id);
    if (state.home && state.home.ids) state.home.ids.delete(id);
    forgetSpeech(id);
    if (typeof state.total === "number" && state.total > 0) state.total -= 1;
    syncEmpty();
    loadHomePage().catch(() => {});
    loadCountryStats().catch(() => {});
  }

  function syncEmpty() {
    const has = feed.children.length > 0;
    empty.hidden = has;
    const sk = $("feed-skeleton");
    if (sk && has) sk.hidden = true;
  }

  async function loadPage() {
    if (state.loading || !state.hasMore) return;
    state.loading = true;
    const firstPaint = state.offset === 0 && state.docs.size === 0;
    const sk = $("feed-skeleton");
    if (sk && firstPaint) {
      sk.hidden = false;
      empty.hidden = true;
      if (sentinel) sentinel.hidden = true;
    } else if (sentinel) {
      sentinel.hidden = false;
    }
    try {
      const data = await api(
        `/api/documents?offset=${state.offset}&limit=${PAGE}&country=${encodeURIComponent(state.country)}`
      );
      const items = data.items || [];
      items.forEach((doc) => upsertCard(doc));
      state.offset += items.length;
      state.total = data.total || 0;
      state.hasMore = Boolean(data.has_more);
    } catch (err) {
      console.error(err);
    } finally {
      state.loading = false;
      if (sk) sk.hidden = true;
      if (sentinel) sentinel.hidden = !state.hasMore;
      syncEmpty();
    }
  }

  /* ---------- Papkalar (shu qurilma diskini ochish) ---------- */

  async function refreshFolders() {
    const folders = await api("/api/folders");
    state.folders = folders || [];
    pickerState.watched = new Set((folders || []).map((f) => f.path));
    renderCountryFiles();
    return folders;
  }

  function setPickerOpen(open) {
    const modal = $("picker-modal");
    if (!modal) return;
    modal.hidden = !open;
    const title = $("picker-title");
    if (title) {
      title.textContent = open
        ? `${countryLabel(pickerState.country)} — papka tanlash`
        : "Papka tanlash";
    }
    const dirs = $("picker-dirs-only");
    if (dirs && open) dirs.checked = pickerState.dirsOnly !== false;
    const hint = $("picker-hint");
    if (hint && open) {
      hint.textContent =
        "Papkani oching va tanlang. Tarmoq: yo‘lga //IP/Ulashuv yozing. Tanlangan papka kuzatiladi.";
    }
  }

  function renderBrowser(data) {
    pickerState.path = data.path || "";
    pickerState.parent = data.parent === undefined ? null : data.parent;
    pickerState.unc = data.unc || "";
    pickerState.selectedPath = "";
    if (data.host) {
      pickerState.lanHost = data.host;
      pickerState.mode = "lan";
    } else if (data.server) {
      pickerState.mode = "local";
    }
    const pathEl = $("picker-path");
    if (pathEl) {
      pathEl.textContent = data.unc || pickerState.path;
      pathEl.title = data.unc || pickerState.path;
    }
    const pathInput = $("picker-path-input");
    if (pathInput && document.activeElement !== pathInput) {
      pathInput.value = data.unc || pickerState.path;
    }
    const up = $("btn-browse-up");
    if (up) {
      up.disabled = pickerState.parent === null || pickerState.parent === undefined;
    }

    const hint = $("picker-hint");
    if (hint && data.hint) hint.textContent = data.hint;

    const crumbs = $("picker-crumbs");
    if (crumbs) {
      const items = data.breadcrumbs || [];
      crumbs.innerHTML = items
        .map((c, i) => {
          const last = i === items.length - 1;
          const label = escapeHtml(c.name);
          if (last) {
            return `<span class="picker-crumb is-current" title="${escapeAttr(c.path)}">${label}</span>`;
          }
          return `<button type="button" class="picker-crumb" data-goto="${escapeAttr(c.path)}" title="${escapeAttr(c.path)}">${label}</button><span class="picker-crumb-sep">/</span>`;
        })
        .join("");
    }

    const shortcuts = $("picker-shortcuts");
    if (shortcuts) {
      if (pickerState.mode === "lan") {
        shortcuts.innerHTML = `<button type="button" data-goto-local="1">← Disk</button>`;
      } else {
        shortcuts.innerHTML = (data.shortcuts || [])
          .map((s) => {
            const active = s.path === pickerState.path ? " is-active" : "";
            return `<button type="button" class="${active.trim()}" data-goto="${escapeAttr(s.path)}">${escapeHtml(s.name)}</button>`;
          })
          .join("");
      }
    }

    const list = $("picker-list");
    const entries = data.entries || [];
    pickerState.entries = entries;
    const canAttachHere = Boolean(pickerState.path);
    if (!entries.length) {
      list.innerHTML = `
        <div class="picker-empty">
          <p>Bu papka bo‘sh yoki ichida ochiladigan papka yo‘q.</p>
          ${
            canAttachHere
              ? `<button type="button" class="btn btn-primary btn-tiny" data-act="use-current">Shu papkani tanlash</button>`
              : ""
          }
        </div>`;
      return;
    }
    list.innerHTML = entries
      .map((e, idx) => {
        const watched = pickerState.watched.has(e.path) ? " is-watched" : "";
        const suggested = e.suggested ? " is-suggested" : "";
        const selected = pickerState.selectedPath === e.path ? " is-selected" : "";
        const isDir = e.is_dir !== false;
        const mark = pickerState.watched.has(e.path)
          ? " · biriktirilgan"
          : e.suggested
            ? " · tavsiya"
            : "";
        return `
          <div class="picker-row${watched}${suggested}${selected}${isDir ? " is-dir" : " is-file"}" role="listitem" data-idx="${idx}">
            <button type="button" class="picker-name-btn${isDir ? "" : " is-file"}" data-act="select" data-idx="${idx}" title="${escapeAttr(e.path)}">${escapeHtml(e.name)}${mark}</button>
            <span class="picker-actions">
              <button type="button" class="btn btn-tiny btn-primary" data-act="select" data-idx="${idx}">Tanlash</button>
              ${
                isDir
                  ? `<button type="button" class="btn btn-tiny" data-act="open" data-idx="${idx}">Ochish</button>`
                  : ""
              }
            </span>
          </div>`;
      })
      .join("");
  }

  function looksLikeLanTarget(text) {
    const t = String(text || "").trim();
    if (!t) return false;
    if (/^\\\\/.test(t) || /^\/\//.test(t)) return true;
    if (/^smb:\/\//i.test(t)) return true;
    if (/^\d{1,3}(\.\d{1,3}){3}(\/|\\|$)/.test(t)) return true;
    return false;
  }

  function isLocalFsPath(text) {
    const t = String(text || "").trim();
    if (!t) return false;
    if (looksLikeLanTarget(t)) return false;
    // Absolute local paths (Linux/Windows)
    if (t.startsWith("/") || /^[A-Za-z]:[\\/]/.test(t)) return true;
    return false;
  }

  function isAuthLanError(msg) {
    const m = String(msg || "").toLowerCase();
    return /auth|parol|password|login|credential|ruxsat|access denied|logon|nt_status/.test(m);
  }

  async function promptLanCredsIfNeeded(errMsg) {
    if (!isAuthLanError(errMsg)) return false;
    const user = window.prompt(
      "Tarmoq papkasi uchun login (bo‘sh qoldirish mumkin):",
      pickerState.lanUser || ""
    );
    if (user === null) return false;
    const pass = window.prompt("Parol (bo‘sh qoldirish mumkin):", "");
    if (pass === null) return false;
    pickerState.lanUser = user;
    pickerState.lanPass = pass;
    return true;
  }

  async function connectLanFromInput(rawHost) {
    const raw = String(rawHost || "").trim();
    if (!raw) throw new Error("Tarmoq yo‘lini yozing: //192.168.1.50/Ulashuv");

    const cleaned = raw
      .replace(/^smb:\/\//i, "")
      .replace(/^\\\\/, "")
      .replace(/^\/\//, "")
      .replace(/\\/g, "/");
    const parts = cleaned.split("/").filter(Boolean);
    const host = parts[0];
    const startPath = parts.length >= 2 ? parts.slice(1).join("/") : "";
    if (!host) throw new Error("IP yoki host noto‘g‘ri");
    pickerState.lanHost = host;
    try {
      await browseLan(startPath);
    } catch (err) {
      // Xato bo‘lsa local rejimga qaytaramiz — keyingi Tanlash buzilmasin
      pickerState.mode = "local";
      throw err;
    }
  }

  async function browseTo(path) {
    if (path && looksLikeLanTarget(path)) {
      return connectLanFromInput(path);
    }
    // Lokal yo‘l — LAN rejimidan chiqaramiz
    if (path && isLocalFsPath(path)) {
      pickerState.mode = "local";
      pickerState.lanHost = "";
    }
    if (pickerState.mode === "lan" && !isLocalFsPath(path || "")) {
      const target = path === undefined || path === null ? pickerState.path : path;
      return browseLan(target);
    }
    pickerState.mode = "local";
    const params = new URLSearchParams();
    if (path) params.set("path", path);
    if (pickerState.country) params.set("country", pickerState.country);
    if (pickerState.dirsOnly !== false) params.set("dirs_only", "true");
    const q = params.toString() ? `?${params.toString()}` : "";
    const data = await api(`/api/browse${q}`);
    renderBrowser(data);
  }

  async function browseLan(path) {
    const host = (pickerState.lanHost || "").trim();
    if (!host) {
      throw new Error("Tarmoq host yo‘q. Yo‘lga //IP/Ulashuv yozing.");
    }
    const params = new URLSearchParams();
    params.set("host", host);
    if (path != null && path !== "") params.set("path", path);
    if (pickerState.lanUser) params.set("username", pickerState.lanUser);
    if (pickerState.lanPass) params.set("password", pickerState.lanPass);
    if (pickerState.dirsOnly !== false) params.set("dirs_only", "true");
    try {
      const data = await api(`/api/browse/lan?${params.toString()}`);
      pickerState.mode = "lan";
      renderBrowser(data);
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      if (await promptLanCredsIfNeeded(msg)) {
        const retry = new URLSearchParams(params);
        if (pickerState.lanUser) retry.set("username", pickerState.lanUser);
        if (pickerState.lanPass) retry.set("password", pickerState.lanPass);
        const data = await api(`/api/browse/lan?${retry.toString()}`);
        pickerState.mode = "lan";
        renderBrowser(data);
        return;
      }
      pickerState.mode = "local";
      throw err;
    }
  }

  function folderDisplayName(path) {
    const parts = String(path || "")
      .replace(/\\/g, "/")
      .split("/")
      .filter(Boolean);
    return parts.length ? parts[parts.length - 1] : String(path || "");
  }

  function confirmFolderChoice(name, path) {
    return new Promise((resolve) => {
      const modal = $("confirm-folder-modal");
      const nameEl = $("confirm-folder-name");
      const pathEl = $("confirm-folder-path");
      const yes = $("confirm-folder-yes");
      const no = $("confirm-folder-no");
      if (!modal || !yes || !no) {
        resolve(window.confirm(`Siz shunday papka tanladingiz:\n${name}\n${path}`));
        return;
      }
      if (nameEl) nameEl.textContent = name || path;
      if (pathEl) pathEl.textContent = path || "";
      modal.hidden = false;
      const finish = (ok) => {
        modal.hidden = true;
        yes.removeEventListener("click", onYes);
        no.removeEventListener("click", onNo);
        modal.removeEventListener("click", onBackdrop);
        resolve(ok);
      };
      const onYes = () => finish(true);
      const onNo = () => finish(false);
      const onBackdrop = (e) => {
        if (e.target === modal) finish(false);
      };
      yes.addEventListener("click", onYes);
      no.addEventListener("click", onNo);
      modal.addEventListener("click", onBackdrop);
    });
  }

  async function addWatchPath(raw) {
    const path = (raw || "").trim();
    const country = pickerState.country || state.country;
    if (!path) {
      alert("Fayl yoki papkani tanlang.");
      return;
    }
    if (!country) {
      alert("Avval davlatni tanlang.");
      return;
    }
    const accepted = await confirmFolderChoice(folderDisplayName(path), path);
    if (!accepted) return;
    if (pickerState.selecting) return;
    pickerState.selecting = true;
    const useBtn = $("btn-use-folder");
    if (useBtn) {
      useBtn.disabled = true;
      useBtn.classList.add("is-busy");
    }
    const useLan =
      !isLocalFsPath(path) && (pickerState.mode === "lan" || looksLikeLanTarget(path));
    try {
      if (useLan) {
        let host = (pickerState.lanHost || "").trim();
        let remotePath = path;
        if (looksLikeLanTarget(path)) {
          const cleaned = path
            .replace(/^smb:\/\//i, "")
            .replace(/^\\\\/, "")
            .replace(/^\/\//, "")
            .replace(/\\/g, "/");
          const parts = cleaned.split("/").filter(Boolean);
          host = parts[0] || host;
          remotePath = parts.slice(1).join("/");
        }
        if (!host) {
          alert("Tarmoq host aniqlanmadi. Yo‘l: //IP/Ulashuv/papka");
          return;
        }
        if (!remotePath) {
          alert("Ulashuv yoki papka nomini yozing: //IP/Ulashuv");
          return;
        }
        toast("Tarmoq papkasi sinxronlanmoqda…", "warn");
        await api("/api/folders/lan", {
          method: "POST",
          body: JSON.stringify({
            host,
            path: remotePath,
            country,
            username: pickerState.lanUser || "",
            password: pickerState.lanPass || "",
          }),
        });
        toast(`${countryLabel(country)} — tarmoq papka biriktirildi va kuzatiladi`, "ok");
      } else {
        await api("/api/folders", { method: "POST", body: JSON.stringify({ path, country }) });
        toast(`${countryLabel(country)} uchun papka biriktirildi`, "ok");
      }
      setPickerOpen(false);
      await refreshFolders();
      if (country === state.country) resetPipelineFeed();
      loadHomePage().catch(() => {});
      loadCountryStats().catch(() => {});
    } catch (err) {
      const msg = (err && err.message) || "Tanlash amalga oshmadi";
      toast(msg, "err");
      alert(msg);
    } finally {
      pickerState.selecting = false;
      if (useBtn) {
        useBtn.disabled = false;
        useBtn.classList.remove("is-busy");
      }
    }
  }

  async function removeWatchFolder(folderId) {
    if (!folderId) return;
    if (!confirm("Bu papkani kuzatuvdan olib tashlaysizmi? Fayllar o‘chirilmaydi.")) return;
    try {
      await api(`/api/folders/${folderId}`, { method: "DELETE" });
      await refreshFolders();
      resetPipelineFeed();
      loadHomePage().catch(() => {});
      loadCountryStats().catch(() => {});
    } catch (err) {
      alert(err.message);
    }
  }

  async function collectLocalDirectory(handle, prefix, out) {
    for await (const [name, child] of handle.entries()) {
      if (name.startsWith(".")) continue;
      const rel = prefix ? `${prefix}/${name}` : name;
      if (child.kind === "file") {
        try {
          const file = await child.getFile();
          out.push({ file, relativePath: rel });
        } catch (err) {
          console.error(err);
        }
      } else if (child.kind === "directory") {
        await collectLocalDirectory(child, rel, out);
      }
    }
  }

  let clientFolderWatch = null;

  function stopClientFolderWatch() {
    if (clientFolderWatch && clientFolderWatch.timer) clearInterval(clientFolderWatch.timer);
    clientFolderWatch = null;
  }

  function watchStore() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open("summarizatsiya-client-watch", 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains("watch")) req.result.createObjectStore("watch");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function saveClientWatch(handle, country) {
    const db = await watchStore();
    await new Promise((resolve, reject) => {
      const tx = db.transaction("watch", "readwrite");
      tx.objectStore("watch").put({ handle, country, name: handle.name || "" }, "current");
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  }

  async function loadSavedClientWatch() {
    const db = await watchStore();
    const row = await new Promise((resolve, reject) => {
      const tx = db.transaction("watch", "readonly");
      const req = tx.objectStore("watch").get("current");
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return row;
  }

  async function resumeSavedClientWatch() {
    let saved = null;
    try {
      saved = await loadSavedClientWatch();
    } catch (_) {
      return;
    }
    if (!saved || !saved.handle) return;
    let perm = "granted";
    try {
      if (saved.handle.queryPermission) perm = await saved.handle.queryPermission({ mode: "read" });
    } catch (_) {
      perm = "prompt";
    }
    if (perm === "granted") {
      startClientWatchLoop(saved.handle, saved.country);
      return;
    }
    state.resumeWatch = saved;
    renderCountryFiles();
  }

  async function continueSavedClientWatch() {
    const saved = state.resumeWatch;
    if (!saved || !saved.handle || !saved.handle.requestPermission) return;
    let perm = "prompt";
    try {
      perm = await saved.handle.requestPermission({ mode: "read" });
    } catch (_) {
      return;
    }
    if (perm !== "granted") return;
    state.resumeWatch = null;
    startClientWatchLoop(saved.handle, saved.country);
    renderCountryFiles();
    toast(`${saved.name || "Papka"} yana kuzatiladi`, "ok");
  }

  function startClientWatchLoop(handle, country) {
    stopClientFolderWatch();
    clientFolderWatch = {
      handle,
      seen: new Map(),
      country: country || pickerState.country || state.country,
      busy: false,
      registered: false,
      timer: null,
    };
    const tick = () => {
      pushClientFolder().catch((err) => console.error(err));
    };
    tick();
    clientFolderWatch.timer = setInterval(tick, 4000);
  }

  async function pushClientFolder() {
    const watch = clientFolderWatch;
    if (!watch || watch.busy) return false;
    watch.busy = true;
    try {
      const found = [];
      await collectLocalDirectory(watch.handle, watch.handle.name || "papka", found);
      const batch = [];
      const sigs = [];
      for (const item of found) {
        if (!isSupportedBrowserFile(item.file)) continue;
        const sig = `${item.file.size}:${item.file.lastModified || 0}`;
        if (watch.seen.get(item.relativePath) === sig) continue;
        batch.push(item);
        sigs.push([item.relativePath, sig]);
      }
      const folderName = watch.handle.name || "papka";
      if (!batch.length) {
        if (!watch.registered) {
          const ok = await uploadPickedFolder([], {
            skipConfirm: true,
            allowEmpty: true,
            folderName,
            country: watch.country,
          });
          watch.registered = Boolean(ok);
        }
        return watch.registered;
      }
      const ok = await uploadPickedFolder(batch, {
        skipConfirm: true,
        allowEmpty: true,
        folderName,
        country: watch.country,
      });
      if (ok) {
        sigs.forEach(([key, sig]) => watch.seen.set(key, sig));
        watch.registered = true;
      }
      return Boolean(ok);
    } finally {
      watch.busy = false;
    }
  }

  async function beginClientWatch(handle) {
    const name = (handle && handle.name) || "papka";
    const accepted = await confirmFolderChoice(name, `Shu kompyuter · ${name}`);
    if (!accepted) return;
    const country = pickerState.country || state.country;
    startClientWatchLoop(handle, country);
    saveClientWatch(handle, country).catch(() => {});
    toast(`${name} kuzatiladi. Shu sahifa ochiq tursa yangi fayllar ham olinadi.`, "ok");
  }

  function openNativePicker(country) {
    pickerState.country = country || state.country;
    setDropdownOpen("dd-files", false);
    // Oynadagi modal OS papka dialogini to‘sib qo‘yishi mumkin
    setPickerOpen(false);
    if (typeof window.showDirectoryPicker === "function") {
      window
        .showDirectoryPicker({ mode: "read", id: "summarizatsiya-watch" })
        .then((handle) => beginClientWatch(handle))
        .catch((err) => {
          if (err && err.name === "AbortError") return;
          const input = $("file-input");
          if (!input) {
            alert("Shu kompyuterdan papka ochilmadi. Tugmani qayta bosing.");
            return;
          }
          input.value = "";
          input.click();
        });
      return;
    }
    const input = $("file-input");
    if (!input) {
      alert("Shu kompyuterdan papka tanlab bo‘lmadi.");
      return;
    }
    input.value = "";
    input.setAttribute("webkitdirectory", "");
    input.setAttribute("directory", "");
    input.multiple = true;
    input.click();
  }

  function isSupportedBrowserFile(file) {
    const name = (file && file.name) || "";
    const dot = name.lastIndexOf(".");
    if (dot < 0) return false;
    const ext = name.slice(dot).toLowerCase();
    return [
      ".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt",
      ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif",
      ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma",
      ".mp4", ".mkv", ".avi", ".mov", ".webm", ".3gp", ".mpeg", ".mpg",
    ].includes(ext);
  }

  function pickedFileEntry(item) {
    if (item && item.file) {
      return {
        file: item.file,
        rel: item.relativePath || item.file.webkitRelativePath || item.file.name,
      };
    }
    return { file: item, rel: (item && (item.webkitRelativePath || item.name)) || "" };
  }

  async function uploadPickedFolder(fileList, options) {
    const opts = options || {};
    const country = opts.country || pickerState.country || state.country;
    const entries = Array.from(fileList || [])
      .map(pickedFileEntry)
      .filter((entry) => entry.file && isSupportedBrowserFile(entry.file));
    if (!country) {
      alert("Avval davlatni tanlang.");
      return false;
    }
    if (!entries.length && !opts.allowEmpty) {
      alert("Papkada qo‘llab-quvvatlanadigan fayl yo‘q (PDF, Word, rasm, audio…).");
      return false;
    }
    if (entries.length > 800) {
      alert("Juda ko‘p fayl (800 dan ortiq). Kichikroq papka tanlang.");
      return false;
    }
    const sampleRel = (entries[0] && (entries[0].rel || entries[0].file.name)) || opts.folderName || "";
    const folderName =
      opts.folderName ||
      sampleRel.split(/[/\\]/).filter(Boolean)[0] ||
      folderDisplayName(sampleRel);
    if (!opts.skipConfirm) {
      const accepted = await confirmFolderChoice(
        folderName,
        `${folderName} · ${entries.length} ta fayl (shu kompyuterdan)`
      );
      if (!accepted) return false;
    }
    const body = new FormData();
    body.append("country", country);
    body.append("folder_name", folderName);
    entries.forEach((entry) => {
      body.append("files", entry.file, entry.rel || entry.file.name);
    });
    if (entries.length) toast(`Papka yuklanmoqda (${entries.length} fayl)…`, "warn");
    try {
      const res = await fetch("/api/upload/folder", { method: "POST", body });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          const data = await res.json();
          detail = data.detail || JSON.stringify(data);
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      setCountry(country, false);
      setPickerOpen(false);
      await refreshFolders();
      resetPipelineFeed();
      loadHomePage().catch(() => {});
      loadCountryStats().catch(() => {});
      const n = data.uploaded || entries.length;
      if (!opts.skipConfirm || n) {
        toast(`${countryLabel(country)} — papka kuzatiladi (${n} fayl)`, "ok");
      }
      return data;
    } catch (err) {
      alert(err.message || "Papka yuklanmadi.");
      return false;
    }
  }

  async function uploadPickedFile(file) {
    const country = pickerState.country || state.country;
    if (!file) return;
    if (!country) {
      alert("Avval davlatni tanlang.");
      return;
    }
    const body = new FormData();
    body.append("country", country);
    body.append("file", file, file.name);
    try {
      const res = await fetch("/api/upload", { method: "POST", body });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          const data = await res.json();
          detail = data.detail || JSON.stringify(data);
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      setCountry(country, false);
      await refreshFolders();
      resetPipelineFeed();
      loadHomePage().catch(() => {});
      loadCountryStats().catch(() => {});
      toast("Fayl yuklandi", "ok");
    } catch (err) {
      alert(err.message || "Fayl yuklanmadi.");
    }
  }

  async function openPicker(country) {
    pickerState.country = country || state.country;
    pickerState.dirsOnly = true;
    pickerState.mode = "local";
    pickerState.lanHost = "";
    pickerState.unc = "";
    setDropdownOpen("dd-files", false);
    setPickerOpen(true);
    try {
      await browseTo(null);
    } catch (err) {
      alert(err.message || "Papkalar ochilmadi");
    }
  }

  /* ---------- WebSocket ---------- */

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);

    ws.addEventListener("message", (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_) {
        return;
      }
      if (msg.type === "document_updated" && msg.payload) {
        const doc = msg.payload;
        const known = state.docs.has(doc.id);
        upsertCard(doc);
        upsertHomeTile(doc);
        noteHomeDocActivity(doc);
        renderHomeDeviceCards();
        loadCountryStats().catch(() => {});
        if (!known) state.total += 1;
        if (state.view === "flow") refreshFlow().catch(() => {});
        requestAnimationFrame(() => updateHomeSignals());
      }
      if (msg.type === "document_deleted" && msg.payload) {
        const id = Number(msg.payload.id);
        if (id) removeCard(id);
        if (state.view === "flow") refreshFlow().catch(() => {});
        loadStatus().catch(() => {});
      }
      if (msg.type === "queue_status" && msg.payload) {
        renderStatus({ device: {}, queue: msg.payload });
        loadStatus().catch(() => {});
      }
      if (msg.type === "folders") {
        refreshFolders().catch(() => {});
      }
      if (msg.type === "hello" && msg.payload && msg.payload.queue) {
        renderStatus({ device: {}, queue: msg.payload.queue });
      }
    });

    ws.addEventListener("close", () => {
      setTimeout(connectWs, 4000);
    });
    ws.addEventListener("error", () => {
      ws.close();
    });
  }

  let _pollBusy = false;
  async function pollUpdates() {
    if (_pollBusy) return;
    _pollBusy = true;
    try {
      await loadStatus();
      const data = await api(
        `/api/documents?offset=0&limit=${PAGE}&country=${encodeURIComponent(state.country)}`
      );
      (data.items || []).forEach((doc) => {
        upsertCard(doc);
      });
      loadHomePage().catch(() => {});
      loadCountryStats().catch(() => {});
      if (state.view === "flow") refreshFlow().catch(() => {});
      state.total = data.total || state.total;
    } catch (_) {
      /* server hali ochilmagan bo'lishi mumkin */
    } finally {
      _pollBusy = false;
    }
  }

  function setSidebarOpen(open) {
    document.querySelector(".app").classList.toggle("is-sidebar-open", open);
    sidebar.setAttribute("aria-hidden", open ? "false" : "true");
    sidebarBtn.classList.toggle("is-active", open);
    sidebarBtn.setAttribute("aria-expanded", open ? "true" : "false");
    sidebarBtn.setAttribute("aria-label", open ? "Sozlamalarni yopish" : "Sozlamalarni ochish");
    sidebarBtn.title = open ? "Sozlamalarni yopish" : "Sozlamalar";
    try {
      localStorage.setItem(SIDEBAR_KEY, open ? "1" : "0");
    } catch (_) {
      /* ignore */
    }
  }

  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  }

  function setTheme(theme) {
    const next = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    const btn = $("btn-theme");
    const isLight = next === "light";
    if (btn) {
      btn.title = isLight ? "Tun rejimi" : "Kun rejimi";
      btn.setAttribute("aria-label", isLight ? "Tun rejimiga o‘tish" : "Kun rejimiga o‘tish");
    }
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (_) {
      /* ignore */
    }
    requestAnimationFrame(() => updateHomeSignals());
  }

  /* ---------- Hodisalar ---------- */

  function bind(id, ev, fn) {
    const el = typeof id === "string" ? $(id) : id;
    if (el) el.addEventListener(ev, fn);
  }

  bind("btn-theme", "click", () => {
    setTheme(currentTheme() === "dark" ? "light" : "dark");
  });

  on(document.querySelector(".app-nav"), "click", (e) => {
    const btn = e.target.closest("[data-view]");
    if (btn) setView(btn.getAttribute("data-view"));
  });

  async function stopQueue() {
    const btn = $("btn-stop-queue");
    if (btn) btn.disabled = true;
    try {
      const data = await api("/api/queue/stop", { method: "POST" });
      toast(data.message || "Jarayon to‘xtatildi", "ok");
      resetPipelineFeed();
      loadHomePage().catch(() => {});
      loadCountryStats().catch(() => {});
    } catch (err) {
      toast((err && err.message) || "To‘xtatilmadi", "err");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  bind("btn-stop-queue", "click", () => {
    stopQueue();
  });

  bind("btn-flow-refresh", "click", () => {
    const btn = $("btn-flow-refresh");
    if (btn) {
      btn.disabled = true;
      btn.classList.add("is-busy");
    }
    refreshFlow()
      .catch((err) => alert(err.message))
      .finally(() => {
        if (btn) {
          btn.disabled = false;
          btn.classList.remove("is-busy");
        }
      });
  });

  bind("flow-files", "click", (e) => {
    const chip = e.target.closest("[data-flow-select]");
    if (!chip) return;
    state.flow.selectedId = Number(chip.getAttribute("data-flow-select") || 0);
    renderFlow({
      stages: FLOW_STAGES,
      columns: state.flow.columns,
      items: state.flow.items,
      active: state.flow.active,
    });
  });

  bind("home-grid", "click", (e) => {
    const tile = e.target.closest("[data-open-doc]");
    if (!tile) return;
    const country = tile.getAttribute("data-doc-country");
    if (country) setCountry(country, false);
    setView("pipeline");
    resetPipelineFeed();
  });

  on($("chat-form"), "submit", async (e) => {
    e.preventDefault();
    const input = $("chat-input");
    const text = (input.value || "").trim();
    if (!text) return;
    const box = $("chat-messages");
    box.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-bubble user">${escapeHtml(text)}</div>`
    );
    pushChatMessage("user", text);
    renderChatSessions();
    input.value = "";
    box.scrollTop = box.scrollHeight;
    const sendBtn = $("btn-chat-send");
    sendBtn.disabled = true;
    sendBtn.classList.add("is-busy");
    state.chatBusy = true;
    const micBtn = $("btn-chat-mic");
    if (micBtn) micBtn.disabled = true;
    const neu = $("btn-chat-new");
    if (neu) neu.disabled = true;
    const pending = document.createElement("div");
    pending.className = "chat-bubble bot is-pending";
    pending.id = "chat-pending";
    pending.innerHTML =
      `<span class="typing-dots" aria-hidden="true"><i></i><i></i><i></i></span>Javob tayyorlanmoqda…`;
    box.appendChild(pending);
    box.scrollTop = box.scrollHeight;
    try {
      const res = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          message: text,
          country: state.country,
          // Joriy xabardan oldingi suhbat — qisqa follow-up qidiruvi uchun
          history: chatHistory(state.country)
            .slice(0, -1)
            .slice(-6)
            .map((m) => ({
              role: m.role === "bot" || m.role === "assistant" ? "assistant" : "user",
              content: String(m.text || m.content || ""),
            }))
            .filter((m) => m.content.trim()),
        }),
      });
      const names = [...new Set((res.sources || []).map((s) => s.filename).filter(Boolean))];
      const src = names.length
        ? `<p class="chat-sources">Manba: ${escapeHtml(names.join(", "))}</p>`
        : "";
      pending.remove();
      box.insertAdjacentHTML(
        "beforeend",
        `<div class="chat-bubble bot">${formatChatReply(res.reply || "")}${src}</div>`
      );
      pushChatMessage("bot", res.reply || "", names);
      renderChatSessions();
    } catch (err) {
      pending.remove();
      const msg = err.message || "Xatolik";
      if (msg.includes("Sozlamalar bo'limida API")) toast(NOT_CONFIGURED_MSG, "warn");
      box.insertAdjacentHTML(
        "beforeend",
        `<div class="chat-bubble bot">${escapeHtml(msg)}</div>`
      );
      pushChatMessage("bot", msg);
      renderChatSessions();
    } finally {
      state.chatBusy = false;
      sendBtn.disabled = false;
      sendBtn.classList.remove("is-busy");
      if (micBtn) micBtn.disabled = false;
      const neu = $("btn-chat-new");
      if (neu) neu.disabled = false;
      box.scrollTop = box.scrollHeight;
    }
  });

  /* ---------- RAG chat ovozli so‘rov (Seamless) ---------- */
  const chatVoice = {
    recorder: null,
    stream: null,
    chunks: [],
    busy: false,
  };

  function chatMicMime() {
    const types = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (const t of types) {
      if (window.MediaRecorder && MediaRecorder.isTypeSupported(t)) return t;
    }
    return "";
  }

  function chatGetUserMedia() {
    const md = navigator.mediaDevices;
    if (md && typeof md.getUserMedia === "function") {
      return (constraints) => md.getUserMedia(constraints);
    }
    const legacy =
      navigator.getUserMedia ||
      navigator.webkitGetUserMedia ||
      navigator.mozGetUserMedia ||
      navigator.msGetUserMedia;
    if (legacy) {
      return (constraints) =>
        new Promise((resolve, reject) => {
          legacy.call(navigator, constraints, resolve, reject);
        });
    }
    return null;
  }

  function chatMicAvailable() {
    if (!window.MediaRecorder) return false;
    if (!chatGetUserMedia()) return false;
    const host = location.hostname;
    const local =
      host === "localhost" || host === "127.0.0.1" || host === "[::1]";
    /* Brauzer mikrofonni faqat HTTPS yoki localhost da beradi */
    if (window.isSecureContext === false && !local) return false;
    return true;
  }

  function pickChatVoiceFile() {
    const input = $("chat-voice-file");
    if (input) input.click();
  }

  function stopChatMicTracks() {
    if (chatVoice.stream) {
      chatVoice.stream.getTracks().forEach((t) => t.stop());
      chatVoice.stream = null;
    }
  }

  function setChatMicUi(mode) {
    const btn = $("btn-chat-mic");
    if (!btn) return;
    btn.classList.toggle("is-recording", mode === "recording");
    btn.classList.toggle("is-busy", mode === "busy");
    btn.disabled = mode === "busy" || state.chatBusy;
    if (mode === "recording") {
      btn.title = "Yozishni to‘xtatish";
      btn.setAttribute("aria-label", "Yozishni to‘xtatish");
    } else if (mode === "busy") {
      btn.title = "Matnga aylanmoqda…";
      btn.setAttribute("aria-label", "Matnga aylanmoqda");
    } else if (!chatMicAvailable()) {
      btn.title = "Ovoz faylini tanlash (yoki HTTPS orqali mikrofon)";
      btn.setAttribute("aria-label", "Ovoz faylini tanlash");
    } else {
      btn.title = "Ovozli so‘rov";
      btn.setAttribute("aria-label", "Ovozli so‘rovni yozib olish");
    }
  }

  async function sendChatVoiceBlob(blob, filename) {
    const input = $("chat-input");
    chatVoice.busy = true;
    setChatMicUi("busy");
    toast("Ovoz matnga aylanmoqda…", "ok");
    try {
      const fd = new FormData();
      let name = filename || "";
      if (!name) {
        const ext = (blob.type || "").includes("ogg")
          ? "ogg"
          : (blob.type || "").includes("mp4") || (blob.type || "").includes("m4a")
            ? "m4a"
            : (blob.type || "").includes("mpeg") || (blob.type || "").includes("mp3")
              ? "mp3"
              : (blob.type || "").includes("wav")
                ? "wav"
                : "webm";
        name = `chat-mic-${Date.now()}.${ext}`;
      }
      fd.append("file", blob, name);
      fd.append("language", "auto");
      /* Chat ovoz: davlat tiliga majburan og‘ishmasin — eshitilgan til */
      fd.append("country", "");
      const res = await fetch("/api/chat/transcribe", { method: "POST", body: fd });
      let data = {};
      try {
        data = await res.json();
      } catch (_) {
        /* ignore */
      }
      if (!res.ok) {
        const detail = data.detail;
        let msg = res.statusText || "Transkripsiya xatosi";
        if (typeof detail === "string") msg = detail;
        else if (Array.isArray(detail)) {
          msg = detail.map((d) => d.msg || d).join("; ");
        } else if (data.message) msg = data.message;
        throw new Error(msg);
      }
      const text = String(data.text || "").trim();
      if (!text) throw new Error("Nutq aniqlanmadi");
      if (input) {
        input.value = text;
        input.focus();
      }
      toast("Matn tayyor — tekshirib «Yuborish» ni bosing", "ok");
    } catch (err) {
      toast(err.message || "Ovoz yuborilmadi", "err");
    } finally {
      chatVoice.busy = false;
      setChatMicUi("idle");
    }
  }

  async function toggleChatMic() {
    if (state.chatBusy || chatVoice.busy) return;
    const btn = $("btn-chat-mic");
    if (!btn) return;

    if (chatVoice.recorder && chatVoice.recorder.state === "recording") {
      chatVoice.recorder.stop();
      return;
    }

    const getUserMedia = chatGetUserMedia();
    if (!chatMicAvailable() || !getUserMedia) {
      toast("Mikrofon ochilmadi — ovoz faylini tanlang", "warn");
      pickChatVoiceFile();
      return;
    }

    try {
      const stream = await getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      const mime = chatMicMime();
      const rec = mime
        ? new MediaRecorder(stream, { mimeType: mime })
        : new MediaRecorder(stream);
      chatVoice.stream = stream;
      chatVoice.chunks = [];
      chatVoice.recorder = rec;
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size) chatVoice.chunks.push(e.data);
      };
      rec.onstop = async () => {
        stopChatMicTracks();
        setChatMicUi("idle");
        const type = (rec.mimeType || mime || "audio/webm").split(";")[0];
        const blob = new Blob(chatVoice.chunks, { type });
        chatVoice.recorder = null;
        chatVoice.chunks = [];
        if (!blob.size) {
          toast("Yozuv bo‘sh — qayta urinib ko‘ring", "warn");
          return;
        }
        await sendChatVoiceBlob(blob);
      };
      rec.onerror = () => {
        stopChatMicTracks();
        chatVoice.recorder = null;
        setChatMicUi("idle");
        toast("Yozish xatosi", "err");
      };
      rec.start();
      setChatMicUi("recording");
      toast("Gapiring… tugagach mikrofonni yana bosing", "ok");
    } catch (err) {
      stopChatMicTracks();
      setChatMicUi("idle");
      const msg = String(err && err.message ? err.message : err || "");
      if (/NotAllowed|Permission|denied/i.test(msg)) {
        toast("Mikrofon ruxsati berilmagan — Sozlamalardan ruxsat bering", "err");
      } else {
        toast("Mikrofon ochilmadi — ovoz faylini tanlang", "warn");
        pickChatVoiceFile();
      }
    }
  }

  bind("btn-chat-mic", "click", () => {
    toggleChatMic().catch((err) => toast(err.message || "Mikrofon xatosi", "err"));
  });

  bind("chat-voice-file", "change", (e) => {
    const file = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!file) return;
    sendChatVoiceBlob(file, file.name).catch((err) =>
      toast(err.message || "Fayl yuborilmadi", "err")
    );
  });

  setChatMicUi("idle");

  bind("chat-input", "keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  on(sidebarBtn, "click", () => {
    setSidebarOpen(!document.querySelector(".app").classList.contains("is-sidebar-open"));
  });

  bind("country-file-list", "click", (e) => {
    const card = e.target.closest("[data-ai-service]");
    if (card) {
      e.preventDefault();
      e.stopPropagation();
      setAiModalOpen(true, card.getAttribute("data-ai-service"), card.getAttribute("data-ai-country"));
      return;
    }
    const resumeWatch = e.target.closest("button[data-resume-watch]");
    if (resumeWatch) {
      e.preventDefault();
      e.stopPropagation();
      continueSavedClientWatch().catch((err) => alert(err.message));
      return;
    }
    const unwatch = e.target.closest("button[data-unwatch]");
    if (unwatch) {
      e.preventDefault();
      e.stopPropagation();
      removeWatchFolder(unwatch.getAttribute("data-unwatch")).catch((err) => alert(err.message));
      return;
    }
    const btn = e.target.closest("button[data-pick-country]");
    if (!btn) return;
    e.preventDefault();
    e.stopPropagation();
    openPicker(btn.getAttribute("data-pick-country")).catch((err) => alert(err.message));
  });
  bind("btn-ai-modal-close", "click", () => setAiModalOpen(false));
  on($("ai-settings-modal"), "click", (e) => {
    if (e.target === $("ai-settings-modal")) setAiModalOpen(false);
  });
  bind("btn-ai-save", "click", () => {
    saveAiModal().catch((err) => toast(err.message || "Saqlanmadi", "err"));
  });
  bind("btn-ai-test", "click", () => {
    testAiConnection().catch((err) => toast(err.message || "Ulanib bo‘lmadi", "err"));
  });
  bind("ai-modal-body", "click", (e) => {
    const eye = e.target.closest("#ai-key-toggle");
    if (!eye) return;
    const input = $("ai-key");
    if (!input) return;
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    eye.innerHTML = show ? EYE_OFF : EYE_OPEN;
    eye.setAttribute("aria-label", show ? "Kalitni yashirish" : "Kalitni ko‘rsatish");
  });

  bind("btn-offline", "click", openModelsModalFromUi);
  // Zaxira: agar birinchi bind ishlamasa ham ochilsin
  document.addEventListener(
    "click",
    (e) => {
      const btn = e.target && e.target.closest && e.target.closest("#btn-offline");
      if (!btn) return;
      openModelsModalFromUi(e);
    },
    true
  );
  bind("btn-models-modal-close", "click", () => setModelsModalOpen(false));
  bind("btn-models-modal-done", "click", () => setModelsModalOpen(false));
  on($("models-modal"), "click", (e) => {
    if (e.target === $("models-modal")) setModelsModalOpen(false);
  });
  bind("btn-models-refresh-all", "click", () => {
    const btn = $("btn-models-refresh-all");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "…";
    }
    api("/api/models/health")
      .then((data) => {
        renderWorkers(data.workers || []);
        return probeCountryConnections();
      })
      .catch(() => {})
      .finally(() => {
        if ($("btn-models-refresh-all")) {
          $("btn-models-refresh-all").disabled = false;
          $("btn-models-refresh-all").textContent = "Tekshirish";
        }
      });
  });

  bind("btn-models-start-all", "click", () => {
    startRequiredWorkers().catch((err) => alert(err.message || "Ishga tushmadi"));
  });

  function handleModelHealthClick(e) {
    const startBtn = e.target.closest("[data-worker-start]");
    if (startBtn) {
      e.preventDefault();
      e.stopPropagation();
      controlWorker(startBtn.getAttribute("data-worker-start"), "start");
      return;
    }
    const stopBtn = e.target.closest("[data-worker-stop]");
    if (stopBtn) {
      e.preventDefault();
      e.stopPropagation();
      controlWorker(stopBtn.getAttribute("data-worker-stop"), "stop");
      return;
    }
    if (e.target.closest("#btn-model-refresh")) {
      e.preventDefault();
      e.stopPropagation();
      const refresh = $("btn-model-refresh");
      if (refresh) {
        refresh.disabled = true;
        refresh.textContent = "…";
      }
      api("/api/models/health")
        .then((data) => {
          renderWorkers(data.workers || []);
          return probeCountryConnections();
        })
        .catch(() => {})
        .finally(() => {
          if ($("btn-model-refresh")) {
            $("btn-model-refresh").disabled = false;
            $("btn-model-refresh").textContent = "Tekshirish";
          }
        });
      return;
    }
    const selectBtn = e.target.closest("[data-worker-select]");
    if (selectBtn) {
      e.preventDefault();
      e.stopPropagation();
      DROPDOWNS.forEach((id) => setDropdownOpen(id, false));
      toggleModelPanel(selectBtn.getAttribute("data-worker-select") || "");
      renderModelControlList();
      return;
    }
    const chip = e.target.closest(".model-chip");
    if (!chip) return;
    e.preventDefault();
    e.stopPropagation();
    DROPDOWNS.forEach((id) => setDropdownOpen(id, false));
    syncServiceChipWorkers();
    const service = chip.getAttribute("data-service") || "";
    const cfg = service ? activeCountryServiceCfg(service) : {};
    const worker =
      (service && workerForConfiguredService(service, cfg)) ||
      chip.getAttribute("data-worker") ||
      "";
    if (worker) chip.setAttribute("data-worker", worker);
    toggleModelPanel(worker);
  }

  bind("model-control-list", "click", handleModelHealthClick);
  bind("model-health", "click", handleModelHealthClick);
  bind("model-health-panel", "click", handleModelHealthClick);

  document.addEventListener("click", (e) => {
    const root = $("model-health");
    const list = $("model-control-list");
    const panel = $("model-health-panel");
    if (root && root.contains(e.target)) return;
    if (list && list.contains(e.target)) return;
    if (panel && panel.contains(e.target)) return;
    if ($("btn-offline") && $("btn-offline").contains(e.target)) return;
    if ($("models-modal") && $("models-modal").contains(e.target)) return;
    setModelPanelOpen(false);
  });

  bind("country-file-list", "change", (e) => {
    const sel = e.target.closest("[data-folder-ai]");
    if (!sel) return;
    e.stopPropagation();
    const id = sel.getAttribute("data-folder-id");
    const field = sel.getAttribute("data-folder-ai");
    if (!id || !field) return;
    const folder = (state.folders || []).find((f) => String(f.id) === String(id));
    const cfg = { ...((folder && folder.ai_config) || {}), [field]: sel.value || "" };
    sel.disabled = true;
    api(`/api/folders/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ ai_config: cfg }),
    })
      .then(() => refreshFolders())
      .catch((err) => {
        toast(err.message || "Saqlanmadi", "err");
        alert(err.message);
      })
      .finally(() => {
        sel.disabled = false;
      });
  });

  bind("btn-upload-file", "click", () => {
    openNativePicker(pickerState.country || state.country);
  });

  bind("file-input", "change", (e) => {
    const list = e.target.files;
    if (!list || !list.length) return;
    // webkitdirectory — bir nechta fayl (papka)
    if (list.length > 1 || (list[0] && list[0].webkitRelativePath)) {
      uploadPickedFolder(list).catch((err) => alert(err.message));
      return;
    }
    uploadPickedFile(list[0]).catch((err) => alert(err.message));
  });

  bind("btn-picker-close", "click", () => setPickerOpen(false));

  on($("picker-modal"), "click", (e) => {
    if (e.target === $("picker-modal")) setPickerOpen(false);
  });

  bind("btn-browse-up", "click", () => {
    if (pickerState.parent === null || pickerState.parent === undefined) return;
    browseTo(pickerState.parent).catch((e) => alert(e.message));
  });

  bind("btn-use-folder", "click", () => {
    const path = pickerState.selectedPath || pickerState.path;
    if (path) addWatchPath(path);
    else alert("Avval papkani oching yoki tanlang.");
  });

  bind("picker-goto", "submit", (e) => {
    e.preventDefault();
    const input = $("picker-path-input");
    const path = (input && input.value || "").trim();
    if (!path) {
      alert("Papka yo‘lini yozing.");
      return;
    }
    browseTo(path).catch((err) => alert(err.message));
  });

  bind("picker-dirs-only", "change", (e) => {
    pickerState.dirsOnly = Boolean(e.target.checked);
    if (pickerState.mode === "lan") {
      browseLan(pickerState.path || "").catch((err) => alert(err.message));
      return;
    }
    browseTo(pickerState.path || null).catch((err) => alert(err.message));
  });

  bind("picker-shortcuts", "click", (e) => {
    const backDisk = e.target.closest("[data-goto-local]");
    if (backDisk) {
      pickerState.mode = "local";
      pickerState.lanHost = "";
      browseTo(null).catch((err) => alert(err.message));
      return;
    }
    const btn = e.target.closest("[data-goto]");
    if (!btn) return;
    browseTo(btn.getAttribute("data-goto")).catch((err) => alert(err.message));
  });

  bind("picker-crumbs", "click", (e) => {
    const btn = e.target.closest("[data-goto]");
    if (!btn) return;
    browseTo(btn.getAttribute("data-goto")).catch((err) => alert(err.message));
  });

  bind("picker-list", "click", (e) => {
    const useCurrent = e.target.closest("[data-act='use-current']");
    if (useCurrent) {
      e.preventDefault();
      e.stopPropagation();
      if (pickerState.path) addWatchPath(pickerState.path);
      return;
    }
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    e.preventDefault();
    e.stopPropagation();
    const act = btn.getAttribute("data-act");
    const idx = Number(btn.getAttribute("data-idx"));
    const entry = Number.isFinite(idx) ? pickerState.entries[idx] : null;
    const path = entry && entry.path ? String(entry.path) : "";
    if (!path) {
      alert("Papka topilmadi — ro‘yxatni yangilang.");
      return;
    }
    pickerState.selectedPath = path;
    if (act === "open") {
      if (entry && entry.is_dir === false) {
        addWatchPath(path);
        return;
      }
      browseTo(path).catch((err) => alert(err.message));
      return;
    }
    if (act === "select") {
      addWatchPath(path);
    }
  });

  bind("picker-list", "dblclick", (e) => {
    const row = e.target.closest("[data-idx]");
    if (!row) return;
    e.preventDefault();
    const idx = Number(row.getAttribute("data-idx"));
    const entry = Number.isFinite(idx) ? pickerState.entries[idx] : null;
    const path = entry && entry.path ? String(entry.path) : "";
    if (!path) return;
    if (entry && entry.is_dir === false) {
      addWatchPath(path);
      return;
    }
    browseTo(path).catch((err) => alert(err.message));
  });

  function onCountryTabClick(e) {
    const btn = e.target.closest("[data-country]");
    if (btn) setCountry(btn.getAttribute("data-country"));
  }
  bind("pipeline-countries", "click", onCountryTabClick);
  bind("chat-countries", "click", onCountryTabClick);
  bind("btn-chat-new", "click", startNewChat);
  bind("chat-sessions", "click", (e) => {
    const del = e.target.closest("[data-chat-delete]");
    if (del) {
      e.preventDefault();
      e.stopPropagation();
      deleteChatSession(del.getAttribute("data-chat-delete"));
      return;
    }
    const btn = e.target.closest("[data-chat-open]");
    if (!btn) return;
    openChatSession(btn.getAttribute("data-chat-open"));
  });

  bind("home-col-left", "click", (e) => {
    const btn = e.target.closest("[data-home-country]");
    if (!btn) return;
    setHomeCountry(btn.getAttribute("data-home-country") || "");
  });
  bind("home-col-right", "click", (e) => {
    const btn = e.target.closest("[data-home-country]");
    if (!btn) return;
    setHomeCountry(btn.getAttribute("data-home-country") || "");
  });
  bind("btn-home-all", "click", () => setHomeCountry(""));

  function onHomeMapCountryActivate(e) {
    if (e.type === "keydown" && e.key !== "Enter" && e.key !== " ") return;
    let g = e.target.closest && e.target.closest(".country-region");
    /* 3D + perspective ba’zan targetni SVG ning o‘ziga beradi — elementsFromPoint */
    if (!g && typeof document.elementsFromPoint === "function" && e.clientX != null) {
      const hit = document.elementsFromPoint(e.clientX, e.clientY).find((node) => {
        const region = node.closest && node.closest(".country-region");
        return region && e.currentTarget.contains(region);
      });
      g = hit && hit.closest(".country-region");
    }
    if (!g || !e.currentTarget.contains(g)) return;
    if (e.type === "keydown") e.preventDefault();
    const code = g.getAttribute("data-country") || "";
    if (!code) return;
    setHomeCountry(code);
  }
  bind("home-map-pane-center", "click", onHomeMapCountryActivate);
  bind("home-map-pane-center", "keydown", onHomeMapCountryActivate);

  /* ArcGIS Scene: xarita ustida yumshoq 3D parallax */
  (function wireHomeMapParallax() {
    const pane = $("home-map-pane-center");
    const stack = $("home-map-stack");
    if (!pane || !stack) return;
    const reduce =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) return;

    let raf = 0;
    let targetX = 0;
    let targetY = 0;

    function applyParallax() {
      raf = 0;
      stack.style.setProperty("--map-parallax-x", `${targetX.toFixed(2)}deg`);
      stack.style.setProperty("--map-parallax-y", `${targetY.toFixed(2)}deg`);
    }

    pane.addEventListener("pointermove", (e) => {
      const r = pane.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const nx = ((e.clientX - r.left) / r.width) * 2 - 1;
      const ny = ((e.clientY - r.top) / r.height) * 2 - 1;
      targetX = Math.max(-1, Math.min(1, nx)) * 2.2;
      targetY = Math.max(-1, Math.min(1, ny)) * -1.6;
      if (!raf) raf = requestAnimationFrame(applyParallax);
    });

    pane.addEventListener("pointerleave", () => {
      targetX = 0;
      targetY = 0;
      if (!raf) raf = requestAnimationFrame(applyParallax);
    });
  })();
  bind("home-stat-chart", "click", (e) => {
    const btn = e.target.closest("[data-home-country]");
    if (!btn) return;
    setHomeCountry(btn.getAttribute("data-home-country") || "");
  });

  bind("home-countries", "click", (e) => {
    const btn = e.target.closest("[data-home-country]");
    if (!btn) return;
    setHomeCountry(btn.getAttribute("data-home-country") || "");
  });

  bind("stat-list", "click", (e) => {
    const btn = e.target.closest("[data-home-country]");
    if (!btn) return;
    setHomeCountry(btn.getAttribute("data-home-country") || "");
  });

  bind("period-tabs", "click", (e) => {
    const btn = e.target.closest("[data-period]");
    if (!btn) return;
    state.period = btn.getAttribute("data-period");
    $("period-tabs").querySelectorAll("[data-period]").forEach((b) => {
      b.classList.toggle("is-active", b === btn);
    });
    loadCountryStats();
    loadHomePage().catch(() => {});
  });

  bind("btn-stats-chart", "click", () => {
    state.chartOpen = !state.chartOpen;
    $("stat-chart").hidden = !state.chartOpen;
    $("btn-stats-chart").classList.toggle("is-active", state.chartOpen);
  });

  on(feed, "toggle", (e) => {
    const fold = e.target.closest && e.target.closest(".summary-fold");
    if (!fold || !feed.contains(fold)) return;
    const card = fold.closest(".card");
    if (!card) return;
    const id = Number(card.dataset.id);
    if (!id) return;
    if (fold.open) state.openSummaries.add(id);
    else state.openSummaries.delete(id);
  });

  function speakButton(id) {
    return document.querySelector(`[data-speak="${id}"]`);
  }

  function speakSlot(id) {
    return document.querySelector(`[data-speak-slot="${id}"]`);
  }

  /** Yangrayotgan hamma narsani jimlantiradi. DOM dan chiqarilgan <audio> ham
   *  o'z-o'zidan to'xtamaydi, shuning uchun oxirgisi alohida eslab qolinadi. */
  function stopSpeech() {
    const playing = [...document.querySelectorAll(".speak-slot audio")];
    if (tts.current) playing.push(tts.current);
    playing.forEach((audio) => {
      try {
        audio.pause();
      } catch (_) {
        /* ignore */
      }
    });
    tts.current = null;
    document
      .querySelectorAll(".btn-speak.is-playing")
      .forEach((b) => b.classList.remove("is-playing"));
  }

  /** Slotda pleyer bo'lmasa yaratadi; bo'lsa o'shaning o'zini qaytaradi. */
  function mountPlayer(id, url) {
    const slot = speakSlot(id);
    if (!slot) return null;
    let audio = slot.querySelector("audio");
    if (!audio) {
      audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "auto";
      audio.src = url;
      slot.appendChild(audio);
      audio.addEventListener("play", () => {
        if (tts.current && tts.current !== audio) {
          try {
            tts.current.pause();
          } catch (_) {
            /* ignore */
          }
        }
        tts.current = audio;
        const btn = speakButton(id);
        if (btn) btn.classList.add("is-playing");
      });
      const clear = () => {
        const btn = speakButton(id);
        if (btn) btn.classList.remove("is-playing");
      };
      audio.addEventListener("pause", clear);
      audio.addEventListener("ended", clear);
    }
    slot.hidden = false;
    return audio;
  }

  /** Karta qayta chizilganda tugma holati va pleyerni tiklaydi, ijroni uzmaydi. */
  function restoreSpeakPlayer(card) {
    const btn = card && card.querySelector("[data-speak]");
    if (!btn) return;
    const id = Number(btn.getAttribute("data-speak"));
    if (tts.pending.has(id)) {
      btn.disabled = true;
      btn.classList.add("is-busy");
      btn.title = SPEAK_BUSY_TITLE;
      return;
    }
    const url = tts.urls.get(id);
    if (!url) return;
    const audio = mountPlayer(id, url);
    if (!audio) return;
    const stale = tts.current;
    if (stale && stale !== audio && !stale.paused) {
      const at = stale.currentTime;
      try {
        stale.pause();
      } catch (_) {
        /* ignore */
      }
      audio.currentTime = at;
      audio.play().catch(() => {});
    }
  }

  /** Xulosa o'zgarsa yoki karta yo'qolsa — eski ovoz endi yaroqsiz. */
  function forgetSpeech(id) {
    const url = tts.urls.get(id);
    if (!url) return;
    if (tts.current && tts.current.src === url) stopSpeech();
    URL.revokeObjectURL(url);
    tts.urls.delete(id);
  }

  async function playSummary(btn) {
    const id = Number(btn.getAttribute("data-speak"));
    if (!id || tts.pending.has(id)) return;

    // Bitta xulosa — bitta ovoz: yangisini boshlashdan oldin hammasi jim bo'ladi
    stopSpeech();

    const cached = tts.urls.get(id);
    if (cached) {
      const audio = mountPlayer(id, cached);
      if (audio) {
        audio.currentTime = 0;
        audio.play().catch(() => {});
      }
      return;
    }

    tts.pending.add(id);
    btn.disabled = true;
    btn.classList.add("is-busy");
    btn.title = SPEAK_BUSY_TITLE;
    try {
      const res = await fetch(`/api/documents/${id}/speak`);
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      tts.urls.set(id, URL.createObjectURL(await res.blob()));
      const audio = mountPlayer(id, tts.urls.get(id));
      if (audio) audio.play().catch(() => {});
    } catch (err) {
      toast(`Ovoz tayyorlanmadi: ${err.message}`, "warn");
    } finally {
      tts.pending.delete(id);
      // So'rov davomida karta qayta chizilgan bo'lishi mumkin — tugmani qaytadan topamiz
      const fresh = speakButton(id) || btn;
      fresh.disabled = false;
      fresh.classList.remove("is-busy");
      fresh.title = SPEAK_TITLE;
    }
  }

  on(feed, "click", async (e) => {
    const stopJob = e.target.closest("[data-stop-queue]");
    if (stopJob) {
      e.preventDefault();
      e.stopPropagation();
      stopQueue();
      return;
    }
    const speak = e.target.closest("[data-speak]");
    if (speak) {
      e.preventDefault();
      e.stopPropagation();
      await playSummary(speak);
      return;
    }
    const reprocess = e.target.closest("[data-reprocess]");
    if (reprocess) {
      try {
        await api(`/api/documents/${reprocess.getAttribute("data-reprocess")}/reprocess`, {
          method: "POST",
        });
      } catch (err) {
        alert(err.message);
      }
      return;
    }
    const toggle = e.target.closest("[data-card-toggle]");
    if (toggle) {
      e.preventDefault();
      e.stopPropagation();
      const id = Number(toggle.getAttribute("data-card-toggle"));
      if (!id) return;
      const willCollapse = !state.collapsedCards.has(id);
      if (willCollapse) state.collapsedCards.add(id);
      else state.collapsedCards.delete(id);
      const card = toggle.closest(".card") || document.getElementById(`doc-${id}`);
      if (card) card.classList.toggle("is-collapsed", willCollapse);
      toggle.setAttribute("aria-expanded", willCollapse ? "false" : "true");
      toggle.setAttribute("title", willCollapse ? "Pastga ochish" : "Yuqoriga yopish");
      toggle.setAttribute("aria-label", willCollapse ? "Ochish" : "Yopish");
      return;
    }
    const delBtn = e.target.closest("[data-doc-delete]");
    if (delBtn) {
      e.preventDefault();
      e.stopPropagation();
      const id = delBtn.getAttribute("data-doc-delete");
      if (!id) return;
      if (!confirm("Bu hujjatni o‘chirasizmi? Matn, xulosa va tarjima ham o‘chadi.")) return;
      delBtn.disabled = true;
      try {
        await api(`/api/documents/${id}`, { method: "DELETE" });
        removeCard(Number(id));
        loadStatus().catch(() => {});
      } catch (err) {
        alert(err.message || "O‘chirilmadi");
        delBtn.disabled = false;
      }
      return;
    }
    const indexBtn = e.target.closest("[data-index-rag]");
    if (!indexBtn) return;
    const id = indexBtn.getAttribute("data-index-rag");
    indexBtn.disabled = true;
    const prev = indexBtn.textContent;
    indexBtn.textContent = "Yozilmoqda…";
    try {
      const updated = await api(`/api/documents/${id}/index`, { method: "POST" });
      upsertCard({ ...(state.docs.get(Number(id)) || {}), ...updated, in_rag: true });
      if (updated.country) setCountry(updated.country, false);
      loadStatus().catch(() => {});
    } catch (err) {
      alert(err.message);
      indexBtn.disabled = false;
      indexBtn.textContent = prev;
    }
  });

  const io = new IntersectionObserver(
    (entries) => {
      if (entries.some((x) => x.isIntersecting)) loadPage();
    },
    {
      root: $("workspace-scroll") || null,
      rootMargin: "200px",
    }
  );
  if (sentinel) io.observe(sentinel);

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      setPickerOpen(false);
      setModelPanelOpen(false);
      setAiModalOpen(false);
      setModelsModalOpen(false);
    }
  });

  window.addEventListener("hashchange", () => {
    setView(location.hash.replace("#", "") || "home");
  });

  /* ---------- Start ---------- */

  (async function init() {
    try {
      const saved = localStorage.getItem(COUNTRY_KEY);
      if (saved && COUNTRIES.some((c) => c.key === saved)) state.country = saved;
    } catch (_) {
      /* ignore */
    }
    setTheme(currentTheme());
    setView(location.hash.replace("#", "") || "home");
    let open = false;
    try {
      open = localStorage.getItem(SIDEBAR_KEY) === "1" && state.view === "pipeline";
    } catch (_) {
      /* ignore */
    }
    setSidebarOpen(open);

    /* LAN HTTP → HTTPS redirectdan keyin mikrofonni avtomatik boshlash */
    try {
      const wantMic = new URLSearchParams(location.search).get("mic") === "1";
      if (wantMic && chatMicAvailable()) {
        history.replaceState({}, "", location.pathname + location.hash);
        setTimeout(() => {
          toggleChatMic().catch(() => {});
        }, 600);
      }
    } catch (_) {
      /* ignore */
    }

    const statusP = loadStatus().catch((err) => {
      pillDevice.textContent = "Serverga ulanib bo‘lmadi";
      pillDevice.classList.add("pill-err");
      console.error(err);
    });
    if (sentinel) sentinel.hidden = false;
    updateCountryChrome();
    updateCountryGlass(state.country, "pipeline");
    updateHomeRegionMaps();
    syncHomeDetailVisibility();
    renderChatHistory();
    await Promise.all([statusP, loadPage(), loadHomePage(), loadCountryStats()]);
    probeCountryConnections();
    refreshFolders().catch(() => {});
    resumeSavedClientWatch().catch(() => {});
    connectWs();
    setInterval(pollUpdates, 12000);
    requestAnimationFrame(() => updateHomeSignals());
    let signalTimer = 0;
    window.addEventListener("resize", () => {
      window.clearTimeout(signalTimer);
      signalTimer = window.setTimeout(() => updateHomeSignals(), 120);
    });
  })();
})();
