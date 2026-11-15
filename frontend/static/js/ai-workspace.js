/**
 * AI Workspace Studio — alohida modul (mavjud pipeline/chat ga tegmaydi).
 */
(() => {
  "use strict";

  const NLLB_LANGS = [
    { code: "auto", label: "Avto-aniqlash" },
    { code: "uzn_Latn", label: "O‘zbek" },
    { code: "eng_Latn", label: "Inglizcha" },
    { code: "rus_Cyrl", label: "Ruscha" },
    { code: "kaz_Cyrl", label: "Qozoqcha" },
    { code: "tgk_Cyrl", label: "Tojikcha" },
    { code: "kir_Cyrl", label: "Qirg‘izcha" },
    { code: "tur_Latn", label: "Turkcha" },
    { code: "tuk_Latn", label: "Turkmancha" },
    { code: "deu_Latn", label: "Nemischa" },
    { code: "fra_Latn", label: "Fransuzcha" },
    { code: "spa_Latn", label: "Ispancha" },
    { code: "zho_Hans", label: "Xitoycha" },
    { code: "arb_Arab", label: "Arabcha" },
    { code: "hin_Deva", label: "Hindcha" },
    { code: "pes_Arab", label: "Forscha" },
    { code: "pbt_Arab", label: "Pushtu" },
  ];

  /** Faster-Whisper / NLLB: ISO → FLORES. Auto faqat ALLOWED_LANGS ichida. */
  const ASR_LANGS = [
    { code: "auto", label: "Avto (Auto-detect)", short: "Avto", nllb: "" },
    { code: "tg", label: "Tojik tili", short: "Tojik", nllb: "tgk_Cyrl" },
    { code: "kk", label: "Qozoq tili", short: "Qozoq", nllb: "kaz_Cyrl" },
    { code: "ky", label: "Qirg'iz tili", short: "Qirg'iz", nllb: "kir_Cyrl" },
    { code: "tk", label: "Turkman tili", short: "Turkman", nllb: "tuk_Latn" },
    { code: "uz", label: "O'zbek tili", short: "O'zbek", nllb: "uzn_Latn" },
    { code: "ru", label: "Rus tili", short: "Rus", nllb: "rus_Cyrl" },
    { code: "en", label: "Ingliz tili", short: "Ingliz", nllb: "eng_Latn" },
  ];

  const state = {
    mod: "home",
    denoise: {
      file: null,
      jobId: "",
      urlOrig: "",
      urlClean: "",
      urlVad: "",
      usingClean: false,
      duration: 0,
      peaksOrig: null,
      peaksClean: null,
      peaksVad: null,
      stages: null,
      mediaRecorder: null,
      chunks: [],
    },
    asr: {
      file: null,
      url: "",
      segments: [],
      language: "auto",
      detectedLanguage: "",
      nllbLang: "",
      skipPreprocessing: false,
      backendUsed: "",
    },
    ocr: {
      pages: [],
      index: 0,
    },
    docqa: {
      id: null,
      filename: "",
      text: "",
      summary: "",
      status: "",
      poll: null,
    },
    live: {
      language: "uz",
      items: [],
      recording: false,
      mediaRecorder: null,
      chunks: [],
      stream: null,
      busy: false,
    },
    nllb: {
      abort: null,
    },
  };

  const $ = (id) => document.getElementById(id);

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function setBusy(panelId, progressId, runBtn, on) {
    const panel = $(panelId);
    const progress = $(progressId);
    if (panel) panel.classList.toggle("is-busy", !!on);
    if (progress) progress.hidden = !on;
    if (runBtn) {
      if (on) {
        runBtn.disabled = true;
      } else if (runBtn.dataset.needsFile === "1") {
        runBtn.disabled = true;
      } else {
        runBtn.disabled = false;
      }
    }
  }

  function setBusyDetail(busyId, text) {
    const el = $(busyId);
    if (!el) return;
    const msg = (text || "").trim() || "Jarayon ketmoqda…";
    el.innerHTML = `<span class="aws-spinner" aria-hidden="true"></span> ${escapeHtml(msg)}`;
  }

  function startJobProgressPoll(busyId, opts) {
    const intervalMs = (opts && opts.intervalMs) || 700;
    const apply = (opts && opts.apply) || null;
    const tick = async () => {
      try {
        const res = await fetch("/api/studio/job-progress");
        if (!res.ok) return;
        const data = await res.json();
        if (!data || !data.busy) return;
        const detail = data.detail || data.stage || "";
        if (detail) setBusyDetail(busyId, detail);
        if (apply) apply(data);
      } catch (_) {
        /* ignore */
      }
    };
    tick();
    return window.setInterval(tick, intervalMs);
  }

  function markFileReady(zoneId, ready) {
    const zone = $(zoneId);
    if (zone) zone.classList.toggle("is-ready", !!ready);
  }

  function enableRun(btnId, enabled) {
    const btn = $(btnId);
    if (!btn) return;
    btn.dataset.needsFile = enabled ? "0" : "1";
    const panel = btn.closest(".aws-panel");
    if (!(panel && panel.classList.contains("is-busy"))) {
      btn.disabled = !enabled;
    }
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function setModule(mod) {
    state.mod = mod || "home";
    document.querySelectorAll("[data-aws-panel]").forEach((el) => {
      const on = el.getAttribute("data-aws-panel") === state.mod;
      el.hidden = !on;
      el.classList.toggle("is-active", on);
    });
    document.querySelectorAll("[data-aws-mod]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-aws-mod") === state.mod);
    });
    if (state.mod === "docqa") {
      fetch("/api/models/gemma/start?wait=0", { method: "POST" }).catch(() => {});
    }
    if (state.mod === "ocr") {
      fetch("/api/models/surya/start?wait=0", { method: "POST" }).catch(() => {});
    }
  }

  function bindDropzone(zone, input, onFile) {
    if (!zone || !input) return;
    const pick = () => input.click();
    zone.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      pick();
    });
    zone.querySelectorAll("button").forEach((btn) => {
      if (btn.id && btn.id.endsWith("-pick")) btn.addEventListener("click", (e) => {
        e.stopPropagation();
        pick();
      });
    });
    ["dragenter", "dragover"].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.add("is-drag");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.remove("is-drag");
      });
    });
    zone.addEventListener("drop", (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) onFile(f);
    });
    input.addEventListener("change", () => {
      const f = input.files && input.files[0];
      if (f) onFile(f);
      input.value = "";
    });
  }

  async function decodePeaks(arrayBuffer, bars = 180) {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    try {
      const buf = await ctx.decodeAudioData(arrayBuffer.slice(0));
      const ch = buf.getChannelData(0);
      const block = Math.max(1, Math.floor(ch.length / bars));
      const peaks = new Float32Array(bars);
      for (let i = 0; i < bars; i++) {
        let max = 0;
        const start = i * block;
        const end = Math.min(ch.length, start + block);
        for (let j = start; j < end; j++) max = Math.max(max, Math.abs(ch[j]));
        peaks[i] = max;
      }
      return { peaks, duration: buf.duration };
    } finally {
      await ctx.close().catch(() => {});
    }
  }

  function drawWave(canvas, peaks, progress, tone) {
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(1, Math.floor(canvas.clientWidth || canvas.parentElement?.clientWidth || 600));
    const cssH = Number(canvas.dataset.waveH) || Number(canvas.getAttribute("height")) || 72;
    canvas.dataset.waveH = String(cssH);
    canvas.style.width = "100%";
    canvas.style.height = `${cssH}px`;
    const needW = Math.floor(cssW * dpr);
    const needH = Math.floor(cssH * dpr);
    if (canvas.width !== needW || canvas.height !== needH) {
      canvas.width = needW;
      canvas.height = needH;
    }
    const g = canvas.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cssW, cssH);
    g.fillStyle = cssVar("--navy-900", "#0f172a");
    g.fillRect(0, 0, cssW, cssH);
    if (!peaks || !peaks.length) {
      g.fillStyle = cssVar("--ink-dim", "#a8b4c4");
      g.font = "12px sans-serif";
      g.fillText("To‘lqin hali yo‘q", 12, cssH / 2 + 4);
      return;
    }
    const mid = cssH / 2;
    const barW = cssW / peaks.length;
    const muted = cssVar("--ink-dim", "#a8b4c4");
    const prog = Math.max(0, Math.min(1, Number(progress) || 0));
    for (let i = 0; i < peaks.length; i++) {
      const amp = Math.max(2, peaks[i] * (cssH * 0.42));
      const active = i / peaks.length <= prog;
      g.fillStyle = active ? tone : muted;
      g.globalAlpha = active ? 1 : 0.45;
      g.fillRect(i * barW + 0.5, mid - amp, Math.max(1, barW - 1), amp * 2);
      g.globalAlpha = 1;
    }
    g.strokeStyle = cssVar("--accent", "#5b8def");
    g.beginPath();
    g.moveTo(prog * cssW, 0);
    g.lineTo(prog * cssW, cssH);
    g.stroke();
  }

  function audioProgress(el) {
    if (!el || !el.duration || Number.isNaN(el.duration) || el.duration <= 0) return 0;
    return Math.max(0, Math.min(1, el.currentTime / el.duration));
  }

  function revokeIfBlob(url) {
    if (url && String(url).startsWith("blob:")) URL.revokeObjectURL(url);
  }

  function setDownloadLink(id, href, filename) {
    const a = $(id);
    if (!a) return;
    if (!href) {
      a.hidden = true;
      a.removeAttribute("href");
      return;
    }
    a.hidden = false;
    a.href = href;
    if (filename) a.download = filename;
  }

  function syncDenoiseBlocks() {
    const orig = $("aws-audio-orig");
    const clean = $("aws-audio-clean");
    const vad = $("aws-audio-vad");
    const blockOrig = $("aws-block-orig");
    const blockClean = $("aws-block-clean");
    const blockVad = $("aws-block-vad");
    if (blockOrig) blockOrig.classList.toggle("is-playing", !!(orig && !orig.paused && !orig.ended));
    if (blockClean) {
      blockClean.classList.toggle("is-playing", !!(clean && !clean.paused && !clean.ended));
      blockClean.classList.toggle("is-empty", !state.denoise.urlClean);
    }
    if (blockVad) {
      blockVad.classList.toggle("is-playing", !!(vad && !vad.paused && !vad.ended));
      blockVad.classList.toggle("is-empty", !state.denoise.urlVad);
    }
    const playOrig = $("aws-play-orig");
    const playClean = $("aws-play-clean");
    const playVad = $("aws-play-vad");
    if (playOrig) playOrig.textContent = orig && !orig.paused && !orig.ended ? "Pauza" : "Eshitish";
    if (playClean) {
      playClean.disabled = !state.denoise.urlClean;
      playClean.textContent = clean && !clean.paused && !clean.ended ? "Pauza" : "Eshitish";
    }
    if (playVad) {
      playVad.disabled = !state.denoise.urlVad;
      playVad.textContent = vad && !vad.paused && !vad.ended ? "Pauza" : "Eshitish";
    }
    const hint = $("aws-clean-hint");
    if (hint) hint.hidden = !!state.denoise.urlClean;
    const vadHint = $("aws-vad-hint");
    if (vadHint) vadHint.hidden = !!state.denoise.urlVad;
  }

  function redrawWaves() {
    const orig = $("aws-audio-orig");
    const clean = $("aws-audio-clean");
    const vad = $("aws-audio-vad");
    drawWave(
      $("aws-wave-orig"),
      state.denoise.peaksOrig,
      audioProgress(orig),
      cssVar("--err", "#e06b6b")
    );
    drawWave(
      $("aws-wave-clean"),
      state.denoise.peaksClean,
      audioProgress(clean),
      cssVar("--ok", "#3dba8b")
    );
    drawWave(
      $("aws-wave-vad"),
      state.denoise.peaksVad,
      audioProgress(vad),
      cssVar("--accent", "#5b9fd4")
    );
    syncDenoiseBlocks();
  }

  function pauseDenoiseExcept(keepId) {
    ["aws-audio-orig", "aws-audio-clean", "aws-audio-vad"].forEach((id) => {
      if (id === keepId) return;
      const el = $(id);
      if (el && !el.paused) el.pause();
    });
  }

  function toggleTrack(which) {
    const map = { orig: "aws-audio-orig", clean: "aws-audio-clean", vad: "aws-audio-vad" };
    const id = map[which] || "aws-audio-orig";
    const a = $(id);
    if (!a) return;
    if (which === "clean" && !state.denoise.urlClean) {
      alert("Avval «Tozalashni boshlash» ni bosing");
      return;
    }
    if (which === "vad" && !state.denoise.urlVad) {
      alert("VAD natijasi hali yo‘q — avval tozalang");
      return;
    }
    if (!a.getAttribute("src") && !a.src) {
      alert(which === "orig" ? "Avval audio yuklang" : "Bu bosqich hali tayyor emas");
      return;
    }
    if (!a.paused && !a.ended) {
      a.pause();
      syncDenoiseBlocks();
      return;
    }
    pauseDenoiseExcept(id);
    a.play().catch((err) => alert(err.message || "Ijro qilinmadi"));
    syncDenoiseBlocks();
  }

  async function loadDenoiseFile(file) {
    state.denoise.file = file;
    state.denoise.jobId = "";
    state.denoise.stages = null;
    revokeIfBlob(state.denoise.urlOrig);
    revokeIfBlob(state.denoise.urlClean);
    revokeIfBlob(state.denoise.urlVad);
    state.denoise.urlOrig = URL.createObjectURL(file);
    state.denoise.urlClean = "";
    state.denoise.urlVad = "";
    state.denoise.usingClean = false;
    state.denoise.peaksClean = null;
    state.denoise.peaksVad = null;
    const orig = $("aws-audio-orig");
    const clean = $("aws-audio-clean");
    const vad = $("aws-audio-vad");
    if (orig) {
      orig.pause();
      orig.src = state.denoise.urlOrig;
      orig.load();
    }
    [clean, vad].forEach((el) => {
      if (!el) return;
      el.pause();
      el.removeAttribute("src");
      el.load();
    });
    setDownloadLink("aws-dl-orig", state.denoise.urlOrig, file.name || "original.wav");
    setDownloadLink("aws-dl-clean", "");
    setDownloadLink("aws-dl-vad", "");
    const buf = await file.arrayBuffer();
    const decoded = await decodePeaks(buf);
    state.denoise.peaksOrig = decoded.peaks;
    state.denoise.duration = decoded.duration;
    $("aws-ab").hidden = false;
    $("aws-snr-badge").textContent = "Sifat —";
    enableRun("aws-denoise-run", true);
    markFileReady("aws-denoise-drop", true);
    $("aws-denoise-hint").textContent = `${file.name} yuklandi. «Tozalashni boshlash» — denoise + VAD.`;
    redrawWaves();
  }

  async function bindStageAudio(audioId, url, peaksKey) {
    const el = $(audioId);
    if (el) {
      el.pause();
      el.src = url;
      el.load();
    }
    try {
      const buf = await fetch(url).then((r) => r.arrayBuffer());
      const decoded = await decodePeaks(buf);
      state.denoise[peaksKey] = decoded.peaks;
    } catch (_) {
      state.denoise[peaksKey] = null;
    }
  }

  async function runDenoise() {
    if (!state.denoise.file) {
      alert("Avval audio yuklang");
      return;
    }
    const runBtn = $("aws-denoise-run");
    const hint = $("aws-denoise-hint");
    setBusy("aws-panel-denoise", "aws-denoise-progress", runBtn, true);
    if (hint) hint.textContent = "Denoise + VAD bajarilmoqda…";
    try {
      const fd = new FormData();
      fd.append("file", state.denoise.file, state.denoise.file.name || "audio.wav");
      const res = await fetch("/api/studio/denoise?mode=denoise", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      const meta = await res.json();
      const stages = meta.stages || {};
      state.denoise.jobId = meta.job_id || "";
      state.denoise.stages = stages;

      const origUrl = stages.original && stages.original.download;
      const cleanUrl = stages.denoised && stages.denoised.download;
      const vadUrl = stages.vad && stages.vad.download;

      if (origUrl) {
        revokeIfBlob(state.denoise.urlOrig);
        state.denoise.urlOrig = origUrl;
        setDownloadLink("aws-dl-orig", origUrl, "01_original.wav");
        await bindStageAudio("aws-audio-orig", origUrl, "peaksOrig");
      }
      if (cleanUrl) {
        revokeIfBlob(state.denoise.urlClean);
        state.denoise.urlClean = cleanUrl;
        setDownloadLink("aws-dl-clean", cleanUrl, "02_denoised.wav");
        await bindStageAudio("aws-audio-clean", cleanUrl, "peaksClean");
      }
      if (vadUrl) {
        revokeIfBlob(state.denoise.urlVad);
        state.denoise.urlVad = vadUrl;
        setDownloadLink("aws-dl-vad", vadUrl, "03_vad.wav");
        await bindStageAudio("aws-audio-vad", vadUrl, "peaksVad");
      }

      state.denoise.usingClean = true;
      const vadInfo = (stages.vad && stages.vad.vad) || {};
      const removed = vadInfo.silence_removed_sec;
      const segs = vadInfo.speech_segments;
      $("aws-snr-badge").textContent =
        removed != null
          ? `VAD −${removed}s sukut · ${segs || 0} bo‘lak`
          : "Denoise + VAD tayyor";
      if (hint) {
        hint.textContent =
          "Tayyor: 1) asl  2) shovqinsiz  3) VAD. Har birini eshitib / yuklab olishingiz mumkin.";
      }
      redrawWaves();
    } catch (err) {
      if (hint) hint.textContent = `Tozalash xatosi: ${err.message || err}`;
      alert(err.message || "Tozalanmadi");
    } finally {
      setBusy("aws-panel-denoise", "aws-denoise-progress", runBtn, false);
      enableRun("aws-denoise-run", !!state.denoise.file);
    }
  }

  async function toggleMic() {
    const btn = $("aws-denoise-mic");
    if (state.denoise.mediaRecorder && state.denoise.mediaRecorder.state === "recording") {
      state.denoise.mediaRecorder.stop();
      btn.textContent = "Mikrofon";
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      state.denoise.chunks = [];
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size) state.denoise.chunks.push(e.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(state.denoise.chunks, { type: "audio/webm" });
        const file = new File([blob], `mic-${Date.now()}.webm`, { type: blob.type });
        await loadDenoiseFile(file);
      };
      state.denoise.mediaRecorder = rec;
      rec.start();
      btn.textContent = "Stop";
    } catch (err) {
      alert(err.message || "Mikrofon ochilmadi");
    }
  }

  function demoSegmentsFromText(text, duration) {
    const parts = String(text || "")
      .split(/(?<=[.!?…])\s+|\n+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!parts.length) {
      return [{ start: 0, end: duration || 5, text: "Transkripsiya natijasi shu yerda chiqadi." }];
    }
    const slice = Math.max(1.5, (duration || parts.length * 3) / parts.length);
    return parts.map((t, i) => ({
      start: i * slice,
      end: (i + 1) * slice,
      text: t,
    }));
  }

  function renderTranscript() {
    const box = $("aws-transcript");
    if (!box) return;
    const segs = state.asr.segments;
    if (!segs.length) {
      box.innerHTML = `<p class="aws-hint">Hali segment yo‘q. Audio yuklang — karaoke-uslubdagi matn shu yerda sinxronlanadi.</p>`;
      return;
    }
    box.innerHTML = segs
      .map(
        (s, i) => `<button type="button" class="aws-seg" data-aws-seek="${s.start}" data-aws-i="${i}">
        <span class="aws-seg-time">${fmtTime(s.start)}</span>
        <span class="aws-seg-text">${escapeHtml(s.text)}</span>
      </button>`
      )
      .join("");
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightTranscript(t) {
    document.querySelectorAll(".aws-seg").forEach((el) => {
      const i = Number(el.getAttribute("data-aws-i"));
      const seg = state.asr.segments[i];
      const on = seg && t >= seg.start && t < seg.end;
      el.classList.toggle("is-active", !!on);
    });
  }

  function exportTranscript(kind) {
    const segs = state.asr.segments;
    if (!segs.length) {
      alert("Eksport uchun matn yo‘q");
      return;
    }
    let body = "";
    let name = "transcript.txt";
    if (kind === "txt") {
      body = segs.map((s) => s.text).join("\n\n");
    } else if (kind === "srt") {
      name = "transcript.srt";
      body = segs
        .map((s, i) => {
          const a = srtStamp(s.start);
          const b = srtStamp(s.end);
          return `${i + 1}\n${a} --> ${b}\n${s.text}\n`;
        })
        .join("\n");
    } else {
      name = "transcript.vtt";
      body =
        "WEBVTT\n\n" +
        segs
          .map((s) => {
            const a = vttStamp(s.start);
            const b = vttStamp(s.end);
            return `${a} --> ${b}\n${s.text}\n`;
          })
          .join("\n");
    }
    const blob = new Blob([body], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function srtStamp(sec) {
    const ms = Math.floor((sec % 1) * 1000);
    const s = Math.floor(sec) % 60;
    const m = Math.floor(sec / 60) % 60;
    const h = Math.floor(sec / 3600);
    return `${pad(h)}:${pad(m)}:${pad(s)},${String(ms).padStart(3, "0")}`;
  }

  function vttStamp(sec) {
    return srtStamp(sec).replace(",", ".");
  }

  function pad(n) {
    return String(n).padStart(2, "0");
  }

  function asrLangLabel(code) {
    const row = ASR_LANGS.find((x) => x.code === code);
    return row ? row.label : code || "Avto";
  }

  function asrLangShort(code) {
    const row = ASR_LANGS.find((x) => x.code === code);
    return row ? row.short || row.label : "Avto";
  }

  function asrNllbCode(code) {
    const row = ASR_LANGS.find((x) => x.code === code);
    if (row && row.nllb) return row.nllb;
    if (code && String(code).includes("_")) return code;
    return "";
  }

  function setAsrLangMenuOpen(open) {
    const dd = $("aws-asr-lang-dd");
    const btn = $("aws-asr-lang-btn");
    const menu = $("aws-asr-lang-menu");
    if (!dd || !btn || !menu) return;
    dd.classList.toggle("is-open", !!open);
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function syncAsrLangUI() {
    const code = state.asr.language || "auto";
    const label = $("aws-asr-lang-label");
    if (label) label.textContent = `Til · ${asrLangShort(code)}`;
    const menu = $("aws-asr-lang-menu");
    if (!menu) return;
    menu.innerHTML = ASR_LANGS.map(
      (x) =>
        `<li role="option" aria-selected="${x.code === code ? "true" : "false"}">` +
        `<button type="button" class="aws-asr-lang-opt${x.code === code ? " is-active" : ""}" data-lang="${escapeHtml(x.code)}">${escapeHtml(x.label)}</button>` +
        `</li>`
    ).join("");
  }

  function fillAsrLangSelect() {
    if (!ASR_LANGS.some((x) => x.code === state.asr.language)) {
      state.asr.language = "auto";
    }
    syncAsrLangUI();
    setAsrLangMenuOpen(false);
  }

  function transcriptPlainText() {
    return (state.asr.segments || [])
      .map((s) => (s && s.text) || "")
      .filter(Boolean)
      .join("\n\n");
  }

  async function copyTranscript() {
    const text = transcriptPlainText();
    if (!text) {
      alert("Nusxa olish uchun matn yo‘q");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      const status = $("aws-asr-status");
      if (status) {
        const prev = status.textContent;
        status.textContent = "Nusxa olindi";
        window.setTimeout(() => {
          if (status.textContent === "Nusxa olindi") status.textContent = prev;
        }, 1600);
      }
    } catch (_) {
      alert("Nusxa olinmadi");
    }
  }

  async function loadAsrFile(file, opts) {
    state.asr.file = file;
    // Skip: aniq handoff yoki tozalangan fayl nomi
    if (opts && opts.skipPreprocessing) {
      state.asr.skipPreprocessing = true;
    } else {
      state.asr.skipPreprocessing = /03_vad|02_denoised|_vad|_denoised|vad_sukutsiz|tozalangan/i.test(
        file.name || ""
      );
    }
    if (state.asr.url) URL.revokeObjectURL(state.asr.url);
    state.asr.url = URL.createObjectURL(file);
    const audio = $("aws-asr-audio");
    audio.src = state.asr.url;
    state.asr.segments = [];
    renderTranscript();
    $("aws-asr-status").textContent = `${file.name} yuklandi`;
    const hint = $("aws-asr-file-hint");
    if (hint) hint.textContent = file.name;
    enableRun("aws-asr-run", true);
    markFileReady("aws-asr-drop", true);
  }

  async function runAsr() {
    if (!state.asr.file) {
      alert("Avval audio yuklang");
      return;
    }
    const status = $("aws-asr-status");
    const runBtn = $("aws-asr-run");
    const language = state.asr.language || "auto";
    setAsrLangMenuOpen(false);
    setBusy("aws-panel-transcribe", "aws-asr-progress", runBtn, true);
    const pText = $("aws-asr-progress-text");
    const pPct = $("aws-asr-pct");
    const pFill = $("aws-asr-pct-fill");
    const applyProg = (pct, detail) => {
      if (pText) pText.textContent = detail || "Jarayon…";
      if (pPct) pPct.textContent = `${Math.max(0, Math.min(100, pct))}%`;
      if (pFill) pFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    };
    applyProg(1, "Boshlanmoqda…");
    if (status) {
      status.textContent =
        language === "auto"
          ? "Matnga aylantirilmoqda (avto)…"
          : `Matnga aylantirilmoqda (${asrLangLabel(language)})…`;
    }
    let poll = null;
    try {
      poll = window.setInterval(async () => {
        try {
          const pr = await fetch("/api/studio/transcribe/progress");
          if (!pr.ok) return;
          const data = await pr.json();
          const pct = Number(data.pct) || 0;
          applyProg(pct, data.detail || data.stage || "Jarayon…");
          if (status && data.detail) status.textContent = data.detail;
        } catch (_) {
          /* ignore */
        }
      }, 800);
      const fd = new FormData();
      const fname = state.asr.file.name || "audio.wav";
      fd.append("file", state.asr.file, fname);
      fd.append("language", language);
      const skip =
        state.asr.skipPreprocessing ||
        /03_vad|02_denoised|_vad|_denoised|vad_sukutsiz|tozalangan/i.test(fname);
      fd.append("skip_preprocessing", skip ? "1" : "0");
      const res = await fetch("/api/studio/transcribe", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      const audio = $("aws-asr-audio");
      const dur = audio.duration && !Number.isNaN(audio.duration) ? audio.duration : 0;
      const detected = data.detected_language || data.language || language;
      state.asr.detectedLanguage = detected;
      state.asr.nllbLang = data.nllb_lang || asrNllbCode(detected);
      state.asr.backendUsed = data.backend_used || data.backend || "";
      state.asr.skipPreprocessing = false;
      if (Array.isArray(data.segments) && data.segments.length) {
        state.asr.segments = data.segments.map((s) => ({
          start: Number(s.start) || 0,
          end: Number(s.end) || 0,
          text: s.text || "",
        }));
      } else {
        state.asr.segments = demoSegmentsFromText(data.text || "", dur || 12);
      }
      applyProg(100, "Tayyor");
      if (status) {
        const be = state.asr.backendUsed ? ` · ${state.asr.backendUsed}` : "";
        const skipNote = data.skip_preprocessing ? " · skip-prep" : "";
        if (data.low_confidence || data.warning) {
          status.textContent =
            data.warning ||
            "Past ishonch: model radio nutqni taniolmadi";
        } else {
          const ctcNote = data.ctc_used ? " · ctc" : "";
          const gemNote = data.gemma_used ? " · gemma" : "";
          status.textContent = data.text
            ? `Tayyor · ${asrLangLabel(detected)}${be}${skipNote}${ctcNote}${gemNote}`
            : "Matn topilmadi";
        }
      }
      if (data.low_confidence && data.warning) {
        alert(data.warning);
      }
      renderTranscript();
    } catch (err) {
      if (status) status.textContent = err.message || "Xato";
      alert(err.message || "Transkripsiya qilinmadi");
    } finally {
      if (poll) window.clearInterval(poll);
      setBusy("aws-panel-transcribe", "aws-asr-progress", runBtn, false);
      enableRun("aws-asr-run", !!state.asr.file);
    }
  }

  function updateOcrPager() {
    const n = state.ocr.pages.length;
    const i = state.ocr.index;
    $("aws-ocr-pages").textContent = n ? `${i + 1} / ${n} sahifa` : "0 / 0 sahifa";
    const page = state.ocr.pages[i];
    const wrap = $("aws-ocr-preview");
    const img = $("aws-ocr-img");
    if (!page) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = !page.url;
    if (page.url) img.src = page.url;
    $("aws-ocr-text").value = page.text || "";
    const boxes = $("aws-ocr-boxes");
    boxes.innerHTML = (page.boxes || [])
      .map(
        (b) =>
          `<span class="aws-ocr-box" style="left:${b.x}%;top:${b.y}%;width:${b.w}%;height:${b.h}%"></span>`
      )
      .join("");
  }

  async function loadOcrFile(file) {
    if (state.ocr.pages.length) {
      state.ocr.pages.forEach((p) => {
        if (p.url) URL.revokeObjectURL(p.url);
      });
    }
    state.ocr.file = file;
    const isImage =
      file.type.startsWith("image/") || /\.(png|jpe?g|webp|tif{1,2}|gif|bmp)$/i.test(file.name);
    const url = isImage ? URL.createObjectURL(file) : "";
    state.ocr.pages = [{ url, text: "", boxes: [] }];
    state.ocr.index = 0;
    updateOcrPager();
    $("aws-ocr-text").value = "";
    enableRun("aws-ocr-run", true);
    markFileReady("aws-ocr-drop", true);
  }

  async function runOcr() {
    if (!state.ocr.file) {
      alert("Avval fayl yuklang");
      return;
    }
    const runBtn = $("aws-ocr-run");
    setBusy("aws-panel-ocr", "aws-ocr-progress", runBtn, true);
    $("aws-ocr-text").value = "Matn ajratilmoqda…";
    try {
      const fd = new FormData();
      fd.append("file", state.ocr.file, state.ocr.file.name || "doc.png");
      const res = await fetch("/api/studio/ocr", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      const text = data.text || "";
      const page = state.ocr.pages[state.ocr.index] || { url: "", boxes: [] };
      page.text = text;
      state.ocr.pages[state.ocr.index] = page;
      $("aws-ocr-text").value = text || "Matn topilmadi";
      updateOcrPager();
    } catch (err) {
      $("aws-ocr-text").value = "";
      alert(err.message || "Matn ajratilmadi");
    } finally {
      setBusy("aws-panel-ocr", "aws-ocr-progress", runBtn, false);
      enableRun("aws-ocr-run", !!state.ocr.file);
    }
  }

  function langLabel(code) {
    const hit = NLLB_LANGS.find((l) => l.code === code);
    return hit ? hit.label : code || "";
  }

  function fillLangSelect(select, filterVal, preferred) {
    if (!select) return;
    const allowAuto = select.id === "aws-lang-src";
    const list = NLLB_LANGS.filter((l) => !(l.code === "auto" && !allowAuto));
    const cur = select.value || preferred;
    select.innerHTML = list
      .map(
        (l) =>
          `<option value="${l.code}"${l.code === cur ? " selected" : ""}>${l.label}</option>`
      )
      .join("");
    if (!select.value && list[0]) select.value = preferred || list[0].code;
  }

  function updateCounts() {
    const src = $("aws-nllb-src");
    const tgt = $("aws-nllb-tgt");
    if ($("aws-src-count")) $("aws-src-count").textContent = `${(src.value || "").length} belgi`;
    if ($("aws-tgt-count")) $("aws-tgt-count").textContent = `${(tgt.value || "").length} belgi`;
  }

  async function runTranslate() {
    const text = ($("aws-nllb-src").value || "").trim();
    if (!text) {
      alert("Matn kiriting");
      return;
    }
    const status = $("aws-nllb-status");
    const runBtn = $("aws-nllb-run");
    const cancelBtn = $("aws-nllb-cancel");
    status.textContent = "Tarjima…";
    runBtn.disabled = true;
    cancelBtn.disabled = false;
    setBusy("aws-panel-translate", "aws-nllb-progress", runBtn, true);
    const ctrl = new AbortController();
    state.nllb.abort = ctrl;
    try {
      const res = await fetch("/api/studio/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          source: $("aws-lang-src").value,
          target: $("aws-lang-tgt").value,
        }),
        signal: ctrl.signal,
      });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      $("aws-nllb-tgt").value = data.translation || data.text || "";
      status.textContent = `Tayyor · ${langLabel($("aws-lang-src").value)} → ${langLabel(
        $("aws-lang-tgt").value
      )}`;
    } catch (err) {
      if (err.name === "AbortError") {
        status.textContent = "To‘xtatildi";
      } else {
        status.textContent = err.message || "Tarjima xatosi";
        alert(err.message || "Tarjima qilinmadi");
      }
    } finally {
      setBusy("aws-panel-translate", "aws-nllb-progress", runBtn, false);
      runBtn.disabled = false;
      cancelBtn.disabled = true;
      state.nllb.abort = null;
      updateCounts();
    }
  }

  function handoffText(text, mod) {
    if (mod === "translate") {
      setModule("translate");
      $("aws-nllb-src").value = text || "";
      // ASR dan kelgan aniq FLORES src (tg → tgk_Cyrl) — uzn_Latn deb xato yubormaslik
      const srcSel = $("aws-lang-src");
      const nllb =
        state.asr.nllbLang ||
        asrNllbCode(state.asr.detectedLanguage) ||
        asrNllbCode(state.asr.language);
      if (srcSel && nllb) {
        // Select da FLORES kod bo‘lmasa — qo‘shib tanlash
        let opt = Array.from(srcSel.options).find((o) => o.value === nllb);
        if (!opt) {
          opt = document.createElement("option");
          opt.value = nllb;
          opt.textContent = asrLangLabel(state.asr.detectedLanguage || state.asr.language) || nllb;
          srcSel.appendChild(opt);
        }
        srcSel.value = nllb;
      }
      updateCounts();
    } else if (mod === "transcribe") {
      setModule("transcribe");
    }
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderDocqaMessages(items) {
    const box = $("aws-docqa-messages");
    if (!box) return;
    if (!items || !items.length) {
      box.innerHTML =
        '<div class="aws-docqa-bubble bot">Fayl yuklang, so‘ng shu hujjat bo‘yicha savol bering.</div>';
      return;
    }
    box.innerHTML = items
      .map((m) => {
        const role = m.role === "user" ? "user" : "bot";
        return `<div class="aws-docqa-bubble ${role}">${escapeHtml(m.content)}</div>`;
      })
      .join("");
    box.scrollTop = box.scrollHeight;
  }

  function syncDocqaUi() {
    const has = !!state.docqa.id;
    const extracting = state.docqa.status === "extracting";
    const ready = has && !!(state.docqa.text || "").trim();
    const badge = $("aws-docqa-badge");
    const meta = $("aws-docqa-meta");
    if (badge) {
      badge.textContent = has
        ? extracting && !ready
          ? "Matn ajratilmoqda…"
          : state.docqa.filename || `Fayl #${state.docqa.id}`
        : "Fayl yo‘q";
    }
    if (meta) {
      if (!has) {
        meta.textContent = "Hali fayl yuklanmagan. Kuzatuv bazasiga aralashmaydi.";
      } else if (extracting && !ready) {
        meta.textContent = `${state.docqa.filename} saqlandi · matn ajratilmoqda (suhbat shundan keyin ochiladi)`;
      } else {
        meta.textContent =
          `${state.docqa.filename} · ${state.docqa.text.length} belgi` +
          (state.docqa.summary
            ? " · mazmun tayyor"
            : extracting
              ? " · to‘liq matn fonda"
              : " · mazmun fonda yoziladi");
      }
    }
    if ($("aws-docqa-summary")) $("aws-docqa-summary").value = state.docqa.summary || "";
    enableRun("aws-docqa-summarize", ready);
    const del = $("aws-docqa-delete");
    if (del) del.disabled = !has;
    const ask = $("aws-docqa-ask");
    const input = $("aws-docqa-input");
    if (ask) ask.disabled = !ready;
    if (input) {
      input.disabled = !ready;
      if (ready) {
        input.placeholder = "Savolingiz…";
      } else if (extracting) {
        input.placeholder = "Matn chiqguncha kuting…";
      } else {
        input.placeholder = "Savolingiz…";
      }
    }
    markFileReady("aws-docqa-drop", has);
  }

  function stopDocqaPoll() {
    if (state.docqa.poll) {
      clearTimeout(state.docqa.poll);
      state.docqa.poll = null;
    }
  }

  function scheduleDocqaPoll(id) {
    stopDocqaPoll();
    let summaryTries = 0;
    const tick = async () => {
      if (state.docqa.id !== id) return;
      try {
        await loadDocqaDetail(id, { silent: true });
        const extracting = state.docqa.status === "extracting";
        const hasText = !!(state.docqa.text || "").trim();
        // Faqat matn hali chiqmaganda GPU navbati xabarini ko‘rsatamiz.
        // Aks holda boshqa fayl xulosasi «yuklanmayapti»dek ko‘rinardi.
        if (extracting && !hasText) {
          const pr = await fetch("/api/studio/job-progress");
          if (pr.ok) {
            const data = await pr.json();
            if (data && data.busy && data.detail) {
              const meta = $("aws-docqa-meta");
              if (meta) meta.textContent = data.detail;
            }
          }
        }
      } catch (_) {
        /* ignore */
      }
      if (state.docqa.id !== id) return;
      const extracting = state.docqa.status === "extracting";
      const hasText = !!(state.docqa.text || "").trim();
      const hasSummary = !!(state.docqa.summary || "").trim();
      if (extracting && !hasText) {
        state.docqa.poll = setTimeout(tick, 700);
        return;
      }
      // Xulosa ixtiyoriy — suhbat matn bilan ochiladi; biroz kutib to‘xtaymiz.
      if (hasText && !hasSummary && state.docqa.status !== "error" && summaryTries < 8) {
        summaryTries += 1;
        state.docqa.poll = setTimeout(tick, 2000);
      }
    };
    state.docqa.poll = setTimeout(tick, 700);
  }

  async function loadDocqaDetail(id, opts) {
    const silent = !!(opts && opts.silent);
    const res = await fetch(`/api/studio/docs/${id}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const data = await res.json();
    state.docqa.id = data.id;
    state.docqa.filename = data.filename || "";
    state.docqa.text = data.text_content || "";
    state.docqa.summary = data.summary || "";
    state.docqa.status = data.status || "";
    syncDocqaUi();
    if (silent) return;
    const msgs = await fetch(`/api/studio/docs/${id}/messages`);
    if (msgs.ok) {
      const md = await msgs.json();
      renderDocqaMessages(md.items || []);
    } else {
      renderDocqaMessages([]);
    }
  }

  async function uploadDocqaFile(file) {
    if (!file) return;
    stopDocqaPoll();
    const hintBar = $("aws-docqa-progress");
    if (hintBar) hintBar.hidden = false;
    setBusyDetail("aws-docqa-busy", "Fayl bazaga yozilmoqda…");
    const panel = $("aws-panel-docqa");
    if (panel) panel.classList.add("is-busy");
    const poll = startJobProgressPoll("aws-docqa-busy");
    try {
      const fd = new FormData();
      fd.append("file", file, file.name || "file.bin");
      const res = await fetch("/api/studio/docs/upload", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const meta = await res.json();
      await loadDocqaDetail(meta.id);
      const extracting = meta.status === "extracting" || meta.needs_extract;
      const ready = !!(state.docqa.text || "").trim();
      if ($("aws-docqa-hint")) {
        /* optional */
      }
      if (extracting && !ready) {
        renderDocqaMessages([
          {
            role: "bot",
            content: "Fayl saqlandi. Matn ajratilgach savol berishingiz mumkin — xulosa fonda yoziladi.",
          },
        ]);
      } else {
        renderDocqaMessages([
          {
            role: "bot",
            content: "Fayl tayyor. Savol berishingiz mumkin — qisqa mazmun fonda yoziladi.",
          },
        ]);
      }
      scheduleDocqaPoll(meta.id);
    } catch (err) {
      alert(err.message || "Yuklanmadi");
    } finally {
      if (poll) window.clearInterval(poll);
      if (panel) panel.classList.remove("is-busy");
      if (hintBar) hintBar.hidden = true;
      setBusyDetail("aws-docqa-busy", "Jarayon ketmoqda…");
      syncDocqaUi();
    }
  }

  async function runDocqaSummarize() {
    if (!state.docqa.id) return;
    setBusy("aws-panel-docqa", "aws-docqa-progress", $("aws-docqa-summarize"), true);
    setBusyDetail("aws-docqa-busy", "Xulosa modeli tayyorlanmoqda…");
    const poll = startJobProgressPoll("aws-docqa-busy");
    try {
      const res = await fetch(`/api/studio/docs/${state.docqa.id}/summarize`, { method: "POST" });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      state.docqa.summary = data.summary || "";
      syncDocqaUi();
    } catch (err) {
      alert(err.message || "Mazmun yaratilmadi");
    } finally {
      if (poll) window.clearInterval(poll);
      setBusy("aws-panel-docqa", "aws-docqa-progress", $("aws-docqa-summarize"), false);
      setBusyDetail("aws-docqa-busy", "Jarayon ketmoqda…");
      syncDocqaUi();
    }
  }

  async function deleteDocqa() {
    if (!state.docqa.id) return;
    if (!confirm("Faylni studio bazasidan o‘chirasizmi?")) return;
    stopDocqaPoll();
    try {
      await fetch(`/api/studio/docs/${state.docqa.id}`, { method: "DELETE" });
    } catch (_) {
      /* ignore */
    }
    state.docqa = { id: null, filename: "", text: "", summary: "", status: "", poll: null };
    renderDocqaMessages([]);
    syncDocqaUi();
  }

  async function askDocqa(ev) {
    if (ev) ev.preventDefault();
    if (!state.docqa.id) return;
    const input = $("aws-docqa-input");
    const q = (input && input.value || "").trim();
    if (!q) return;
    if (input) input.value = "";
    const box = $("aws-docqa-messages");
    if (box) {
      box.insertAdjacentHTML(
        "beforeend",
        `<div class="aws-docqa-bubble user">${escapeHtml(q)}</div>`
      );
      box.scrollTop = box.scrollHeight;
    }
    setBusy("aws-panel-docqa", "aws-docqa-progress", $("aws-docqa-ask"), true);
    setBusyDetail("aws-docqa-busy", "Javob modeli tayyorlanmoqda…");
    const poll = startJobProgressPoll("aws-docqa-busy");
    try {
      const res = await fetch(`/api/studio/docs/${state.docqa.id}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: q }),
      });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      if (box) {
        box.insertAdjacentHTML(
          "beforeend",
          `<div class="aws-docqa-bubble bot">${escapeHtml(data.reply || "")}</div>`
        );
        box.scrollTop = box.scrollHeight;
      }
    } catch (err) {
      if (box) {
        box.insertAdjacentHTML(
          "beforeend",
          `<div class="aws-docqa-bubble bot">${escapeHtml(err.message || "Xato")}</div>`
        );
      }
    } finally {
      if (poll) window.clearInterval(poll);
      setBusy("aws-panel-docqa", "aws-docqa-progress", $("aws-docqa-ask"), false);
      setBusyDetail("aws-docqa-busy", "Jarayon ketmoqda…");
      syncDocqaUi();
    }
  }

  function liveLangLabel(code) {
    const sel = $("aws-live-lang");
    if (!sel) return code || "auto";
    const opt = Array.from(sel.options).find((o) => o.value === code);
    return opt ? opt.textContent : code;
  }

  function renderLiveMessages() {
    const box = $("aws-live-messages");
    if (!box) return;
    const items = state.live.items;
    if (!items.length) {
      box.innerHTML =
        '<div class="aws-live-empty" id="aws-live-empty">Hali yozuv yo‘q. Tilni tanlang, mikrofonni bosing va gapiring.</div>';
    } else {
      box.innerHTML = items
        .map(
          (it, idx) =>
            `<div class="aws-live-item" data-live-idx="${idx}">` +
            `<span class="aws-live-item-meta">#${idx + 1} · ${escapeHtml(it.langLabel || it.lang || "")}</span>` +
            `${escapeHtml(it.text)}` +
            `</div>`
        )
        .join("");
      box.scrollTop = box.scrollHeight;
    }
    const has = items.length > 0;
    const clearBtn = $("aws-live-clear");
    const copyBtn = $("aws-live-copy");
    if (clearBtn) clearBtn.disabled = !has || state.live.recording || state.live.busy;
    if (copyBtn) copyBtn.disabled = !has;
  }

  function setLiveRecordingUi(on) {
    const btn = $("aws-live-mic");
    const label = $("aws-live-mic-label");
    if (btn) {
      btn.classList.toggle("is-recording", !!on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    }
    if (label) label.textContent = on ? "To‘xtatish va tarjima" : "Mikrofonni yoqish";
    const status = $("aws-live-status");
    if (status && on) status.textContent = "Eshitilmoqda… gapiring";
  }

  function stopLiveStream() {
    if (state.live.stream) {
      state.live.stream.getTracks().forEach((t) => t.stop());
      state.live.stream = null;
    }
  }

  async function transcribeLiveBlob(blob) {
    if (!blob || blob.size < 64) {
      if ($("aws-live-status")) $("aws-live-status").textContent = "Juda qisqa yozuv";
      return;
    }
    state.live.busy = true;
    setBusy("aws-panel-live", "aws-live-progress", $("aws-live-mic"), true);
    if ($("aws-live-status")) $("aws-live-status").textContent = "Tilga tarjima qilinmoqda…";
    const poll = startJobProgressPoll("aws-live-busy", {
      apply: (data) => {
        if ($("aws-live-status") && data.detail) {
          $("aws-live-status").textContent = data.detail;
        }
      },
    });
    try {
      const lang = ($("aws-live-lang") && $("aws-live-lang").value) || state.live.language || "auto";
      state.live.language = lang;
      const fd = new FormData();
      const ext = (blob.type || "").includes("ogg") ? "ogg" : "webm";
      fd.append("file", blob, `live-${Date.now()}.${ext}`);
      fd.append("language", lang);
      const res = await fetch("/api/studio/transcribe", { method: "POST", body: fd });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          detail = (await res.json()).detail || detail;
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      const text = (data.text || "").trim();
      if (!text) {
        if ($("aws-live-status")) $("aws-live-status").textContent = "Nutq aniqlanmadi";
        return;
      }
      state.live.items.push({
        text,
        lang,
        langLabel: liveLangLabel(lang),
        at: Date.now(),
      });
      renderLiveMessages();
      if ($("aws-live-status")) $("aws-live-status").textContent = "Qo‘shildi";
    } catch (err) {
      if ($("aws-live-status")) $("aws-live-status").textContent = err.message || "Xato";
      alert(err.message || "Transkripsiya qilinmadi");
    } finally {
      if (poll) window.clearInterval(poll);
      state.live.busy = false;
      setBusy("aws-panel-live", "aws-live-progress", $("aws-live-mic"), false);
      if ($("aws-live-mic")) $("aws-live-mic").disabled = false;
      renderLiveMessages();
    }
  }

  async function toggleLiveMic() {
    if (state.live.busy) return;
    if (state.live.recording && state.live.mediaRecorder) {
      state.live.mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.live.stream = stream;
      const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : "";
      const rec = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      state.live.chunks = [];
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size) state.live.chunks.push(e.data);
      };
      rec.onstop = async () => {
        state.live.recording = false;
        setLiveRecordingUi(false);
        stopLiveStream();
        const type = rec.mimeType || "audio/webm";
        const blob = new Blob(state.live.chunks, { type });
        state.live.chunks = [];
        state.live.mediaRecorder = null;
        await transcribeLiveBlob(blob);
      };
      state.live.mediaRecorder = rec;
      state.live.recording = true;
      rec.start();
      setLiveRecordingUi(true);
    } catch (err) {
      stopLiveStream();
      state.live.recording = false;
      setLiveRecordingUi(false);
      alert(err.message || "Mikrofon ochilmadi");
    }
  }

  function clearLiveItems() {
    if (state.live.recording || state.live.busy) return;
    if (!state.live.items.length) return;
    if (!confirm("Barcha yozuvlarni o‘chirasizmi?")) return;
    state.live.items = [];
    renderLiveMessages();
    if ($("aws-live-status")) $("aws-live-status").textContent = "Tozalandi";
  }

  async function copyLiveItems() {
    const text = state.live.items.map((it) => it.text).join("\n\n");
    if (!text.trim()) return;
    try {
      await navigator.clipboard.writeText(text);
      if ($("aws-live-status")) $("aws-live-status").textContent = "Nusxa olindi";
    } catch (_) {
      alert("Nusxa olinmadi");
    }
  }

  function bindAll() {
    document.querySelectorAll("[data-aws-mod]").forEach((btn) => {
      btn.addEventListener("click", () => setModule(btn.getAttribute("data-aws-mod")));
    });
    const railHome = $("aws-rail-home");
    if (railHome) {
      const goHome = () => setModule("home");
      railHome.addEventListener("click", goHome);
      railHome.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          goHome();
        }
      });
    }

    bindDropzone($("aws-denoise-drop"), $("aws-denoise-file"), loadDenoiseFile);
    $("aws-denoise-pick") && $("aws-denoise-pick").addEventListener("click", () => $("aws-denoise-file").click());
    $("aws-denoise-mic") && $("aws-denoise-mic").addEventListener("click", toggleMic);
    $("aws-play-orig") && $("aws-play-orig").addEventListener("click", () => toggleTrack("orig"));
    $("aws-play-clean") && $("aws-play-clean").addEventListener("click", () => toggleTrack("clean"));
    $("aws-play-vad") && $("aws-play-vad").addEventListener("click", () => toggleTrack("vad"));
    ["aws-audio-orig", "aws-audio-clean", "aws-audio-vad"].forEach((id) => {
      const a = $(id);
      if (!a) return;
      a.addEventListener("play", () => {
        pauseDenoiseExcept(id);
        redrawWaves();
      });
      a.addEventListener("timeupdate", redrawWaves);
      a.addEventListener("pause", syncDenoiseBlocks);
      a.addEventListener("ended", syncDenoiseBlocks);
    });
    $("aws-denoise-run") && $("aws-denoise-run").addEventListener("click", runDenoise);
    $("aws-send-transcribe") &&
      $("aws-send-transcribe").addEventListener("click", () => {
        const f = state.denoise.file;
        // VAD (sukutsiz) — Whisper uchun eng yaxshi; bo‘lmasa denoise
        const bestUrl = state.denoise.urlVad || state.denoise.urlClean;
        // Nomda 03_vad / 02_denoised — backend ikkinchi denoise/VAD qilmasin
        const bestName = state.denoise.urlVad ? "03_vad.wav" : "02_denoised.wav";
        if (bestUrl) {
          fetch(bestUrl)
            .then((r) => r.blob())
            .then((blob) => {
              const stageFile = new File([blob], bestName, { type: "audio/wav" });
              loadAsrFile(stageFile, { skipPreprocessing: true });
              setModule("transcribe");
            })
            .catch(() => {
              if (f) loadAsrFile(f);
              setModule("transcribe");
            });
          return;
        }
        if (f) loadAsrFile(f);
        setModule("transcribe");
      });

    bindDropzone($("aws-asr-drop"), $("aws-asr-file"), loadAsrFile);
    $("aws-asr-pick") && $("aws-asr-pick").addEventListener("click", () => $("aws-asr-file").click());
    $("aws-asr-run") && $("aws-asr-run").addEventListener("click", runAsr);
    $("aws-asr-copy") && $("aws-asr-copy").addEventListener("click", copyTranscript);
    $("aws-asr-lang-btn") &&
      $("aws-asr-lang-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        const open = !$("aws-asr-lang-dd")?.classList.contains("is-open");
        setAsrLangMenuOpen(open);
      });
    $("aws-asr-lang-menu") &&
      $("aws-asr-lang-menu").addEventListener("click", (e) => {
        const opt = e.target.closest("[data-lang]");
        if (!opt) return;
        e.stopPropagation();
        state.asr.language = opt.getAttribute("data-lang") || "auto";
        syncAsrLangUI();
        setAsrLangMenuOpen(false);
      });
    document.addEventListener("click", (e) => {
      const dd = $("aws-asr-lang-dd");
      if (!dd || !dd.classList.contains("is-open")) return;
      if (dd.contains(e.target)) return;
      setAsrLangMenuOpen(false);
    });
    $("aws-asr-audio") &&
      $("aws-asr-audio").addEventListener("timeupdate", () => highlightTranscript($("aws-asr-audio").currentTime));
    $("aws-transcript") &&
      $("aws-transcript").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-aws-seek]");
        if (!btn) return;
        const audio = $("aws-asr-audio");
        audio.currentTime = Number(btn.getAttribute("data-aws-seek") || 0);
        audio.play().catch(() => {});
      });
    document.querySelectorAll("[data-aws-export]").forEach((btn) => {
      btn.addEventListener("click", () => exportTranscript(btn.getAttribute("data-aws-export")));
    });
    $("aws-send-translate") &&
      $("aws-send-translate").addEventListener("click", () => {
        const text = state.asr.segments.map((s) => s.text).join("\n\n");
        handoffText(text, "translate");
      });

    bindDropzone($("aws-ocr-drop"), $("aws-ocr-file"), loadOcrFile);
    $("aws-ocr-pick") && $("aws-ocr-pick").addEventListener("click", () => $("aws-ocr-file").click());
    $("aws-ocr-run") && $("aws-ocr-run").addEventListener("click", runOcr);
    $("aws-ocr-prev") &&
      $("aws-ocr-prev").addEventListener("click", () => {
        if (!state.ocr.pages.length) return;
        state.ocr.index = (state.ocr.index - 1 + state.ocr.pages.length) % state.ocr.pages.length;
        updateOcrPager();
      });
    $("aws-ocr-next") &&
      $("aws-ocr-next").addEventListener("click", () => {
        if (!state.ocr.pages.length) return;
        state.ocr.index = (state.ocr.index + 1) % state.ocr.pages.length;
        updateOcrPager();
      });
    $("aws-ocr-copy") &&
      $("aws-ocr-copy").addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText($("aws-ocr-text").value || "");
        } catch (_) {
          alert("Nusxa olinmadi");
        }
      });
    $("aws-ocr-to-translate") &&
      $("aws-ocr-to-translate").addEventListener("click", () => {
        handoffText($("aws-ocr-text").value || "", "translate");
      });

    bindDropzone($("aws-docqa-drop"), $("aws-docqa-file"), uploadDocqaFile);
    $("aws-docqa-pick") && $("aws-docqa-pick").addEventListener("click", () => $("aws-docqa-file").click());
    $("aws-docqa-summarize") && $("aws-docqa-summarize").addEventListener("click", runDocqaSummarize);
    $("aws-docqa-delete") && $("aws-docqa-delete").addEventListener("click", deleteDocqa);
    $("aws-docqa-form") && $("aws-docqa-form").addEventListener("submit", askDocqa);

    if ($("aws-live-lang")) {
      $("aws-live-lang").value = state.live.language || "uz";
      $("aws-live-lang").addEventListener("change", (e) => {
        state.live.language = e.target.value || "auto";
      });
    }
    $("aws-live-mic") && $("aws-live-mic").addEventListener("click", toggleLiveMic);
    $("aws-live-clear") && $("aws-live-clear").addEventListener("click", clearLiveItems);
    $("aws-live-copy") && $("aws-live-copy").addEventListener("click", copyLiveItems);

    fillLangSelect($("aws-lang-src"), "", "auto");
    fillLangSelect($("aws-lang-tgt"), "", "uzn_Latn");
    $("aws-lang-swap") &&
      $("aws-lang-swap").addEventListener("click", () => {
        const src = $("aws-lang-src");
        const tgt = $("aws-lang-tgt");
        if (!src || !tgt) return;
        const a = src.value;
        const b = tgt.value;
        /* Maqsad «auto» bo‘lmasin */
        fillLangSelect(src, "", b === "auto" ? "uzn_Latn" : b);
        fillLangSelect(tgt, "", a === "auto" ? "uzn_Latn" : a);
        const srcText = $("aws-nllb-src");
        const tgtText = $("aws-nllb-tgt");
        if (srcText && tgtText) {
          const tmp = srcText.value;
          srcText.value = tgtText.value;
          tgtText.value = tmp;
          updateCounts();
        }
      });
    $("aws-nllb-src") && $("aws-nllb-src").addEventListener("input", updateCounts);
    $("aws-nllb-clear") &&
      $("aws-nllb-clear").addEventListener("click", () => {
        if ($("aws-nllb-src")) $("aws-nllb-src").value = "";
        if ($("aws-nllb-tgt")) $("aws-nllb-tgt").value = "";
        if ($("aws-nllb-status")) $("aws-nllb-status").textContent = "";
        updateCounts();
      });
    $("aws-nllb-copy") &&
      $("aws-nllb-copy").addEventListener("click", async () => {
        const text = ($("aws-nllb-tgt") && $("aws-nllb-tgt").value) || "";
        if (!text.trim()) {
          alert("Nusxa olish uchun tarjima yo‘q");
          return;
        }
        try {
          await navigator.clipboard.writeText(text);
          if ($("aws-nllb-status")) $("aws-nllb-status").textContent = "Nusxa olindi";
        } catch (_) {
          alert("Nusxa olinmadi");
        }
      });
    $("aws-nllb-run") && $("aws-nllb-run").addEventListener("click", runTranslate);
    $("aws-nllb-cancel") &&
      $("aws-nllb-cancel").addEventListener("click", () => {
        if (state.nllb.abort) state.nllb.abort.abort();
      });

    window.addEventListener("resize", () => {
      if (state.mod === "denoise") redrawWaves();
    });
  }

  async function loadStudioLanguages() {
    try {
      const res = await fetch("/api/studio/languages");
      if (!res.ok) return;
      const data = await res.json();
      const list = Array.isArray(data.languages) ? data.languages : [];
      if (!list.length) return;
      NLLB_LANGS.length = 0;
      list.forEach((row) => {
        if (row && row.code && row.label) NLLB_LANGS.push({ code: row.code, label: row.label });
      });
      fillLangSelect($("aws-lang-src"), "", "auto");
      fillLangSelect($("aws-lang-tgt"), "", "uzn_Latn");
    } catch (_) {
      /* offline fallback — lokal NLLB_LANGS */
    }
  }

  function boot() {
    if (!$("aws-shell")) return;
    enableRun("aws-denoise-run", false);
    enableRun("aws-asr-run", false);
    enableRun("aws-ocr-run", false);
    enableRun("aws-docqa-summarize", false);
    fillAsrLangSelect();
    bindAll();
    loadStudioLanguages();
    setModule("home");
    renderTranscript();
    updateCounts();
    syncDocqaUi();
    renderLiveMessages();
    const themeBtn = $("btn-theme");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        window.setTimeout(() => {
          if (state.mod === "denoise") redrawWaves();
        }, 50);
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }

  window.AIWorkspace = { setModule };
})();
