(() => {
  const RISK_LABELS = {
    high: "Yüksek Risk",
    medium: "Orta Risk",
    low: "Güvenli / Düşük",
  };

  const CATEGORY_LABELS = {
    duration: "Süre Çelişkisi",
    amount: "Tutar Çelişkisi",
    jurisdiction: "Yetki / Hukuk Çelişkisi",
    termination: "Fesih Çelişkisi",
    date: "Tarih Çelişkisi",
  };

  const SOURCE_LABELS = {
    rule: "Kural",
    ner: "NER (DL)",
    hybrid: "Hibrit",
  };

  const ENTITY_LABELS = [
    "TARAF",
    "TUTAR",
    "TARIH",
    "SURE",
    "CEZAI_SART",
    "YUKUMLULUK",
    "YETKILI_MAHKEME",
    "RISKLI_IFADE",
  ];

  const QA_SUGGESTIONS = {
    kira: [
      "Aylık kira bedeli ne kadardır?",
      "Depozito tutarı nedir?",
      "Fesih bildirim süresi kaç gündür?",
      "Uyuşmazlıklarda yetkili mahkeme neresidir?",
    ],
    nda: [
      "Gizlilik yükümlülüğü kaç yıl devam eder?",
      "Gizlilik ihlali halinde cezai şart tutarı nedir?",
      "Belgeler kaç gün içinde iade veya imha edilmelidir?",
      "Yetkili mahkeme veya tahkim mercii neresidir?",
    ],
    unknown: [
      "Sözleşme süresi ne kadardır?",
      "Cezai şart tutarı nedir?",
      "Yetkili mahkeme neresidir?",
    ],
  };

  const state = {
    selectedFile: null,
    report: null,
    activeFilter: "all",
    showEntities: true,
    isAsking: false,
  };

  // DOM elemanları
  const healthBadges = document.getElementById("healthBadges");
  const exportActions = document.getElementById("exportActions");
  const uploadSection = document.getElementById("uploadSection");
  const loadingSection = document.getElementById("loadingSection");
  const loadingTitle = document.getElementById("loadingTitle");
  const dashboardSection = document.getElementById("dashboardSection");
  const dropzone = document.getElementById("dropzone");
  const dropzoneTitle = document.getElementById("dropzoneTitle");
  const fileInput = document.getElementById("fileInput");
  const contractTypeSelect = document.getElementById("contractTypeSelect");
  const uploadForm = document.getElementById("uploadForm");
  const btnAnalyze = document.getElementById("btnAnalyze");
  const uploadError = document.getElementById("uploadError");
  const samplesList = document.getElementById("samplesList");

  const warningsBanner = document.getElementById("warningsBanner");
  const docTitle = document.getElementById("docTitle");
  const docMeta = document.getElementById("docMeta");
  const toggleEntities = document.getElementById("toggleEntities");
  const entityLegend = document.getElementById("entityLegend");
  const clausesContainer = document.getElementById("clausesContainer");

  const gaugeProgress = document.getElementById("gaugeProgress");
  const overallScoreValue = document.getElementById("overallScoreValue");
  const overallLevelBadge = document.getElementById("overallLevelBadge");
  const totalTimingBadge = document.getElementById("totalTimingBadge");
  const kpiHigh = document.getElementById("kpiHigh");
  const kpiMedium = document.getElementById("kpiMedium");
  const kpiLow = document.getElementById("kpiLow");
  const timingsDetail = document.getElementById("timingsDetail");

  const badgeContra = document.getElementById("badgeContra");
  const badgeMissing = document.getElementById("badgeMissing");
  const badgeAudit = document.getElementById("badgeAudit");
  const tabContradictions = document.getElementById("tab-contradictions");
  const missingClausesList = document.getElementById("missingClausesList");
  const riskyClausesList = document.getElementById("riskyClausesList");
  const auditSummaryList = document.getElementById("auditSummaryList");

  const qaSuggestions = document.getElementById("qaSuggestions");
  const qaMessages = document.getElementById("qaMessages");
  const qaForm = document.getElementById("qaForm");
  const qaInput = document.getElementById("qaInput");
  const btnAsk = document.getElementById("btnAsk");

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function safeReadJson(res) {
    const raw = await res.text();
    try {
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {
        detail: `Sunucudan beklenmeyen bir yanıt alındı (HTTP ${res.status}).`,
      };
    }
  }

  function showError(msg) {
    uploadError.textContent = msg;
    uploadError.classList.remove("hidden");
  }

  function clearError() {
    uploadError.textContent = "";
    uploadError.classList.add("hidden");
  }

  function setView(mode) {
    uploadSection.classList.toggle("hidden", mode !== "upload");
    loadingSection.classList.toggle("hidden", mode !== "loading");
    dashboardSection.classList.toggle("hidden", mode !== "dashboard");
    exportActions.classList.toggle("hidden", mode !== "dashboard");
  }

  // 1. Sistem sağlık durumu ve demo sözleşmelerini çek
  async function loadHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      const m = data.models || {};
      healthBadges.innerHTML = `
        <span class="status-pill ${m.hybrid_engine_ready ? "ok" : "warn"}">Hibrit Motor: ${m.hybrid_engine_ready ? "Hazır" : "Kapalı"}</span>
        <span class="status-pill ${m.qa_loaded ? "ok" : "warn"}">QA: ${m.qa_loaded ? "Model Yüklü" : "Kural Yedek"}</span>
        <span class="status-pill ${m.ner_loaded ? "ok" : "warn"}">NER: ${m.ner_loaded ? "Model Yüklü" : "Kural Katmanı"}</span>
      `;
    } catch {
      healthBadges.innerHTML = `<span class="status-pill warn">API bağlantısı kurulamadı</span>`;
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/samples");
      const data = await res.json();
      const samples = data.samples || [];
      if (!samples.length) {
        samplesList.innerHTML = `<span class="muted">data/raw klasöründe örnek sözleşme bulunamadı.</span>`;
        return;
      }
      samplesList.innerHTML = samples
        .map(
          (s) => `
          <button class="sample-chip" type="button" data-sample="${escapeHtml(s.filename)}">
            <span>${escapeHtml(s.label)}</span>
            <span class="sample-type-tag">${escapeHtml(s.contract_type)}</span>
          </button>`
        )
        .join("");

      samplesList.querySelectorAll(".sample-chip").forEach((btn) => {
        btn.addEventListener("click", () => analyzeSample(btn.dataset.sample));
      });
    } catch {
      samplesList.innerHTML = `<span class="muted">Örnek sözleşmeler yüklenemedi.</span>`;
    }
  }

  // 2. Dosya yükleme ve analiz
  function selectFile(file) {
    if (!file) return;
    state.selectedFile = file;
    dropzoneTitle.textContent = `Seçilen dosya: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    btnAnalyze.disabled = false;
    clearError();
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      selectFile(e.dataTransfer.files[0]);
    }
  });

  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.selectedFile) return;
    clearError();
    loadingTitle.textContent = `"${state.selectedFile.name}" analiz ediliyor...`;
    setView("loading");

    const formData = new FormData();
    formData.append("file", state.selectedFile);
    if (contractTypeSelect.value) {
      formData.append("contract_type", contractTypeSelect.value);
    }

    try {
      const res = await fetch("/analyze", { method: "POST", body: formData });
      const data = await safeReadJson(res);
      if (!res.ok) {
        throw new Error(data.detail || "Analiz sırasında hata oluştu.");
      }
      renderReport(data);
    } catch (err) {
      setView("upload");
      showError(err.message);
    }
  });

  async function analyzeSample(sampleName) {
    clearError();
    loadingTitle.textContent = `Demo sözleşmesi "${sampleName}" analiz ediliyor...`;
    setView("loading");

    try {
      const res = await fetch(`/samples/${encodeURIComponent(sampleName)}/analyze`, {
        method: "POST",
      });
      const data = await safeReadJson(res);
      if (!res.ok) {
        throw new Error(data.detail || "Demo analizi başarısız oldu.");
      }
      renderReport(data);
    } catch (err) {
      setView("upload");
      showError(err.message);
    }
  }

  // 3. Inline NER vurgulama (XSS güvenli, çakışan span korumalı)
  function renderClauseTextWithEntities(text, entities) {
    if (!state.showEntities || !entities || !entities.length) {
      return escapeHtml(text);
    }
    const sorted = [...entities]
      .filter((e) => typeof e.start === "number" && typeof e.end === "number" && e.end > e.start)
      .sort((a, b) => a.start - b.start || b.end - a.end);

    let htmlOut = "";
    let cursor = 0;
    for (const ent of sorted) {
      if (ent.start < cursor || ent.end > text.length) continue;
      htmlOut += escapeHtml(text.slice(cursor, ent.start));
      const slice = escapeHtml(text.slice(ent.start, ent.end));
      const label = escapeHtml(ent.label);
      const scorePct = Math.round((ent.score || 0) * 100);
      htmlOut += `<span class="ner-span ner-${label}" title="${label} (Güven: %${scorePct})">${slice}<span class="ner-tag">${label}</span></span>`;
      cursor = ent.end;
    }
    htmlOut += escapeHtml(text.slice(cursor));
    return htmlOut;
  }

  function jumpToClause(maddeNo) {
    // Filtre gizliyorsa tümünü aç
    if (state.activeFilter !== "all") {
      state.activeFilter = "all";
      document.querySelectorAll("#riskFilters .filter-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.filter === "all");
      });
      renderClausesList();
    }
    const el = document.getElementById(`clause-${maddeNo}`);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.add("flash-highlight");
    setTimeout(() => el.classList.remove("flash-highlight"), 1600);
  }

  // 4. Raporu tüm panellere bas
  function renderReport(report) {
    state.report = report;
    state.activeFilter = "all";
    document.querySelectorAll("#riskFilters .filter-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.filter === "all");
    });

    // Uyarılar
    if (report.warnings && report.warnings.length) {
      warningsBanner.innerHTML = `<strong>Not / Uyarı:</strong><ul>${report.warnings
        .map((w) => `<li>${escapeHtml(w)}</li>`)
        .join("")}</ul>`;
      warningsBanner.classList.remove("hidden");
    } else {
      warningsBanner.classList.add("hidden");
    }

    // Sol panel üst bilgi
    const doc = report.document || {};
    docTitle.textContent = doc.title || doc.filename || "Sözleşme";
    docMeta.textContent = `Dosya: ${doc.filename || "-"}  •  Tür: ${(doc.contract_type || "unknown").toUpperCase()}  •  ${doc.page_count || 1} sayfa  •  ${doc.clause_count || 0} madde`;

    renderEntityLegend();
    renderClausesList();
    renderSummaryCard(report);
    renderContradictions(report.contradictions || []);
    renderMissingAndRisky(report.missing_clauses || [], report.risky_clauses || []);
    renderAuditSummary(report.audit_summary || {});
    setupQaPanel(doc.contract_type || "unknown");

    // İlk olarak çelişki varsa Çelişkiler, yoksa Eksik & Risk sekmesini aç
    const initialTab = (report.contradictions || []).length > 0 ? "contradictions" : "missing";
    activateTab(initialTab);

    setView("dashboard");
  }

  function renderEntityLegend() {
    entityLegend.classList.toggle("hidden", !state.showEntities);
    entityLegend.innerHTML = ENTITY_LABELS.map(
      (lbl) => `<span class="legend-chip ner-${lbl}">${lbl}</span>`
    ).join("");
  }

  function renderClausesList() {
    if (!state.report) return;
    const clauses = state.report.clauses || [];
    const riskyByMadde = new Map();
    for (const r of state.report.risky_clauses || []) {
      const list = riskyByMadde.get(String(r.madde_no)) || [];
      list.push(r);
      riskyByMadde.set(String(r.madde_no), list);
    }

    const filtered = clauses.filter(
      (c) => state.activeFilter === "all" || c.risk_level === state.activeFilter
    );

    if (!filtered.length) {
      clausesContainer.innerHTML = `<div class="qa-empty">Bu risk filtresine uyan madde bulunamadı.</div>`;
      return;
    }

    clausesContainer.innerHTML = filtered
      .map((cl) => {
        const risks = riskyByMadde.get(String(cl.madde_no)) || [];
        const notesHtml = risks.length
          ? `<div class="clause-risk-notes">
              ${risks
                .map(
                  (r) => `
                <div class="clause-risk-note">
                  <span class="source-badge">${escapeHtml(SOURCE_LABELS[r.source] || r.source)}</span>
                  <strong>${escapeHtml(r.matched_text)}</strong> — ${escapeHtml(r.explanation)}
                </div>`
                )
                .join("")}
            </div>`
          : "";

        return `
          <article id="clause-${escapeHtml(cl.madde_no)}" class="clause-card risk-${escapeHtml(cl.risk_level)}">
            <div class="clause-head">
              <div class="clause-title">MADDE ${escapeHtml(cl.madde_no)}${cl.baslik ? " — " + escapeHtml(cl.baslik) : ""}</div>
              <span class="risk-badge ${escapeHtml(cl.risk_level)}">${escapeHtml(RISK_LABELS[cl.risk_level] || cl.risk_level)} (${cl.risk_score})</span>
            </div>
            <p class="clause-body">${renderClauseTextWithEntities(cl.metin || "", cl.entities || [])}</p>
            ${notesHtml}
          </article>`;
      })
      .join("");
  }

  function renderSummaryCard(report) {
    const score = Math.max(0, Math.min(100, Number(report.overall_risk_score || 0)));
    const level = report.overall_risk_level || "low";
    const circumference = 2 * Math.PI * 50;
    const offset = circumference * (1 - score / 100);
    const strokeColors = { high: "#dc2626", medium: "#d97706", low: "#16a34a" };

    overallScoreValue.textContent = String(score);
    gaugeProgress.style.strokeDashoffset = String(offset);
    gaugeProgress.style.stroke = strokeColors[level] || "#16a34a";

    overallLevelBadge.textContent = RISK_LABELS[level] || level;
    overallLevelBadge.className = `risk-badge ${level}`;

    const rs = report.risk_summary || {};
    kpiHigh.textContent = String(rs.high_count || 0);
    kpiMedium.textContent = String(rs.medium_count || 0);
    kpiLow.textContent = String(rs.low_count || 0);

    const t = report.timings_ms || {};
    totalTimingBadge.textContent = `${t.total || 0} ms`;
    timingsDetail.textContent = `Ayrıştırma: ${t.parse || 0}ms • NER: ${t.ner || 0}ms • QA Denetim: ${t.qa_audit || 0}ms • Hibrit Motor: ${t.hybrid_engine || 0}ms`;
  }

  function renderContradictions(contradictions) {
    badgeContra.textContent = String(contradictions.length);
    if (!contradictions.length) {
      tabContradictions.innerHTML = `<div class="empty-state">Maddeler arasında mantıksal çelişki tespit edilmedi.</div>`;
      return;
    }

    tabContradictions.innerHTML = contradictions
      .map(
        (c) => `
        <div class="contra-card severity-${escapeHtml(c.severity)}">
          <div class="contra-head">
            <span class="risk-badge ${escapeHtml(c.severity)}">${escapeHtml(CATEGORY_LABELS[c.category] || c.category)}</span>
            <span class="muted">Madde ${escapeHtml(c.clause_a.madde_no)} ↔ Madde ${escapeHtml(c.clause_b.madde_no)}</span>
          </div>
          <div class="contra-compare">
            <div class="contra-side" data-jump="${escapeHtml(c.clause_a.madde_no)}">
              <div class="contra-side-title">Madde ${escapeHtml(c.clause_a.madde_no)}${c.clause_a.baslik ? " — " + escapeHtml(c.clause_a.baslik) : ""} ↗</div>
              <p class="contra-side-text">${escapeHtml(c.clause_a.excerpt)}</p>
            </div>
            <div class="contra-side" data-jump="${escapeHtml(c.clause_b.madde_no)}">
              <div class="contra-side-title">Madde ${escapeHtml(c.clause_b.madde_no)}${c.clause_b.baslik ? " — " + escapeHtml(c.clause_b.baslik) : ""} ↗</div>
              <p class="contra-side-text">${escapeHtml(c.clause_b.excerpt)}</p>
            </div>
          </div>
          <p class="contra-explain"><strong>Tespit:</strong> ${escapeHtml(c.explanation)}</p>
        </div>`
      )
      .join("");

    tabContradictions.querySelectorAll("[data-jump]").forEach((el) => {
      el.addEventListener("click", () => jumpToClause(el.dataset.jump));
    });
  }

  function renderMissingAndRisky(missingClauses, riskyClauses) {
    badgeMissing.textContent = String(missingClauses.length + riskyClauses.length);

    if (!missingClauses.length) {
      missingClausesList.innerHTML = `<div class="empty-state">Eksik zorunlu madde tespit edilmedi.</div>`;
    } else {
      missingClausesList.innerHTML = missingClauses
        .map(
          (m) => `
          <div class="info-card">
            <div class="info-card-head">
              <strong>${escapeHtml(m.title)}</strong>
              <span class="risk-badge ${escapeHtml(m.severity)}">${escapeHtml(RISK_LABELS[m.severity] || m.severity)}</span>
            </div>
            <p>${escapeHtml(m.reason)}</p>
            <div class="recommendation-box"><strong>Öneri:</strong> ${escapeHtml(m.recommendation)}</div>
          </div>`
        )
        .join("");
    }

    if (!riskyClauses.length) {
      riskyClausesList.innerHTML = `<div class="empty-state">Riskli ifade tespit edilmedi.</div>`;
    } else {
      riskyClausesList.innerHTML = riskyClauses
        .map(
          (r) => `
          <div class="info-card">
            <div class="info-card-head">
              <div>
                <button class="jump-link" type="button" data-jump="${escapeHtml(r.madde_no)}">Madde ${escapeHtml(r.madde_no)} ↗</button>
                <span class="source-badge">${escapeHtml(SOURCE_LABELS[r.source] || r.source)}</span>
              </div>
              <span class="risk-badge ${escapeHtml(r.risk_level)}">${r.risk_score}/100</span>
            </div>
            <p><strong>İfade:</strong> "${escapeHtml(r.matched_text)}"</p>
            <p>${escapeHtml(r.explanation)}</p>
          </div>`
        )
        .join("");

      riskyClausesList.querySelectorAll("[data-jump]").forEach((btn) => {
        btn.addEventListener("click", () => jumpToClause(btn.dataset.jump));
      });
    }
  }

  function renderAuditSummary(auditSummary) {
    const items = auditSummary.items || [];
    const answered = items.filter((i) => i.is_found).length;
    badgeAudit.textContent = `${answered}/${items.length}`;

    if (!items.length) {
      auditSummaryList.innerHTML = `<div class="qa-empty">Bu sözleşme türü için standart denetim sorusu çalıştırılmadı.</div>`;
      return;
    }

    auditSummaryList.innerHTML = items
      .map(
        (item) => `
        <div class="audit-item">
          <div class="audit-q">${escapeHtml(item.question)}</div>
          <div class="audit-a-row">
            <span class="audit-a ${item.is_found ? "" : "not-found"}">
              ${item.is_found ? escapeHtml(item.answer) : "Sözleşmede bulunamadı"}
            </span>
            ${
              item.is_found && item.madde_no
                ? `<button class="jump-link" type="button" data-jump="${escapeHtml(item.madde_no)}">Madde ${escapeHtml(item.madde_no)} (%${Math.round((item.score || 0) * 100)}) ↗</button>`
                : ""
            }
          </div>
        </div>`
      )
      .join("");

    auditSummaryList.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => jumpToClause(btn.dataset.jump));
    });
  }

  // 5. QA Chat
  function setupQaPanel(contractType) {
    const suggestions = QA_SUGGESTIONS[contractType] || QA_SUGGESTIONS.unknown;
    qaSuggestions.innerHTML = suggestions
      .map((q) => `<button class="qa-chip" type="button">${escapeHtml(q)}</button>`)
      .join("");
    qaSuggestions.querySelectorAll(".qa-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        if (state.isAsking) return;
        qaInput.value = chip.textContent;
        qaForm.dispatchEvent(new Event("submit"));
      });
    });

    qaMessages.innerHTML = `
      <div class="qa-empty">
        Yüklü sözleşme hakkında aklınızdaki soruyu yazın; QA modeli cevabı ilgili madde ve karakter aralığıyla bulsun.
      </div>`;
  }

  qaForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = qaInput.value.trim();
    if (!question || !state.report || state.isAsking) return;

    const empty = qaMessages.querySelector(".qa-empty");
    if (empty) empty.remove();

    qaMessages.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-msg user">${escapeHtml(question)}</div>`
    );
    qaInput.value = "";
    state.isAsking = true;
    btnAsk.disabled = true;

    const pendingId = `pending-${Date.now()}`;
    qaMessages.insertAdjacentHTML(
      "beforeend",
      `<div id="${pendingId}" class="chat-msg bot"><span class="muted">Yanıt aranıyor...</span></div>`
    );
    qaMessages.scrollTop = qaMessages.scrollHeight;

    try {
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.report.session_id, question }),
      });
      const data = await safeReadJson(res);
      if (!res.ok) throw new Error(data.detail || "Soru yanıtlanamadı.");

      const pendingEl = document.getElementById(pendingId);
      if (data.is_found) {
        const scorePct = Math.round((data.score || 0) * 100);
        const charRangeHtml =
          typeof data.char_start === "number" && typeof data.char_end === "number"
            ? `<span>Karakter: ${data.char_start}–${data.char_end}</span>`
            : "";
        pendingEl.innerHTML = `
          <div><strong>${escapeHtml(data.answer)}</strong></div>
          ${data.context_snippet ? `<div class="chat-snippet">${escapeHtml(data.context_snippet)}</div>` : ""}
          <div class="chat-meta">
            ${
              data.madde_no
                ? `<button class="jump-link" type="button" data-jump="${escapeHtml(data.madde_no)}">Madde ${escapeHtml(data.madde_no)}${data.madde_baslik ? " — " + escapeHtml(data.madde_baslik) : ""} ↗</button>`
                : ""
            }
            ${charRangeHtml}
            <span>Güven: %${scorePct}</span>
            <span>Süre: ${data.latency_ms ?? 0} ms</span>
          </div>`;
        pendingEl.querySelectorAll("[data-jump]").forEach((btn) => {
          btn.addEventListener("click", () => jumpToClause(btn.dataset.jump));
        });
      } else {
        pendingEl.innerHTML = `
          <div>Bu sorunun cevabı sözleşme metninde açıkça bulunamadı.</div>
          <div class="chat-meta"><span>Süre: ${data.latency_ms ?? 0} ms</span></div>`;
      }
    } catch (err) {
      const pendingEl = document.getElementById(pendingId);
      pendingEl.innerHTML = `<span style="color:#dc2626;">Hata: ${escapeHtml(err.message)}</span>`;
    } finally {
      state.isAsking = false;
      btnAsk.disabled = false;
      qaMessages.scrollTop = qaMessages.scrollHeight;
    }
  });

  // 6. Filtreler, sekmeler ve dışa aktarma
  document.querySelectorAll("#riskFilters .filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeFilter = btn.dataset.filter;
      document.querySelectorAll("#riskFilters .filter-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderClausesList();
    });
  });

  toggleEntities.addEventListener("change", () => {
    state.showEntities = toggleEntities.checked;
    renderEntityLegend();
    renderClausesList();
  });

  function activateTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  document.getElementById("btnNewAnalysis").addEventListener("click", () => {
    state.selectedFile = null;
    fileInput.value = "";
    dropzoneTitle.textContent = "Dosyayı buraya sürükleyin veya tıklayarak seçin";
    btnAnalyze.disabled = true;
    clearError();
    setView("upload");
  });

  document.getElementById("btnExportHtml").addEventListener("click", () => {
    if (!state.report) return;
    window.location.href = `/export/${encodeURIComponent(state.report.session_id)}?format=html`;
  });

  document.getElementById("btnExportPdf").addEventListener("click", () => {
    if (!state.report) return;
    window.location.href = `/export/${encodeURIComponent(state.report.session_id)}?format=pdf`;
  });

  // Başlangıç yüklemesi
  loadHealth();
  loadSamples();
})();
