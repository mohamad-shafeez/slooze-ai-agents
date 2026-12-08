"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

if (window.pdfjsLib) {
  window.pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/vendor/pdfjs/pdf.worker.min.js";
}

/* ---------- tabs with sliding pill ---------- */
const tabs = [...document.querySelectorAll(".tabs [role=tab]")];
const pill = $(".pill");
let currentTab = "search";

function movePill() {
  const active = tabs.find((t) => t.getAttribute("aria-selected") === "true");
  if (!active || !pill) return;
  pill.style.width = active.offsetWidth + "px";
  pill.style.transform = `translateX(${active.offsetLeft - 4}px)`;
}
function selectTab(name) {
  currentTab = name;
  tabs.forEach((t) => {
    const on = t.dataset.tab === name;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $("#panel-" + t.dataset.tab).hidden = !on;
  });
  movePill();
  history.replaceState(null, "", "#" + name);
  if (name === "pdf") loadLibrary();
}
tabs.forEach((t) => {
  t.addEventListener("click", () => selectTab(t.dataset.tab));
  t.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const next = tabs[(tabs.indexOf(t) + 1) % tabs.length];
      next.focus(); selectTab(next.dataset.tab);
    }
  });
});
window.addEventListener("resize", movePill);
document.fonts && document.fonts.ready.then(movePill);

/* keyboard shortcuts: / focuses input, Ctrl+Enter submits */
document.addEventListener("keydown", (e) => {
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  if (e.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
    e.preventDefault();
    const target = currentTab === "search" ? $("#search-input") : $("#ask-input");
    if (target && !target.closest("[hidden]")) target.focus();
  }
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    const form = document.activeElement && document.activeElement.closest("form");
    if (form) { e.preventDefault(); form.requestSubmit(); }
  }
});

/* ---------- HTTP + SSE helpers ---------- */
async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch (_) { /* non-JSON */ }
  if (!res.ok) {
    let msg = body && body.detail;
    if (Array.isArray(msg)) msg = "Please check your input and try again.";
    throw new Error(msg || `Request failed (${res.status}).`);
  }
  return body;
}

async function consumeSSE(url, payload, handlers) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Accept": "text/event-stream" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status}).`;
    try { const b = await res.json(); if (b && b.detail) msg = Array.isArray(b.detail) ? "Please check your input." : b.detail; } catch (_) {}
    throw new Error(msg);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let donePayload = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let eventName = "message";
      const dataLines = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) continue;
      let data = null;
      try { data = JSON.parse(dataLines.join("\n")); } catch (_) { continue; }
      if (eventName === "stage" && handlers.onStage) handlers.onStage(data);
      else if (eventName === "delta" && handlers.onDelta) handlers.onDelta(data.text || "");
      else if (eventName === "done") { donePayload = data; if (handlers.onDone) handlers.onDone(data); }
      else if (eventName === "error") {
        const err = new Error(data.detail || "Stream error.");
        err.partial = !!data.partial;
        throw err;
      }
    }
  }
  return donePayload;
}

/* ---------- safe markdown & UI helpers ---------- */
function inline(t) {
  return esc(t).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*([^*\n]+?)\*/g, "<em>$1</em>").replace(/`([^`]+)`/g, "<code>$1</code>");
}
function markdown(src) {
  const out = []; let list = null; let tbl = [];
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const splitRow = (r) => r.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const flushTable = () => {
    if (!tbl.length) return;
    if (tbl.length >= 2 && /^[|\s:-]+$/.test(tbl[1])) {
      const hdr = splitRow(tbl[0]);
      const rows = tbl.slice(2).map(splitRow);
      out.push(`<div class="table-wrap"><table><thead><tr>${hdr.map((h) => `<th>${inline(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
    } else {
      tbl.forEach((r) => out.push(`<p>${inline(r)}</p>`));
    }
    tbl = [];
  };
  for (const raw of String(src || "").split(/\n/)) {
    const line = raw.trim();
    let m;
    if (line.startsWith("|") && line.includes("|", 1)) {
      closeList(); tbl.push(line); continue;
    }
    flushTable();
    if ((m = line.match(/^[-*\u2022]\s+(.*)/))) {
      if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
      out.push(`<li>${inline(m[1])}</li>`);
    } else if ((m = line.match(/^\d+[.)]\s+(.*)/))) {
      if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
      out.push(`<li>${inline(m[1])}</li>`);
    } else if (!line) {
      closeList();
    } else {
      closeList(); out.push(`<p>${inline(line.replace(/^#{1,4}\s+/, ""))}</p>`);
    }
  }
  flushTable();
  closeList();
  return out.join("");
}
const host = (u) => { try { return new URL(u).hostname.replace(/^www\./, ""); } catch (_) { return u; } };
const safeUrl = (u) => (/^https?:\/\//i.test(u) ? u : "#");
const errorBox = (msg) => `<div class="error" role="alert">${esc(msg)}</div>`;

function strengthBadgeHtml(label, reason) {
  if (!label || label === "Not assessed") return `<span class="badge">Not assessed</span>`;
  const cls = label.startsWith("Strong") ? "strong" : label.startsWith("Partial") ? "partial" : "weak";
  return `<span class="badge ${cls}" title="${esc(reason || "Qualitative retrieval indicator, not a calibrated probability.")}">${esc(label)}</span>`;
}

function formatUsage(usage) {
  if (!usage || (!usage.total_tokens && !usage.input_tokens && !usage.output_tokens)) return "Not available";
  const parts = [];
  if (usage.input_tokens != null) parts.push(`${usage.input_tokens} in`);
  if (usage.output_tokens != null) parts.push(`${usage.output_tokens} out`);
  if (usage.total_tokens != null) parts.push(`${usage.total_tokens} total`);
  return parts.join(" / ");
}

function formatProvider(provider, model, fallbackUsed) {
  if (!provider && !model) return "None (threshold stop)";
  const p = provider || "unknown";
  const m = model ? ` (${model})` : "";
  return `${p}${m}${fallbackUsed ? " [fallback]" : ""}`;
}

function downloadMarkdown(filename, content) {
  const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function makeButton(label, cls, onClick) {
  const b = document.createElement("button");
  b.className = `btn small ${cls || ""}`.trim();
  b.type = "button";
  b.textContent = label;
  b.addEventListener("click", onClick);
  return b;
}

function copyButton(getText) {
  const b = makeButton("Copy", "", async () => {
    try { await navigator.clipboard.writeText(getText()); b.textContent = "Copied"; }
    catch (_) { b.textContent = "Copy failed"; }
    setTimeout(() => (b.textContent = "Copy"), 1500);
  });
  return b;
}

function createWorkingBox(label) {
  const el = document.createElement("div");
  el.className = "working";
  el.innerHTML = `
    <div class="working-head">
      <span class="dots"><i></i><i></i><i></i></span>
      <span><span class="lbl">${esc(label)}</span> <span class="secs">0s</span></span>
    </div>
    <ul class="live-stages"></ul>
    <div class="stream-preview" hidden></div>`;
  const t0 = Date.now();
  el.timer = setInterval(() => {
    const s = $(".secs", el);
    if (s) s.textContent = Math.floor((Date.now() - t0) / 1000) + "s";
  }, 500);
  el.addStage = (st) => {
    const li = document.createElement("li");
    const ms = st.ms != null ? ` (${st.ms} ms)` : "";
    li.textContent = `${st.label}: ${st.detail || ""}${ms}`;
    $(".live-stages", el).append(li);
  };
  el.appendDelta = (txt) => {
    const pre = $(".stream-preview", el);
    pre.hidden = false;
    pre.textContent += txt;
  };
  el.stop = () => { clearInterval(el.timer); el.remove(); };
  return el;
}

/* ---------- Answer Verification UI (both challenges) ---------- */
function attachVerifyButton(actionsEl, cardEl, answerId, onCiteClick) {
  if (!answerId) return;
  const btn = makeButton("Check this answer", "", async () => {
    btn.disabled = true;
    btn.textContent = "Checking claims…";
    let panel = $(".verify-panel", cardEl);
    if (panel) panel.remove();
    try {
      const v = await api("/api/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answer_id: answerId }),
      });
      panel = document.createElement("div");
      panel.className = "verify-panel";
      const statusCls = (st) => st === "SUPPORTED" ? "supported" : st === "WEAKLY_SUPPORTED" ? "weakly" : "notfound";
      const statusLabel = (st) => st === "SUPPORTED" ? "Supported" : st === "WEAKLY_SUPPORTED" ? "Weakly Supported" : "Not Found";
      const claimsHtml = (v.claims || []).length
        ? v.claims.map((c) => {
            const cites = (c.source_ids || []).map((sid) =>
              `<button type="button" class="cite verify-cite" data-ref="${esc(sid)}">${esc(sid)}</button>`
            ).join(" ");
            return `
              <div class="claim-item">
                <div class="claim-top">
                  <span class="claim-text">${esc(c.claim)}</span>
                  <span class="badge ${statusCls(c.status)}">${statusLabel(c.status)}</span>
                </div>
                <p class="claim-exp">${esc(c.explanation)} ${cites}</p>
                ${c.evidence_quote ? `<div class="claim-quote">"${esc(c.evidence_quote)}" ${c.quote_verified ? "(matched in stored evidence)" : ""}</div>` : ""}
              </div>`;
          }).join("")
        : `<p class="claim-exp">No verifiable factual claims were extracted.</p>`;

      panel.innerHTML = `
        <div class="verify-head">
          <strong>Claim verification (${esc(v.overall_status.replace("_", " "))})</strong>
          <div class="verify-counts">
            <span class="badge supported">${v.supported_count} Supported</span>
            <span class="badge weakly">${v.weakly_supported_count} Weakly Supported</span>
            <span class="badge notfound">${v.not_found_count} Not Found</span>
          </div>
        </div>
        <p class="verify-note">${esc(v.note)} &bull; Verified via ${esc(formatProvider(v.provider, v.model, v.fallback_used))} in ${v.seconds.toFixed(1)}s.</p>
        <div class="claim-list">${claimsHtml}</div>`;
      cardEl.append(panel);
      if (onCiteClick) {
        panel.querySelectorAll(".verify-cite").forEach((b) =>
          b.addEventListener("click", () => onCiteClick(b.dataset.ref))
        );
      }
      btn.textContent = "Re-check answer";
    } catch (err) {
      cardEl.insertAdjacentHTML("beforeend", errorBox(err.message));
      btn.textContent = "Check this answer";
    } finally {
      btn.disabled = false;
    }
  });
  actionsEl.append(btn);
}

/* ---------- Browser-local search history ---------- */
const HISTORY_KEY = "slooze_search_history_v1";
function saveSearchHistory(q) {
  try {
    const items = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]").filter((x) => x !== q);
    items.unshift(q);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 6)));
    renderSearchHistory();
  } catch (_) {}
}
function renderSearchHistory() {
  const bar = $("#search-history");
  if (!bar) return;
  try {
    const items = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    if (!items.length) { bar.hidden = true; return; }
    bar.hidden = false;
    bar.innerHTML = `<span>Recent:</span>` + items.map((q) =>
      `<button type="button" class="chip hist-chip">${esc(q)}</button>`
    ).join("");
    bar.querySelectorAll(".hist-chip").forEach((b) =>
      b.addEventListener("click", () => { $("#search-input").value = b.textContent; $("#search-input").focus(); })
    );
  } catch (_) { bar.hidden = true; }
}

/* ---------- Challenge A: Web Search ---------- */
const searchForm = $("#search-form"), searchInput = $("#search-input"), searchOut = $("#search-out");

document.querySelectorAll("#examples .chip").forEach((c) =>
  c.addEventListener("click", () => { searchInput.value = c.textContent; searchForm.requestSubmit(); })
);

function retrievalBadge(status) {
  if (status === "retrieved") return `<span class="badge supported">Full page read</span>`;
  if (status === "partial") return `<span class="badge info">Partial page read</span>`;
  if (status === "failed") return `<span class="badge notfound">Fetch failed</span>`;
  return `<span class="badge weakly">Snippet only</span>`;
}

function searchToMarkdown(r) {
  const lines = [
    `# Web Search Answer`,
    ``,
    `**Question:** ${r.query}`,
    `**Provider / Model:** ${formatProvider(r.provider, r.model, r.fallback_used)}`,
    `**Search Provider:** ${r.search_provider}${r.search_fallback_used ? " (fallback)" : ""}`,
    `**Evidence Strength:** ${r.evidence_strength} (${r.evidence_strength_reason})`,
    ``,
    `## Answer`,
    ``,
    r.answer,
    ``,
    `## Sources`,
    ``,
  ];
  for (const s of r.sources) {
    const sid = s.id || `S${s.index}`;
    const pub = s.published_date ? ` | Published: ${s.published_date}` : " | Published: Date unavailable";
    lines.push(`- **[${sid}]** [${s.title}](${s.url}) (${s.source_category}, ${s.retrieval_status}${pub})`);
  }
  return lines.join("\n") + "\n";
}

function renderSearch(r) {
  const cited = r.sources.filter((s) => s.cited), other = r.sources.filter((s) => !s.cited);
  const answerHtml = markdown(r.answer).replace(/\[(?:S)?(\d{1,2})\]/g, (m, n) => {
    const match = r.sources.find((s) => s.index == n || s.id === `S${n}`);
    return match ? `<a class="cite" href="#src-S${n}" data-ref="S${n}" aria-label="Source S${n}">S${n}</a>` : m;
  });

  const srcRow = (s) => {
    const sid = s.id || `S${s.index}`;
    return `
      <div class="src ${s.cited ? "cited" : ""}" id="src-${esc(sid)}">
        <span class="num">${esc(sid)}</span>
        <div>
          <a class="title" href="${esc(safeUrl(s.url))}" target="_blank" rel="noopener noreferrer">${esc(s.title)}</a>
          <div class="src-meta">
            <span>${esc(host(s.url))}</span>
            <span>&bull;</span>
            <span>${esc(s.source_category || "Other domain")}</span>
            ${retrievalBadge(s.retrieval_status)}
            <span>&bull; ${esc(s.freshness || "Date unavailable")}</span>
          </div>
          ${s.snippet ? `<p class="snip">${esc(s.snippet)}</p>` : ""}
        </div>
      </div>`;
  };

  const steps = (r.trace || []).map((t) =>
    `<li><span class="what">${esc(t.label)}</span><span class="took">${t.ms < 1000 ? t.ms + " ms" : (t.ms / 1000).toFixed(1) + " s"}</span>
     <div class="detail">${esc(t.detail)}</div></li>`).join("");

  const wrap = document.createElement("div");
  wrap.className = "result";
  const warnHtml = r.citation_validation && r.citation_validation.warning
    ? `<div class="notice">${esc(r.citation_validation.warning)}</div>` : "";
  const insuffHtml = r.insufficient_evidence
    ? `<div class="notice">Insufficient evidence: the retrieved sources did not fully answer this question.</div>` : "";

  wrap.innerHTML = `
    <article class="answer-card">
      <div class="answer-head">
        <div class="answer-title-group">
          <h2>Answer</h2>
          ${strengthBadgeHtml(r.evidence_strength, r.evidence_strength_reason)}
        </div>
        <div class="answer-actions"></div>
      </div>
      ${insuffHtml}${warnHtml}
      <div class="prose">${answerHtml}</div>
      <div class="meta-strip">
        <span><strong>LLM:</strong> ${esc(formatProvider(r.provider, r.model, r.fallback_used))}</span>
        <span><strong>Search:</strong> ${esc(r.search_provider || "unknown")}${r.search_fallback_used ? " (fallback)" : ""}</span>
        <span><strong>Tokens:</strong> ${esc(formatUsage(r.usage))}</span>
        <span><strong>Latency:</strong> ${r.seconds.toFixed(2)}s</span>
      </div>
      <div class="sources">
        <h3>Sources</h3>
        ${cited.length ? cited.map(srcRow).join("") : '<p class="snip">The answer did not cite a specific source.</p>'}
        ${other.length ? `<p class="sub">Also consulted</p>${other.map(srcRow).join("")}` : ""}
      </div>
      <details class="trace">
        <summary>Execution timeline (${(r.trace || []).length} stages &bull; ${r.seconds.toFixed(1)} s)</summary>
        <ol class="steps">${steps}</ol>
      </details>
      ${(r.follow_up_questions && r.follow_up_questions.length) ? `
        <div class="followups">
          <div class="followups-label">Suggested follow-ups</div>
          <div class="chips">${r.follow_up_questions.map((q) => `<button type="button" class="chip fu-chip">${esc(q)}</button>`).join("")}</div>
        </div>` : ""}
    </article>`;

  const scrollToSource = (ref) => {
    const row = $(`#src-${ref}`, wrap);
    if (row) {
      row.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
      row.classList.add("flash"); setTimeout(() => row.classList.remove("flash"), 900);
    }
  };

  const actions = $(".answer-actions", wrap);
  attachVerifyButton(actions, $(".answer-card", wrap), r.answer_id, scrollToSource);
  actions.append(makeButton("Export MD", "", () => downloadMarkdown("slooze-search-answer.md", searchToMarkdown(r))));
  actions.append(copyButton(() => searchToMarkdown(r)));

  wrap.querySelectorAll(".cite").forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault();
    scrollToSource(a.dataset.ref);
  }));
  wrap.querySelectorAll(".fu-chip").forEach((b) => b.addEventListener("click", () => {
    searchInput.value = b.textContent;
    searchInput.focus();
  }));
  return wrap;
}

searchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = searchInput.value.trim();
  if (query.length < 3) return;
  saveSearchHistory(query);
  const btn = $("button[type=submit]", searchForm); btn.disabled = true;
  searchOut.innerHTML = "";
  const w = createWorkingBox("Searching live web and streaming answer");
  searchOut.append(w);
  try {
    const finalRes = await consumeSSE("/api/search/stream", { query }, {
      onStage: (st) => w.addStage(st),
      onDelta: (txt) => w.appendDelta(txt),
    });
    w.stop();
    if (finalRes) searchOut.append(renderSearch(finalRes));
  } catch (err) {
    const partialText = $(".stream-preview", w)?.textContent || "";
    w.stop();
    if (err.partial && partialText) {
      searchOut.innerHTML = errorBox(`Stream interrupted after partial response: ${err.message}`)
        + `<article class="answer-card"><div class="prose">${markdown(partialText)}</div></article>`;
    } else {
      searchOut.innerHTML = errorBox(err.message);
    }
  } finally {
    btn.disabled = false;
  }
});

/* ---------- Interactive PDF.js Evidence Viewer ---------- */
const shell = $("#app-shell"), viewerPane = $("#pdf-viewer-pane");
let viewerState = { docId: null, filename: "", pdfDoc: null, page: 1, scale: 1.15, highlightText: "" };

function normalizeForMatch(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9\s]/g, " ").replace(/\s+/g, " ").trim();
}

async function renderViewerPage() {
  if (!viewerState.pdfDoc) return;
  const pageNum = Math.max(1, Math.min(viewerState.page, viewerState.pdfDoc.numPages));
  viewerState.page = pageNum;
  $("#viewer-page-info").textContent = `Page ${pageNum} / ${viewerState.pdfDoc.numPages}`;
  $("#viewer-prev").disabled = pageNum <= 1;
  $("#viewer-next").disabled = pageNum >= viewerState.pdfDoc.numPages;

  const page = await viewerState.pdfDoc.getPage(pageNum);
  const viewport = page.getViewport({ scale: viewerState.scale });
  const canvas = $("#pdf-canvas");
  const ctx = canvas.getContext("2d");
  canvas.width = viewport.width;
  canvas.height = viewport.height;

  const stage = $("#pdf-page-stage");
  stage.style.width = `${viewport.width}px`;
  stage.style.height = `${viewport.height}px`;
  await page.render({ canvasContext: ctx, viewport }).promise;

  // Build text layer & attempt reliable normalized passage highlighting
  const textLayer = $("#pdf-text-layer");
  textLayer.innerHTML = "";
  const statusEl = $("#viewer-highlight-status");
  const textContent = await page.getTextContent();

  const targetNorm = normalizeForMatch(viewerState.highlightText);
  const targetTokens = new Set(targetNorm.split(" ").filter((w) => w.length >= 4));
  let matchedSpans = 0;

  for (const item of textContent.items) {
    if (!item.str || !item.str.trim()) continue;
    const tx = window.pdfjsLib.Util.transform(viewport.transform, item.transform);
    const span = document.createElement("span");
    span.textContent = item.str;
    const fontHeight = Math.hypot(tx[2], tx[3]) || 10;
    span.style.left = `${tx[4]}px`;
    span.style.top = `${tx[5] - fontHeight}px`;
    span.style.fontSize = `${fontHeight}px`;
    if (item.width) span.style.width = `${item.width * viewerState.scale}px`;

    if (targetTokens.size >= 3) {
      const itemNorm = normalizeForMatch(item.str);
      const itemWords = itemNorm.split(" ").filter((w) => w.length >= 4);
      const hits = itemWords.filter((w) => targetTokens.has(w)).length;
      if ((itemWords.length >= 2 && hits / itemWords.length >= 0.5) || (itemNorm.length >= 16 && targetNorm.includes(itemNorm))) {
        span.classList.add("hl");
        matchedSpans++;
      }
    }
    textLayer.append(span);
  }

  if (viewerState.highlightText) {
    statusEl.hidden = false;
    if (matchedSpans > 0) {
      statusEl.className = "viewer-status";
      statusEl.textContent = `Highlighted ${matchedSpans} matching text segment(s) on page ${pageNum}.`;
    } else {
      statusEl.className = "viewer-status warn";
      statusEl.textContent = `Opened page ${pageNum}. Exact visual highlighting unavailable for this passage; extracted excerpt shown below.`;
    }
  } else {
    statusEl.hidden = true;
  }
}

async function openPdfViewer(docId, filename, pageNum = 1, passageText = "") {
  if (!window.pdfjsLib) {
    alert("PDF.js failed to load.");
    return;
  }
  shell.classList.add("with-viewer");
  viewerPane.hidden = false;
  $("#viewer-title").textContent = filename || `Document ${docId}`;
  viewerState.highlightText = passageText || "";
  const pBox = $("#viewer-passage-box");
  if (passageText) {
    pBox.hidden = false;
    $("#viewer-passage-text").textContent = passageText;
  } else {
    pBox.hidden = true;
  }

  if (viewerState.docId !== docId || !viewerState.pdfDoc) {
    viewerState.docId = docId;
    viewerState.filename = filename;
    $("#viewer-page-info").textContent = "Loading PDF…";
    try {
      const loadingTask = window.pdfjsLib.getDocument(`/api/pdf/documents/${encodeURIComponent(docId)}/file`);
      viewerState.pdfDoc = await loadingTask.promise;
    } catch (err) {
      $("#viewer-page-info").textContent = "Unable to load PDF";
      $("#viewer-highlight-status").hidden = false;
      $("#viewer-highlight-status").className = "viewer-status warn";
      $("#viewer-highlight-status").textContent = "Could not load stored PDF file (it may have been deleted).";
      return;
    }
  }
  viewerState.page = pageNum || 1;
  await renderViewerPage();
}

$("#viewer-prev").addEventListener("click", () => { viewerState.page -= 1; renderViewerPage(); });
$("#viewer-next").addEventListener("click", () => { viewerState.page += 1; renderViewerPage(); });
$("#viewer-zoom-out").addEventListener("click", () => { viewerState.scale = Math.max(0.6, +(viewerState.scale - 0.15).toFixed(2)); renderViewerPage(); });
$("#viewer-zoom-in").addEventListener("click", () => { viewerState.scale = Math.min(2.2, +(viewerState.scale + 0.15).toFixed(2)); renderViewerPage(); });
$("#viewer-close").addEventListener("click", () => { viewerPane.hidden = true; shell.classList.remove("with-viewer"); });

/* ---------- Challenge B: PDF Assistant & Library ---------- */
const drop = $("#drop"), fileInput = $("#file-input"), docBar = $("#doc"), askForm = $("#ask-form"),
      askInput = $("#ask-input"), pdfOut = $("#pdf-out");
let activeDoc = null;
let libraryDocs = [];
let thread = null;

function resetThread() { pdfOut.innerHTML = ""; thread = document.createElement("div"); thread.className = "thread"; pdfOut.append(thread); }

async function loadSuggestions(docId) {
  const box = $("#pdf-suggestions");
  box.hidden = true;
  box.innerHTML = "";
  try {
    const r = await api(`/api/pdf/documents/${encodeURIComponent(docId)}/suggestions`, { method: "POST" });
    if (r.questions && r.questions.length) {
      box.hidden = false;
      box.innerHTML = r.questions.map((q) => `<button type="button" class="chip sug-chip">${esc(q)}</button>`).join("");
      box.querySelectorAll(".sug-chip").forEach((b) =>
        b.addEventListener("click", () => { askInput.value = b.textContent; askInput.focus(); })
      );
    }
  } catch (_) {}
}

function selectActiveDoc(meta) {
  activeDoc = meta;
  $("#doc-name").textContent = meta.filename;
  $("#doc-meta").textContent =
    `${meta.pages} page${meta.pages === 1 ? "" : "s"} · ${meta.chunk_count} chunks · ${meta.embedding_backend} (${meta.embedding_model || "default"}) · ${meta.vector_backend} index`;
  $("#doc-degraded").hidden = !meta.embedding_degraded;
  docBar.hidden = false;
  askForm.hidden = false;
  resetThread();
  renderLibraryList();
  loadSuggestions(meta.doc_id);
  askInput.focus();
}

function renderLibraryList() {
  const sec = $("#library-section"), list = $("#library-list"), cmpBtn = $("#toggle-compare-btn");
  if (!libraryDocs.length) {
    sec.hidden = true;
    $("#compare-panel").hidden = true;
    return;
  }
  sec.hidden = false;
  cmpBtn.hidden = libraryDocs.length < 2;
  list.innerHTML = libraryDocs.map((d) => `
    <div class="lib-item ${activeDoc && activeDoc.doc_id === d.doc_id ? "active" : ""}" data-id="${esc(d.doc_id)}">
      <div class="lib-info">
        <strong>${esc(d.filename)}</strong>
        <div class="lib-meta">
          <span>ID: ${esc(d.doc_id)}</span>
          <span>&bull; ${d.pages}p / ${d.chunk_count} chunks</span>
          <span>&bull; ${esc(d.embedding_backend)} / ${esc(d.vector_backend)}</span>
          ${d.embedding_degraded ? '<span class="badge weakly">Degraded lexical</span>' : '<span class="badge supported">Semantic</span>'}
        </div>
      </div>
      <div class="lib-btns">
        <button type="button" class="btn small lib-open">Open</button>
        <button type="button" class="btn small lib-view">View PDF</button>
        <button type="button" class="btn small danger lib-del">Delete</button>
      </div>
    </div>`).join("");

  list.querySelectorAll(".lib-item").forEach((row) => {
    const meta = libraryDocs.find((x) => x.doc_id === row.dataset.id);
    $(".lib-open", row).addEventListener("click", () => selectActiveDoc(meta));
    $(".lib-view", row).addEventListener("click", () => openPdfViewer(meta.doc_id, meta.filename, 1, ""));
    $(".lib-del", row).addEventListener("click", async () => {
      if (!confirm(`Delete "${meta.filename}" and its vector index?`)) return;
      try {
        await api(`/api/pdf/documents/${encodeURIComponent(meta.doc_id)}`, { method: "DELETE" });
        if (activeDoc && activeDoc.doc_id === meta.doc_id) {
          activeDoc = null; docBar.hidden = true; askForm.hidden = true; $("#pdf-suggestions").hidden = true; pdfOut.innerHTML = "";
        }
        if (viewerState.docId === meta.doc_id) {
          viewerState.docId = null; viewerState.pdfDoc = null; viewerPane.hidden = true; shell.classList.remove("with-viewer");
        }
        await loadLibrary();
      } catch (err) { pdfOut.innerHTML = errorBox(err.message); }
    });
  });

  // Update compare selects
  const selA = $("#compare-a"), selB = $("#compare-b");
  const opts = libraryDocs.map((d) => `<option value="${esc(d.doc_id)}">${esc(d.filename)} (${esc(d.doc_id)})</option>`).join("");
  selA.innerHTML = opts;
  selB.innerHTML = opts;
  if (libraryDocs.length >= 2) selB.selectedIndex = 1;
}

async function loadLibrary() {
  try {
    const r = await api("/api/pdf/documents");
    libraryDocs = r.documents || [];
    renderLibraryList();
    if (!activeDoc && libraryDocs.length) selectActiveDoc(libraryDocs[0]);
  } catch (_) {}
}

$("#refresh-lib-btn").addEventListener("click", loadLibrary);
$("#open-viewer-btn").addEventListener("click", () => {
  if (activeDoc) openPdfViewer(activeDoc.doc_id, activeDoc.filename, 1, "");
});
$("#toggle-compare-btn").addEventListener("click", () => {
  $("#compare-panel").hidden = !$("#compare-panel").hidden;
});
$("#close-compare-btn").addEventListener("click", () => { $("#compare-panel").hidden = true; });

async function upload(file) {
  if (!file) return;
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
    pdfOut.innerHTML = errorBox("That isn't a PDF. Choose a file ending in .pdf.");
    return;
  }
  drop.classList.add("busy");
  $(".drop-title", drop).textContent = "Reading pages, chunking, and building FAISS index…";
  pdfOut.innerHTML = "";
  const form = new FormData(); form.append("file", file);
  try {
    const r = await api("/api/pdf/upload", { method: "POST", body: form });
    await loadLibrary();
    const meta = libraryDocs.find((d) => d.doc_id === r.doc_id) || {
      doc_id: r.doc_id, filename: r.filename, pages: r.pages, chunk_count: r.chunks,
      embedding_backend: r.embedding_backend, embedding_model: r.embedding_model,
      embedding_degraded: r.embedding_degraded, vector_backend: r.vector_backend,
    };
    selectActiveDoc(meta);
  } catch (err) {
    pdfOut.innerHTML = errorBox(err.message);
  } finally {
    drop.classList.remove("busy");
    $(".drop-title", drop).textContent = "Drop a PDF here or choose a file";
    fileInput.value = "";
  }
}

fileInput.addEventListener("change", () => upload(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });

function pdfAnswerToMarkdown(title, question, r, filename) {
  const lines = [
    `# ${title}: ${filename}`,
    ``,
    ...(question ? [`**Question:** ${question}`] : []),
    `**Provider / Model:** ${formatProvider(r.provider, r.model, r.fallback_used)}`,
    ...(r.retrieval_mode ? [`**Retrieval Mode:** ${r.retrieval_mode} (${r.vector_backend || "faiss"})`] : []),
    ...(r.evidence_strength ? [`**Evidence Strength:** ${r.evidence_strength}`] : []),
    ``,
    r.answer || r.summary,
    ``,
  ];
  if (r.citations && r.citations.length) {
    lines.push("## Passages Retrieved", "");
    for (const c of r.citations) {
      lines.push(`- **[${c.ref_id || `p${c.page}`}]** (Page ${c.page}, score ${c.score}${c.cited ? ", cited" : ""}): ${c.text}`);
    }
  }
  return lines.join("\n") + "\n";
}

function renderPdfCard(title, question, r, docMeta) {
  const card = document.createElement("article");
  card.className = "answer-card result";
  const text = r.answer || r.summary || "";
  const passages = r.citations || [];

  const html = markdown(text)
    .replace(/\[P(\d+)-C(\d+)\]/g, (m, p, c) =>
      `<button type="button" class="pg" data-page="${p}" data-ref="P${p}-C${c}" title="Open page ${p} in PDF viewer">P${p}-C${c}</button>`)
    .replace(/\[p(\d+)\]/g, (m, p) =>
      `<button type="button" class="pg" data-page="${p}" data-ref="p${p}" title="Open page ${p} in PDF viewer">p. ${p}</button>`);

  const warnHtml = r.citation_validation && r.citation_validation.warning
    ? `<div class="notice">${esc(r.citation_validation.warning)}</div>` : "";
  const covHtml = r.chunks_total
    ? `<span><strong>Coverage:</strong> ${r.chunks_covered}/${r.chunks_total} chunks (${r.batches_processed} batch${r.batches_processed === 1 ? "" : "es"}${r.cached ? ", cached" : ""})</span>` : "";

  card.innerHTML = `
    <div class="answer-head">
      <div class="answer-title-group">
        <h2>${esc(title)}</h2>
        ${r.evidence_strength ? strengthBadgeHtml(r.evidence_strength, r.evidence_strength_reason) : ""}
      </div>
      <div class="answer-actions"></div>
    </div>
    ${warnHtml}
    <div class="prose">${html}</div>
    <div class="meta-strip">
      <span><strong>LLM:</strong> ${esc(formatProvider(r.provider, r.model, r.fallback_used))}</span>
      ${r.retrieval_mode ? `<span><strong>Retrieval:</strong> ${esc(r.retrieval_mode)} (${esc(r.vector_backend || "faiss")})</span>` : ""}
      ${covHtml}
      <span><strong>Tokens:</strong> ${esc(formatUsage(r.usage))}</span>
      <span><strong>Latency:</strong> ${(r.seconds || 0).toFixed(2)}s</span>
    </div>`;

  const openCitation = (ref, pageFallback) => {
    const match = passages.find((c) => c.ref_id === ref) || passages.find((c) => String(c.page) === String(pageFallback));
    const pageNum = match ? match.page : Number(pageFallback || (String(ref).match(/(\d+)/) || [])[1] || 1);
    openPdfViewer(docMeta.doc_id, docMeta.filename, pageNum, match ? match.text : "");
  };

  const actions = $(".answer-actions", card);
  attachVerifyButton(actions, card, r.answer_id, (ref) => openCitation(ref, null));
  actions.append(makeButton("Export MD", "", () =>
    downloadMarkdown(`${docMeta.safe_filename || "pdf"}-${title.toLowerCase()}.md`, pdfAnswerToMarkdown(title, question, r, docMeta.filename))
  ));
  actions.append(copyButton(() => pdfAnswerToMarkdown(title, question, r, docMeta.filename)));

  if (passages.length) {
    const box = document.createElement("div");
    box.className = "passages";
    box.innerHTML = `<h3>Retrieved passages</h3>` + passages.map((c) => `
      <details class="passage" data-page="${c.page}" data-ref="${esc(c.ref_id || `p${c.page}`)}">
        <summary>
          <span>${esc(c.ref_id || `Page ${c.page}`)} (Page ${c.page})</span>
          ${c.cited ? '<span class="used">cited</span>' : ""}
          <button type="button" class="btn small open-pg-btn" data-page="${c.page}" data-ref="${esc(c.ref_id || "")}">Open page</button>
        </summary>
        <p>${esc(c.text)}${c.text.length >= 400 ? "…" : ""}</p>
      </details>`).join("");
    card.append(box);
    box.querySelectorAll(".open-pg-btn").forEach((b) => b.addEventListener("click", (e) => {
      e.preventDefault(); e.stopPropagation();
      openCitation(b.dataset.ref, b.dataset.page);
    }));
  }

  if (r.follow_up_questions && r.follow_up_questions.length) {
    const fu = document.createElement("div");
    fu.className = "followups";
    fu.innerHTML = `<div class="followups-label">Suggested follow-ups</div>
      <div class="chips">${r.follow_up_questions.map((q) => `<button type="button" class="chip fu-chip">${esc(q)}</button>`).join("")}</div>`;
    fu.querySelectorAll(".fu-chip").forEach((b) => b.addEventListener("click", () => {
      askInput.value = b.textContent; askInput.focus();
    }));
    card.append(fu);
  }

  card.querySelectorAll(".pg").forEach((b) => b.addEventListener("click", () => {
    openCitation(b.dataset.ref, b.dataset.page);
  }));
  return card;
}

$("#summarize-btn").addEventListener("click", async () => {
  if (!activeDoc) return;
  const w = createWorkingBox("Summarizing complete document");
  thread.append(w);
  const btn = $("#summarize-btn"); btn.disabled = true;
  try {
    const r = await api("/api/pdf/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: activeDoc.doc_id }),
    });
    w.stop();
    const card = renderPdfCard("Summary", null, r, activeDoc);
    thread.append(card);
    card.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (err) {
    w.stop();
    thread.insertAdjacentHTML("beforeend", errorBox(err.message));
  } finally {
    btn.disabled = false;
  }
});

askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = askInput.value.trim();
  if (question.length < 3 || !activeDoc) return;
  askInput.value = "";
  const qEl = document.createElement("div");
  qEl.className = "q"; qEl.textContent = question;
  thread.append(qEl);
  const w = createWorkingBox("Searching document and streaming answer");
  thread.append(w);
  const btn = $("button[type=submit]", askForm); btn.disabled = true;
  try {
    const finalRes = await consumeSSE("/api/pdf/ask/stream", { doc_id: activeDoc.doc_id, question }, {
      onStage: (st) => w.addStage(st),
      onDelta: (txt) => w.appendDelta(txt),
    });
    w.stop();
    if (finalRes) {
      const card = renderPdfCard("Answer", question, finalRes, activeDoc);
      thread.append(card);
      card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  } catch (err) {
    const partialText = $(".stream-preview", w)?.textContent || "";
    w.stop();
    if (err.partial && partialText) {
      thread.insertAdjacentHTML("beforeend", errorBox(`Stream interrupted after partial response: ${err.message}`)
        + `<article class="answer-card"><div class="prose">${markdown(partialText)}</div></article>`);
    } else {
      thread.insertAdjacentHTML("beforeend", errorBox(err.message));
    }
  } finally {
    btn.disabled = false;
  }
});

/* ---------- Two-Document Comparison ---------- */
$("#compare-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const doc_id_a = $("#compare-a").value;
  const doc_id_b = $("#compare-b").value;
  const question = $("#compare-input").value.trim();
  if (!doc_id_a || !doc_id_b || question.length < 3) return;
  if (!thread) resetThread();
  const qEl = document.createElement("div");
  qEl.className = "q"; qEl.textContent = `Compare: ${question}`;
  thread.append(qEl);
  const w = createWorkingBox("Retrieving passages from both PDFs and comparing");
  thread.append(w);
  const btn = $("button[type=submit]", $("#compare-form")); btn.disabled = true;
  try {
    const r = await api("/api/pdf/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id_a, doc_id_b, question }),
    });
    w.stop();
    const card = document.createElement("article");
    card.className = "answer-card result";
    const allPassages = [...(r.citations_a || []), ...(r.citations_b || [])];
    const html = markdown(r.answer).replace(/\[([AB]):P(\d+)-C(\d+)\]/g, (m, side, p, c) =>
      `<button type="button" class="pg" data-side="${side}" data-page="${p}" data-ref="${side}:P${p}-C${c}">${side}:P${p}-C${c}</button>`
    );
    card.innerHTML = `
      <div class="answer-head">
        <div class="answer-title-group">
          <h2>Comparison: ${esc(r.filename_a)} vs ${esc(r.filename_b)}</h2>
          ${strengthBadgeHtml(r.evidence_strength, r.evidence_strength_reason)}
        </div>
        <div class="answer-actions"></div>
      </div>
      <div class="prose">${html}</div>
      <div class="meta-strip">
        <span><strong>LLM:</strong> ${esc(formatProvider(r.provider, r.model, r.fallback_used))}</span>
        <span><strong>Tokens:</strong> ${esc(formatUsage(r.usage))}</span>
        <span><strong>Latency:</strong> ${r.seconds.toFixed(2)}s</span>
      </div>`;

    const openCmpRef = (ref) => {
      const match = allPassages.find((c) => c.ref_id === ref);
      const isA = String(ref).startsWith("A:");
      const targetId = isA ? r.doc_id_a : r.doc_id_b;
      const targetName = isA ? r.filename_a : r.filename_b;
      const pNum = match ? match.page : Number((String(ref).match(/P(\d+)/) || [])[1] || 1);
      openPdfViewer(targetId, targetName, pNum, match ? match.text : "");
    };

    const cmpMd = () => [
      `# PDF Comparison: ${r.filename_a} vs ${r.filename_b}`,
      ``, `**Question:** ${r.question}`,
      `**Provider / Model:** ${formatProvider(r.provider, r.model, r.fallback_used)}`,
      ``, r.answer, ``,
      `## Document A (${r.filename_a})`,
      ...(r.citations_a || []).map((c) => `- **[${c.ref_id}]** (p.${c.page}): ${c.text}`),
      ``, `## Document B (${r.filename_b})`,
      ...(r.citations_b || []).map((c) => `- **[${c.ref_id}]** (p.${c.page}): ${c.text}`),
    ].join("\n") + "\n";

    const actions = $(".answer-actions", card);
    attachVerifyButton(actions, card, r.answer_id, openCmpRef);
    actions.append(makeButton("Export MD", "", () => downloadMarkdown("slooze-pdf-comparison.md", cmpMd())));
    actions.append(copyButton(cmpMd));
    card.querySelectorAll(".pg").forEach((b) => b.addEventListener("click", () => openCmpRef(b.dataset.ref)));
    thread.append(card);
    card.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (err) {
    w.stop();
    thread.insertAdjacentHTML("beforeend", errorBox(err.message));
  } finally {
    btn.disabled = false;
  }
});

/* ---------- health banner & boot ---------- */
fetch("/health").then((r) => r.json()).then((h) => {
  $("#health").textContent = h.llm_providers.length
    ? `Configured: ${h.llm_providers.join(" -> ")} | Search: ${h.search_provider} | Embeddings: ${h.embeddings} | Vector store: ${h.vector_store}`
    : "No language model configured yet. Add GEMINI_API_KEY or GROQ_API_KEY to .env and restart.";
}).catch(() => { $("#health").textContent = "Can't reach the server."; });

renderSearchHistory();
selectTab(location.hash === "#pdf" ? "pdf" : "search");
