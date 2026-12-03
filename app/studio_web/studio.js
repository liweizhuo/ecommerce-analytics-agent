"use strict";
/**
 * Studio frontend. One implementation per action; no demo handlers or function replacement chains.
 * State is owned here, API calls are same-origin, and each async result is tied to its request snapshot.
 * Filters are enhanced explicitly after rendering, avoiding observers that recursively rewrite the DOM.
 */
let meta,
  activeScope,
  activeThread = null,
  chatState = null,
  busy = false;
let currentMode = "assistant",
  activeModule = "经营总览",
  sections = [];
let businessRequestId = 0,
  evidenceRequestId = 0,
  previousRenderedHistory = null;
let floatThread = null,
  floatBusy = false,
  openSelectMenu = null;
const floatRoot = document.getElementById("floatingAssistant");
const studioMotion = { ease: "cubic-bezier(.22,.61,.36,1)" };
const textSizeBase = new WeakMap();
const escapeText = (value) =>
  String(value ?? "—").replace(
    /[&<>"']/g,
    (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]
  );

// Session-local immutable data: scope keys are canonical and page reload invalidates the snapshot.
const dashboardCache = new Map();
let plotlyReady = null;
function loadPlotly() {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (!plotlyReady)
    plotlyReady = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "/assets/plotly.js";
      script.onload = () => resolve(window.Plotly);
      script.onerror = () => {
        script.remove();
        plotlyReady = null;
        reject(Error("图表加载失败，请重新打开专题"));
      };
      document.head.appendChild(script);
    });
  return plotlyReady;
}
function drawChart(id, data, layout, options) {
  const target = document.getElementById(id);
  if (!target) return;
  loadPlotly()
    .then((plotly) => {
      // A later navigation may reuse the same id; never draw an old chart into the new page.
      if (target.isConnected && document.getElementById(id) === target)
        return plotly.newPlot(target, data, layout, options);
    })
    .catch((error) => {
      if (target.isConnected) target.textContent = error.message;
    });
}
function dashboardPayload(module, scope) {
  const key = JSON.stringify([module, scope.start, scope.end, scope.state, scope.category, scope.min_orders]);
  if (dashboardCache.has(key)) {
    const value = dashboardCache.get(key);
    dashboardCache.delete(key);
    dashboardCache.set(key, value);
    return value;
  }
  const pending = api(
    "/api/data?module=" + encodeURIComponent(module) + "&scope=" + encodeURIComponent(JSON.stringify(scope))
  );
  dashboardCache.set(key, pending);
  if (dashboardCache.size > 20) dashboardCache.delete(dashboardCache.keys().next().value);
  pending.catch(() => {
    if (dashboardCache.get(key) === pending) dashboardCache.delete(key);
  });
  return pending;
}

// Data rendering keeps the API's raw values intact; CSV exports use those values, not formatted text.
// A request id survives network retries; reloading never automatically sends a model request.
function readSession(key) {
  try {
    return JSON.parse(sessionStorage.getItem("olist." + key) || "null");
  } catch {
    return null;
  }
}
function saveSession(key, value) {
  try {
    value === null
      ? sessionStorage.removeItem("olist." + key)
      : sessionStorage.setItem("olist." + key, JSON.stringify(value));
  } catch {
    /* Storage can be unavailable in private contexts. */
  }
}
function prepareRequest(slot, question, scope, threadId, context = null) {
  const signature = JSON.stringify({ question, scope, threadId, context });
  const previous = readSession("pending." + slot);
  if (previous?.signature === signature) return previous.payload;
  const payload = { question, scope, thread_id: threadId, request_id: crypto.randomUUID() };
  if (!threadId) payload.new_thread_id = crypto.randomUUID();
  if (context) payload.context = context;
  saveSession("pending." + slot, { signature, payload });
  return payload;
}

async function api(path, data) {
  const response = await fetch(
    path,
    data
      ? {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(data),
        }
      : {}
  );
  const value = await response.json();
  if (!response.ok) throw Error(value.error || "请求失败");
  return value;
}

function formatValue(v, format) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number" && format === "ratio") return (v * 100).toFixed(2) + "%";
  if (typeof v === "number")
    return Number.isInteger(v)
      ? v.toLocaleString()
      : v.toLocaleString(undefined, {
          maximumFractionDigits: 4,
        });
  if (typeof v === "object") return escapeText(JSON.stringify(v));
  return escapeText(v);
}

function table(rows, formats = {}) {
  if (!rows?.length) return '<p class="muted">当前范围没有记录。</p>';
  const keys = Object.keys(rows[0]);
  return (
    '<div style="overflow:auto"><table><thead><tr>' +
    keys.map((k) => "<th>" + escapeText(k) + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .slice(0, 100)
      .map((row) => "<tr>" + keys.map((k) => "<td>" + formatValue(row[k], formats[k]) + "</td>").join("") + "</tr>")
      .join("") +
    "</tbody></table></div>"
  );
}

function markdown(text) {
  const lines = escapeText(text).split("\n");
  let result = "",
    rows = [];
  const inline = (line) =>
    line.replace(/\*\*(.*?)\*\*/g, "<b>$1</b>").replace(/\[T(\d+)\]/g, '<button class="cite">依据 $1 ↗</button>');

  function flush() {
    if (!rows.length) return;
    const cells = rows.map((row) =>
      row
        .trim()
        .replace(/^\||\|$/g, "")
        .split("|")
        .map((x) => x.trim())
    );
    result +=
      '<div style="overflow:auto;margin:16px 0"><table style="font-size:12px;text-align:left"><thead><tr>' +
      cells[0].map((c) => "<th>" + inline(c) + "</th>").join("") +
      "</tr></thead><tbody>" +
      cells
        .slice(1)
        .filter((row) => !row.every((c) => /^:?-+:?$/.test(c)))
        .map((row) => "<tr>" + row.map((c) => "<td>" + inline(c) + "</td>").join("") + "</tr>")
        .join("") +
      "</tbody></table></div>";
    rows = [];
  }
  for (const line of lines) {
    if (line.trim().startsWith("|")) {
      rows.push(line);
      continue;
    }
    flush();
    if (/^---+$/.test(line.trim())) result += '<hr style="border:0;border-top:1px solid #edf0e8;margin:24px 0">';
    else if (/^#+ /.test(line)) result += "<h3>" + inline(line.replace(/^#+\s*/, "")) + "</h3>";
    else result += "<div>" + inline(line) + "</div>";
  }
  flush();
  return result;
}

function motionAllowed() {
  return !matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function playStudioMotion(element, frames, duration = 180) {
  if (!element || !motionAllowed() || !element.animate) return null;
  return element.animate(frames, {
    duration,
    easing: studioMotion.ease,
    fill: "none",
  });
}

function toggleEvidence(show) {
  const panel = document.getElementById("evidence");
  const visible = show === undefined ? panel.classList.contains("hidden") : show;
  panel.classList.toggle("hidden", !visible);
  if (!visible) evidenceRequestId++;
}

function add(text, kind) {
  const element = document.createElement("div");
  element.className = kind;
  element.textContent = text;
  element.style.marginTop = "22px";
  document.getElementById("messages").appendChild(element);
  playStudioMotion(element, [
    { opacity: 0, transform: "translateY(5px)" },
    { opacity: 1, transform: "none" },
  ]);
  element.scrollIntoView({ behavior: motionAllowed() ? "smooth" : "auto", block: "end" });
  return element;
}

function ask(question) {
  document.getElementById("question").value = question;
  document.getElementById("question").focus();
}

function setMode(mode) {
  const changed = currentMode !== mode;
  currentMode = mode;
  const business = mode === "business";
  for (const [id, display] of [
    ["businessTopics", business ? "block" : "none"],
    ["assistantChildren", business ? "none" : "block"],
    ["businessWorkspace", business ? "block" : "none"],
    ["chatWorkspace", business ? "none" : "flex"],
  ])
    document.getElementById(id).style.display = display;
  const title = document.getElementById("title");
  title.textContent = business ? "经营分析" : "分析助手";
  if (business) {
    const topic = document.createElement("span");
    topic.className = "moduleHeaderTopic";
    topic.textContent = " / " + activeModule;
    title.appendChild(topic);
  }
  document.querySelector(".budget").style.visibility = business ? "hidden" : "visible";
  document.getElementById("businessNav").classList.toggle("active", business);
  document.getElementById("assistantNav").classList.toggle("active", !business);
  refreshFloating();
  if (changed)
    playStudioMotion(
      document.getElementById(business ? "businessWorkspace" : "chatWorkspace"),
      [
        { opacity: 0.2, transform: "translateY(6px)" },
        { opacity: 1, transform: "none" },
      ],
      200
    );
}

function switchMode(mode) {
  if (!meta) return;
  setMode(mode);
  if (mode === "business") loadBusiness(activeModule);
  else renderScope();
}

function startAnalysis() {
  if (busy || !meta) return;
  activeThread = null;
  saveSession("lastThread", null);
  saveSession("pending.main", null);
  chatState = null;
  previousRenderedHistory = null;
  setMode("assistant");
  toggleEvidence(false);
  document.getElementById("messages").innerHTML = `
        <div class="welcome"><div class="welcomeIcon">✧</div>
        <div class="eyebrow" style="margin:19px 0 12px">OLIST · ANALYSIS ASSISTANT</div>
        <h1>从一个经营问题开始</h1><p>看清变化，追查线索，让每个结论都有数据依据。</p>
        <div class="suggestions">
        <button onclick="ask('对比2017年Q1和Q2的履约情况')"><span>◷ 履约表现</span>两个季度的配送时效有什么变化？<b>↗</b></button>
        <button onclick="ask('哪些商家的订单最多？')"><span>◈ 商家分析</span>哪些商家表现突出，值得继续分析？<b>↗</b></button>
        <button onclick="ask('查看低评分评论，归纳这些样本的具体诉求')"><span>◎ 客户体验</span>从低评分评论中找出值得排查的线索<b>↗</b></button>
        </div></div>`;
  document.getElementById("question").value = "";
  renderScope();
  refreshThreads().catch((error) => add(error.message, "muted"));
  enlargeTextHalfPixel();
}

async function loadThread(id) {
  if (busy) return;
  try {
    const value = await api("/api/thread/" + encodeURIComponent(id));
    activeThread = id;
    saveSession("lastThread", id);
    chatState = value.state;
    activeScope = { ...chatState.scope };
    setMode("assistant");
    renderHistory();
    renderScope();
    await refreshThreads();
    toggleEvidence(false);
  } catch (error) {
    add(error.message, "muted");
  }
}

function renderHistory() {
  const messages = document.getElementById("messages");
  const fragment = document.createDocumentFragment();
  for (const answer of chatState?.history || []) {
    const user = document.createElement("div");
    user.className = "user";
    user.style.marginTop = "22px";
    user.textContent = answer.question;
    fragment.appendChild(user);
    const article = document.createElement("article");
    article.className = "assistant";
    article.style.marginTop = "25px";
    article.innerHTML = markdown(answer.answer);
    article.querySelectorAll(".cite").forEach((button) => (button.onclick = () => openEvidence(answer)));
    fragment.appendChild(article);
    if (Object.keys(answer.evidence || {}).length) {
      const button = document.createElement("button");
      button.className = "plain";
      button.style.margin = "16px 0 25px";
      button.textContent = "查看数据依据 ↗";
      button.onclick = () => openEvidence(answer);
      fragment.appendChild(button);
    }
  }
  messages.replaceChildren(fragment);
  const signature = activeThread + ":" + (chatState?.history.length || 0);
  if (signature !== previousRenderedHistory) {
    const last = messages.querySelectorAll("article.assistant");
    playStudioMotion(last[last.length - 1], [
      { opacity: 0, transform: "translateY(4px)" },
      { opacity: 1, transform: "none" },
    ]);
    previousRenderedHistory = signature;
  }
  enlargeTextHalfPixel();
  messages.scrollTop = messages.scrollHeight;
}

async function openEvidence(answer) {
  window.lastAnswer = answer;
  const panel = document.getElementById("evidence");
  panel.innerHTML =
    '<div class="evhead">数据依据<button class="plain" onclick="toggleEvidence(false)">✕</button></div>';
  toggleEvidence(true);
  const request = ++evidenceRequestId,
    thread = activeThread;
  try {
    const index = chatState?.history.indexOf(answer) ?? -1;
    if (!thread || index < 0) throw Error("这条回答尚未关联已保存的会话。");
    const views = await api("/api/evidence?thread=" + encodeURIComponent(thread) + "&index=" + index);
    if (request !== evidenceRequestId || thread !== activeThread) return;
    for (const [ref, view] of Object.entries(views)) {
      const card = document.createElement("div");
      card.className = "evcard";
      card.innerHTML =
        '<div class="tiny">依据 ' +
        escapeText(ref.slice(1)) +
        "</div><h3>" +
        escapeText(view.title) +
        '</h3><div class="muted">' +
        escapeText(view.caption) +
        "</div>" +
        table(view.table) +
        (view.more.length ? "<details><summary>更多指标</summary>" + table(view.more) + "</details>" : "") +
        view.comments
          .map(
            (row) =>
              "<p><b>" +
              escapeText(row.ref) +
              " · " +
              escapeText(row.score) +
              " 星</b><br>" +
              escapeText(row.full_text || row.text) +
              "</p>"
          )
          .join("") +
        (view.resources ? "<p>" + escapeText(view.resources) + "</p>" : "") +
        '<p class="evnote">' +
        view.notes.map(escapeText).join("<br>") +
        "</p>";
      panel.appendChild(card);
    }
    const details = document.createElement("details");
    details.innerHTML =
      '<summary class="muted">分析过程与用量</summary><pre>' +
      escapeText(JSON.stringify({ tokens: answer.tokens, cache_hit: answer.cache_hit, trace: answer.trace }, null, 2)) +
      "</pre>";
    panel.appendChild(details);
    enlargeTextHalfPixel();
  } catch (error) {
    if (request === evidenceRequestId) {
      const note = document.createElement("p");
      note.textContent = error.message;
      panel.appendChild(note);
    }
  }
}

function validateDateFields(container) {
  for (const field of container.querySelectorAll(".dateText")) {
    field.dispatchEvent(new Event("change"));
    if (!field.checkValidity()) {
      container.closest("details")?.setAttribute("open", "");
      field.reportValidity();
      return false;
    }
  }
  const dates = container.querySelectorAll('input[type="date"]');
  if (dates.length === 2 && dates[0].value > dates[1].value) {
    const field = dates[1].parentElement.querySelector(".dateText");
    field.setCustomValidity("开始日期不能晚于结束日期。");
    field.reportValidity();
    return false;
  }
  return true;
}

async function submit() {
  if (busy || !meta || !validateDateFields(document.getElementById("scopeControls"))) return;
  const input = document.getElementById("question"),
    question = input.value.trim();
  if (!question) return;
  const submittedScope = { ...activeScope };
  busy = true;
  input.disabled = true;
  document.querySelector(".send").disabled = true;
  if (document.querySelector(".welcome")) document.getElementById("messages").replaceChildren();
  add(question, "user");
  input.value = "";
  const pending = add("正在查询数据与分析…", "run");
  try {
    const result = await api("/api/ask", prepareRequest("main", question, submittedScope, activeThread));
    saveSession("pending.main", null);
    saveSession("lastThread", result.thread_id);
    activeThread = result.thread_id;
    chatState = result.state;
    if (currentMode === "assistant") activeScope = { ...chatState.scope };
    renderHistory();
    renderScope();
    await refreshThreads();
  } catch (error) {
    pending.textContent = error.message;
    if (error.message.includes("上次请求中断")) saveSession("pending.main", null);
  } finally {
    busy = false;
    input.disabled = false;
    document.querySelector(".send").disabled = false;
    refreshUsage();
  }
}

// Filters, applied scope and data requests.
function renderScope() {
  if (!activeScope || !meta) return;
  const scope = document.querySelector(".scope");
  scope.innerHTML =
    "<details><summary>分析范围 · " +
    escapeText(meta.categories[activeScope.category] || activeScope.category) +
    " · " +
    escapeText(activeScope.state) +
    '</summary><div class="assistantScope"><div id="scopeControls"></div></div></details>';
  const controls = document.getElementById("scopeControls");
  for (const key of ["start", "end"]) {
    const input = document.createElement("input");
    input.type = "date";
    input.value = activeScope[key];
    input.min = meta.scope.start;
    input.max = meta.scope.end;
    input.onchange = () => (activeScope[key] = input.value);
    controls.appendChild(input);
  }
  for (const key of ["category", "state"]) {
    const select = document.createElement("select");
    const options =
      key === "category"
        ? Object.entries(meta.categories)
        : meta.states.map((value) => [value, value === "全部" ? "全部地区" : value]);
    for (const [value, label] of options) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.appendChild(option);
    }
    select.value = activeScope[key];
    select.onchange = () => (activeScope[key] = select.value);
    controls.appendChild(select);
  }
  enhanceFilters();
  editableDates();
  enlargeTextHalfPixel();
}

function openTopic(button, title) {
  activeModule = title;
  setMode("business");
  document.querySelectorAll("#businessTopics .nav").forEach((item) => item.classList.remove("active"));
  if (button) button.classList.add("active");
  loadBusiness(title);
}

async function loadBusiness(module) {
  const request = ++businessRequestId;
  activeModule = module;
  setMode("business");
  closeFilterMenu();
  const target = document.getElementById("businessWorkspace");
  target.innerHTML =
    '<div id="businessFilters"></div><div id="businessContent" style="margin-top:22px">正在读取经营数据…</div>';
  const filters = document.getElementById("businessFilters"),
    draft = { ...activeScope };
  for (const key of ["start", "end"]) {
    const input = document.createElement("input");
    input.type = "date";
    input.value = draft[key];
    input.min = meta.scope.start;
    input.max = meta.scope.end;
    input.className = "plain";
    input.onchange = () => (draft[key] = input.value);
    filters.appendChild(input);
  }
  for (const key of ["category", "state"]) {
    const select = document.createElement("select");
    select.className = "plain";
    const options =
      key === "category"
        ? Object.entries(meta.categories)
        : meta.states.map((value) => [value, value === "全部" ? "全部地区" : value]);
    for (const [value, label] of options) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.appendChild(option);
    }
    select.value = draft[key];
    select.onchange = () => (draft[key] = select.value);
    filters.appendChild(select);
  }
  const apply = document.createElement("button");
  apply.className = "plain";
  apply.textContent = "应用筛选";
  apply.onclick = () => {
    if (!validateDateFields(filters)) return;
    activeScope = { ...draft };
    renderScope();
    loadBusiness(module);
  };
  filters.appendChild(apply);
  enhanceFilters();
  editableDates();
  enlargeTextHalfPixel();
  const requestedScope = { ...activeScope };
  try {
    const result = await dashboardPayload(module, requestedScope);
    // Module name alone is not sufficient: A → B → A can otherwise accept the first stale response.
    if (request !== businessRequestId) return;
    window.modulePayload = result;
    sections = result.sections;
    const content = document.getElementById("businessContent");
    content.innerHTML =
      '<div id="sectionTabs" style="display:flex;gap:8px;flex-wrap:wrap;margin:24px 0"></div><div id="sectionContent"></div>';
    const tabs = document.getElementById("sectionTabs"),
      home = document.createElement("button");
    home.className = "plain";
    home.id = "moduleOverviewTab";
    home.textContent = "总览";
    home.onclick = () => showModuleOverview(result);
    tabs.appendChild(home);
    sections.forEach((part, index) => {
      const button = document.createElement("button");
      button.className = "plain";
      button.textContent = part.title;
      button.onclick = () => showSection(index, button);
      tabs.appendChild(button);
    });
    showModuleOverview(result);
  } catch (error) {
    if (request === businessRequestId) document.getElementById("businessContent").textContent = error.message;
  }
}

function selectSectionButton(button) {
  document.querySelectorAll("#sectionTabs button").forEach((item) => {
    item.style.background = "white";
    item.setAttribute("aria-pressed", String(item === button));
  });
  button.style.background = "#EAF0F8";
}

function showSection(index, button) {
  const part = sections[index];
  if (!part) return;
  window.selectedDashboardTopic = part.title;
  selectSectionButton(button);
  document.getElementById("sectionContent").innerHTML =
    '<div class="card" style="background:white"><h3>' +
    escapeText(part.question) +
    '</h3><div id="realChart"></div><p class="evnote">' +
    escapeText(part.note || "使用当前筛选范围的数据。") +
    '</p><div style="display:flex;justify-content:space-between"><span class="muted">共 ' +
    part.rows.length +
    " 行 · 展示前 " +
    Math.min(100, part.rows.length) +
    ' 行</span><button class="plain" id="downloadSection">下载完整 CSV</button></div>' +
    table(part.rows, part.column_formats) +
    "</div>";
  if (part.figure)
    drawChart("realChart", part.figure.data, part.figure.layout, { responsive: true, displaylogo: false });
  document.getElementById("downloadSection").onclick = () => downloadCsv(part.rows, part.title);
  refreshFloating();
  enlargeTextHalfPixel();
}

function showModuleOverview(payload) {
  window.selectedDashboardTopic = "总览";
  selectSectionButton(document.getElementById("moduleOverviewTab"));
  const overview = payload.overview;
  document.getElementById("sectionContent").innerHTML =
    '<p style="line-height:1.8">' +
    escapeText(overview.description) +
    '</p><div class="overviewMetrics">' +
    overview.metrics
      .map(
        ([title, value, note]) =>
          '<div class="card" style="background:white"><div class="k">' +
          escapeText(title) +
          '</div><div class="value">' +
          escapeText(value) +
          '</div><div class="delta">' +
          escapeText(note) +
          "</div></div>"
      )
      .join("") +
    '</div><div class="overviewCharts">' +
    overview.charts
      .map(
        (chart, index) =>
          '<div class="card" style="background:white"><h3>' +
          escapeText(chart.title) +
          '</h3><div id="overviewChart' +
          index +
          '"></div><p class="muted">' +
          escapeText(chart.note) +
          "</p></div>"
      )
      .join("") +
    '</div><div class="card" style="background:white;margin-top:18px"><h3>值得关注</h3>' +
    overview.observations.map((note) => "<p>" + escapeText(note) + "</p>").join("") +
    "</div>";
  overview.charts.forEach((chart, index) =>
    drawChart("overviewChart" + index, chart.figure.data, chart.figure.layout, {
      responsive: true,
      displaylogo: false,
    })
  );
  refreshFloating();
  enlargeTextHalfPixel();
}

function downloadCsv(rows, title) {
  if (!rows.length) return;
  const keys = Object.keys(rows[0]),
    cell = (value) => '"' + String(value ?? "").replace(/"/g, '""') + '"';
  const csv =
    "\ufeff" +
    keys.map(cell).join(",") +
    "\r\n" +
    rows.map((row) => keys.map((key) => cell(row[key])).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" })),
    link = document.createElement("a");
  link.href = url;
  link.download = title + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function enhanceFilters() {
  for (const select of document.querySelectorAll("#businessFilters select,#scopeControls select")) {
    if (select.dataset.enhanced) continue;
    select.dataset.enhanced = "yes";
    select.style.display = "none";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "studioSelect";
    button.setAttribute("role", "combobox");
    button.setAttribute("aria-expanded", "false");
    const isCategory = select.options[0]?.textContent.includes("品类");
    const update = () => {
      button.innerHTML =
        "<span class=selectValue>" +
        escapeText(select.selectedOptions[0].textContent) +
        '</span><svg width=16 height=16 viewBox="0 0 16 16" fill=none aria-hidden=true><path d="M4 6l4 4 4-4" stroke=currentColor stroke-width=1.5 stroke-linecap=round stroke-linejoin=round /></svg>';
    };
    update();
    select.after(button);
    button.onclick = (event) => {
      event.stopPropagation();
      if (openSelectMenu) {
        const previous = openSelectMenu.control;
        openSelectMenu.control.setAttribute("aria-expanded", "false");
        openSelectMenu.remove();
        openSelectMenu = null;
        if (previous === button) return;
      }
      const menu = document.createElement("div");
      menu.className = "selectMenu";
      menu.control = button;
      button.setAttribute("aria-expanded", "true");
      const search = document.createElement("input");
      search.placeholder = isCategory ? "搜索品类…" : "搜索客户州…";
      search.setAttribute("aria-label", search.placeholder);
      const options = document.createElement("div");
      options.setAttribute("role", "listbox");
      menu.append(search, options);

      function paint() {
        options.replaceChildren();
        const query = search.value.trim().toLowerCase();
        for (const option of Array.from(select.options).filter((o) => o.textContent.toLowerCase().includes(query))) {
          const row = document.createElement("button");
          row.className = "selectOption" + (option.selected ? " chosen" : "");
          row.setAttribute("role", "option");
          row.setAttribute("aria-selected", String(option.selected));
          row.textContent = option.textContent + (option.selected ? "   ✓" : "");
          row.onclick = () => {
            select.value = option.value;
            update();
            select.dispatchEvent(new Event("change"));
            button.setAttribute("aria-expanded", "false");
            menu.remove();
            openSelectMenu = null;
          };
          options.appendChild(row);
        }
        if (!options.childElementCount) options.textContent = "没有匹配项";
      }
      search.oninput = paint;
      paint();
      document.body.appendChild(menu);
      const bounds = button.getBoundingClientRect();
      menu.style.width = Math.min(innerWidth - 24, Math.max(240, bounds.width)) + "px";
      const rect = menu.getBoundingClientRect();
      menu.style.left = Math.max(12, Math.min(bounds.left, innerWidth - rect.width - 12)) + "px";
      menu.style.top =
        Math.max(
          12,
          innerHeight - bounds.bottom - 12 >= rect.height ? bounds.bottom + 7 : bounds.top - rect.height - 7
        ) + "px";
      openSelectMenu = menu;
      search.focus();
      menu.addEventListener("keydown", (event) => {
        const choices = Array.from(options.querySelectorAll("button"));
        let index = choices.indexOf(document.activeElement);
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          choices[(index + (event.key === "ArrowDown" ? 1 : -1) + choices.length) % choices.length]?.focus();
        }
        if (event.key === "Enter" && document.activeElement === search) {
          event.preventDefault();
          choices[0]?.click();
        }
      });
    };
  }
  const container = document.getElementById("businessFilters");
  if (container && !container.dataset.labels) {
    container.dataset.labels = "yes";
    const dates = container.querySelectorAll("input[type=date]");
    dates.forEach((input, index) => {
      const label = document.createElement("label");
      label.className = "filterField";
      label.textContent = index === 0 ? "下单开始日期" : "下单结束日期";
      input.before(label);
      label.appendChild(input);
    });
    container.querySelectorAll(".studioSelect").forEach((button, index) => {
      const label = document.createElement("label");
      label.className = "filterField";
      label.textContent = index === 0 ? "商品品类" : "客户地区";
      button.before(label);
      label.appendChild(button);
    });
    container.lastElementChild.classList.add("applyFilter");
  }
}

function closeFilterMenu() {
  if (openSelectMenu) {
    openSelectMenu.control.setAttribute("aria-expanded", "false");
    openSelectMenu.remove();
    openSelectMenu = null;
  }
}

function editableDates() {
  for (const input of document.querySelectorAll("input[type=date]")) {
    if (input.dataset.editableDate) continue;
    input.dataset.editableDate = "true";
    const container = document.createElement("div");
    container.className = "editableDate";
    if (input.parentElement.id === "scopeControls") {
      container.style.gridColumn = "auto";
      container.style.minWidth = "0";
    }
    input.before(container);
    container.appendChild(input);
    const text = document.createElement("input");
    text.type = "text";
    text.className = "dateText";
    text.placeholder = "YYYY-MM-DD";
    text.value = input.value;
    text.inputMode = "numeric";
    text.maxLength = 10;
    text.setAttribute("aria-label", input.closest("label")?.childNodes[0]?.textContent || "日期（YYYY-MM-DD）");
    const calendar = document.createElement("button");
    calendar.type = "button";
    calendar.className = "calendarTrigger";
    calendar.title = "选择日期";
    calendar.setAttribute("aria-label", "打开日历");
    calendar.innerHTML =
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 11h18"/></svg>';
    container.append(text, calendar);
    const error = document.createElement("span");
    error.className = "dateError";
    error.setAttribute("role", "status");
    container.appendChild(error);

    function commit() {
      let value = text.value.trim().replace(/[/.]/g, "-");
      if (/^\d{8}$/.test(value)) value = value.slice(0, 4) + "-" + value.slice(4, 6) + "-" + value.slice(6);
      const match = value.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/);
      if (match) value = match[1] + "-" + match[2].padStart(2, "0") + "-" + match[3].padStart(2, "0");
      const date = new Date(value + "T00:00:00Z");
      if (
        !/^\d{4}-\d{2}-\d{2}$/.test(value) ||
        !Number.isFinite(date.getTime()) ||
        date.toISOString().slice(0, 10) !== value
      ) {
        error.textContent = "请输入有效日期，如 2017-01-01";
        text.setCustomValidity(error.textContent);
        return false;
      }
      if ((input.min && value < input.min) || (input.max && value > input.max)) {
        error.textContent = "可选范围：" + input.min + " 至 " + input.max;
        text.setCustomValidity(error.textContent);
        return false;
      }
      error.textContent = "";
      text.setCustomValidity("");
      text.value = value;
      input.value = value;
      input.dispatchEvent(
        new Event("change", {
          bubbles: true,
        })
      );
      return true;
    }
    text.addEventListener("change", commit);
    text.addEventListener("blur", commit);
    text.addEventListener("input", () => {
      text.setCustomValidity("");
      error.textContent = "";
    });
    text.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        commit();
        text.blur();
      }
    });
    input.addEventListener("change", () => {
      text.value = input.value;
      error.textContent = "";
      text.setCustomValidity("");
    });
    calendar.onclick = () => {
      input.value = text.value.match(/^\d{4}-\d{2}-\d{2}$/) ? text.value : input.value;
      try {
        input.showPicker();
      } catch (e) {
        input.focus();
        input.click();
      }
    };
  }
}

async function refreshUsage() {
  try {
    const u = await api("/api/usage");
    const percent = u.limit ? (u.used / u.limit) * 100 : 0;
    document.querySelector(".budget").innerHTML =
      '<div class="ring" style="background:conic-gradient(#547CA8 0 ' +
      Math.min(percent, 100) +
      "%,#E6ECF4 " +
      Math.min(percent, 100) +
      '%)"><span style="display:grid;place-items:center;background:white;width:26px;height:26px;border-radius:50%;font-size:8px">' +
      percent.toFixed(0) +
      "%</span></div><div>今日 Token 用量<b>" +
      u.used.toLocaleString() +
      ' <span style="color:#a7ada2">/ ' +
      u.limit.toLocaleString() +
      "</span></b></div>";
    document.querySelector(".budget").title = "另有 " + u.reserved + " Token 待确认或预留";
  } catch (e) {
    document.querySelector(".budget").textContent = "用量暂时不可用";
  }
}

async function refreshThreads() {
  const list = await api("/api/threads");
  document.getElementById("assistantChildren").innerHTML =
    '<button class="new" style="width:100%;background:#466FA2;color:white;border:0;margin-bottom:24px" onclick="startAnalysis()">＋ &nbsp; 新建分析</button><div class="label">最近会话</div>';
  for (const thread of list) {
    const button = document.createElement("div");
    button.className = "history" + (thread.id === activeThread ? " selected" : "");
    button.textContent = thread.title;
    button.onclick = () => loadThread(thread.id);
    document.getElementById("assistantChildren").appendChild(button);
  }
}

function floatingContext() {
  const topic = window.selectedDashboardTopic || "总览";
  return {
    module: activeModule,
    topic,
    scope: {
      ...activeScope,
    },
  };
}

function refreshFloating() {
  floatRoot.hidden = currentMode !== "business";
  const context = floatingContext();
  document.getElementById("floatingContext").textContent =
    context.module + " · " + context.topic + " · " + (meta?.categories[activeScope?.category] || "全部品类");
}

// Floating conversation owns its thread and applied dashboard context, never the draft filter values.
function floatMessage(text, kind) {
  document.querySelector(".floatWelcome")?.remove();
  const message = document.createElement("div");
  message.className = "floatMessage " + kind;
  message.textContent = text;
  document.getElementById("floatingMessages").appendChild(message);
  playStudioMotion(message, [
    { opacity: 0, transform: "translateY(5px)" },
    { opacity: 1, transform: "none" },
  ]);
  message.scrollIntoView({ block: "nearest" });
  enlargeTextHalfPixel();
  return message;
}

function openFloating() {
  document.getElementById("floatingPanel").hidden = false;
  document.getElementById("floatingLauncher").hidden = true;
  refreshFloating();
  document.getElementById("floatingQuestion").focus();
  playStudioMotion(
    document.getElementById("floatingPanel"),
    [
      { opacity: 0, transform: "translateY(8px)" },
      { opacity: 1, transform: "none" },
    ],
    200
  );
}

function closeFloating() {
  document.getElementById("floatingPanel").hidden = true;
  document.getElementById("floatingLauncher").hidden = false;
}

async function sendFloating() {
  if (floatBusy || busy || !validateDateFields(document.getElementById("businessFilters"))) return;
  const input = document.getElementById("floatingQuestion"),
    question = input.value.trim();
  if (!question) return;
  const context = floatingContext();
  floatBusy = true;
  input.disabled = true;
  document.getElementById("floatingSend").disabled = true;
  input.value = "";
  floatMessage(question, "user");
  const pending = floatMessage("正在结合当前看板分析…", "assistant");
  try {
    const result = await api(
      "/api/ask",
      prepareRequest("floating", question, context.scope, floatThread, { module: context.module, topic: context.topic })
    );
    saveSession("pending.floating", null);
    floatThread = result.thread_id;
    pending.innerHTML = markdown(result.response.answer);
    pending.querySelectorAll(".cite").forEach(
      (button) =>
        (button.onclick = async () => {
          await loadThread(floatThread);
          openEvidence(chatState.history[chatState.history.length - 1]);
        })
    );
    const details = document.createElement("button");
    details.className = "plain";
    details.textContent = "在完整助手中查看依据 ↗";
    details.onclick = () => loadThread(floatThread);
    pending.appendChild(details);
  } catch (error) {
    pending.textContent = error.message;
  } finally {
    floatBusy = false;
    input.disabled = false;
    document.getElementById("floatingSend").disabled = false;
    refreshUsage();
    enlargeTextHalfPixel();
  }
}

function enlargeTextHalfPixel() {
  for (const el of document.querySelectorAll("body,body *")) {
    if (el.closest("svg,canvas,script,style,.js-plotly-plot") || ["SCRIPT", "STYLE", "PATH"].includes(el.tagName))
      continue;
    if (textSizeBase.has(el)) continue;
    const computed = getComputedStyle(el);
    const size = parseFloat(computed.fontSize);
    if (!Number.isFinite(size)) continue;
    const ownText = Array.from(el.childNodes).some((node) => node.nodeType === 3 && node.textContent.trim());
    const field = ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(el.tagName);
    if (!ownText && !field) continue;
    if (!textSizeBase.has(el)) {
      const parent = el.parentElement;
      const parentBase = parent && textSizeBase.get(parent);
      textSizeBase.set(el, parentBase !== undefined && Math.abs(size - (parentBase + 0.5)) < 0.01 ? parentBase : size);
    }
    const wanted = textSizeBase.get(el) + 0.5 + "px";
    if (el.style.getPropertyValue("font-size") !== wanted) el.style.setProperty("font-size", wanted, "important");
  }
}

async function initializeStudio() {
  try {
    meta = await api("/api/meta");
    activeScope = { ...meta.scope };
    window.selectedDashboardTopic = "总览";
    document.getElementById("question").disabled = false;
    document.querySelector(".send").disabled = false;
    const topics = document.getElementById("businessTopics");
    topics.innerHTML = '<div class="label">分析专题</div>';
    for (const module of meta.modules) {
      const button = document.createElement("button");
      button.className = "nav";
      button.textContent = module;
      button.onclick = () => openTopic(button, module);
      topics.appendChild(button);
    }
    document.getElementById("floatingLauncher").onclick = openFloating;
    document.getElementById("floatingMinimize").onclick = closeFloating;
    document.getElementById("floatingSend").onclick = sendFloating;
    document.getElementById("floatingQuestion").onkeydown = (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendFloating();
      }
    };
    document.getElementById("floatingFull").onclick = () =>
      floatThread ? loadThread(floatThread) : (startAnalysis(), ask(document.getElementById("floatingQuestion").value));
    const interrupted = readSession("pending.main");
    const lastThread = readSession("lastThread");
    startAnalysis();
    const restoreId = interrupted?.payload.thread_id || interrupted?.payload.new_thread_id || lastThread;
    if (restoreId) {
      try {
        const restored = await api("/api/thread/" + encodeURIComponent(restoreId));
        activeThread = restoreId;
        chatState = restored.state;
        activeScope = { ...chatState.scope };
        saveSession("lastThread", restoreId);
        renderHistory();
        renderScope();
        const completed = chatState.history.some((turn) => turn.request_id === interrupted?.payload.request_id);
        if (interrupted && !completed) {
          saveSession("pending.main", interrupted);
          document.getElementById("question").value = interrupted.payload.question;
        }
      } catch {
        if (interrupted) {
          saveSession("pending.main", interrupted);
          document.getElementById("question").value = interrupted.payload.question;
        }
      }
    }
    await refreshUsage();
  } catch (error) {
    document.getElementById("messages").textContent = "工作台加载失败：" + error.message;
  }
}

document.addEventListener("click", (event) => {
  if (openSelectMenu && !openSelectMenu.contains(event.target) && event.target !== openSelectMenu.control)
    closeFilterMenu();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeFilterMenu();
});
window.addEventListener("resize", closeFilterMenu);
window.addEventListener(
  "scroll",
  (event) => {
    if (!(event.target instanceof Node && openSelectMenu?.contains(event.target))) closeFilterMenu();
  },
  true
);
initializeStudio();
