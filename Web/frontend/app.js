/* NewsClassifier — khung trò chuyện phân loại bài báo.
   Mỗi tin nhắn (văn bản, đường dẫn hoặc tệp) được gửi tới /api/chat hoặc /api/chat/upload;
   máy chủ trích xuất bài, phân loại và trả về cả bài lẫn kết quả. Lịch sử lưu trong localStorage. */

const $ = (id) => document.getElementById(id);
const app = $("app");
const thread = $("thread");
const messagesEl = $("messages");
const welcome = $("welcome");
const form = $("composer");
const input = $("message");
const send = $("send");
const fileInput = $("file");
const reader = $("reader");

const STORAGE_KEY = "newsclassifier.chats.v1";
const MAX_STORED_CONTENT = 40000;  // ký tự nội dung bài giữ lại trong lịch sử
const MIN_THINKING_MS = 1700;      // khung chat "suy nghĩ" ít nhất chừng này trước khi trả lời
const STEPS = {
  url: ["Đang tải bài từ đường dẫn…", "Đang trích xuất nội dung…", "Đang tách từ và phân tích…", "Đang đối chiếu bốn nhóm chủ đề…"],
  file: ["Đang đọc tệp…", "Đang trích xuất văn bản…", "Đang tách từ và phân tích…", "Đang đối chiếu bốn nhóm chủ đề…"],
  text: ["Đang đọc bài báo…", "Đang tách từ và phân tích…", "Đang đối chiếu bốn nhóm chủ đề…"],
};

const numberFormat = new Intl.NumberFormat("vi-VN");
const percent = (value) => (value * 100).toLocaleString("vi-VN", {maximumFractionDigits: value >= 0.995 || value < 0.1 ? 0 : 1}) + "%";
let labels = {0: "Đời sống – Giáo dục – Xã hội", 1: "Khoa học – Công nghệ – Kỹ thuật", 2: "Văn hóa – Thể thao – Giải trí", 3: "Khác"};
let modelReady = false;
let modelName = "mô hình";
let chats = loadChats();
let currentId = null;
let busy = false;
let attachedFile = null;
let lastFailed = null;   // đầu vào của lần gửi lỗi gần nhất, để thử lại

/* ---------- Tiện ích DOM ---------- */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

function icon(path, extra = "") {
  const wrapper = document.createElement("span");
  wrapper.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" ${extra}>${path}</svg>`;
  return wrapper.firstChild;
}
const ICONS = {
  trash: '<path d="M5 7h14M10 11v6M14 11v6M6 7l1 12a2 2 0 002 2h6a2 2 0 002-2l1-12M9 7V4h6v3"/>',
  book: '<path d="M4 5.5A2.5 2.5 0 016.5 3H20v15H6.5A2.5 2.5 0 004 20.5zM4 20.5A2.5 2.5 0 016.5 23H20v-5"/>',
  flask: '<path d="M9 3h6M10 3v6L4.5 18.5A2 2 0 006.2 21.5h11.6a2 2 0 001.7-3L14 9V3M7.5 15h9"/>',
  alert: '<path d="M12 9v4M12 17h.01M10.3 3.9L2.4 18a2 2 0 001.7 3h15.8a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z"/>',
};

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function scrollToBottom(smooth = true) {
  requestAnimationFrame(() => thread.scrollTo({top: thread.scrollHeight, behavior: smooth && !reducedMotion ? "smooth" : "auto"}));
}

function safeUrl(url) {
  try {
    const parsed = new URL(url);
    return ["http:", "https:"].includes(parsed.protocol) ? parsed : null;
  } catch {
    return null;
  }
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 2 ** 20) return numberFormat.format(Math.round(bytes / 1024)) + " KB";
  return (bytes / 2 ** 20).toLocaleString("vi-VN", {maximumFractionDigits: 1}) + " MB";
}

/* ---------- Lưu trữ lịch sử ---------- */
function loadChats() {
  try {
    const data = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

function saveChats() {
  for (;;) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
      return;
    } catch {
      // Hết dung lượng: bỏ cuộc trò chuyện cũ nhất (không bỏ cuộc đang mở) rồi thử lại.
      const oldest = [...chats].sort((a, b) => a.updatedAt - b.updatedAt).find((chat) => chat.id !== currentId);
      if (!oldest) return;
      chats = chats.filter((chat) => chat !== oldest);
    }
  }
}

function currentChat() {
  return chats.find((chat) => chat.id === currentId) || null;
}

// Bài nghiên cứu dùng bảng màu riêng cho 6 lĩnh vực (f1–f6), tin báo dùng màu 4 nhóm (0–3).
const isPaper = (prediction) => prediction.kind === "paper";
const labelKey = (prediction) => (isPaper(prediction) ? "f" : "") + prediction.label_id;
const labelTag = (prediction) => isPaper(prediction)
  ? `Bài nghiên cứu · ${prediction.label_name}` : prediction.label_name;

function chatLabel(chat) {
  const last = [...chat.messages].reverse().find((message) => message.prediction);
  return last ? labelKey(last.prediction) : "none";
}

/* ---------- Thanh lịch sử ---------- */
function renderHistory() {
  const history = $("history");
  const query = $("history-search").value.trim().toLocaleLowerCase("vi");
  history.replaceChildren();
  const list = [...chats]
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .filter((chat) => !query || chat.title.toLocaleLowerCase("vi").includes(query));
  if (!list.length) {
    history.append(el("p", {class: "history-empty", text: query ? "Không tìm thấy cuộc trò chuyện nào." : "Chưa có cuộc trò chuyện nào. Gửi bài báo đầu tiên để bắt đầu."}));
    return;
  }
  const startOfToday = new Date().setHours(0, 0, 0, 0);
  const groups = [["Hôm nay", (t) => t >= startOfToday], ["7 ngày qua", (t) => t >= startOfToday - 6 * 864e5], ["Cũ hơn", () => true]];
  const used = new Set();
  for (const [title, test] of groups) {
    const items = list.filter((chat) => !used.has(chat.id) && test(chat.updatedAt));
    if (!items.length) continue;
    items.forEach((chat) => used.add(chat.id));
    const section = el("section", {class: "history-group"}, el("h2", {text: title}));
    const ul = el("ul");
    for (const chat of items) {
      const count = chat.messages.filter((message) => message.prediction).length;
      const when = new Date(chat.updatedAt);
      const meta = `${count} bài · ${title === "Hôm nay" ? when.toLocaleTimeString("vi-VN", {hour: "2-digit", minute: "2-digit"}) : when.toLocaleDateString("vi-VN")}`;
      const li = el("li", {class: "history-item", "data-label": chatLabel(chat), "aria-current": String(chat.id === currentId)},
        el("a", {href: "#" + chat.id, onclick: (event) => { event.preventDefault(); openChat(chat.id); }},
          el("span", {class: "dot", "aria-hidden": "true"}),
          el("span", {class: "name", text: chat.title}),
          el("span", {class: "meta", text: meta})),
        el("button", {class: "delete", type: "button", "aria-label": `Xóa "${chat.title}"`, title: "Xóa",
          onclick: () => deleteChat(chat.id)}, icon(ICONS.trash)));
      ul.append(li);
    }
    section.append(ul);
    history.append(section);
  }
}

function deleteChat(id) {
  const chat = chats.find((item) => item.id === id);
  if (!chat || !confirm(`Xóa cuộc trò chuyện "${chat.title}"?`)) return;
  chats = chats.filter((item) => item.id !== id);
  saveChats();
  if (id === currentId) newChat();
  else renderHistory();
}

function setSidebar(open) {
  app.dataset.sidebar = open ? "open" : "closed";
  $("scrim").hidden = !open;
  $("menu-button").setAttribute("aria-expanded", String(open));
}

/* ---------- Mở / tạo cuộc trò chuyện ---------- */
function setTitle(text) {
  $("chat-title").textContent = text;
  document.title = text === "Cuộc trò chuyện mới" ? "NewsClassifier · Trò chuyện phân loại bài báo" : `${text} · NewsClassifier`;
}

function newChat() {
  if (busy) return;
  currentId = null;
  messagesEl.replaceChildren();
  welcome.hidden = false;
  setTitle("Cuộc trò chuyện mới");
  history.replaceState(null, "", location.pathname);
  renderHistory();
  setSidebar(false);
  input.focus();
}

function openChat(id) {
  if (busy) return;
  const chat = chats.find((item) => item.id === id);
  if (!chat) return newChat();
  currentId = id;
  welcome.hidden = true;
  messagesEl.replaceChildren();
  for (const message of chat.messages) {
    messagesEl.append(message.role === "user" ? userMessage(message) : assistantMessage(message, {animate: false}));
  }
  setTitle(chat.title);
  history.replaceState(null, "", "#" + id);
  renderHistory();
  setSidebar(false);
  scrollToBottom(false);
}

/* ---------- Tin nhắn người dùng ---------- */
function userMessage(message) {
  let body;
  if (message.kind === "file") {
    body = el("div", {class: "user-file"}, el("span", {class: "file-icon", "aria-hidden": "true"}),
      el("div", {}, el("strong", {text: message.fileName}), el("small", {text: formatBytes(message.fileSize || 0)})));
  } else if (message.kind === "url") {
    const url = safeUrl(message.text);
    body = el("div", {},
      url ? el("a", {class: "user-link", href: url.href, target: "_blank", rel: "noopener noreferrer", text: message.text})
        : el("p", {class: "user-text", text: message.text}),
      message.via === "browser" ? el("p", {class: "user-more", text: "Gửi từ trình duyệt"}) : null);
  } else {
    const long = message.text.length > 480;
    body = el("div", {},
      el("p", {class: "user-text" + (long ? " clamped" : ""), text: long ? message.text.slice(0, 1200) : message.text}),
      long ? el("p", {class: "user-more", text: `${numberFormat.format(message.text.length)} ký tự đã gửi`}) : null);
  }
  return el("li", {class: "message user"}, el("div", {class: "bubble"}, body));
}

/* ---------- Tin nhắn trả lời ---------- */
function routerSentence(prediction) {
  const router = prediction.router;
  if (!router) return "";
  const paper = percent(router.probability_paper);
  return isPaper(prediction)
    ? ` Mô hình 1 xếp văn bản vào nhóm Bài nghiên cứu (xác suất ${paper}), rồi Mô hình 2 tìm lĩnh vực.`
    : ` Xác suất là bài nghiên cứu chỉ ${paper}.`;
}

function paperReply(prediction) {
  const ranked = [...prediction.probabilities].sort((a, b) => b.probability - a.probability);
  const head = [
    {text: "Đây là bài nghiên cứu thuộc lĩnh vực "},
    {text: prediction.label_name, cls: "label-word", label: labelKey(prediction)},
    {text: ` (mã ${prediction.label_id}, Thông tư 24/2025/TT-BKHCN).`},
  ];
  let detail;
  if (prediction.confidence >= 0.85) {
    detail = `Mô hình 2 khá chắc chắn với xác suất ${percent(prediction.confidence)}.`;
  } else if (prediction.confidence >= 0.6) {
    detail = `Xác suất ${percent(prediction.confidence)}; lĩnh vực gần thứ hai là ${ranked[1].label_name} (${percent(ranked[1].probability)}).`;
  } else {
    detail = `Mô hình 2 phân vân giữa ${ranked[0].label_name} (${percent(ranked[0].probability)}) và ${ranked[1].label_name} (${percent(ranked[1].probability)}); bài có thể mang tính liên ngành.`;
  }
  return [head, [{text: detail + routerSentence(prediction)}]];
}

function replySegments(prediction) {
  if (isPaper(prediction)) return paperReply(prediction);
  const label = String(prediction.label_id);
  const head = [
    {text: "Bài này thuộc nhóm "},
    {text: prediction.label_name, cls: "label-word", label},
    {text: ` (mã ${label}).`},
  ];
  let detail;
  const ranked = [...prediction.probabilities].sort((a, b) => b.probability - a.probability);
  if (prediction.decided_by === "academic") {
    const fromModel = prediction.model_label_id !== prediction.label_id
      ? ` Nếu chỉ dựa vào từ vựng tin tức, ${modelName} sẽ nghiêng về nhóm ${prediction.model_label_name} (${percent(prediction.confidence)}).`
      : "";
    detail = "Đây là một bài nghiên cứu khoa học: bài có cấu trúc của công trình nghiên cứu, nên được xếp vào nhóm Khoa học – Công nghệ – Kỹ thuật." + fromModel;
  } else if (prediction.academic?.detected && !prediction.router) {
    detail = `Kết quả của ${modelName}, xác suất ${percent(prediction.confidence)}. Lưu ý: văn bản có dạng bài nghiên cứu khoa học, `
      + "loại văn bản mô hình chưa được học (mô hình học từ tin báo), nên kết quả kém tin cậy.";
  } else if (prediction.confidence >= 0.85) {
    detail = `${capitalize(modelName)} khá chắc chắn với xác suất ${percent(prediction.confidence)}.`;
  } else if (prediction.confidence >= 0.6) {
    detail = `Xác suất ${percent(prediction.confidence)}; nhóm gần thứ hai là ${ranked[1].label_name} (${percent(ranked[1].probability)}).`;
  } else {
    detail = `${capitalize(modelName)} còn phân vân giữa ${ranked[0].label_name} (${percent(ranked[0].probability)}) và ${ranked[1].label_name} (${percent(ranked[1].probability)}).`;
  }
  return [head, [{text: detail + routerSentence(prediction)}]];
}

const capitalize = (text) => text.charAt(0).toLocaleUpperCase("vi") + text.slice(1);

async function typeReply(container, paragraphs, animate) {
  const nodes = paragraphs.map((segments) => {
    const p = el("p");
    const parts = segments.map((segment) => {
      const span = el("span", {class: segment.cls || null, "data-label": segment.label || null});
      p.append(span);
      return [span, segment.text];
    });
    container.append(p);
    return parts;
  }).flat();
  if (!animate || reducedMotion) {
    nodes.forEach(([span, text]) => { span.textContent = text; });
    return;
  }
  container.classList.add("caret");
  const total = nodes.reduce((sum, [, text]) => sum + text.length, 0);
  const step = Math.max(1, Math.round(total / 70));  // gõ xong trong khoảng một giây
  for (const [span, text] of nodes) {
    for (let index = 0; index < text.length; index += step) {
      span.textContent = text.slice(0, index + step);
      await delay(14);
    }
  }
  container.classList.remove("caret");
}

function previewCard(article, prediction) {
  const label = labelKey(prediction);
  const url = article.source_url ? safeUrl(article.source_url) : null;
  const length = article.length || article.content.length;
  const minutes = Math.max(1, Math.round(length / 1100));
  const meta = el("p", {class: "meta"},
    el("span", {text: `${numberFormat.format(length)} ký tự · khoảng ${minutes} phút đọc`}),
    url ? el("a", {href: url.href, target: "_blank", rel: "noopener noreferrer", text: "Mở bài gốc · " + url.hostname.replace(/^www\./, "")}) : null,
    article.filename ? el("span", {text: article.filename}) : null);
  return el("section", {class: "card preview", "data-label": label, "aria-label": "Xem trước bài báo"},
    el("div", {class: "preview-body"},
      el("span", {class: "label-tag", text: labelTag(prediction)}),
      el("h3", {text: article.title || "Bài không có tiêu đề"}),
      article.description ? el("p", {class: "description", text: article.description}) : null,
      meta,
      el("div", {class: "excerpt", text: article.content.slice(0, 900)})),
    el("div", {class: "preview-foot"},
      el("button", {class: "read-more", type: "button", onclick: () => openReader(article, prediction)},
        icon(ICONS.book), "Đọc toàn bài")));
}

function resultCard(prediction) {
  const paper = isPaper(prediction);
  const label = labelKey(prediction);
  const prefix = paper ? "f" : "";
  const sub = prediction.decided_by === "academic" ? "Nhận diện bài nghiên cứu khoa học"
    : `${paper ? "Mô hình 2 · lĩnh vực" : capitalize(modelName)} · xác suất ${percent(prediction.confidence)}`;
  const top = Math.max(...prediction.probabilities.map((item) => item.probability));
  const bars = el("div", {class: "bars"});
  for (const item of [...prediction.probabilities].sort((a, b) => a.label_id - b.label_id)) {
    const fill = el("div", {class: "bar-fill", "data-width": (item.probability * 100).toFixed(1) + "%"});
    bars.append(el("div", {class: "bar" + (item.probability === top ? " is-top" : ""), "data-label": prefix + item.label_id},
      el("span", {class: "bar-name", text: `${item.label_id} · ${item.label_name}`}),
      el("span", {class: "bar-value", text: percent(item.probability)}),
      el("div", {class: "bar-track"}, fill)));
  }
  const notes = [];
  if (prediction.router) {
    const value = prediction.router.probability_paper;
    notes.push(el("div", {class: "note router"}, icon(ICONS.flask),
      el("div", {}, `Mô hình 1: ${paper ? "nhóm Bài nghiên cứu" : "tin báo"} · xác suất là bài nghiên cứu ${percent(value)}`,
        el("div", {class: "router-track"}, el("div", {class: "router-fill", style: `width: ${(value * 100).toFixed(1)}%`})))));
  }
  if (paper && prediction.paper?.keywords) {
    notes.push(el("div", {class: "note academic"}, icon(ICONS.book),
      el("div", {}, "Từ khóa của bài:",
        el("div", {class: "chips"}, prediction.paper.keywords.split(/[;,]/).map((word) => word.trim()).filter(Boolean)
          .slice(0, 8).map((word) => el("span", {text: word}))))));
  }
  if (prediction.academic?.detected) {
    notes.push(el("div", {class: "note academic"}, icon(ICONS.flask),
      el("div", {}, "Dấu hiệu bài nghiên cứu khoa học:",
        el("div", {class: "chips"}, prediction.academic.signals.map((signal) => el("span", {text: signal}))))));
  }
  for (const warning of prediction.warnings || []) {
    notes.push(el("div", {class: "note warning"}, icon(ICONS.alert), el("span", {text: warning})));
  }
  return el("section", {class: "card result", "aria-label": "Kết quả phân loại"},
    el("h4", {text: "Kết quả dự đoán"}),
    el("div", {class: "verdict", "data-label": label},
      el("span", {class: "verdict-code", text: label}),
      el("div", {}, el("p", {class: "verdict-name", text: prediction.label_name}), el("p", {class: "verdict-sub", text: sub}))),
    el("h4", {text: paper ? "Xác suất theo lĩnh vực" : "Xác suất theo mô hình"}),
    bars,
    el("p", {class: "bars-note", text: prediction.calibrated ? "Xác suất đã hiệu chỉnh trên tập validation." : "Xác suất chưa được hiệu chỉnh, chỉ để so sánh tương đối."}),
    notes);
}

function fillBars(scope) {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    scope.querySelectorAll(".bar-fill").forEach((fill) => { fill.style.width = fill.dataset.width; });
  }));
}

function assistantMessage(message, {animate}) {
  const bubble = el("div", {class: "bubble"});
  const li = el("li", {class: "message assistant"},
    el("span", {class: "avatar", "aria-hidden": "true"}, el("i"), el("i"), el("i"), el("i")), bubble);
  if (message.error) {
    const box = el("div", {class: "error-bubble", role: "alert"}, el("p", {text: message.error}));
    if (message.retryable && lastFailed) {
      box.append(el("button", {class: "retry", type: "button", text: "Thử lại", onclick: () => retry(li)}));
    }
    bubble.append(box);
    return li;
  }
  const reply = el("div", {class: "reply"});
  bubble.append(reply);
  const cards = el("div", {class: "cards"}, previewCard(message.article, message.prediction), resultCard(message.prediction));
  if (!animate) {
    typeReply(reply, replySegments(message.prediction), false);
    bubble.append(cards);
    fillBars(cards);
    return li;
  }
  li.reveal = async () => {
    await typeReply(reply, replySegments(message.prediction), true);
    bubble.append(cards);
    fillBars(cards);
    scrollToBottom();
  };
  return li;
}

/* ---------- Đọc toàn bài ---------- */
function openReader(article, prediction) {
  $("reader-sheet").dataset.label = labelKey(prediction);
  $("reader-tag").textContent = `${prediction.label_id} · ${labelTag(prediction)}`;
  $("reader-title").textContent = article.title || "Bài không có tiêu đề";
  $("reader-description").textContent = article.description || "";
  $("reader-description").hidden = !article.description;
  const meta = $("reader-meta");
  meta.replaceChildren(`${numberFormat.format(article.length || article.content.length)} ký tự`);
  const url = article.source_url ? safeUrl(article.source_url) : null;
  if (url) meta.append(" · ", el("a", {href: url.href, target: "_blank", rel: "noopener noreferrer", text: "Mở bài gốc"}));
  if (article.filename) meta.append(" · " + article.filename);
  const truncated = article.length && article.length > article.content.length;
  $("reader-content").textContent = article.content + (truncated ? "\n\n[…] Lịch sử chỉ lưu phần đầu của bài dài." : "");
  reader.showModal();
  reader.querySelector(".reader-body").scrollTop = 0;
}
$("reader-close").addEventListener("click", () => reader.close());
reader.addEventListener("click", (event) => { if (event.target === reader) reader.close(); });

/* ---------- Gửi tin nhắn ---------- */
async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw Object.assign(new Error("Không kết nối được máy chủ. Kiểm tra cửa sổ chạy web rồi thử lại."), {retryable: true});
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    let message = "Máy chủ không xử lý được bài này. Kiểm tra nội dung rồi thử lại.";
    if (typeof payload?.detail === "string") message = payload.detail;
    else if (response.status === 422 && Array.isArray(payload?.detail)) message = "Nội dung gửi lên không hợp lệ hoặc quá dài.";
    throw Object.assign(new Error(message), {retryable: response.status >= 500});
  }
  return payload;
}

function describeInput(job) {
  if (job.page) return {role: "user", kind: "url", text: job.page.url, via: "browser"};
  if (job.file) return {role: "user", kind: "file", fileName: job.file.name, fileSize: job.file.size};
  const kind = /^https?:\/\/\S+$/i.test(job.text) ? "url" : "text";
  return {role: "user", kind, text: job.text.length > MAX_STORED_CONTENT ? job.text.slice(0, MAX_STORED_CONTENT) : job.text};
}

function storedArticle(article) {
  return {
    title: article.title, description: article.description, source_url: article.source_url, filename: article.filename,
    length: article.content.length, content: article.content.slice(0, MAX_STORED_CONTENT),
  };
}

function ensureChat(userMessageData) {
  let chat = currentChat();
  if (!chat) {
    const now = Date.now();
    const base = userMessageData.kind === "file" ? userMessageData.fileName : userMessageData.text.split("\n")[0];
    chat = {id: now.toString(36) + Math.random().toString(36).slice(2, 7), title: base.slice(0, 70) || "Bài báo", createdAt: now, updatedAt: now, messages: []};
    chats.push(chat);
    currentId = chat.id;
    history.replaceState(null, "", "#" + chat.id);
  }
  return chat;
}

async function runSteps(typing, steps, signal) {
  const label = typing.querySelector(".typing-step");
  for (const step of steps) {
    if (signal.done) return;
    label.textContent = step;
    await delay(650 + Math.random() * 350);
  }
}

async function submit(job, {record = true} = {}) {
  if (busy) return;
  busy = true;
  refreshComposer();
  welcome.hidden = true;
  const userData = describeInput(job);
  const chat = ensureChat(userData);
  if (record) {
    chat.messages.push(userData);
    messagesEl.append(userMessage(userData));
  }
  chat.updatedAt = Date.now();
  saveChats();
  renderHistory();
  setTitle(chat.title);

  const typing = $("tpl-typing").content.firstElementChild.cloneNode(true);
  messagesEl.append(typing);
  scrollToBottom();

  const kind = job.file ? "file" : job.page ? "text" : userData.kind;
  const signal = {done: false};
  const steps = runSteps(typing, STEPS[kind], signal);
  const request = job.page
    ? api("/api/chat/page", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(job.page)})
    : job.file
    ? api("/api/chat/upload?" + new URLSearchParams({filename: job.file.name}), {
      method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: job.file})
    : api("/api/chat", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({message: job.text})});

  let message;
  try {
    const [result] = await Promise.all([request, delay(MIN_THINKING_MS + Math.random() * 600)]);
    message = {role: "assistant", at: Date.now(), article: storedArticle(result.article), prediction: result.prediction};
    lastFailed = null;
    if (chat.messages.filter((item) => item.prediction).length === 0 && result.article.title) {
      chat.title = result.article.title.slice(0, 90);
    }
  } catch (error) {
    await delay(400);
    lastFailed = error.retryable ? job : null;
    message = {role: "assistant", at: Date.now(), error: error.message, retryable: Boolean(error.retryable)};
  }
  signal.done = true;
  await Promise.race([steps, delay(0)]);

  const node = assistantMessage(message, {animate: true});
  typing.replaceWith(node);
  if (message.error) {
    // Lỗi không lưu vào lịch sử ở dạng có nút thử lại sau khi tải lại trang.
    chat.messages.push({...message, retryable: false});
  } else {
    chat.messages.push(message);
  }
  chat.updatedAt = Date.now();
  saveChats();
  renderHistory();
  setTitle(chat.title);
  scrollToBottom();
  if (node.reveal) await node.reveal();
  busy = false;
  refreshComposer();
  input.focus({preventScroll: true});
}

function retry(node) {
  if (!lastFailed || busy) return;
  const chat = currentChat();
  const job = lastFailed;
  // Bỏ tin lỗi khỏi lịch sử và khỏi màn hình rồi gửi lại cùng đầu vào.
  if (chat && chat.messages.at(-1)?.error) chat.messages.pop();
  node.remove();
  submit(job, {record: false});
}

/* ---------- Ô nhập ---------- */
function autoresize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 220) + "px";
  const length = input.value.length;
  $("composer-count").textContent = length > 200 ? numberFormat.format(length) + " ký tự" : "";
}

function refreshComposer() {
  const hasInput = Boolean(attachedFile || input.value.trim());
  send.disabled = busy || !hasInput;
  send.classList.toggle("is-busy", busy);
  $("attach").disabled = busy;
}

function attach(file) {
  if (!file) return;
  if (!/\.(txt|docx|pdf)$/i.test(file.name)) {
    alert("Chỉ hỗ trợ tệp TXT, DOCX hoặc PDF.");
    return;
  }
  attachedFile = file;
  $("attachment-name").textContent = `${file.name} · ${formatBytes(file.size)}`;
  $("attachment").hidden = false;
  refreshComposer();
  input.focus();
}

function clearAttachment() {
  attachedFile = null;
  fileInput.value = "";
  $("attachment").hidden = true;
  refreshComposer();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (busy) return;
  const text = input.value.trim();
  if (attachedFile) {
    const file = attachedFile;
    clearAttachment();
    submit({file});
    // Nếu vừa đính kèm vừa gõ chữ, phần chữ được giữ lại để gửi tiếp.
  } else if (text) {
    input.value = "";
    autoresize();
    refreshComposer();
    submit({text});
  }
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
input.addEventListener("input", () => { autoresize(); refreshComposer(); });
$("attach").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => attach(fileInput.files[0]));
$("attachment-remove").addEventListener("click", clearAttachment);

// Kéo thả tệp vào khung chat.
let dragDepth = 0;
const chatArea = $("chat");
chatArea.addEventListener("dragenter", (event) => {
  if (![...event.dataTransfer.types].includes("Files")) return;
  event.preventDefault();
  dragDepth += 1;
  $("drop-overlay").hidden = false;
});
chatArea.addEventListener("dragover", (event) => { if ([...event.dataTransfer.types].includes("Files")) event.preventDefault(); });
chatArea.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $("drop-overlay").hidden = true;
});
chatArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  $("drop-overlay").hidden = true;
  if (!busy) attach(event.dataTransfer.files[0]);
});

/* ---------- Ví dụ ở màn hình chào ---------- */
const EXAMPLES = [
  {
    title: "Tin thể thao",
    text: "Tuyển Việt Nam thắng ngược Thái Lan ở chung kết lượt đi\nTrên sân Việt Trì tối qua, đội tuyển Việt Nam đã lội ngược dòng thắng Thái Lan 2-1 trong trận chung kết lượt đi. Bị dẫn trước từ phút 23, thầy trò huấn luyện viên Kim Sang-sik kiên nhẫn kiểm soát bóng và gỡ hòa ở phút 58 nhờ cú đánh đầu của Nguyễn Xuân Son. Mười phút cuối trận, Tuấn Hải ghi bàn quyết định sau đường căng ngang của Văn Vĩ. Hơn 20.000 cổ động viên đã có mặt trên khán đài. Trận lượt về sẽ diễn ra tại Bangkok vào cuối tuần này.",
  },
  {
    title: "Tóm tắt bài nghiên cứu",
    text: "Thiết kế bộ điều khiển PID mờ cho hệ thống ổn định nhiệt độ lò sấy nông sản\nTóm tắt: Bài báo đề xuất bộ điều khiển PID mờ (Fuzzy-PID) nhằm cải thiện chất lượng điều khiển nhiệt độ trong lò sấy nông sản. Các hệ số Kp, Ki, Kd được hiệu chỉnh trực tuyến dựa trên luật mờ với hai đầu vào là sai lệch và tốc độ thay đổi sai lệch. Mô phỏng trên Matlab/Simulink và thực nghiệm trên vi điều khiển STM32 cho thấy độ quá điều chỉnh giảm từ 12% xuống 3%, thời gian xác lập rút ngắn 40% so với PID kinh điển.\nTừ khóa: điều khiển mờ, PID, lò sấy, STM32.",
  },
  {
    title: "Tin kinh tế",
    text: "Giá vàng miếng tăng mạnh, chênh lệch mua bán nới rộng\nSáng nay, giá vàng miếng SJC được các doanh nghiệp niêm yết ở mức 86,5 triệu đồng mỗi lượng chiều mua vào và 88,5 triệu đồng chiều bán ra, tăng 700.000 đồng so với hôm qua. Chênh lệch giữa giá mua và bán vẫn ở mức 2 triệu đồng. Trên thị trường quốc tế, giá vàng giao ngay tăng lên 2.650 USD mỗi ounce khi đồng USD suy yếu. Giới phân tích cho rằng nhu cầu mua vào của các ngân hàng trung ương tiếp tục hỗ trợ giá kim loại quý.",
  },
];
$("examples").append(...EXAMPLES.map((example) => el("button", {class: "example", type: "button", onclick: () => {
  if (busy) return;
  submit({text: example.text});
}}, el("strong", {text: example.title}), el("span", {text: example.text.split("\n")[1] || example.text}))));

/* ---------- Trạng thái mô hình ---------- */
const MODEL_MESSAGES = {ready: "Mô hình đã sẵn sàng", missing: "Chưa có gói mô hình", load_error: "Không nạp được mô hình"};

function readableModel(candidate) {
  if (!candidate) return "";
  const svm = candidate.match(/^LinearSVC_C(.+)$/);
  if (svm) return `Linear SVM (C=${svm[1]})`;
  const knn = candidate.match(/^KNN_k(\d+)$/);
  if (knn) return `KNN (k=${knn[1]})`;
  return candidate.startsWith("MLP") ? "MLP" : candidate;
}

async function checkHealth() {
  const state = $("model-state");
  try {
    const health = await api("/api/health");
    modelReady = health.model_ready;
    if (health.labels) labels = {...labels, ...health.labels};
    state.dataset.state = health.model_status;
    state.textContent = MODEL_MESSAGES[health.model_status] || "Không rõ trạng thái mô hình";
    const info = health.model_info || {};
    const name = readableModel(info.candidate);
    if (name) modelName = "mô hình " + name;
    const parts = [];
    if (name) parts.push(name);
    if (typeof info.test_macro_f1 === "number") parts.push(`Macro-F1 test ${info.test_macro_f1.toLocaleString("vi-VN", {maximumFractionDigits: 3})}`);
    if (info.trained_at_utc) parts.push(`huấn luyện ${new Date(info.trained_at_utc).toLocaleDateString("vi-VN")}`);
    const papers = info.papers;
    if (health.paper_model_status === "ready" && papers) {
      let text = "5 nhóm + 6 lĩnh vực bài nghiên cứu";
      if (typeof papers.field_unseen_macro_f1 === "number") {
        text += ` (Macro-F1 tạp chí chưa gặp ${papers.field_unseen_macro_f1.toLocaleString("vi-VN", {maximumFractionDigits: 3})})`;
      }
      parts.push(text);
    }
    $("model-info").textContent = parts.join(" · ");
  } catch {
    modelReady = false;
    state.dataset.state = "offline";
    state.textContent = "Không kết nối được máy chủ";
  }
}

/* ---------- Khởi động ---------- */
$("new-chat").addEventListener("click", newChat);
$("history-search").addEventListener("input", renderHistory);
$("menu-button").addEventListener("click", () => setSidebar(true));
$("sidebar-close").addEventListener("click", () => setSidebar(false));
$("scrim").addEventListener("click", () => setSidebar(false));
$("clear-history").addEventListener("click", () => {
  if (busy || !chats.length || !confirm("Xóa toàn bộ lịch sử trò chuyện trên trình duyệt này?")) return;
  chats = [];
  saveChats();
  newChat();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && app.dataset.sidebar === "open") setSidebar(false);
});

checkHealth();
setInterval(checkHealth, 10000);
/* ---------- Nhận bài từ nút trên thanh dấu trang ----------
   Nút (bookmarklet) chạy trên trang báo người dùng đang đọc: mở cửa sổ NewsClassifier với ?nhan=trang
   rồi gửi mã HTML của trang qua postMessage. Trình duyệt đã tải bài như người đọc bình thường. */
const RECEIVE_MODE = new URLSearchParams(location.search).has("nhan");

function bookmarkletSource(origin) {
  const code = `(()=>{const o=${JSON.stringify(origin)};const w=window.open(o+"/?nhan=trang","newsclassifier");`
    + `if(!w){alert("Trình duyệt đã chặn cửa sổ mới. Hãy cho phép cửa sổ bật lên rồi bấm lại.");return}`
    + `const b=document.body.cloneNode(true);`
    + `b.querySelectorAll("script,style,noscript,svg,iframe,canvas,video,audio,form,button,select,template,link").forEach(e=>e.remove());`
    + `const h="<html><head>"+[...document.head.querySelectorAll("title,meta")].map(e=>e.outerHTML).join("")+"</head><body>"+b.innerHTML+"</body></html>";`
    + `const m={type:"newsclassifier-page",url:location.href,html:h};let n=0;`
    + `const t=setInterval(()=>{try{w.postMessage(m,o)}catch(e){}if(++n>80)clearInterval(t)},250);`
    + `addEventListener("message",e=>{if(e.origin===o&&e.data==="newsclassifier-received")clearInterval(t)})})()`;
  return "javascript:" + encodeURIComponent(code);
}

const bookmarklet = $("bookmarklet");
bookmarklet.href = bookmarkletSource(location.origin);
bookmarklet.addEventListener("click", (event) => {
  event.preventDefault();
  alert("Kéo nút “Gửi sang NewsClassifier” lên thanh dấu trang của trình duyệt. Khi đang đọc một bài báo, bấm nút đó để gửi bài sang đây.");
});

let pageReceived = false;
window.addEventListener("message", (event) => {
  const data = event.data;
  if (!RECEIVE_MODE || pageReceived || !data || data.type !== "newsclassifier-page") return;
  if (event.source !== window.opener || typeof data.url !== "string" || typeof data.html !== "string") return;
  const url = safeUrl(data.url);
  if (!url || url.origin !== event.origin) return;  // chỉ nhận trang do chính cửa sổ đã mở trang này gửi
  pageReceived = true;
  event.source.postMessage("newsclassifier-received", event.origin);
  history.replaceState(null, "", location.pathname);
  const start = () => (busy ? setTimeout(start, 200) : (newChat(), submit({page: {url: url.href, html: data.html}})));
  start();
});

const initial = location.hash.slice(1);
if (initial && chats.some((chat) => chat.id === initial)) openChat(initial);
else newChat();
if (RECEIVE_MODE) {
  setTimeout(() => {
    if (pageReceived) return;
    history.replaceState(null, "", location.pathname);
    welcome.hidden = true;
    messagesEl.append(assistantMessage({error: "Không nhận được bài từ trang báo. Có thể trang chặn việc gửi dữ liệu "
      + "sang cửa sổ khác; hãy chọn toàn bộ nội dung bài (Ctrl+A, Ctrl+C) rồi dán vào đây."}, {animate: false}));
  }, 10000);
}
autoresize();
refreshComposer();
