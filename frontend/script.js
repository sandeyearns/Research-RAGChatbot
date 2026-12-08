// script.js - the chat page logic. It talks to the FastAPI backend using fetch() and JSON.

// Same server: leave API_BASE empty. Frontend hosted elsewhere? Set window.API_BASE first.
const API = (window.API_BASE || "") + "/api";
const SAVE_KEY = "ragchat_paper";

const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const sampleBtn = document.getElementById("sample-btn");
const statusEl = document.getElementById("status");
const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const questionEl = document.getElementById("question");
const sendBtn = document.getElementById("send-btn");

let paper = null;   // { doc_id, filename, pages, chunks } of the paper we are chatting with
let history = [];   // earlier messages, sent along so follow-up questions work
let busy = false;

// ---------- small helpers ----------
function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.className = "status " + (kind || "");
}

function addMessage(text, classes) {
  const div = document.createElement("div");
  div.className = "msg " + classes;
  div.textContent = text; // textContent (not innerHTML) keeps the page safe
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function addSources(messageEl, sources) {
  if (!sources || !sources.length) return;
  const box = document.createElement("div");
  box.className = "sources";

  const pages = [...new Set(sources.map((s) => s.page))].sort((a, b) => a - b);
  const title = document.createElement("div");
  title.className = "sources-title";
  title.textContent = "Sources: " + pages.map((p) => "page " + p).join(", ");
  box.appendChild(title);

  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Show the text used";
  details.appendChild(summary);
  sources.forEach((s) => {
    const p = document.createElement("p");
    p.textContent = "p. " + s.page + ": " + s.text + "...";
    details.appendChild(p);
  });
  box.appendChild(details);
  messageEl.appendChild(box);
}

function updateButtons() {
  uploadBtn.disabled = busy;
  sampleBtn.disabled = busy;
  const canChat = paper !== null && !busy;
  questionEl.disabled = !canChat;
  sendBtn.disabled = !canChat;
}

function savePaper() {
  try { localStorage.setItem(SAVE_KEY, JSON.stringify(paper)); } catch (e) { /* ignore */ }
}

function forgetPaper() {
  paper = null;
  history = [];
  try { localStorage.removeItem(SAVE_KEY); } catch (e) { /* ignore */ }
}

function showReady() {
  setStatus(
    "Ready: " + paper.filename + " (" + paper.pages + " pages, " + paper.chunks + " chunks)",
    "ok"
  );
}

function showPaper(info) {
  paper = info;
  history = [];
  savePaper();
  showReady();
  addMessage('Loaded "' + info.filename + '". Ask me anything about it!', "bot");
}

// ---------- talking to the backend ----------
async function callApi(path, options) {
  const res = await fetch(API + path, options);
  let data = null;
  try { data = await res.json(); } catch (e) { /* the reply was not JSON */ }
  if (!res.ok) {
    const detail = data && typeof data.detail === "string" ? data.detail : null;
    const error = new Error(detail || "Something went wrong (error " + res.status + ").");
    error.status = res.status;
    throw error;
  }
  return data;
}

async function loadPaper(path, options, workingText) {
  busy = true;
  updateButtons();
  setStatus(workingText, "working");
  try {
    showPaper(await callApi(path, options));
  } catch (err) {
    setStatus(err.message, "error");
  } finally {
    busy = false;
    updateButtons();
    if (paper) questionEl.focus();
  }
}

// ---------- buttons ----------
uploadBtn.addEventListener("click", () => {
  const file = fileInput.files[0];
  if (!file) {
    setStatus("Please choose a PDF file first.", "error");
    return;
  }
  const body = new FormData();
  body.append("file", file);
  loadPaper("/upload", { method: "POST", body: body },
            "Reading and indexing your paper... this can take up to a minute.");
});

sampleBtn.addEventListener("click", () => {
  loadPaper("/sample", { method: "POST" }, "Preparing the sample paper...");
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question || !paper || busy) return;

  addMessage(question, "user");
  questionEl.value = "";
  busy = true;
  updateButtons();
  const thinking = addMessage("Thinking...", "bot thinking");

  try {
    const data = await callApi("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: paper.doc_id,
        question: question,
        history: history.slice(-6),
      }),
    });
    thinking.remove();
    addSources(addMessage(data.answer, "bot"), data.sources);
    history.push({ role: "user", content: question.slice(0, 900) });
    history.push({ role: "assistant", content: data.answer.slice(0, 3900) });
  } catch (err) {
    thinking.remove();
    addMessage(err.message, "bot error");
    if (err.status === 404) {
      forgetPaper();
      setStatus("Please upload your paper again.", "error");
    }
  } finally {
    busy = false;
    updateButtons();
    if (paper) questionEl.focus();
  }
});

// ---------- when the page opens ----------
try {
  const saved = localStorage.getItem(SAVE_KEY);
  if (saved) {
    paper = JSON.parse(saved);
    showReady();
  }
} catch (e) {
  paper = null;
}
updateButtons();
