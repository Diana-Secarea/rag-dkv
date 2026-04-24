/**
 * Customer Support AI — Chat Frontend
 *
 * Architecture
 * ────────────
 * Single-responsibility modules:
 *   State   — conversation history, streaming flag
 *   UI      — DOM manipulation (render, scroll, show/hide)
 *   Stream  — fetch-based SSE consumer
 *   App     — wires modules together, handles events
 *
 * Streaming approach
 * ──────────────────
 * The native EventSource API only supports GET requests.  We use fetch()
 * with a streaming response body instead, which lets us POST the request
 * payload while still reading the response incrementally.  The server
 * emits text/event-stream — we parse it manually (trivial format).
 *
 * Markdown rendering
 * ──────────────────
 * Bot responses are rendered via marked.js (loaded from CDN in index.html).
 * We sanitise the output by removing dangerous attributes — a lightweight
 * approach appropriate for a PoC (use DOMPurify in production).
 */

"use strict";

/* ═══════════════════════════════════════════════════════════════════════════
   Constants
   ═══════════════════════════════════════════════════════════════════════════ */

const API_URL       = "/api/v1/chat/stream";
const UPLOAD_URL    = "/api/v1/documents/upload";
const AUTH_LOGIN    = "/api/v1/auth/login";
const AUTH_REGISTER = "/api/v1/auth/register";
const MAX_INPUT     = 2000;
const SESSION_ID    = crypto.randomUUID();
const TOKEN_KEY     = "dkv_token";
const USER_KEY      = "dkv_user_id";

/* ═══════════════════════════════════════════════════════════════════════════
   State
   ═══════════════════════════════════════════════════════════════════════════ */

// "shared" → query user_id="shared" | "personal" → query user_id=USER_ID
let MODE = "shared";

const WELCOME = {
  shared: {
    heading: "How can I help you?",
    sub:     "Ask me anything from the shared knowledge base.",
  },
  personal: {
    heading: "Your personal knowledge base",
    sub:     "Ask me anything from documents you have uploaded.",
  },
};

function activeUserId() {
  return MODE === "shared" ? "shared" : USER_ID;
}

const state = {
  history: [],     // [{role, content}]
  streaming: false,
};

/* ═══════════════════════════════════════════════════════════════════════════
   Auth — JWT stored in localStorage
   ═══════════════════════════════════════════════════════════════════════════ */

let TOKEN   = localStorage.getItem(TOKEN_KEY)   || "";
let USER_ID = localStorage.getItem(USER_KEY)    || "";

function authHeaders() {
  return TOKEN ? { "Authorization": `Bearer ${TOKEN}` } : {};
}

function handleUnauthorized() {
  TOKEN = "";
  USER_ID = "";
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
  location.reload();
}

// isRegisterMode controls whether the form submits to /register or /login
let isRegisterMode = false;

function initAuth() {
  const overlay     = $("login-overlay");
  const input       = $("login-input");
  const password    = $("login-password");
  const loginBtn    = $("login-btn");
  const toggleBtn   = $("toggle-mode-btn");
  const errorDiv    = $("auth-error");

  if (TOKEN && USER_ID) {
    overlay.classList.add("hidden");
    $("user-badge").textContent = USER_ID;
    return;
  }

  function setError(msg) {
    errorDiv.textContent = msg;
    errorDiv.style.display = msg ? "" : "none";
  }

  function setMode(register) {
    isRegisterMode = register;
    $("auth-title").textContent    = register ? "Create account" : "Sign in";
    $("auth-subtitle").textContent = register ? "Choose a username and password" : "Enter your credentials to continue";
    loginBtn.textContent           = register ? "Register" : "Sign in";
    toggleBtn.textContent          = register ? "Already have an account? Sign in" : "No account? Register";
    setError("");
  }

  toggleBtn.addEventListener("click", () => setMode(!isRegisterMode));

  async function doAuth() {
    const username = input.value.trim();
    const pwd      = password.value;
    if (!username) { setError("Username is required"); return; }
    if (pwd.length < 4) { setError("Password must be at least 4 characters"); return; }

    loginBtn.disabled = true;
    setError("");

    const url = isRegisterMode ? AUTH_REGISTER : AUTH_LOGIN;
    try {
      const res  = await fetch(url, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ username, password: pwd }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.detail || (res.status === 409 ? "Username taken" : "Authentication failed"));
        return;
      }
      TOKEN   = data.access_token;
      USER_ID = data.user_id;
      localStorage.setItem(TOKEN_KEY, TOKEN);
      localStorage.setItem(USER_KEY, USER_ID);
      overlay.classList.add("hidden");
      $("user-badge").textContent = USER_ID;
    } catch (err) {
      setError("Network error: " + err.message);
    } finally {
      loginBtn.disabled = false;
    }
  }

  loginBtn.addEventListener("click", doAuth);
  password.addEventListener("keydown", e => { if (e.key === "Enter") doAuth(); });
  input.addEventListener("keydown",   e => { if (e.key === "Enter") password.focus(); });
  input.focus();
}

function logout() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
  location.reload();
}

/* ═══════════════════════════════════════════════════════════════════════════
   UI helpers
   ═══════════════════════════════════════════════════════════════════════════ */

const $ = id => document.getElementById(id);

const ui = {
  chatArea:    $("chat-area"),
  messages:    $("messages"),
  welcome:     $("welcome"),
  input:       $("input"),
  sendBtn:     $("send-btn"),
  clearBtn:    $("clear-btn"),
  uploadBtn:   $("upload-btn"),
  fileInput:   $("file-input"),
  uploadToast: $("upload-toast"),
  statusDot:   $("status-dot"),
  charCount:   $("char-count"),
  latency:     $("latency"),
  userBadge:   $("user-badge"),

  setStatus(s /* online | loading | error */) {
    this.statusDot.className = `status-dot ${s}`;
  },

  scrollToBottom() {
    this.chatArea.scrollTop = this.chatArea.scrollHeight;
  },

  showWelcome(visible) {
    this.welcome.style.display = visible ? "" : "none";
  },

  updateCharCount(len) {
    this.charCount.textContent = `${len} / ${MAX_INPUT}`;
    this.charCount.classList.toggle("warn", len > MAX_INPUT * 0.85);
  },

  appendUserMessage(text) {
    this.showWelcome(false);
    const el = createMessage("user", escapeHtml(text));
    this.messages.appendChild(el);
    this.scrollToBottom();
    return el;
  },

  appendBotMessage() {
    const el = createMessage("bot", "");
    // Replace text content area with a div for live markdown updates
    const bubble = el.querySelector(".bubble");
    const content = document.createElement("div");
    content.className = "bubble-content";
    bubble.appendChild(content);
    this.messages.appendChild(el);
    this.scrollToBottom();
    return { el, bubble, content };
  },

  appendTypingIndicator() {
    const el = document.createElement("div");
    el.className = "message bot";
    el.id = "typing";
    el.innerHTML = `
      <div class="avatar">AI</div>
      <div class="bubble">
        <div class="typing-indicator">
          <span></span><span></span><span></span>
        </div>
      </div>`;
    this.messages.appendChild(el);
    this.scrollToBottom();
    return el;
  },

  removeTypingIndicator() {
    $("typing")?.remove();
  },

  showSources(bubble, sources) {
    if (!sources || sources.length === 0) return;
    const el = document.createElement("div");
    el.className = "sources";
    el.innerHTML = `<div class="sources-label">Sources</div>` +
      sources.map(s => `
        <div class="source-item">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
            <polyline points="14 2 14 8 20 8"/>
          </svg>
          <span>
            <strong>${escapeHtml(s.source)}</strong>
            ${s.section ? `· <em>${escapeHtml(s.section)}</em>` : ""}
            ${s.page    ? `· p. ${s.page}` : ""}
          </span>
        </div>`
      ).join("") ;
    bubble.appendChild(el);
  },

  showLatency(ms) {
    this.latency.textContent = ms ? `${ms} ms` : "";
  },

  setInputEnabled(enabled) {
    this.input.disabled    = !enabled;
    this.sendBtn.disabled  = !enabled || this.input.value.trim() === "";
    if (enabled) this.input.focus();
  },
};

/* ═══════════════════════════════════════════════════════════════════════════
   DOM construction
   ═══════════════════════════════════════════════════════════════════════════ */

function createMessage(role, htmlContent) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  el.innerHTML = `
    <div class="avatar">${role === "user" ? "You" : "AI"}</div>
    <div class="bubble">${htmlContent}</div>`;
  return el;
}

function escapeHtml(str) {
  return str.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
            .replace(/"/g,"&quot;").replace(/'/g,"&#039;");
}

function renderMarkdown(md) {
  if (typeof marked === "undefined") return escapeHtml(md);
  // Basic sanitisation: strip on* handlers and javascript: hrefs
  const html = marked.parse(md, { breaks: true });
  const tmp = document.createElement("div");
  tmp.innerHTML = html;
  tmp.querySelectorAll("*").forEach(el => {
    [...el.attributes].forEach(attr => {
      if (attr.name.startsWith("on") || (attr.name === "href" && attr.value.startsWith("javascript:"))) {
        el.removeAttribute(attr.name);
      }
    });
  });
  return tmp.innerHTML;
}

/* ═══════════════════════════════════════════════════════════════════════════
   SSE stream consumer
   ═══════════════════════════════════════════════════════════════════════════ */

/**
 * Parse SSE lines from a raw text chunk.
 * Handles partial-line buffering for robustness.
 */
function* parseSseChunk(buffer, newText) {
  buffer += newText;
  const lines = buffer.split("\n");
  // Last element may be partial; keep it in the buffer
  const partial = lines.pop();
  for (const line of lines) {
    if (line.startsWith("data: ")) {
      const raw = line.slice(6).trim();
      if (raw) {
        try { yield JSON.parse(raw); }
        catch { /* malformed line — skip */ }
      }
    }
  }
  return partial; // caller stores this as the new buffer
}

async function streamChat(message) {
  ui.setStatus("loading");
  ui.setInputEnabled(false);

  const indicator = ui.appendTypingIndicator();
  let   botNode   = null;
  let   rawMarkdown = "";
  let   buffer    = "";

  const payload = {
    message,
    session_id:           SESSION_ID + "_" + MODE,
    user_id:              activeUserId(),
    conversation_history: state.history.slice(),  // snapshot
  };

  try {
    const response = await fetch(API_URL, {
      method:  "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body:    JSON.stringify(payload),
      signal:  AbortSignal.timeout(30_000),
    });

    if (response.status === 401) { handleUnauthorized(); return; }
    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: "Server error" }));
      throw new Error(err.detail || `HTTP ${response.status}`);
    }

    const reader  = response.body.getReader();
    const decoder = new TextDecoder();
    let   sources = null;
    let   totalMs = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const text   = decoder.decode(value, { stream: true });
      const newBuf = buffer + text;
      const lines  = newBuf.split("\n");
      buffer       = lines.pop() ?? "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        let event;
        try { event = JSON.parse(line.slice(6)); }
        catch { continue; }

        switch (event.type) {
          case "token": {
            // Show bot bubble on first token, remove typing indicator
            if (!botNode) {
              ui.removeTypingIndicator();
              botNode = ui.appendBotMessage();
            }
            rawMarkdown += event.content;
            botNode.content.innerHTML = renderMarkdown(rawMarkdown);
            ui.scrollToBottom();
            break;
          }
          case "sources": {
            sources = event.sources;
            break;
          }
          case "metrics": {
            totalMs = event.metrics?.total_ms ?? null;
            break;
          }
          case "error": {
            ui.removeTypingIndicator();
            const errEl = createMessage("bot", `<div class="bubble-content error">${escapeHtml(event.message)}</div>`);
            errEl.querySelector(".bubble").classList.add("error");
            ui.messages.appendChild(errEl);
            ui.scrollToBottom();
            ui.setStatus("error");
            return;
          }
          case "done": {
            break;
          }
        }
      }
    }

    // Attach sources below the final answer
    if (botNode && sources) {
      ui.showSources(botNode.bubble, sources);
    }
    if (totalMs) ui.showLatency(totalMs);

    // Persist to conversation history (for multi-turn context)
    state.history.push({ role: "user",      content: message });
    state.history.push({ role: "assistant", content: rawMarkdown });

    ui.setStatus("online");

  } catch (err) {
    ui.removeTypingIndicator();
    if (!botNode) botNode = ui.appendBotMessage();
    botNode.content.innerHTML = `<em>Error: ${escapeHtml(err.message)}</em>`;
    botNode.bubble.classList.add("error");
    ui.setStatus("error");
    console.error("[Chat]", err);
  } finally {
    ui.setInputEnabled(true);
    state.streaming = false;
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   Document upload
   ═══════════════════════════════════════════════════════════════════════════ */

let _toastTimer = null;

function showToast(message, type /* success | error | loading */) {
  ui.uploadToast.textContent = message;
  ui.uploadToast.className = `upload-toast show ${type}`;
  clearTimeout(_toastTimer);
  if (type !== "loading") {
    _toastTimer = setTimeout(() => {
      ui.uploadToast.className = "upload-toast";
    }, 4000);
  }
}

async function uploadFile(file) {
  showToast(`Uploading ${file.name}…`, "loading");
  ui.uploadBtn.disabled = true;

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch(UPLOAD_URL, {
      method: "POST",
      body: form,
      headers: authHeaders(),
    });
    if (res.status === 401) { handleUnauthorized(); return; }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || `Upload failed (${res.status})`, "error");
    } else {
      showToast(`✓ ${file.name} — ${data.chunks} chunks ingested`, "success");
    }
  } catch (err) {
    showToast(`Upload error: ${err.message}`, "error");
  } finally {
    ui.uploadBtn.disabled = false;
    ui.fileInput.value = "";
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
   Event wiring
   ═══════════════════════════════════════════════════════════════════════════ */

function send() {
  const text = ui.input.value.trim();
  if (!text || state.streaming) return;
  if (text.length > MAX_INPUT) return;

  state.streaming = true;
  ui.input.value = "";
  ui.input.style.height = "auto";
  ui.updateCharCount(0);
  ui.showLatency(null);
  ui.appendUserMessage(text);
  streamChat(text);
}

ui.input.addEventListener("input", () => {
  // Auto-resize textarea
  ui.input.style.height = "auto";
  ui.input.style.height = Math.min(ui.input.scrollHeight, 160) + "px";
  const len = ui.input.value.length;
  ui.updateCharCount(len);
  ui.sendBtn.disabled = len === 0 || len > MAX_INPUT || state.streaming;
});

ui.input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

ui.sendBtn.addEventListener("click", send);

ui.uploadBtn.addEventListener("click", () => ui.fileInput.click());

ui.fileInput.addEventListener("change", async () => {
  const files = [...ui.fileInput.files];
  if (!files.length) return;
  if (files.length === 1) {
    await uploadFile(files[0]);
    return;
  }
  let totalChunks = 0;
  let errors = 0;
  for (const file of files) {
    showToast(`Uploading ${file.name}…`, "loading");
    ui.uploadBtn.disabled = true;
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(UPLOAD_URL, {
        method: "POST",
        body: form,
        headers: authHeaders(),
      });
      const data = await res.json();
      if (res.ok) totalChunks += data.chunks || 0;
      else errors++;
    } catch { errors++; }
  }
  ui.uploadBtn.disabled = false;
  ui.fileInput.value = "";
  if (errors) showToast(`Done — ${totalChunks} chunks ingested, ${errors} error(s)`, "error");
  else showToast(`✓ ${files.length} files — ${totalChunks} chunks ingested`, "success");
});

ui.clearBtn.addEventListener("click", () => {
  state.history   = [];
  ui.messages.innerHTML = "";
  ui.showWelcome(true);
  ui.showLatency(null);
  ui.setStatus("online");
  ui.input.focus();
});

$("logout-btn").addEventListener("click", logout);

/* ── Tab switching ─────────────────────────────────────────────────────────── */

function switchTab(mode) {
  if (mode === MODE) return;
  MODE = mode;

  // Update tab active state
  document.querySelectorAll(".tab").forEach(t => {
    t.classList.toggle("active", t.dataset.mode === mode);
  });

  // Reset conversation
  state.history = [];
  ui.messages.innerHTML = "";
  ui.showLatency(null);

  // Update welcome copy
  const w = WELCOME[mode];
  ui.welcome.querySelector("h2").textContent = w.heading;
  ui.welcome.querySelector("p").textContent  = w.sub;
  ui.showWelcome(true);

  // Update upload tooltip
  ui.uploadBtn.title = mode === "shared"
    ? "Upload to shared knowledge base"
    : "Upload to your personal documents";
}

$("tab-shared").addEventListener("click",   () => switchTab("shared"));
$("tab-personal").addEventListener("click", () => switchTab("personal"));

/* ── Boot ──────────────────────────────────────────────────────────────────── */

initAuth();

(async () => {
  try {
    const r = await fetch("/api/v1/health/ready");
    ui.setStatus(r.ok ? "online" : "error");
  } catch {
    ui.setStatus("error");
  }
  if (USER_ID) ui.input.focus();
})();
