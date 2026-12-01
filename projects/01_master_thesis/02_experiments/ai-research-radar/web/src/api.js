/**
 * Self-hosted FastAPI + MINDA JWT API client for AI Research Radar.
 */

const TOKEN_STORAGE_KEY = "minda_token";

export function getStoredToken() {
  try {
    return (localStorage.getItem(TOKEN_STORAGE_KEY) || "").trim();
  } catch {
    return "";
  }
}

export function setStoredToken(token) {
  try {
    if (token) {
      localStorage.setItem(TOKEN_STORAGE_KEY, token);
    }
  } catch {
    // ignore storage blocked
  }
}

export function clearStoredToken() {
  try {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore
  }
}

async function apiRequest(path, options = {}) {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (options.body && !(options.body instanceof URLSearchParams) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(path, {
    ...options,
    headers
  });

  const text = await resp.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }

  if (!resp.ok) {
    const err = new Error((data && (data.detail || data.message)) || `HTTP ${resp.status}`);
    err.status = resp.status;
    throw err;
  }

  return data;
}

export async function loginWithMinda(email, password) {
  const body = new URLSearchParams();
  body.set("username", email.trim());
  body.set("password", password);

  const resp = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body
  });

  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data?.access_token) {
    const err = new Error(data?.detail || "Email hoặc mật khẩu chưa đúng.");
    err.status = resp.status;
    throw err;
  }

  setStoredToken(data.access_token);
  return data;
}

export function fetchAuthMe() {
  return apiRequest("./api/auth/me", { method: "GET", cache: "no-store" });
}

export function fetchBootstrap() {
  return apiRequest("./api/bootstrap", { method: "GET", cache: "no-store" });
}

export function toggleBookmarkApi(itemType, itemId, title, url) {
  return apiRequest("./api/bookmarks/toggle", {
    method: "POST",
    body: JSON.stringify({
      itemType,
      itemId: String(itemId).slice(0, 128),
      title: String(title || "Đã lưu").slice(0, 300),
      url: String(url || "").slice(0, 1000)
    })
  });
}

export function createRequestApi(topic, focus, depth) {
  return apiRequest("./api/requests", {
    method: "POST",
    body: JSON.stringify({ topic, focus, depth })
  });
}

export function deleteRequestApi(reqId) {
  return apiRequest(`./api/requests/${encodeURIComponent(reqId)}`, {
    method: "DELETE"
  });
}

export function triggerRadarJob() {
  return apiRequest("./api/jobs/run-radar", { method: "POST" });
}

export function triggerThesisHunterJob() {
  return apiRequest("./api/jobs/run-thesis-hunter", { method: "POST" });
}

export function triggerDailyResearchJob() {
  return triggerThesisHunterJob();
}

export function savePaperToMindaApi({ url, pillar, venue }) {
  return apiRequest("/api/research/papers/from-url", {
    method: "POST",
    body: JSON.stringify({
      url,
      read_status: "unread",
      pillar: String(pillar || "AI Radar đề xuất").slice(0, 240),
      venue: String(venue || "").slice(0, 240),
      auto_summarize: true
    })
  });
}
