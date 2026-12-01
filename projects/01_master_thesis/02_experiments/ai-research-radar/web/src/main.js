import {
  clearStoredToken,
  createRequestApi,
  deleteRequestApi,
  fetchAuthMe,
  fetchBootstrap,
  getStoredToken,
  loginWithMinda,
  savePaperToMindaApi,
  toggleBookmarkApi,
  triggerRadarJob,
  triggerThesisHunterJob
} from "./api.js";
import {
  formatTime,
  renderRadarCards,
  renderReportCards,
  renderReportModalContent,
  renderRequestCards
} from "./renderers.js";
import "./styles.css";
import { initThemeManager } from "./theme.js";

const USE_FIREBASE = Boolean(
  (import.meta.env.VITE_FIREBASE_API_KEY || "").trim() &&
    (import.meta.env.VITE_FIREBASE_PROJECT_ID || "").trim() &&
    (import.meta.env.VITE_FIREBASE_APP_ID || "").trim()
);

const OWNER_EMAIL = "darber3110@gmail.com";

const state = {
  user: null,
  radarItems: [],
  reports: [],
  requests: [],
  bookmarks: new Set(),
  savedMindaUrls: new Set(),
  thesisContext: null,
  filterCategory: "all",
  searchText: "",
  lastSyncAt: null,
  lastDataSignature: null,
  jobs: {
    radarRunning: false,
    researchRunning: false,
    lastRadarError: null,
    lastResearchError: null
  },
  pollTimer: null,
  unsubscribers: []
};

// --- Accessible Tabs Controller (follows modern-web-guidance `tabs`) ---
function initTabs() {
  const tablist = document.querySelector(".tablist");
  const tabs = Array.from(document.querySelectorAll('.tablist [role="tab"]'));
  const panels = Array.from(document.querySelectorAll('.panels-grid > [role="tabpanel"]'));

  function activateTab(targetTab, moveFocus = false) {
    const targetId = targetTab.id;
    for (let i = 0; i < tabs.length; i += 1) {
      const tab = tabs[i];
      const panel = panels[i];
      const isSelected = tab === targetTab;
      tab.ariaSelected = String(isSelected);
      tab.toggleAttribute("focusgroupstart", isSelected);
      if (panel && panel.getAttribute("aria-labelledby") === tab.id) {
        panel.hidden = isSelected ? false : "until-found";
        if (isSelected) {
          panel.setAttribute("tabindex", "0");
        } else {
          panel.removeAttribute("tabindex");
        }
      }
    }
    targetTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (moveFocus) targetTab.focus();
    const matchedPanel = panels.find((p) => p.getAttribute("aria-labelledby") === targetId);
    if (matchedPanel) matchedPanel.hidden = false;
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab, false));
    tab.addEventListener("keydown", (e) => {
      if (Object.hasOwn(HTMLElement.prototype, "focusGroup")) return;
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        activateTab(tabs[nextIdx], true);
      }
    });
  });

  panels.forEach((panel) => {
    panel.addEventListener("beforematch", () => {
      const ownerId = panel.getAttribute("aria-labelledby");
      const ownerTab = tabs.find((t) => t.id === ownerId);
      if (ownerTab) activateTab(ownerTab, false);
    });
  });

  return { activateTab, tablist };
}

// --- Modal Light-Dismiss Fallback (follows modern-web-guidance `light-dismiss-a-dialog`) ---
function setupLightDismissFallback(dialog) {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    const isDialogContent =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (isDialogContent) return;
    dialog.close();
  });
}

// --- Post-Interaction Validation & ARIA Sync (follows `validate-input-after-interaction`) ---
function initFormValidation() {
  const linkError = (el, shown) => {
    const errorId = el.dataset?.error;
    if (!errorId) return;
    const ids = (el.getAttribute("aria-describedby") || "")
      .split(/\s+/)
      .filter((id) => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
    else el.removeAttribute("aria-describedby");
  };

  const supportsUserInvalid = CSS.supports("selector(:user-invalid)");
  const dirtyState = new WeakMap();
  const flagged = new WeakSet();

  const syncAria = (el, allowShow = false) => {
    if (!el.matches?.("input, select, textarea") || !el.dataset?.error) return;
    let isInvalid = false;
    if (supportsUserInvalid) {
      isInvalid = el.matches(":user-invalid");
    } else if (allowShow) {
      isInvalid = !el.validity.valid;
      el.classList.toggle("user-invalid-fallback", isInvalid);
    }

    if (isInvalid) {
      el.setAttribute("aria-invalid", "true");
      linkError(el, true);
      flagged.add(el);
    } else if (flagged.has(el) || el.getAttribute("aria-invalid") === "true") {
      el.classList.remove("user-invalid-fallback");
      el.setAttribute("aria-invalid", "false");
      linkError(el, false);
      flagged.delete(el);
    }
  };

  document.addEventListener(
    "blur",
    (e) => {
      const el = e.target;
      if (!el?.dataset?.error) return;
      const st = dirtyState.get(el) || { interacted: false, blurred: false };
      st.blurred = true;
      dirtyState.set(el, st);
      if (supportsUserInvalid || st.interacted) syncAria(el, true);
    },
    true
  );

  document.addEventListener("input", (e) => {
    const el = e.target;
    if (!el?.dataset?.error) return;
    const st = dirtyState.get(el) || { interacted: false, blurred: false };
    st.interacted = true;
    dirtyState.set(el, st);
    if (supportsUserInvalid || st.blurred) syncAria(el, st.blurred);
  });

  document.addEventListener(
    "invalid",
    (e) => {
      const el = e.target;
      if (!el?.dataset?.error) return;
      dirtyState.set(el, { interacted: true, blurred: true });
      syncAria(el, true);
    },
    true
  );

  document.addEventListener(
    "reset",
    (e) => {
      const form = e.target;
      setTimeout(() => {
        for (const el of form.elements || []) {
          dirtyState.delete(el);
          el.classList.remove("user-invalid-fallback");
          if (el.dataset?.error) {
            el.setAttribute("aria-invalid", "false");
            linkError(el, false);
          }
        }
      });
    },
    true
  );
}

// --- Rendering Sync ---
const runRadarBtn = document.getElementById("run-radar-btn");
const runResearchBtn = document.getElementById("run-research-btn");
const radarJobStatusEl = document.getElementById("radar-job-status");
const thesisSyncBannerEl = document.getElementById("thesis-sync-banner");

function refreshUI() {
  const radarList = document.getElementById("radar-list");
  const reportList = document.getElementById("report-list");
  const requestList = document.getElementById("request-list");
  const syncStatus = document.getElementById("sync-status");

  const search = state.searchText.trim().toLowerCase();
  const filteredRadar = state.radarItems.filter((item) => {
    if (state.filterCategory === "saved") {
      if (!state.bookmarks.has(`radar_${item.itemId}`)) return false;
    } else if (state.filterCategory !== "all" && item.category !== state.filterCategory) {
      return false;
    }
    if (!search) return true;
    const haystack = `${item.title || ""} ${item.summary_vi || ""} ${(item.tags || []).join(" ")} ${item.source || ""}`.toLowerCase();
    return haystack.includes(search);
  });

  renderRadarCards(radarList, filteredRadar, state.bookmarks, handleToggleBookmark);
  renderReportCards(reportList, state.reports, state.bookmarks, openReportModal, handleToggleBookmark);
  renderRequestCards(requestList, state.requests, openReportById, handleDeleteRequest);

  if (runRadarBtn) {
    const busy = Boolean(state.jobs?.radarRunning);
    runRadarBtn.disabled = USE_FIREBASE || busy;
    runRadarBtn.textContent = busy ? "Đang quét nguồn & AI..." : "Quét Radar ngay";
    runRadarBtn.hidden = USE_FIREBASE;
  }

  if (runResearchBtn) {
    const busy = Boolean(state.jobs?.researchRunning);
    runResearchBtn.disabled = USE_FIREBASE || busy;
    runResearchBtn.textContent = busy ? "Đang săn & chắt lọc bài..." : "Săn bài báo hay nhất";
    runResearchBtn.hidden = USE_FIREBASE;
  }

  if (thesisSyncBannerEl) {
    const ctx = state.thesisContext;
    if (ctx && ctx.synced) {
      thesisSyncBannerEl.hidden = false;
      thesisSyncBannerEl.textContent = `🔗 Đã đồng bộ MINDA /research: ${ctx.existingPaperCount} bài cũ • ${ctx.gapCount} Research Gaps (${ctx.proposedModelName || "VLM-CBM"})`;
    } else {
      thesisSyncBannerEl.hidden = true;
    }
  }

  if (radarJobStatusEl) {
    if (state.jobs?.radarRunning) {
      radarJobStatusEl.textContent = "Đang thu thập HN, Hugging Face, GitHub & arXiv...";
    } else if (state.jobs?.lastRadarError) {
      radarJobStatusEl.textContent = `Cảnh báo quét gần nhất: ${state.jobs.lastRadarError}`;
    } else {
      radarJobStatusEl.textContent = "Tự quét HN, Hugging Face, GitHub & arXiv mỗi 3 giờ";
    }
  }

  if (state.jobs?.radarRunning || state.jobs?.researchRunning) {
    syncStatus.textContent = "Đang xử lý tác vụ AI trên VPS...";
  } else if (state.lastSyncAt) {
    syncStatus.textContent = `VPS 24/7 • Cập nhật ${formatTime(state.lastSyncAt)}`;
  } else {
    syncStatus.textContent = USE_FIREBASE ? "Realtime • Đã kết nối Firestore" : "VPS 24/7 • Sẵn sàng";
  }
}

// --- Modal Dialogs ---
const reportDialog = document.getElementById("report-dialog");
const settingsDialog = document.getElementById("settings-dialog");

function openReportModal(report) {
  document.getElementById("dialog-report-meta").textContent = `${
    report.mode === "thesis"
      ? "Săn bài báo Luận văn"
      : report.depth === "quick"
      ? "Báo cáo nhanh"
      : "Hội đồng 4 chuyên gia"
  } · ${formatTime(report.createdAt)}`;
  document.getElementById("dialog-report-title").textContent = report.topic || "Chi tiết báo cáo";
  renderReportModalContent(
    document.getElementById("dialog-report-body"),
    report,
    state.savedMindaUrls,
    handleSavePaperToMinda
  );
  reportDialog.showModal();
}

async function handleSavePaperToMinda({ url, pillar, venue }) {
  return savePaperToMindaApi({ url, pillar, venue });
}

function openReportById(reportId) {
  const found = state.reports.find((r) => r.reportId === reportId);
  if (found) {
    openReportModal(found);
  } else {
    document.getElementById("tab-research")?.click();
  }
}

// --- Polling & Self-Hosted Data Sync ---
function stopPolling() {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function hasActiveWork() {
  return (
    Boolean(state.jobs?.radarRunning) ||
    Boolean(state.jobs?.researchRunning) ||
    state.requests.some((r) => r.status === "pending" || r.status === "running")
  );
}

function scheduleNextPoll() {
  stopPolling();
  if (USE_FIREBASE || !state.user) return;
  if (document.visibilityState === "hidden") return;
  const delayMs = hasActiveWork() ? 4000 : 15000;
  state.pollTimer = setTimeout(async () => {
    await refreshFromApi();
    scheduleNextPoll();
  }, delayMs);
}

async function refreshFromApi() {
  try {
    const data = await fetchBootstrap();
    const sig = JSON.stringify({
      v: data.version,
      j: data.jobs,
      r: data.meta?.radar?.lastRunAt,
      t: data.meta?.research?.lastRunAt
    });
    if (sig === state.lastDataSignature) return;
    state.lastDataSignature = sig;
    state.radarItems = Array.isArray(data.radarItems) ? data.radarItems : [];
    state.reports = Array.isArray(data.reports) ? data.reports : [];
    state.requests = Array.isArray(data.requests) ? data.requests : [];
    state.bookmarks = new Set(Array.isArray(data.bookmarks) ? data.bookmarks : []);
    state.thesisContext = data.thesisContext || null;
    state.jobs = data.jobs || state.jobs;
    state.lastSyncAt = data.meta?.radar?.lastRunAt || data.meta?.research?.lastRunAt || new Date().toISOString();
    refreshUI();
  } catch (err) {
    if (err?.status === 401 || err?.status === 403) {
      if (err?.status === 401) clearStoredToken();
      await initAuth();
    }
  }
}

// --- Bookmarks & Requests ---
async function handleToggleBookmark(itemType, itemId, title, url) {
  const key = `${itemType}_${itemId}`;
  if (!USE_FIREBASE) {
    const res = await toggleBookmarkApi(itemType, itemId, title, url);
    state.bookmarks = new Set(Array.isArray(res.bookmarks) ? res.bookmarks : []);
    refreshUI();
    return;
  }
  const { db } = await import("./firebase.js");
  const { deleteDoc, doc, serverTimestamp, setDoc } = await import("firebase/firestore");
  if (!db) return;
  const ref = doc(db, "bookmarks", key);
  if (state.bookmarks.has(key)) {
    await deleteDoc(ref);
  } else {
    await setDoc(ref, {
      itemType,
      itemId: String(itemId).slice(0, 128),
      title: String(title || "Đã lưu").slice(0, 300),
      url: String(url || "").slice(0, 1000),
      savedAt: serverTimestamp()
    });
  }
}

async function handleDeleteRequest(reqId) {
  if (!USE_FIREBASE) {
    await deleteRequestApi(reqId);
    state.requests = state.requests.filter((r) => r.id !== reqId);
    refreshUI();
    return;
  }
  const { db } = await import("./firebase.js");
  const { deleteDoc, doc } = await import("firebase/firestore");
  if (!db) return;
  await deleteDoc(doc(db, "research_requests", reqId));
}

// --- Optional Legacy Firebase Listeners (only when VITE_FIREBASE_* env set) ---
function detachSubscriptions() {
  stopPolling();
  while (state.unsubscribers.length) {
    const unsub = state.unsubscribers.pop();
    try {
      unsub();
    } catch {
      // ignore
    }
  }
}

async function attachRealtimeListeners() {
  detachSubscriptions();
  const { db } = await import("./firebase.js");
  if (!db) return;
  const { collection, doc, limit, onSnapshot, orderBy, query } = await import("firebase/firestore");

  const radarQ = query(collection(db, "radar_items"), orderBy("publishedAt", "desc"), limit(60));
  state.unsubscribers.push(
    onSnapshot(radarQ, (snap) => {
      state.radarItems = snap.docs.map((d) => ({ itemId: d.id, ...d.data() }));
      refreshUI();
    })
  );

  const reportQ = query(collection(db, "research_reports"), orderBy("createdAt", "desc"), limit(30));
  state.unsubscribers.push(
    onSnapshot(reportQ, (snap) => {
      state.reports = snap.docs.map((d) => ({ reportId: d.id, ...d.data() }));
      refreshUI();
    })
  );

  const reqQ = query(collection(db, "research_requests"), orderBy("createdAt", "desc"), limit(20));
  state.unsubscribers.push(
    onSnapshot(reqQ, (snap) => {
      state.requests = snap.docs.map((d) => ({ id: d.id, ...d.data() }));
      refreshUI();
    })
  );

  const bookmarkQ = query(collection(db, "bookmarks"), orderBy("savedAt", "desc"), limit(100));
  state.unsubscribers.push(
    onSnapshot(bookmarkQ, (snap) => {
      state.bookmarks = new Set(snap.docs.map((d) => d.id));
      refreshUI();
    })
  );

  state.unsubscribers.push(
    onSnapshot(doc(db, "system_meta", "radar_status"), (snap) => {
      if (snap.exists()) {
        state.lastSyncAt = snap.data().lastRunAt || null;
        refreshUI();
      }
    })
  );
}

// --- Auth State Transitions ---
const authGate = document.getElementById("auth-gate");
const appMain = document.getElementById("app-main");
const authMsg = document.getElementById("auth-message");
const loginForm = document.getElementById("minda-login-form");
const loginFeedback = document.getElementById("login-feedback");
const signInBtn = document.getElementById("google-signin-btn");
const signOutWrongBtn = document.getElementById("signout-wrong-user-btn");
const accountInfo = document.getElementById("account-info");

function showAuthGate(message, wrongAccount = false) {
  detachSubscriptions();
  state.user = null;
  state.lastDataSignature = null;
  state.radarItems = [];
  state.reports = [];
  state.requests = [];
  authGate.hidden = false;
  appMain.hidden = true;
  authMsg.textContent = message;
  signOutWrongBtn.hidden = !wrongAccount;
  loginForm.hidden = USE_FIREBASE || wrongAccount;
  signInBtn.hidden = !USE_FIREBASE || wrongAccount;
  document.getElementById("sync-status").textContent = wrongAccount ? "Từ chối quyền truy cập" : "Chờ đăng nhập";
}

async function initAuth() {
  detachSubscriptions();

  if (!USE_FIREBASE) {
    signInBtn.hidden = true;
    loginForm.hidden = false;

    const token = getStoredToken();
    if (!token) {
      showAuthGate(`Đăng nhập bằng tài khoản ${OWNER_EMAIL} để truy cập AI Research Radar.`);
      accountInfo.textContent = "Chưa đăng nhập";
      return;
    }

    try {
      const me = await fetchAuthMe();
      if (!me?.authenticated) {
        clearStoredToken();
        showAuthGate(`Phiên đăng nhập MINDA đã hết hạn hoặc chưa đăng nhập. Vui lòng đăng nhập bằng ${OWNER_EMAIL}.`);
        accountInfo.textContent = "Chưa đăng nhập";
        return;
      }
      if (!me.authorized) {
        showAuthGate(
          `Tài khoản ${me.user?.email || "(ẩn)"} không có quyền truy cập. Chỉ tài khoản ${OWNER_EMAIL} mới được phép sử dụng AI Research Radar.`,
          true
        );
        accountInfo.textContent = `Từ chối quyền: ${me.user?.email || ""}`;
        return;
      }

      state.user = me.user;
      authGate.hidden = true;
      appMain.hidden = false;
      accountInfo.textContent = `Đã đăng nhập: ${me.user.email || OWNER_EMAIL}`;
      await refreshFromApi();
      scheduleNextPoll();
    } catch {
      showAuthGate("Không kết nối được máy chủ xác thực. Vui lòng thử lại sau ít phút.");
      accountInfo.textContent = "Mất kết nối API";
    }
    return;
  }

  const fb = await import("./firebase.js");
  fb.getRedirectResult(fb.auth).catch(() => {});
  fb.onAuthStateChanged(fb.auth, (user) => {
    state.user = user;
    if (!user) {
      showAuthGate(`Vui lòng đăng nhập bằng Google (${fb.OWNER_EMAIL}) để xem tin tức và báo cáo riêng tư.`);
      accountInfo.textContent = "Chưa đăng nhập";
      return;
    }
    const email = (user.email || "").toLowerCase();
    if (!user.emailVerified || email !== fb.OWNER_EMAIL) {
      showAuthGate(
        `Tài khoản ${user.email || "(ẩn)"} không khớp chủ sở hữu (${fb.OWNER_EMAIL}). Vui lòng đổi đúng tài khoản.`,
        true
      );
      accountInfo.textContent = `Từ chối quyền: ${user.email}`;
      return;
    }
    authGate.hidden = true;
    appMain.hidden = false;
    accountInfo.textContent = `Đã đăng nhập: ${user.email}`;
    attachRealtimeListeners();
    refreshUI();
  });
}

// --- Event Listeners ---
function bindEvents() {
  document.getElementById("radar-search").addEventListener("input", (e) => {
    state.searchText = e.target.value;
    refreshUI();
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      state.filterCategory = btn.dataset.filter || "all";
      refreshUI();
    });
  });

  const pwInput = document.getElementById("login-password");
  const togglePwBtn = document.getElementById("toggle-login-password");
  togglePwBtn.addEventListener("click", () => {
    const showing = pwInput.type === "text";
    pwInput.type = showing ? "password" : "text";
    togglePwBtn.setAttribute("aria-pressed", String(!showing));
    togglePwBtn.setAttribute("aria-label", showing ? "Hiện mật khẩu" : "Ẩn mật khẩu");
    togglePwBtn.textContent = showing ? "Hiện" : "Ẩn";
  });

  loginForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const emailEl = document.getElementById("login-email");
    const submitBtn = document.getElementById("minda-login-btn");

    if (!loginForm.reportValidity()) {
      const firstInvalid = loginForm.querySelector(":invalid");
      if (firstInvalid) firstInvalid.focus();
      return;
    }

    loginFeedback.classList.remove("is-error");
    loginFeedback.textContent = "Đang xác thực tài khoản MINDA...";
    submitBtn.disabled = true;
    try {
      await loginWithMinda(emailEl.value, pwInput.value);
      pwInput.value = "";
      loginFeedback.textContent = "";
      await initAuth();
    } catch (err) {
      loginFeedback.classList.add("is-error");
      loginFeedback.textContent = err?.message || "Đăng nhập thất bại.";
      emailEl.focus();
    } finally {
      submitBtn.disabled = false;
    }
  });

  runRadarBtn.addEventListener("click", async () => {
    if (USE_FIREBASE) return;
    state.jobs = { ...state.jobs, radarRunning: true };
    refreshUI();
    try {
      const res = await triggerRadarJob();
      state.jobs = res.jobs || state.jobs;
    } catch (err) {
      state.jobs = { ...state.jobs, radarRunning: false, lastRadarError: err.message };
    }
    refreshUI();
    scheduleNextPoll();
  });

  runResearchBtn.addEventListener("click", async () => {
    if (USE_FIREBASE) return;
    state.jobs = { ...state.jobs, researchRunning: true };
    refreshUI();
    try {
      const res = await triggerThesisHunterJob();
      state.jobs = res.jobs || state.jobs;
    } catch (err) {
      state.jobs = { ...state.jobs, researchRunning: false, lastResearchError: err.message };
    }
    refreshUI();
    scheduleNextPoll();
  });

  const reqForm = document.getElementById("request-form");
  reqForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const topicEl = document.getElementById("req-topic");
    const focusEl = document.getElementById("req-focus");
    const depthEl = document.getElementById("req-depth");
    const feedbackEl = document.getElementById("req-feedback");

    if (!reqForm.reportValidity()) {
      const firstInvalid = reqForm.querySelector(":invalid");
      if (firstInvalid) firstInvalid.focus();
      return;
    }

    const topic = topicEl.value.trim();
    const focus = focusEl.value.trim();
    const depth = depthEl.value === "quick" ? "quick" : "deep";

    const submitBtn = document.getElementById("req-submit-btn");
    feedbackEl.classList.remove("is-error");
    submitBtn.disabled = true;
    try {
      if (!USE_FIREBASE) {
        const res = await createRequestApi(topic, focus, depth);
        if (res.request) state.requests.unshift(res.request);
        if (res.jobs) state.jobs = res.jobs;
        topicEl.value = "";
        focusEl.value = "";
        feedbackEl.textContent = "Đã gửi yêu cầu! Hội đồng AI trên VPS đang bắt đầu phân tích (~1–2 phút).";
        refreshUI();
        scheduleNextPoll();
      } else {
        const { db } = await import("./firebase.js");
        const { addDoc, collection, serverTimestamp } = await import("firebase/firestore");
        if (!db || !state.user?.email) return;
        await addDoc(collection(db, "research_requests"), {
          topic,
          focus,
          depth,
          status: "pending",
          createdAt: serverTimestamp(),
          requestedBy: state.user.email
        });
        topicEl.value = "";
        focusEl.value = "";
        feedbackEl.textContent = "Đã gửi yêu cầu lên Firestore!";
      }
    } catch (err) {
      feedbackEl.classList.add("is-error");
      feedbackEl.textContent = `Không gửi được yêu cầu: ${err.message}`;
    } finally {
      submitBtn.disabled = false;
    }
  });

  signInBtn.addEventListener("click", async () => {
    if (!USE_FIREBASE) return;
    const fb = await import("./firebase.js");
    if (!fb.auth) return;
    const provider = new fb.GoogleAuthProvider();
    try {
      await fb.signInWithPopup(fb.auth, provider);
    } catch (err) {
      if (err?.code === "auth/popup-blocked" || err?.code === "auth/operation-not-supported-in-this-environment") {
        await fb.signInWithRedirect(fb.auth, provider);
      } else {
        authMsg.textContent = `Lỗi đăng nhập: ${err.message}`;
      }
    }
  });

  const doSignOut = async () => {
    if (!USE_FIREBASE) {
      clearStoredToken();
      await initAuth();
      return;
    }
    const fb = await import("./firebase.js");
    if (fb.auth) await fb.signOut(fb.auth);
  };

  signOutWrongBtn.addEventListener("click", doSignOut);
  document.getElementById("logout-btn").addEventListener("click", async () => {
    settingsDialog.close();
    await doSignOut();
  });

  document.getElementById("open-settings-btn").addEventListener("click", () => settingsDialog.showModal());
  document.getElementById("close-settings-dialog").addEventListener("click", () => settingsDialog.close());
  document.getElementById("footer-close-settings").addEventListener("click", () => settingsDialog.close());
  document.getElementById("close-report-dialog").addEventListener("click", () => reportDialog.close());
  document.getElementById("footer-close-report").addEventListener("click", () => reportDialog.close());

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && !USE_FIREBASE && state.user) {
      refreshFromApi().then(scheduleNextPoll);
    } else if (document.visibilityState === "hidden") {
      stopPolling();
    }
  });
}

// --- Boot ---
initThemeManager();
initTabs();
initFormValidation();
setupLightDismissFallback(reportDialog);
setupLightDismissFallback(settingsDialog);
bindEvents();
initAuth();

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}
