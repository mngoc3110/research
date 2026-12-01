/**
 * Tri-state color scheme preference controller (System / Light / Dark)
 * Synchronized with <meta name="color-scheme">, localStorage, and cross-tab storage events.
 */

const STORAGE_KEY = "color-scheme";

export function getStoredThemeChoice() {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    return val === "light" || val === "dark" ? val : "system";
  } catch {
    return "system";
  }
}

export function applyThemeChoice(choice) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const metaValue = choice === "light" || choice === "dark" ? choice : "light dark";
  if (meta) {
    meta.content = metaValue;
  }
  try {
    if (choice === "light" || choice === "dark") {
      localStorage.setItem(STORAGE_KEY, choice);
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Storage blocked
  }
  syncThemeControls(choice);
}

export function syncThemeControls(choice = getStoredThemeChoice()) {
  const buttons = document.querySelectorAll(".theme-opt-btn");
  for (const btn of buttons) {
    const isSelected = btn.dataset.themeChoice === choice;
    btn.setAttribute("aria-pressed", String(isSelected));
  }

  const note = document.getElementById("theme-system-note");
  if (note) {
    const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    if (choice === "system") {
      note.textContent = sysDark ? "Đang dùng mặc định hệ thống (Tối)" : "Đang dùng mặc định hệ thống (Sáng)";
    } else if (choice === "dark") {
      note.textContent = "Đang ghim chế độ Tối";
    } else {
      note.textContent = "Đang ghim chế độ Sáng";
    }
  }
}

export function initThemeManager() {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", () => syncThemeControls());

  window.addEventListener("storage", (e) => {
    if (e.key === STORAGE_KEY) {
      const next = e.newValue === "light" || e.newValue === "dark" ? e.newValue : "system";
      const meta = document.querySelector('meta[name="color-scheme"]');
      if (meta) meta.content = next === "system" ? "light dark" : next;
      syncThemeControls(next);
    }
  });

  document.querySelectorAll(".theme-opt-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyThemeChoice(btn.dataset.themeChoice || "system");
    });
  });

  syncThemeControls();
}
