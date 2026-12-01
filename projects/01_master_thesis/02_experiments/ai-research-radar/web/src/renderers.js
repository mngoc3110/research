/**
 * Safe DOM builders (zero untrusted innerHTML; strict http/https URL allowlist).
 */

export function safeUrl(raw) {
  if (!raw || typeof raw !== "string") return "";
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.href;
    }
  } catch {
    return "";
  }
  return "";
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "className") {
      node.className = v;
    } else if (k === "textContent") {
      node.textContent = v;
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        node.dataset[dk] = String(dv);
      }
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  const childList = Array.isArray(children) ? children : [children];
  for (const child of childList) {
    if (child === null || child === undefined) continue;
    if (typeof child === "string") {
      node.appendChild(document.createTextNode(child));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

export function formatTime(value) {
  if (!value) return "Vừa cập nhật";
  let dateObj = null;
  if (typeof value === "object" && typeof value.toDate === "function") {
    dateObj = value.toDate();
  } else if (typeof value === "string" || typeof value === "number") {
    dateObj = new Date(value);
  }
  if (!dateObj || Number.isNaN(dateObj.getTime())) return "Vừa cập nhật";

  const diffMin = Math.round((Date.now() - dateObj.getTime()) / 60000);
  if (diffMin < 1) return "Vừa xong";
  if (diffMin < 60) return `${diffMin} phút trước`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr < 24) return `${diffHr} giờ trước`;
  return dateObj.toLocaleDateString("vi-VN", { day: "2-digit", month: "2-digit" });
}

const CATEGORY_LABELS = {
  news: "Tin AI",
  repo: "Repo Hot",
  paper: "Paper"
};

export function renderRadarCards(container, items, bookmarkedIds, onToggleBookmark) {
  container.replaceChildren();
  if (!items.length) {
    container.appendChild(
      el("div", {
        className: "empty-state",
        textContent: "Chưa có mục nào khớp bộ lọc hiện tại."
      })
    );
    return;
  }

  for (const item of items) {
    const bookmarkKey = `radar_${item.itemId}`;
    const isSaved = bookmarkedIds.has(bookmarkKey);
    const verifiedHref = safeUrl(item.url);

    const tags = Array.isArray(item.tags) ? item.tags.slice(0, 5) : [];
    const bookmarkBtn = el("button", {
      type: "button",
      className: "bookmark-btn",
      "aria-pressed": String(isSaved),
      textContent: isSaved ? "Đã lưu ★" : "Lưu ☆"
    });
    bookmarkBtn.addEventListener("click", () => onToggleBookmark("radar", item.itemId, item.title, item.url));

    const actions = [
      verifiedHref
        ? el("a", {
            className: "card-link-btn",
            href: verifiedHref,
            target: "_blank",
            rel: "noopener noreferrer",
            textContent: "Mở nguồn gốc ↗"
          })
        : el("span", { className: "tag-pill", textContent: "Không có URL" }),
      bookmarkBtn
    ];

    const card = el("article", { className: "feed-card" }, [
      el("div", { className: "card-meta-row" }, [
        el("span", {
          className: "cat-badge",
          textContent: `${CATEGORY_LABELS[item.category] || "AI"} • ${item.source || ""}`
        }),
        el("span", {
          textContent: [item.metrics_text, formatTime(item.publishedAt)].filter(Boolean).join(" · ")
        })
      ]),
      el("h3", { className: "card-title", textContent: item.title || "" }),
      el("p", { className: "card-summary", textContent: item.summary_vi || "" }),
      item.why_it_matters
        ? el("p", { className: "card-why", textContent: `Giá trị: ${item.why_it_matters}` })
        : null,
      tags.length
        ? el(
            "div",
            { className: "tag-row" },
            tags.map((t) => el("span", { className: "tag-pill", textContent: `#${t}` }))
          )
        : null,
      el("div", { className: "card-actions" }, actions)
    ]);

    container.appendChild(card);
  }
}

function truncateText(text, maxLen = 120) {
  const s = String(text || "").trim();
  if (s.length <= maxLen) return s;
  return `${s.slice(0, maxLen - 1).trimEnd()}…`;
}

export function renderReportCards(container, reports, bookmarkedIds, onOpenReport, onToggleBookmark) {
  container.replaceChildren();
  if (!reports.length) {
    container.appendChild(
      el("div", {
        className: "empty-state",
        textContent: "Chưa có báo cáo nào. Bấm \"Săn bài báo hay nhất\" để Agent quét & chắt lọc ngay!"
      })
    );
    return;
  }

  for (const report of reports) {
    const bookmarkKey = `report_${report.reportId}`;
    const isSaved = bookmarkedIds.has(bookmarkKey);
    const papers = Array.isArray(report.cited_papers) ? report.cited_papers : [];
    const paperCount = papers.length;

    const readBtn = el("button", {
      type: "button",
      className: "card-link-btn",
      textContent: `Xem Top ${paperCount} bài hay nhất & phân tích`
    });
    readBtn.style.border = "0";
    readBtn.style.cursor = "pointer";
    readBtn.addEventListener("click", () => onOpenReport(report));

    const saveBtn = el("button", {
      type: "button",
      className: "bookmark-btn",
      "aria-pressed": String(isSaved),
      textContent: isSaved ? "Đã lưu ★" : "Lưu ☆"
    });
    saveBtn.addEventListener("click", () =>
      onToggleBookmark("report", report.reportId, report.topic, "")
    );

    const isThesis = report.mode === "thesis";
    const metaLabel = isThesis
      ? "Săn bài báo Luận văn"
      : report.depth === "quick"
      ? "Báo cáo Nhanh"
      : "Hội đồng Chuyên sâu";

    const statParts = [];
    if (report.candidates_scanned > 0) statParts.push(`Quét ${report.candidates_scanned}`);
    if (report.excluded_existing_count > 0) statParts.push(`Loại ${report.excluded_existing_count} bài cũ`);
    statParts.push(formatTime(report.createdAt));

    const previewItems = papers.slice(0, 3).map((cp) => {
      const scoreTag = cp.novelty_score ? `[${cp.novelty_score}/10] ` : "";
      const tech = cp.cool_technology ? truncateText(cp.cool_technology, 115) : truncateText(cp.key_contribution, 115);
      return el("div", { className: "curated-mini-item" }, [
        el("div", {
          className: "curated-mini-title",
          textContent: `${scoreTag}${cp.title || ""}`
        }),
        tech
          ? el("div", {
              className: "curated-mini-tech",
              textContent: `⚡ ${tech}`
            })
          : null
      ]);
    });

    const card = el("article", { className: "feed-card" }, [
      el("div", { className: "card-meta-row" }, [
        el("span", { className: "cat-badge", textContent: metaLabel }),
        el("span", { textContent: statParts.join(" · ") })
      ]),
      el("h3", { className: "card-title", textContent: report.topic || "" }),
      el("p", { className: "card-summary", textContent: report.executive_summary || "" }),
      previewItems.length ? el("div", { className: "curated-mini-list" }, previewItems) : null,
      Array.isArray(report.tags) && report.tags.length
        ? el(
            "div",
            { className: "tag-row" },
            report.tags.slice(0, 5).map((t) => el("span", { className: "tag-pill", textContent: `#${t}` }))
          )
        : null,
      el("div", { className: "card-actions" }, [readBtn, saveBtn])
    ]);

    container.appendChild(card);
  }
}

export function renderReportModalContent(container, report, savedMindaUrls = new Set(), onSaveToMinda = null) {
  container.replaceChildren();

  if (report.executive_summary) {
    container.appendChild(
      el("section", { className: "expert-block" }, [
        el("h3", { textContent: "Tóm tắt điều hành (Chủ tọa)" }),
        el("p", { textContent: report.executive_summary })
      ])
    );
  }

  // Highlighted Top Curated Papers FIRST for immediate scanning
  if (Array.isArray(report.cited_papers) && report.cited_papers.length) {
    const curatedCards = report.cited_papers.map((cp) => {
      const href = safeUrl(cp.url);
      const codeHref = safeUrl(cp.code_url);
      const gaps = Array.isArray(cp.gap_tags) ? cp.gap_tags.slice(0, 4) : [];

      const badgeRow = el("div", { className: "curated-badges" }, [
        cp.novelty_score > 0
          ? el("span", { className: "score-pill", textContent: `⭐ ${cp.novelty_score}/10` })
          : null,
        ...gaps.map((g) => el("span", { className: "gap-pill", textContent: g })),
        cp.venue_year ? el("span", { className: "tag-pill", textContent: cp.venue_year }) : null
      ]);

      const actionButtons = [];
      if (href) {
        actionButtons.push(
          el("a", {
            className: "card-link-btn",
            href,
            target: "_blank",
            rel: "noopener noreferrer",
            textContent: "Mở bài báo ↗"
          })
        );
      }
      if (codeHref) {
        actionButtons.push(
          el("a", {
            className: "card-link-btn",
            href: codeHref,
            target: "_blank",
            rel: "noopener noreferrer",
            textContent: "Code GitHub ↗"
          })
        );
      }

      const saveStatusNote = el("p", { className: "save-note", hidden: true });
      if (onSaveToMinda && href) {
        const alreadySaved = savedMindaUrls.has(href);
        const saveBtn = el("button", {
          type: "button",
          className: "save-minda-btn",
          disabled: alreadySaved,
          textContent: alreadySaved ? "✅ Đã lưu vào /research" : "+ Lưu vào Nghiên cứu (MINDA)"
        });
        saveBtn.addEventListener("click", async () => {
          saveBtn.disabled = true;
          saveBtn.textContent = "Đang trích xuất & lưu...";
          saveStatusNote.hidden = true;
          saveStatusNote.classList.remove("is-error");
          try {
            await onSaveToMinda({
              url: href,
              pillar: gaps.length ? gaps.join(" · ") : "AI Radar đề xuất",
              venue: cp.venue_year || ""
            });
            savedMindaUrls.add(href);
            saveBtn.textContent = "✅ Đã lưu vào /research";
          } catch (err) {
            saveBtn.disabled = false;
            saveBtn.textContent = "+ Thử lưu lại vào MINDA";
            saveStatusNote.textContent = err?.message || "Không lưu được từ URL (hãy mở bài báo và tải PDF lên /research).";
            saveStatusNote.classList.add("is-error");
            saveStatusNote.hidden = false;
          }
        });
        actionButtons.push(saveBtn);
      }

      return el("div", { className: "curated-paper-card" }, [
        badgeRow,
        href
          ? el("a", {
              className: "citation-link",
              href,
              target: "_blank",
              rel: "noopener noreferrer",
              textContent: cp.title || ""
            })
          : el("span", { className: "citation-link", textContent: cp.title || "" }),
        cp.cool_technology
          ? el("p", { className: "curated-detail", textContent: `⚡ Công nghệ hay ho nhất: ${cp.cool_technology}` })
          : null,
        cp.thesis_fit || cp.key_contribution
          ? el("p", {
              className: "curated-detail",
              textContent: `🎯 Áp dụng cho luận văn: ${cp.thesis_fit || cp.key_contribution}`
            })
          : null,
        cp.gpu_feasibility
          ? el("p", { className: "curated-detail", textContent: `💻 Khả năng chạy GPU: ${cp.gpu_feasibility}` })
          : null,
        actionButtons.length ? el("div", { className: "curated-actions" }, actionButtons) : null,
        saveStatusNote
      ]);
    });

    container.appendChild(
      el("section", { className: "expert-block" }, [
        el("h3", { textContent: `🏆 Top bài báo chắt lọc & Công nghệ hay ho nhất (${report.cited_papers.length})` }),
        ...curatedCards
      ])
    );
  }

  if (Array.isArray(report.synthesis_actions) && report.synthesis_actions.length) {
    container.appendChild(
      el("section", { className: "expert-block" }, [
        el("h3", { textContent: "Đề xuất hành động cụ thể" }),
        el(
          "ul",
          {},
          report.synthesis_actions.map((step) => el("li", { textContent: step }))
        )
      ])
    );
  }

  const deepBlocks = [
    ["Giáo sư đầu ngành (Lý thuyết & Research Gaps)", report.professor_analysis],
    ["Kỹ sư trưởng AI (Kiến trúc, Code & GPU)", report.engineer_analysis],
    ["Phản biện (Điểm yếu & Rủi ro thực nghiệm)", report.reviewer_critique]
  ];
  for (const [heading, text] of deepBlocks) {
    if (!text) continue;
    container.appendChild(
      el("section", { className: "expert-block" }, [
        el("h3", { textContent: heading }),
        el("p", { textContent: text })
      ])
    );
  }
}

const REQUEST_STATUS_VI = {
  pending: "⏳ Đang chờ Worker",
  running: "⚙️ Hội đồng đang nghiên cứu...",
  completed: "✅ Đã có báo cáo",
  failed: "⚠️ Gặp lỗi"
};

export function renderRequestCards(container, requests, onOpenById, onDeleteRequest) {
  container.replaceChildren();
  if (!requests.length) {
    container.appendChild(
      el("div", {
        className: "empty-state",
        textContent: "Bạn chưa gửi yêu cầu nghiên cứu nào từ điện thoại."
      })
    );
    return;
  }

  for (const req of requests) {
    const statusText = REQUEST_STATUS_VI[req.status] || req.status;
    const footerChildren = [];

    if (req.status === "completed" && req.reportId) {
      const openBtn = el("button", {
        type: "button",
        className: "card-link-btn",
        textContent: "Mở báo cáo vừa trả về"
      });
      openBtn.style.border = "0";
      openBtn.style.cursor = "pointer";
      openBtn.addEventListener("click", () => onOpenById(req.reportId));
      footerChildren.push(openBtn);
    } else if (req.status === "pending" || req.status === "failed") {
      const delBtn = el("button", {
        type: "button",
        className: "bookmark-btn",
        textContent: "Hủy yêu cầu"
      });
      delBtn.addEventListener("click", () => onDeleteRequest(req.id));
      footerChildren.push(delBtn);
    }

    const card = el("article", { className: "feed-card" }, [
      el("div", { className: "card-meta-row" }, [
        el("span", { className: "cat-badge", textContent: statusText }),
        el("span", { textContent: formatTime(req.createdAt) })
      ]),
      el("h3", { className: "card-title", textContent: req.topic || "" }),
      req.focus ? el("p", { className: "card-summary", textContent: `Trọng tâm: ${req.focus}` }) : null,
      req.error ? el("p", { className: "card-why", textContent: `Lỗi: ${req.error}` }) : null,
      footerChildren.length ? el("div", { className: "card-actions" }, footerChildren) : null
    ]);

    container.appendChild(card);
  }
}
