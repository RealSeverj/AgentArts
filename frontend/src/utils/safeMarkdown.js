/**
 * Safe client-side Markdown-to-HTML formatter for clinical replies.
 * Escapes all raw HTML first and restricts links to relative /v1/ or http(s) URLs.
 */

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => {
    const map = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return map[ch];
  });
}

export function normalizeLocalReportUrl(url) {
  if (typeof url !== "string") return "";
  const trimmed = url.trim();
  const match = /^(?:https?:\/\/[^/]+)?(\/v1\/his\/reports\/[A-Za-z0-9_-]+\/(?:patient|doctor)\.html)$/.exec(trimmed);
  if (match) return match[1];
  if (trimmed.startsWith("/v1/")) return trimmed;
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return "";
}

function formatInline(escapedLine) {
  let out = escapedLine;
  // Highlight [SRC_*] citation tokens
  out = out.replace(/\[(SRC_[A-Z0-9_]+)\]/g, '<span class="src-tag">$1</span>');
  // Markdown links [label](url)
  out = out.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, label, rawUrl) => {
    const safeHref = normalizeLocalReportUrl(rawUrl);
    if (!safeHref) return label;
    return `<a href="${escapeHtml(safeHref)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });
  // Bold **text**
  out = out.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  // Inline code `text`
  out = out.replace(/`([^`]+)`/g, '<code class="px-1.5 py-0.5 rounded-chip bg-oat-surface text-sage-700 text-caption">$1</code>');
  return out;
}

export function renderSafeMarkdown(rawText) {
  const escaped = escapeHtml(rawText || "");
  const lines = escaped.split(/\r?\n/);
  const blocks = [];
  let listType = null;
  let listItems = [];

  const flushList = () => {
    if (!listType || listItems.length === 0) return;
    blocks.push(`<${listType}>${listItems.map((item) => `<li>${item}</li>`).join("")}</${listType}>`);
    listType = null;
    listItems = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }
    const ulMatch = /^[-*]\s+(.+)$/.exec(line);
    if (ulMatch) {
      if (listType && listType !== "ul") flushList();
      listType = "ul";
      listItems.push(formatInline(ulMatch[1]));
      continue;
    }
    const olMatch = /^\d+\.\s+(.+)$/.exec(line);
    if (olMatch) {
      if (listType && listType !== "ol") flushList();
      listType = "ol";
      listItems.push(formatInline(olMatch[1]));
      continue;
    }
    flushList();
    const hMatch = /^#{1,4}\s+(.+)$/.exec(line);
    if (hMatch) {
      blocks.push(`<p><strong>${formatInline(hMatch[1])}</strong></p>`);
      continue;
    }
    blocks.push(`<p>${formatInline(line)}</p>`);
  }
  flushList();
  return blocks.join("");
}
