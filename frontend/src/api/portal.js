/**
 * API client for the local FastAPI clinical backend and bridged AgentArts runtime.
 */

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok && (!data || typeof data !== "object")) {
    throw new Error(`HTTP ${response.status}`);
  }
  return { status: response.status, ok: response.ok, data };
}

export async function getPortalConfig() {
  const { data } = await requestJson("/v1/his/portal/config");
  return data;
}

export async function listPatients() {
  const { data } = await requestJson("/v1/his/patients");
  return data?.patients || [];
}

export async function getPatientOverview(phone) {
  const { ok, data } = await requestJson(`/v1/his/patients/${encodeURIComponent(phone)}`);
  return ok ? data : null;
}

export async function getReportDetail(reportId) {
  const { ok, data } = await requestJson(`/v1/his/reports/${encodeURIComponent(reportId)}`);
  return ok ? data?.report || null : null;
}

export async function upsertPatient(payload) {
  return requestJson("/v1/his/patients", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function uploadHospitalImage(payload) {
  return requestJson("/v1/his/images/upload", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function sendPortalChat(payload) {
  return requestJson("/v1/his/portal/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/**
 * Stream chat responses via Server-Sent Events (trace + text delta + replace + final payload).
 */
export async function streamPortalChat(payload, { onTrace, onStage, onDelta, onReplace, onDone, onError } = {}) {
  const sendBody = { ...(payload || {}) };
  if (Array.isArray(sendBody.history) && sendBody.history.length === 0) {
    delete sendBody.history;
  }

  const doPost = (bodyObj) =>
    fetch("/v1/his/portal/chat/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(bodyObj),
    });

  let response = await doPost(sendBody);

  // Graceful fallback if an un-restarted older backend rejects the new `history` field with HTTP 422.
  if (response.status === 422 && Object.prototype.hasOwnProperty.call(sendBody, "history")) {
    const retryBody = { ...sendBody };
    delete retryBody.history;
    response = await doPost(retryBody);
  }

  if (!response.ok || !response.body) {
    let errText = `请求失败（HTTP ${response.status}），请确认本地后端已重启并运行正常。`;
    try {
      const errJson = await response.json();
      if (errJson?.reply) {
        errText = errJson.reply;
      } else if (errJson?.message) {
        errText = errJson.message;
      } else if (response.status === 422 && Array.isArray(errJson?.detail)) {
        const fields = errJson.detail.map((d) => (Array.isArray(d?.loc) ? d.loc.join(".") : "")).filter(Boolean);
        errText = `请求参数未被当前后端接受（HTTP 422${fields.length ? `: ${fields.join(", ")}` : ""}），请重启 python run.py 使最新后端生效。`;
      }
    } catch {
      if (response.status >= 500) {
        errText = `无法连接本地后端服务（HTTP ${response.status}），请确认 python run.py 正在运行。`;
      }
    }
    onError?.({ ok: false, reply: errText });
    return null;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalData = null;

  const processBlock = (block) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    let parsed = null;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    if (eventName === "trace" || eventName === "stage") {
      onTrace?.(parsed);
      onStage?.(parsed);
    } else if (eventName === "delta") {
      onDelta?.(parsed.text || "");
    } else if (eventName === "replace") {
      onReplace?.(parsed.text || "");
    } else if (eventName === "done") {
      finalData = parsed;
      onDone?.(parsed);
    } else if (eventName === "error") {
      onError?.(parsed);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const block = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      if (block) processBlock(block);
      sepIndex = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) {
    processBlock(buffer.trim());
  }
  return finalData;
}

export async function listKnowledgeEntries({ category = "all", q = "", role = "all" } = {}) {
  const params = new URLSearchParams({ category, q, role });
  return requestJson(`/v1/his/knowledge?${params.toString()}`);
}

export async function streamCurateKnowledge(
  { topic, category = "auto", allow_network = true },
  { onTrace, onDraft, onDone, onError } = {},
) {
  const response = await fetch("/v1/his/knowledge/curate/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, category, allow_network }),
  });

  if (!response.ok || !response.body) {
    const errPayload = await response.json().catch(() => ({ message: `请求失败 (${response.status})` }));
    onError?.(errPayload);
    return null;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalData = null;

  const processBlock = (block) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    let parsed = null;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    if (eventName === "trace") onTrace?.(parsed);
    else if (eventName === "draft") onDraft?.(parsed);
    else if (eventName === "done") {
      finalData = parsed;
      onDone?.(parsed);
    } else if (eventName === "error") onError?.(parsed);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const block = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      if (block) processBlock(block);
      sepIndex = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) processBlock(buffer.trim());
  return finalData;
}

export function saveKnowledgeEntry(entry) {
  return requestJson("/v1/his/knowledge", {
    method: "POST",
    body: JSON.stringify(entry),
  });
}

export function deleteKnowledgeEntry(code) {
  return requestJson(`/v1/his/knowledge/${encodeURIComponent(code)}`, {
    method: "DELETE",
  });
}

export function normalizeMediaUrl(url) {
  if (typeof url !== "string") return "";
  const match = /^(?:https?:\/\/[^/]+)?(\/v1\/his\/reports\/[A-Za-z0-9_-]+\/(?:original|overlay)\.jpg)$/.exec(url.trim());
  if (match) return match[1];
  return url.startsWith("/v1/") ? url : "";
}
