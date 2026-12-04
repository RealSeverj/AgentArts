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
 * Stream chat responses via Server-Sent Events (stage progress + text delta + final payload).
 */
export async function streamPortalChat(payload, { onStage, onDelta, onDone, onError } = {}) {
  const response = await fetch("/v1/his/portal/chat/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok || !response.body) {
    let errText = "请求失败，请稍后重试。";
    try {
      const errJson = await response.json();
      if (errJson?.reply) errText = errJson.reply;
    } catch {
      // ignore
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
    if (eventName === "stage") {
      onStage?.(parsed);
    } else if (eventName === "delta") {
      onDelta?.(parsed.text || "");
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

export function normalizeMediaUrl(url) {
  if (typeof url !== "string") return "";
  const match = /^(?:https?:\/\/[^/]+)?(\/v1\/his\/reports\/[A-Za-z0-9_-]+\/(?:original|overlay)\.jpg)$/.exec(url.trim());
  if (match) return match[1];
  return url.startsWith("/v1/") ? url : "";
}
