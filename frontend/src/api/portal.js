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
