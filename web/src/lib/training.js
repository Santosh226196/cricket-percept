// training.js: requests to the engine's training pages.

export async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* not json */ }
  if (!res.ok || body?.ok === false) throw new Error(body?.reason || body?.detail || `${res.status} ${res.statusText}`);
  return body;
}

export function uploadSample(blob, { label, start, end, name, source }) {
  const q = new URLSearchParams({ label, start_seconds: String(Math.max(0, start || 0)) });
  if (Number.isFinite(end) && end > (start || 0)) q.set("end_seconds", String(end));
  if (name) q.set("name", name);
  if (source) q.set("source", source);
  return api(`/training/samples?${q}`, {
    method: "POST",
    headers: { "Content-Type": blob.type && blob.type.startsWith("video/") ? blob.type : "application/octet-stream" },
    body: blob,
  });
}
