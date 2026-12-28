// phoneLink.js — the address a phone opens to become the camera of this laptop.

const LOOPBACK = /^(localhost|127\.|\[?::1)/i;
const isAddress = (host) => /^\d+(\.\d+){3}$/.test(host || "");

/**
 * Phones only open the camera on https pages, so on the home network the https
 * port is used when it is running. `null`: no address a phone could reach.
 */
export function phoneAddress({ protocol, hostname, port, origin }, { ip = null, httpsPort = "off", code = "" } = {}) {
  const page = `/remote?code=${encodeURIComponent(code)}`;
  const local = LOOPBACK.test(hostname);
  if (!local && (protocol === "https:" || !isAddress(hostname))) return origin + page;
  const host = local ? ip : hostname;
  if (!isAddress(host) || LOOPBACK.test(host)) return null;
  if (httpsPort && httpsPort !== "off") return `https://${host}:${httpsPort}${page}`;
  return `${protocol}//${host}${port ? `:${port}` : ""}${page}`;
}

const LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";      // none that look alike
const KEY = "cricket-laptop-code";

export function newCode(random = () => crypto.getRandomValues(new Uint32Array(1))[0]) {
  return Array.from({ length: 6 }, () => LETTERS[random() % LETTERS.length]).join("");
}

/** This tab's code: the same after a reload, different in every tab. */
export function tabCode({ fresh = false, store = globalThis.sessionStorage } = {}) {
  try {
    const kept = store.getItem(KEY);
    if (!fresh && /^[A-Z0-9]{6}$/.test(kept || "")) return kept;
    const code = newCode();
    store.setItem(KEY, code);
    return code;
  } catch { return newCode(); }
}
