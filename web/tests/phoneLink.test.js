import test from "node:test";
import assert from "node:assert/strict";
import { newCode, phoneAddress, tabCode } from "../src/lib/phoneLink.js";

const at = (url) => { const u = new URL(url); return { protocol: u.protocol, hostname: u.hostname, port: u.port, origin: u.origin }; };

test("the phone gets an address it can reach, over https when that runs", () => {
  const code = "AB12CD";
  assert.equal(phoneAddress(at("http://localhost:3000"), { ip: "192.168.1.5", httpsPort: "3443", code }), "https://192.168.1.5:3443/remote?code=AB12CD");
  assert.equal(phoneAddress(at("http://localhost:3000"), { ip: "192.168.1.5", httpsPort: "off", code }), "http://192.168.1.5:3000/remote?code=AB12CD");
  assert.equal(phoneAddress(at("http://192.168.1.5:3000"), { ip: "10.0.0.9", httpsPort: "3443", code }), "https://192.168.1.5:3443/remote?code=AB12CD");
  assert.equal(phoneAddress(at("https://demo.ngrok.app"), { ip: "192.168.1.5", httpsPort: "3443", code }), "https://demo.ngrok.app/remote?code=AB12CD");
});

test("no Wi-Fi means no link, not a link to the phone itself", () => {
  assert.equal(phoneAddress(at("http://localhost:3000"), { ip: null, code: "A" }), null);
  assert.equal(phoneAddress(at("http://localhost:3000"), { ip: "127.0.0.1", code: "A" }), null);
});

test("a tab keeps its code over a reload and can ask for another", () => {
  const kept = new Map(), store = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v) };
  const first = tabCode({ store });
  assert.match(first, /^[A-HJKMNP-Z2-9]{6}$/);
  assert.equal(tabCode({ store }), first);
  let n = 0;
  assert.equal(newCode(() => n++), "ABCDEF");
  tabCode({ store, fresh: true });
  assert.match(kept.get("cricket-laptop-code"), /^[A-Z0-9]{6}$/);
});
