// httpsForPhones.js — the same site over https, so a phone may open its camera.
//
// Browsers only give the live camera to https pages (or localhost). The app
// itself stays on http://localhost:3000; this adds https://<this computer>:3443,
// which passes everything on to it. The certificate is made here and stays on
// this computer (node_modules/.phone-https), so the phone warns once: that is
// expected on your own Wi-Fi. HTTPS_PORT changes the port, HTTPS_PORT=off stops it.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import os from "node:os";
import path from "node:path";

export const HTTPS_PORT = process.env.HTTPS_PORT || "3443";

export const wifiAddresses = () => Object.values(os.networkInterfaces()).flat()
  .filter((a) => a && a.family === "IPv4" && !a.internal).map((a) => a.address);

function certificate(dir) {
  const names = ["DNS:localhost", "IP:127.0.0.1", ...wifiAddresses().map((a) => `IP:${a}`)].join(",");
  const [key, cert, made] = ["key.pem", "cert.pem", "names.txt"].map((f) => path.join(dir, f));
  const fresh = () => fs.existsSync(cert) && fs.readFileSync(made, "utf8") === names
    && Date.now() - fs.statSync(cert).mtimeMs < 300 * 864e5;
  let ok = false;
  try { ok = fresh(); } catch { /* make it */ }
  if (!ok) {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    const conf = path.join(dir, "openssl.cnf");
    fs.writeFileSync(conf, `[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n[dn]\nCN=Cricket Percept (this computer)\n[ext]\nsubjectAltName=${names}\nextendedKeyUsage=serverAuth\n`);
    execFileSync("openssl", ["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
      "-keyout", key, "-out", cert, "-config", conf], { stdio: "ignore" });
    fs.chmodSync(key, 0o600);
    fs.writeFileSync(made, names);
  }
  return { key: fs.readFileSync(key), cert: fs.readFileSync(cert) };
}

/** An https server that passes every request and socket on to http://localhost:<port>. */
export function phoneServer(options, port) {
  const target = { host: "127.0.0.1", port };
  const server = https.createServer(options, (req, res) => {
    const up = http.request({ ...target, method: req.method, path: req.url, headers: req.headers }, (r) => {
      res.writeHead(r.statusCode, r.headers);
      r.pipe(res);
    });
    up.on("error", () => { if (!res.headersSent) res.writeHead(502); res.end(); });
    res.on("close", () => up.destroy());            // the phone left: stop the work behind it too
    req.pipe(up);
  });
  server.requestTimeout = 0;                       // a long video may take minutes to arrive
  server.on("upgrade", (req, socket, head) => {
    const up = net.connect(target.port, target.host, () => {
      up.write(`${req.method} ${req.url} HTTP/1.1\r\n${req.rawHeaders.reduce((s, v, i) => s + (i % 2 ? `${v}\r\n` : `${v}: `), "")}\r\n`);
      if (head.length) up.write(head);
      up.pipe(socket).pipe(up);
    });
    const end = () => { up.destroy(); socket.destroy(); };
    up.on("error", end); socket.on("error", end);
  });
  return server;
}

export default function httpsForPhones() {
  const start = (server) => {
    if (HTTPS_PORT === "off" || !server.httpServer) return;
    server.httpServer.once("listening", () => {
      const { port } = server.httpServer.address();
      let secure;
      try { secure = phoneServer(certificate(path.resolve("node_modules/.phone-https")), port); }
      catch (e) { server.config.logger.warn(`  Phone camera address not started: ${e.message}`); return; }
      secure.on("error", (e) => server.config.logger.warn(`  Phone camera address not started: ${e.code || e.message}`));
      secure.listen(Number(HTTPS_PORT), "0.0.0.0", () => {
        for (const a of wifiAddresses()) server.config.logger.info(`  Phone with live camera: https://${a}:${HTTPS_PORT}  (accept the warning once)`);
      });
      server.httpServer.once("close", () => secure.close());
    });
  };
  return { name: "https-for-phones", configureServer: start, configurePreviewServer: start };
}
