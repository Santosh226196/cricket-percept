// engineAutostart.js — starts the Python clip engine together with `npm run dev`.
// Without it the app silently falls back to the browser scan, which sees far fewer
// frames and often cannot follow the ball.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { connect } from "node:net";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SERVICE = join(dirname(fileURLToPath(import.meta.url)), "..", "service");
export const PORT = Number(process.env.ENGINE_PORT) || 8000;

/** True when something already listens there (run-all.sh, run-service.sh, another copy). */
export const portInUse = (port, host = "localhost") => new Promise((done) => {
  const s = connect({ port, host });
  const end = (v) => { s.destroy(); done(v); };
  s.setTimeout(1500, () => end(false)).once("connect", () => end(true)).once("error", () => end(false));
});

/** Why the engine should not be started here, or null when it should. */
export function skipReason(env, { installed, running }) {
  if (env.ENGINE === "off") return "switched off with ENGINE=off";
  if (env.SERVICE_URL) return `using ${env.SERVICE_URL}`;
  if (running) return "already running";
  if (!installed) return "not installed yet: run bash run-service.sh once";
  return null;
}

export default function engineAutostart() {
  return {
    name: "cricket-engine",
    apply: "serve",
    async configureServer(server) {
      if (globalThis.__cricketEngine) return;       // the config was reloaded; it is ours and still up
      const log = (m) => server.config.logger.info(`  engine: ${m}`);
      const py = join(SERVICE, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
      const why = skipReason(process.env, { installed: existsSync(py), running: await portInUse(PORT) });
      if (why) { log(why); return; }
      const child = spawn(py, ["-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", String(PORT), "--log-level", "warning"], {
        cwd: SERVICE, stdio: ["ignore", "inherit", "inherit"],
        env: { BALL_MODEL: "models/cricket-ball-yolov8.pt", SOURCE: "sample.mp4", ...process.env },
      });
      globalThis.__cricketEngine = child;
      log(`starting on port ${PORT}`);
      const gone = (m) => { if (globalThis.__cricketEngine === child) globalThis.__cricketEngine = null; log(m); };
      child.once("error", (e) => gone(`could not start (${e.message})`));
      child.once("exit", (code) => gone(`stopped${code ? ` with code ${code}` : ""}. Start it with: bash run-service.sh`));
      process.once("exit", () => child.kill());
    },
  };
}
