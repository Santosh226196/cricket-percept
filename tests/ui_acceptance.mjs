// Browser UI acceptance for one analysed window.
// Usage: node tests/ui_acceptance.mjs <file> <start|full|20s> <end> <label> [front|back] [shot|long]
// Writes /tmp/ui_<label>.png and /tmp/ui_<label>.txt
import { chromium } from 'playwright';
import fs from 'node:fs';

const [, , file, startArg, endArg, label, cameraArg = 'back', expectArg = 'shot'] = process.argv;
if (!file || !label) {
  console.error('usage: node tests/ui_acceptance.mjs <file> <start> <end> <label> [front|back] [shot|long]');
  process.exit(2);
}
const start = Number(startArg);
const end = Number(endArg);

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
const logs = [];
page.on('console', (m) => { if (m.type() === 'error') logs.push(`console.error: ${m.text()}`); });
page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));

let exitCode = 0;
try {
  await page.goto('http://127.0.0.1:3000/?nocache=1', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForSelector('h1', { timeout: 30000 });

  // 1. Expand the configuration panel and set Back camera / Batting / Right hand.
  const summary = page.locator('summary', { hasText: 'Configuration (camera angle, mode, batter hand)' });
  if (await summary.count()) {
    const details = page.locator('details.mc-config-panel');
    const open = await details.evaluate((el) => el.open);
    if (!open) await summary.first().click();
  }
  const config = page.locator('.mc-config-body');
  await config.getByRole('button', { name: cameraArg === 'front' ? 'Front (umpire / non-striker side)' : 'Back (behind wicket keeper)' }).click();
  await config.getByRole('group', { name: 'What to analyse' }).getByRole('button', { name: 'Batting' }).click();
  await config.getByRole('button', { name: 'Right hand' }).click();

  // 2. Upload the clip.
  await page.locator('input[aria-label="Choose a delivery video"]').setInputFiles(file);
  await page.waitForFunction(() => {
    const v = document.querySelector('video');
    return v && v.readyState >= 1 && Number.isFinite(v.duration) && v.duration > 0;
  }, { timeout: 60000 });

  // Set End first (Start is bounded by the current End), then Start. The
  // special values "full" / "20s" click the matching window buttons instead.
  const nums = page.locator('.mc-window-times input[type=number]');
  let windowLabel = `${start}-${end}`;
  if (startArg === 'full' || startArg === '20s') {
    await page.getByRole('button', { name: startArg === 'full' ? 'Full clip' : 'Use 20s', exact: true }).click();
    windowLabel = `${await nums.nth(0).inputValue()}-${await nums.nth(1).inputValue()}`;
  } else {
    await nums.nth(1).fill(String(end));
    await nums.nth(0).fill(String(start));
  }

  // 4. Analyse.
  const responsePromise = page.waitForResponse(
    (r) => r.url().includes('/analyse-clip') && r.request().method() === 'POST',
    { timeout: 180000 },
  ).catch(() => null);
  await page.getByRole('button', { name: 'Analyze selected section' }).click();
  const resp = await responsePromise;

  // Wait for the analysis to finish. The button says "Analyzing…" while the
  // engine and any browser supplement are still running; "Last delivery" is a
  // static panel heading, so it is not a completion signal.
  await page.waitForFunction((mode) => {
    const busy = [...document.querySelectorAll('button')].some((b) => /Analyzing/.test(b.textContent || ''));
    if (busy) return false;
    const t = document.body.innerText;
    return mode === 'long'
      ? /Range too long/i.test(t)
      : /Analysed in|HOLD|Unavailable|no carry/i.test(t);
  }, expectArg, { timeout: 180000 });
  await page.waitForTimeout(2500);

  const overlay = await page.locator('vite-error-overlay').count();
  const body = await page.locator('body').innerText();
  // Scope the acceptance check to the analysis result region: "Cover" is also a
  // static field-position label in the wagon wheel, not a shot claim.
  const startIdx = body.indexOf('What was analyzed');
  const endIdx = body.indexOf('TRAINING REVIEW');
  const resultText = startIdx >= 0 ? body.slice(startIdx, endIdx > startIdx ? endIdx : undefined) : body;
  const screenshot = `/tmp/ui_${label}.png`;
  const textFile = `/tmp/ui_${label}.txt`;
  await page.screenshot({ path: screenshot, fullPage: true });

  const header = [
    `label=${label}`,
    `file=${file}`,
    `window=${windowLabel}`,
    `httpStatus=${resp ? resp.status() : 'no-response'}`,
    `viteErrorOverlay=${overlay}`,
    `consoleErrors=${logs.length}`,
    ...logs.map((l) => `  ${l}`),
    '--- analysis result text ---',
    resultText,
    '--- full visible text ---',
  ].join('\n');
  fs.writeFileSync(textFile, `${header}\n${body}\n`);

  // Zero metrics must not leak anywhere; mistimed/Cover are shot claims, and
  // "Cover" is also a static field-position label, so scope those to the result.
  const zeroHits = [/(^|[^\d.])0\s*km\/h\b/i, /(^|[^\d.])0\s*m\b/i].filter((re) => re.test(body)).map(String);
  const claimHits = ['Mistimed', 'Cover'].filter((f) => resultText.includes(f));
  const hits = [...zeroHits, ...claimHits];
  const hasUnavailable = body.includes('Unavailable');
  const unavailableOk = expectArg === 'long' ? true : hasUnavailable;
  const longOk = expectArg === 'long'
    ? body.includes('Range too long') && /use this window/i.test(body)
    : true;
  console.log(`label=${label} overlay=${overlay} http=${resp ? resp.status() : 'none'} forbidden=${JSON.stringify(hits)} unavailable=${hasUnavailable}${expectArg === 'long' ? ` rangeWarning=${longOk}` : ''}`);
  console.log(`screenshot=${screenshot} text=${textFile}`);
  if (overlay > 0 || hits.length || !unavailableOk || !longOk) exitCode = 1;
} catch (err) {
  console.error(`FAILED ${label}: ${err?.message || err}`);
  try {
    await page.screenshot({ path: `/tmp/ui_${label}.png`, fullPage: true });
    fs.writeFileSync(`/tmp/ui_${label}.txt`, `FAILED\n${err?.stack || err}\n${logs.join('\n')}\n`);
  } catch { /* ignore */ }
  exitCode = 1;
} finally {
  await browser.close();
}
process.exit(exitCode);
