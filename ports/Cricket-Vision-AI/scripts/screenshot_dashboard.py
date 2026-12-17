"""Drive the dashboard in a real browser, screenshot it, and check its layout.

The dashboard's component tests mount every panel against captured API
payloads, so the *content* is pinned: the right numbers reach the right
components. What they cannot check is whether any of it is legible. jsdom has
no layout engine — every element is 0x0, nothing wraps, nothing overflows, and
a chart squeezed into a zero-height container renders "successfully". A correct
number in an unreadable column passes the whole suite.

This script closes that gap with the one thing jsdom lacks: a browser that
actually performs layout. It walks the five routes (the video page once per
tab), and on each one it

  * fails on any console error or uncaught exception,
  * fails if the document scrolls horizontally,
  * fails if any Recharts container has zero width or height — the silent
    failure mode for a responsive chart whose parent has no resolved size,
  * fails if a visible element spills past the right edge of the viewport,

then writes a full-page PNG. The PNGs are a by-product of a check that either
passes or names what is wrong; they are not the point on their own.

It runs at two viewport widths because the failures differ: a desktop width
catches charts that collapse, and a phone width catches tables and stat rows
that refuse to reflow.

    # with the API on :8000 and the dashboard on :3000
    python scripts/screenshot_dashboard.py

Exit status is 0 only if every route passed every check.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from cricketvision.constants import PROJECT_ROOT
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

ASSETS = PROJECT_ROOT / "docs" / "assets" / "dashboard"

# The tab labels on the video page, exactly as `TABS` in
# `frontend/app/videos/[id]/page.tsx` renders them.
VIDEO_TABS = [
    ("video", "Video"),
    ("batting", "Batting"),
    ("bowling", "Bowling"),
    ("ball", "Ball tracking"),
    ("players", "Player tracking"),
    ("deliveries", "Deliveries"),
    ("reports", "Reports"),
]

# Widths, not devices. 1440 is a laptop; 390 is an iPhone-class phone, the
# width at which a seven-column table has to decide what to do.
VIEWPORTS = [("desktop", 1440, 900), ("mobile", 390, 844)]

# Console noise that is not a defect: Next's dev server logging its own
# lifecycle, and headless Chromium refusing a codec it does not ship.
IGNORED_CONSOLE = (
    "[Fast Refresh]",
    "Download the React DevTools",
    "react-devtools",
    "net::ERR_ABORTED",
)


@dataclass
class RouteResult:
    """What one route at one viewport did."""

    name: str
    viewport: str
    shot: Path | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


# Runs in the page. Returns the layout problems the DOM can only report once it
# has been laid out — which is exactly what jsdom cannot do.
LAYOUT_PROBES = """
() => {
  const problems = [];
  const width = window.innerWidth;

  if (document.documentElement.scrollWidth > width + 1) {
    problems.push(
      'document scrolls horizontally: ' + document.documentElement.scrollWidth +
      'px of content in ' + width + 'px'
    );
  }

  // A Recharts ResponsiveContainer inside a parent with no resolved height
  // renders an SVG of zero area and shows nothing, with no error anywhere.
  document.querySelectorAll('.recharts-wrapper').forEach((el, i) => {
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) {
      problems.push('chart ' + i + ' has zero area (' +
        Math.round(r.width) + 'x' + Math.round(r.height) + ')');
    }
  });

  // Something visible sticking out past the right edge. Scroll containers are
  // allowed to be wider than the viewport — that is what they are for — so
  // anything inside an element that scrolls on its own is exempt.
  const scrolls = (el) => {
    for (let n = el; n && n !== document.body; n = n.parentElement) {
      const o = getComputedStyle(n).overflowX;
      if (o === 'auto' || o === 'scroll') return true;
    }
    return false;
  };
  const seen = new Set();
  document.querySelectorAll('body *').forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return;
    if (getComputedStyle(el).visibility === 'hidden') return;
    if (r.right <= width + 2) return;
    if (scrolls(el)) return;
    const label = el.tagName.toLowerCase() + '.' +
      (el.className || '').toString().slice(0, 60);
    if (seen.has(label)) return;
    seen.add(label);
    problems.push(label + ' extends to ' + Math.round(r.right) +
      'px, past the ' + width + 'px viewport');
  });

  return problems;
}
"""


def _analysed_video_id(api_url: str) -> str:
    """The first analysed video the API knows about.

    Screenshotting an unanalysed video would produce seven pictures of the same
    empty state and check nothing, so this refuses rather than picking any
    video at all.
    """
    with urllib.request.urlopen(f"{api_url}/api/videos?limit=50", timeout=20) as response:
        payload = json.load(response)
    for video in payload.get("videos", []):
        if str(video.get("status", "")).upper() == "ANALYSED":
            return str(video["id"])
    raise SystemExit(
        "No analysed video in the database. Analyse one first:\n"
        "    python scripts/run_pipeline.py --video data/samples/demo_reel.mp4"
    )


def _wait_for(url: str, what: str) -> None:
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            response.read(1)
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"{what} is not answering on {url} ({exc}). Start it first.") from exc


def _settle(page, timeout_ms: int = 20_000) -> None:
    """Wait for the page's own data, not just for the network to go quiet.

    Every route fetches on mount and shows a spinner meanwhile. Screenshotting
    the spinner would pass every check and show nothing, so wait for it to go.
    """
    page.wait_for_load_state("networkidle", timeout=timeout_ms)
    # A spinner that never appeared times out here, which is the good case.
    with contextlib.suppress(Exception):
        page.wait_for_selector("text=/Loading|Analysing/i", state="detached", timeout=timeout_ms)
    page.wait_for_timeout(700)  # chart animations


def _capture(page, name: str, viewport: str, out_dir: Path, console: list[str]) -> RouteResult:
    result = RouteResult(name=name, viewport=viewport)
    _settle(page)

    result.problems.extend(page.evaluate(LAYOUT_PROBES))
    result.problems.extend(console)
    console.clear()

    out_dir.mkdir(parents=True, exist_ok=True)
    shot = out_dir / f"{name}-{viewport}.png"
    page.screenshot(path=str(shot), full_page=True)
    result.shot = shot

    log.info("%-24s %-8s %s", name, viewport, "ok" if result.ok else "PROBLEM")
    for problem in result.problems:
        log.warning("    %s", problem)
    return result


def _console_sink(page, console: list[str]) -> None:
    def on_message(message) -> None:
        if message.type != "error":
            return
        if any(noise in message.text for noise in IGNORED_CONSOLE):
            return
        console.append(f"console error: {message.text[:300]}")

    page.on("console", on_message)
    page.on("pageerror", lambda exc: console.append(f"uncaught exception: {exc}"))


def run(base_url: str, video_id: str, out_dir: Path) -> list[RouteResult]:
    from playwright.sync_api import sync_playwright

    results: list[RouteResult] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            for viewport, width, height in VIEWPORTS:
                # A fresh context per viewport: the dashboard remembers the last
                # tab in localStorage, and a run should not depend on what the
                # previous one left behind.
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                    reduced_motion="reduce",
                )
                page = context.new_page()
                console: list[str] = []
                _console_sink(page, console)

                for name, path in [
                    ("home", "/"),
                    ("videos", "/videos"),
                    ("players", "/players"),
                    ("system", "/system"),
                ]:
                    page.goto(f"{base_url}{path}", wait_until="domcontentloaded")
                    results.append(_capture(page, name, viewport, out_dir, console))

                page.goto(f"{base_url}/videos/{video_id}", wait_until="domcontentloaded")
                _settle(page)
                for tab_id, label in VIDEO_TABS:
                    page.get_by_role("button", name=label, exact=True).click()
                    results.append(_capture(page, f"video-{tab_id}", viewport, out_dir, console))

                context.close()
        finally:
            browser.close()
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:3000", help="dashboard base URL")
    parser.add_argument("--api", default="http://localhost:8000", help="FastAPI base URL")
    parser.add_argument("--video", default=None, help="video id (default: first analysed)")
    parser.add_argument("--output", type=Path, default=ASSETS, help="where the PNGs go")
    args = parser.parse_args(argv)

    base_url = args.url.rstrip("/")
    api_url = args.api.rstrip("/")

    _wait_for(f"{api_url}/api/health", "The API")
    _wait_for(base_url, "The dashboard")
    video_id = args.video or _analysed_video_id(api_url)
    log.info("Screenshotting %s against video %s", base_url, video_id)

    results = run(base_url, video_id, args.output)

    failed = [result for result in results if not result.ok]
    log.info(
        "%d/%d route-viewport combinations clean; PNGs in %s",
        len(results) - len(failed),
        len(results),
        args.output,
    )
    if failed:
        log.error(
            "Layout problems on: %s",
            ", ".join(f"{result.name}/{result.viewport}" for result in failed),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
