import { useEffect, useRef, useState } from "react";

/** The parts of the ball report, in page order: [id of the part, name]. */
export const REPORT_PARTS = [
  ["rp-shot", "Shot"], ["rp-wheel", "Wagon wheel"], ["rp-list", "Shot list"], ["rp-umpire", "Umpire"],
  ["rp-crease", "Crease"], ["rp-move", "Movement"], ["rp-figs", "Figures"],
];

/** Stays at the top while the report scrolls: jump to a part, and see which one is showing. */
export default function ReportNav() {
  const ref = useRef(null);
  const [now, setNow] = useState(REPORT_PARTS[0][0]);
  useEffect(() => {
    let raf = 0;
    const look = () => {
      raf = 0;
      const line = (ref.current?.getBoundingClientRect().bottom || 0) + 60;
      let at = REPORT_PARTS[0][0], top = -Infinity;
      for (const [id] of REPORT_PARTS) {
        const y = document.getElementById(id)?.getBoundingClientRect().top;
        if (y != null && y <= line && y > top + 1) { at = id; top = y; }     // side by side: the first of the row
      }
      setNow(at);
    };
    const later = () => { raf ||= requestAnimationFrame(look); };
    look();
    window.addEventListener("scroll", later, { passive: true }); window.addEventListener("resize", later);
    return () => { cancelAnimationFrame(raf); window.removeEventListener("scroll", later); window.removeEventListener("resize", later); };
  }, []);
  // On a phone the strip is wider than the screen: keep the current name in sight.
  useEffect(() => {
    const strip = ref.current, b = strip?.querySelector('[aria-current="true"]');
    if (b) strip.scrollTo({ left: b.offsetLeft - (strip.clientWidth - b.offsetWidth) / 2, behavior: "smooth" });
  }, [now]);
  const jump = (id) => {
    const part = document.getElementById(id); if (!part) return;
    if (part.tagName === "DETAILS") part.open = true;
    part.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  };
  return (
    <nav className="rp-nav" ref={ref} aria-label="Parts of this report">
      {REPORT_PARTS.map(([id, name]) => <button key={id} type="button" aria-current={now === id ? "true" : undefined} onClick={() => jump(id)}>{name}</button>)}
    </nav>
  );
}
