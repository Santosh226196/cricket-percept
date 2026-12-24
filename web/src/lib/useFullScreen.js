import { useCallback, useEffect, useState } from "react";

/**
 * Full screen for one part of the page. Uses the browser's own full screen; where that
 * is missing (iPhone), the part covers the page instead. Esc leaves it either way.
 * @returns {[boolean, () => void]}  whether it is on, and the switch
 */
export function useFullScreen(ref) {
  const [full, setFull] = useState(false);
  useEffect(() => {
    const change = () => { const el = document.fullscreenElement || document.webkitFullscreenElement; if (!el || el === ref.current) setFull(Boolean(el)); };
    const events = ["fullscreenchange", "webkitfullscreenchange"];
    events.forEach((e) => document.addEventListener(e, change));
    return () => events.forEach((e) => document.removeEventListener(e, change));
  }, [ref]);
  useEffect(() => {
    if (!full) return undefined;
    const key = (e) => { if (e.key === "Escape") setFull(false); }, was = document.documentElement.style.overflow;
    document.documentElement.style.overflow = "hidden";
    window.addEventListener("keydown", key);
    return () => { document.documentElement.style.overflow = was; window.removeEventListener("keydown", key); };
  }, [full]);
  const toggle = useCallback(() => {
    const el = ref.current, on = document.fullscreenElement || document.webkitFullscreenElement;
    if (on) { (document.exitFullscreen || document.webkitExitFullscreen).call(document); return; }
    if (full) { setFull(false); return; }
    const ask = el?.requestFullscreen || el?.webkitRequestFullscreen;
    if (!ask) { setFull(true); return; }
    // Refused, or no answer (some built-in browsers): cover the page instead.
    const cover = () => { if (!document.fullscreenElement && !document.webkitFullscreenElement) setFull(true); };
    try { Promise.resolve(ask.call(el)).catch(cover); } catch { cover(); }
    setTimeout(cover, 700);
  }, [ref, full]);
  return [full, toggle];
}
