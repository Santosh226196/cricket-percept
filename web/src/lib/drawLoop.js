/**
 * Call draw(now) once a screen refresh, but only while `el` is on screen. A 3D view that
 * keeps drawing while scrolled away takes the graphics chip the analysis is using.
 * Returns a function that stops it.
 */
export function drawLoop(el, draw) {
  let raf = 0, seen = true, over = false;
  const tick = (now) => { raf = requestAnimationFrame(tick); draw(now); };
  const set = (on) => {
    if (over || on === seen && raf) return;
    seen = on;
    cancelAnimationFrame(raf);
    raf = on ? requestAnimationFrame(tick) : 0;
  };
  const io = typeof IntersectionObserver === "undefined" ? null
    : new IntersectionObserver((entries) => set(entries[entries.length - 1].isIntersecting), { rootMargin: "80px" });
  io?.observe(el);
  raf = requestAnimationFrame(tick);
  return () => { over = true; cancelAnimationFrame(raf); io?.disconnect(); };
}
