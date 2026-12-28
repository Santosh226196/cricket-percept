// matchLog.js — what of the match is kept in the browser. Pure.

const KEEP_BODY = 30, KEEP_STILLS = 6;
/** Browser storage is small: traced joints are rounded, and kept for recent balls only; the pictures of the swing for the last few. */
export const slimLog = (log) => log.map((d, i) => {
  if (d.players?.stills && i < log.length - KEEP_STILLS) d = { ...d, players: { ...d.players, stills: null } };
  const swing = d.players?.swing;
  if (!swing?.length) return d;
  if (i < log.length - KEEP_BODY) return { ...d, players: { ...d.players, swing: [] } };
  const near = (p) => p && p.map((v) => (Number.isFinite(v) ? Math.round(v * 10) / 10 : v));
  return { ...d, players: { ...d.players, swing: swing.map((p) => ({ ...p, hands: near(p.hands), joints: p.joints?.map(near) })) } };
});

/**
 * Saves the log, and only when it changed. Two open tabs share one saved log: a tab
 * that saves again without a change would put its older copy over the other tab's balls.
 */
export const logKeeper = (storage, key) => {
  let last = null;
  return {
    save(log) {
      const text = JSON.stringify(slimLog(log));
      if (text === last) return false;
      if (last === null && !log.length && !storage.getItem(key)) { last = text; return false; }
      storage.setItem(key, text); last = text;
      return true;
    },
    /** Another tab saved: its log, to show here without saving it back. */
    receive(text, tidy = (d) => d) {
      const parsed = JSON.parse(text || "[]"), log = Array.isArray(parsed) ? parsed.map(tidy) : [];
      last = JSON.stringify(slimLog(log));
      return log;
    },
  };
};
