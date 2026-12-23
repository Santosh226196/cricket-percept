// tabKeys.js: arrow keys, Home and End in a row of tabs, as in every other app.

/** onKeyDown for a role="tablist" element. Moves the focus and opens the tab. */
export function tabKeys(e) {
  const tabs = [...e.currentTarget.querySelectorAll('[role="tab"]:not([disabled])')];
  const at = tabs.indexOf(e.target.closest?.('[role="tab"]'));
  const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tabs.length - 1 }[e.key];
  if (at < 0 || to === undefined) return;
  e.preventDefault();
  const next = tabs[(to + tabs.length) % tabs.length];
  next.focus();
  next.click();
}
