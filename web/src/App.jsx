import { lazy, Suspense } from "react";
import VelodromeShell from "./components/VelodromeShell";

// The phone remote and the full Match Centre are separate entry points. Splitting
// them keeps /remote small and lets the dashboard shell paint immediately.
const MatchCentre = lazy(() => import("./components/MatchCentre"));
const MobileRemote = lazy(() => import("./components/MobileRemote"));

export default function App() {
  const remote = /^\/remote\/?$/i.test(window.location.pathname);

  const fallback = <div className="vd-canvas" aria-live="polite"><p className="mc-note">Loading…</p></div>;

  if (remote) {
    return (
      <VelodromeShell compact>
        <Suspense fallback={fallback}><MobileRemote /></Suspense>
      </VelodromeShell>
    );
  }

  return (
    <VelodromeShell>
      <Suspense fallback={fallback}><MatchCentre /></Suspense>
    </VelodromeShell>
  );
}
