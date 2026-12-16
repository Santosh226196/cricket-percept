import { useState } from "react";
import MatchCentre from "./components/MatchCentre";
import MobileRemote from "./components/MobileRemote";
import ZootaHome from "./components/ZootaHome";

export default function App() {
  const remote = /^\/remote\/?$/i.test(window.location.pathname);
  const zoota = /^\/zoota\/?$/i.test(window.location.pathname);
  const [started, setStarted] = useState(false);

  if (remote) {
    return (
      <div style={{ background: "#0f1720", minHeight: "100vh" }}>
        <MobileRemote />
      </div>
    );
  }

  // Zoota-style mobile-first shell. "Start" hands off to the existing engine,
  // so the Home screen, the Match Centre and the React Native app all share
  // one calculation pipeline.
  if (zoota && !started) {
    return (
      <ZootaHome
        onStart={() => setStarted(true)}
        onOpenMatchCentre={() => setStarted(true)}
      />
    );
  }

  return (
    <div style={{ background: "#0f1720", minHeight: "100vh" }}>
      <div style={{ padding: "12px 12px 0" }}>
        <MatchCentre />
      </div>
    </div>
  );
}
