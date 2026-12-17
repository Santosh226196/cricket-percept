import MatchCentre from "./components/MatchCentre";
import MobileRemote from "./components/MobileRemote";
import VelodromeShell from "./components/VelodromeShell";

export default function App() {
  const remote = /^\/remote\/?$/i.test(window.location.pathname);

  if (remote) {
    return (
      <VelodromeShell compact>
        <MobileRemote />
      </VelodromeShell>
    );
  }

  return (
    <VelodromeShell>
      <MatchCentre />
    </VelodromeShell>
  );
}
