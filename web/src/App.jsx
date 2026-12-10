import MatchCentre from "./components/MatchCentre";
import MobileRemote from "./components/MobileRemote";

export default function App() {
  const remote = /^\/remote\/?$/i.test(window.location.pathname);

  if (remote) {
    return (
      <div className="min-h-screen bg-cc-bg text-cc-ink font-sans">
        <MobileRemote />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-cc-bg text-cc-ink font-sans">
      <main className="mx-auto max-w-[1680px] p-4 md:p-5">
        <MatchCentre />
      </main>
    </div>
  );
}
