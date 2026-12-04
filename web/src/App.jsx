import MatchCentre from "./components/MatchCentre";
import MobileRemote from "./components/MobileRemote";

export default function App() {
  const remote = /^\/remote\/?$/i.test(window.location.pathname);
  return (
    <div style={{ background: "#0f1720", minHeight: "100vh" }}>
      {remote ? <MobileRemote /> : <div style={{ padding: "12px 12px 0" }}><MatchCentre /></div>}
    </div>
  );
}
