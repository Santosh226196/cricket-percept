import React from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import "./styles/components.css";
import "./styles/velodrome.css";
import "./styles/pro.css";
import "./styles/cross.css";
import App from "./App";

// A page left open while the site was updated asks for files that are gone: load it afresh, once.
window.addEventListener("vite:preloadError", (e) => {
  if (Date.now() - Number(sessionStorage.getItem("cc-reload") || 0) < 30000) return;
  sessionStorage.setItem("cc-reload", String(Date.now()));
  e.preventDefault();
  window.location.reload();
});

createRoot(document.getElementById("root")).render(<App />);
