import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/layout.css";
import "./styles/themes.css";
import "./styles/responsive.css";
import { App } from "./app/App";

const root = document.getElementById("root");
if (!root) {
  throw new Error("Root mount node #root not found.");
}

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);