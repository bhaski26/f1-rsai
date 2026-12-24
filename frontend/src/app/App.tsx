import { BrowserRouter } from "react-router-dom";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { AppShell } from "../layouts/AppShell";
import { QueryProvider } from "./QueryProvider";
import { AppRoutes } from "./router";
import { StrategyProvider } from "./StrategyContext";

export function App() {
  return (
    <QueryProvider>
      <BrowserRouter>
        <StrategyProvider>
          <AppShell>
            <ErrorBoundary>
              <AppRoutes />
            </ErrorBoundary>
          </AppShell>
        </StrategyProvider>
      </BrowserRouter>
    </QueryProvider>
  );
}
