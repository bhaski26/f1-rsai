import { lazy, Suspense } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { WorkstationSkeleton } from "../components/Skeletons";

const HomePage = lazy(() =>
  import("../pages/HomePage").then((m) => ({ default: m.HomePage })),
);
const CommandCentrePage = lazy(() =>
  import("../pages/CommandCentrePage").then((m) => ({ default: m.CommandCentrePage })),
);
const HistoricalExplorerPage = lazy(() =>
  import("../pages/HistoricalExplorerPage").then((m) => ({
    default: m.HistoricalExplorerPage,
  })),
);
const StrategyIntelligencePage = lazy(() =>
  import("../pages/StrategyIntelligencePage").then((m) => ({
    default: m.StrategyIntelligencePage,
  })),
);
const DecisionExplanationsPage = lazy(() =>
  import("../pages/DecisionExplanationsPage").then((m) => ({
    default: m.DecisionExplanationsPage,
  })),
);
const RaceSimulationPage = lazy(() =>
  import("../pages/RaceSimulationPage").then((m) => ({ default: m.RaceSimulationPage })),
);
const TelemetryAnalyticsPage = lazy(() =>
  import("../pages/TelemetryAnalyticsPage").then((m) => ({
    default: m.TelemetryAnalyticsPage,
  })),
);
const TyreAnalyticsPage = lazy(() =>
  import("../pages/TyreAnalyticsPage").then((m) => ({ default: m.TyreAnalyticsPage })),
);
const ScenarioAnalysisPage = lazy(() =>
  import("../pages/ScenarioAnalysisPage").then((m) => ({
    default: m.ScenarioAnalysisPage,
  })),
);
const DecisionHistoryPage = lazy(() =>
  import("../pages/DecisionHistoryPage").then((m) => ({
    default: m.DecisionHistoryPage,
  })),
);
const ExperimentsPage = lazy(() =>
  import("../pages/ExperimentsPage").then((m) => ({ default: m.ExperimentsPage })),
);
const DataManagementPage = lazy(() =>
  import("../pages/DataManagementPage").then((m) => ({ default: m.DataManagementPage })),
);
const ModelIntegrityPage = lazy(() =>
  import("../pages/ModelIntegrityPage").then((m) => ({ default: m.ModelIntegrityPage })),
);
const SettingsPage = lazy(() =>
  import("../pages/SettingsPage").then((m) => ({ default: m.SettingsPage })),
);
const HelpPage = lazy(() =>
  import("../pages/HelpPage").then((m) => ({ default: m.HelpPage })),
);

export function AppRoutes() {
  return (
    <Suspense fallback={<WorkstationSkeleton />}>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/command" element={<CommandCentrePage />} />
        <Route path="/historical" element={<HistoricalExplorerPage />} />
        <Route path="/strategy" element={<StrategyIntelligencePage />} />
        <Route path="/explanations" element={<DecisionExplanationsPage />} />
        <Route path="/simulation" element={<RaceSimulationPage />} />
        <Route path="/telemetry" element={<TelemetryAnalyticsPage />} />
        <Route path="/tyres" element={<TyreAnalyticsPage />} />
        <Route path="/scenarios" element={<ScenarioAnalysisPage />} />
        <Route path="/history" element={<DecisionHistoryPage />} />
        <Route path="/experiments" element={<ExperimentsPage />} />
        <Route path="/data" element={<DataManagementPage />} />
        <Route path="/integrity" element={<ModelIntegrityPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="/help" element={<HelpPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}
