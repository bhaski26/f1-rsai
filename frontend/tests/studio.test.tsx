import { afterEach, describe, expect, it } from "vitest";
import { useNotificationStore } from "../src/stores/useNotificationStore";
import { useSettingsStore } from "../src/stores/useSettingsStore";
import { useWorkspaceStore } from "../src/stores/useWorkspaceStore";
import { getChartThemeTokens, THEME_LIST } from "../src/themes/themes";
import { buildCsv } from "../src/utils/export";

afterEach(() => {
  window.localStorage.clear();
  useSettingsStore.getState().resetDefaults();
  useWorkspaceStore.getState().clearAllWorkspaces();
  useNotificationStore.getState().clearAll();
});

describe("F1-RSAI Studio stores, themes, workspaces, and exports", () => {
  it("provides all 6 complete themes and applies resolved theme attributes to DOM", () => {
    expect(THEME_LIST.map((t) => t.id)).toEqual([
      "motorsport",
      "dark",
      "light",
      "midnight",
      "graphite",
      "system",
    ]);

    useSettingsStore.getState().update("theme", "light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    expect(getChartThemeTokens("light", "motorsport").isLight).toBe(true);

    useSettingsStore.getState().update("theme", "midnight");
    expect(document.documentElement.getAttribute("data-theme")).toBe("midnight");
    expect(getChartThemeTokens("midnight", "colorblind_safe").refColor).toBe("#0072b2");
  });

  it("defaults to Comfortable density and supports Compact and Engineering Workstation modes", () => {
    expect(useSettingsStore.getState().settings.density).toBe("comfortable");
    expect(document.documentElement.getAttribute("data-density")).toBe("comfortable");

    useSettingsStore.getState().update("density", "compact");
    expect(document.documentElement.getAttribute("data-density")).toBe("compact");

    useSettingsStore.getState().update("density", "workstation");
    expect(document.documentElement.getAttribute("data-density")).toBe("workstation");
  });

  it("persists and validates settings import/export via Zod", () => {
    useSettingsStore.getState().setLayoutPreset("simulation_engineer");
    expect(useSettingsStore.getState().settings.visiblePanels.timingTower).toBe(false);
    expect(useSettingsStore.getState().settings.visiblePanels.positionChart).toBe(true);

    const invalid = useSettingsStore.getState().importSettingsJson('{"theme":"invalid"}');
    expect(invalid.ok).toBe(false);

    const validJson = JSON.stringify(useSettingsStore.getState().settings);
    const valid = useSettingsStore.getState().importSettingsJson(validJson);
    expect(valid.ok).toBe(true);
  });

  it("supports full local workspace lifecycle and decision/strategy bookmarking", () => {
    const ws = useWorkspaceStore.getState().createWorkspace({
      name: "Wet Transition Study",
      circuitId: "synthetic_studio_circuit",
      selectedDriverId: "D04",
    });
    expect(useWorkspaceStore.getState().activeWorkspaceId).toBe(ws.id);

    useWorkspaceStore.getState().renameWorkspace(ws.id, "Silverstone Wet Study");
    expect(useWorkspaceStore.getState().workspaces[0]?.name).toBe("Silverstone Wet Study");

    const copy = useWorkspaceStore.getState().duplicateWorkspace(ws.id);
    expect(copy?.name).toBe("Silverstone Wet Study (Copy)");
    expect(useWorkspaceStore.getState().workspaces.length).toBe(2);

    const bookmarked = useWorkspaceStore.getState().toggleDecisionBookmark({
      driverId: "D04",
      sequence: 2,
      cutoffMs: 400000,
      recommendationId: "pit_4_D04_WET",
    });
    expect(bookmarked).toBe(true);

    useWorkspaceStore.getState().deleteWorkspace(ws.id);
    expect(useWorkspaceStore.getState().workspaces.length).toBe(1);
  });

  it("records notifications, marks read, and formats RFC-4180 CSV safely", () => {
    useNotificationStore.getState().notify({
      severity: "success",
      title: "Export complete",
      detail: "Downloaded strategies CSV",
    });
    expect(useNotificationStore.getState().items.length).toBe(1);
    useNotificationStore.getState().markAllRead();
    expect(useNotificationStore.getState().items[0]?.read).toBe(true);

    const csv = buildCsv(["id", "note"], [["D01", 'Quoted "test", value']]);
    expect(csv).toBe('id,note\r\nD01,"Quoted ""test"", value"');
  });
});
