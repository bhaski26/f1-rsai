import { Palette } from "lucide-react";
import { useState } from "react";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import { THEME_LIST } from "../themes/themes";

export function ThemeQuickSwitcher() {
  const theme = useSettingsStore((s) => s.settings.theme);
  const update = useSettingsStore((s) => s.update);
  const notify = useNotificationStore((s) => s.notify);
  const [open, setOpen] = useState(false);

  return (
    <div style={{ position: "relative" }}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label="Switch theme"
        aria-expanded={open}
        title={`Current theme: ${theme}`}
      >
        <Palette size={14} />
        <span style={{ textTransform: "capitalize" }}>{theme}</span>
      </button>

      {open && (
        <div
          className="panel"
          role="menu"
          aria-label="Theme presets"
          style={{
            position: "absolute",
            right: 0,
            top: "calc(100% + 6px)",
            width: 240,
            zIndex: 60,
            boxShadow: "0 14px 38px rgba(0, 0, 0, 0.45)",
            padding: 8,
          }}
        >
          <div className="stack" style={{ gap: 4 }}>
            {THEME_LIST.map((t) => (
              <button
                key={t.id}
                type="button"
                role="menuitemradio"
                aria-checked={theme === t.id}
                className={theme === t.id ? "tab-pill active" : "palette-item"}
                style={{ justifyContent: "space-between", padding: "6px 8px" }}
                onClick={() => {
                  update("theme", t.id);
                  setOpen(false);
                  notify({
                    severity: "info",
                    title: "Appearance updated",
                    detail: `Applied ${t.name} theme across shell and charts.`,
                  });
                }}
              >
                <span>{t.name}</span>
                <span style={{ display: "inline-flex", gap: 3 }}>
                  <span
                    style={{
                      width: 10,
                      height: 10,
                      borderRadius: 2,
                      background: t.previewBg,
                      border: "1px solid var(--border-strong)",
                    }}
                  />
                  <span
                    style={{
                      width: 10,
                      height: 10,
                      borderRadius: 2,
                      background: t.previewAccent,
                    }}
                  />
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
