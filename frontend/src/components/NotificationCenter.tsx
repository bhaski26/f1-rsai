import { Bell, CheckCheck, Trash2, X } from "lucide-react";
import { useNotificationStore } from "../stores/useNotificationStore";
import { StatusPill } from "./StatusPill";

export function NotificationDrawer({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const { items, markAllRead, markRead, dismiss, clearAll } = useNotificationStore();

  if (!open) return null;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Notification Centre"
      onClick={onClose}
    >
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="panel-header" style={{ marginBottom: 4 }}>
          <div className="panel-title">
            <Bell size={14} /> Activity &amp; Notifications
          </div>
          <button type="button" onClick={onClose} aria-label="Close notifications">
            <X size={14} />
          </button>
        </div>

        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" onClick={markAllRead} disabled={items.length === 0}>
            <CheckCheck size={13} /> Mark all read
          </button>
          <button type="button" onClick={clearAll} disabled={items.length === 0}>
            <Trash2 size={13} /> Clear
          </button>
        </div>

        {items.length === 0 ? (
          <div className="state-banner">
            <strong>No activity yet</strong>
            <p className="text-muted">
              Genuine backend connection updates, replay recommendation shifts, exports, and
              workspace actions appear here.
            </p>
          </div>
        ) : (
          <div className="stack" style={{ gap: 8 }}>
            {items.map((n) => (
              <div
                key={n.id}
                className="panel"
                style={{ opacity: n.read ? 0.7 : 1, padding: "10px 12px" }}
                onClick={() => markRead(n.id)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 6,
                    marginBottom: 4,
                  }}
                >
                  <StatusPill
                    variant={
                      n.severity === "success"
                        ? "green"
                        : n.severity === "warning"
                          ? "amber"
                          : n.severity === "error"
                            ? "danger"
                            : "cyan"
                    }
                  >
                    {n.severity.toUpperCase()}
                  </StatusPill>
                  <span className="mono text-muted" style={{ fontSize: "10px" }}>
                    {n.timestamp}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      dismiss(n.id);
                    }}
                    aria-label="Dismiss notification"
                    style={{ padding: "2px 4px" }}
                  >
                    <X size={12} />
                  </button>
                </div>
                <strong style={{ display: "block", fontSize: "12px" }}>{n.title}</strong>
                <p className="text-muted" style={{ fontSize: "11.5px", marginTop: 2 }}>
                  {n.detail}
                </p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function ToastStack() {
  const { toasts, dismissToast } = useNotificationStore();
  if (toasts.length === 0) return null;

  return (
    <div className="toast-stack" aria-live="polite" aria-label="Recent notifications">
      {toasts.map((t) => (
        <div key={t.id} className={`toast-item ${t.severity}`}>
          <div>
            <strong style={{ display: "block", marginBottom: 2 }}>{t.title}</strong>
            <span className="text-muted" style={{ fontSize: "11px" }}>
              {t.detail}
            </span>
          </div>
          <button
            type="button"
            onClick={() => dismissToast(t.id)}
            aria-label="Dismiss toast"
            style={{ padding: "2px 4px", border: 0, background: "transparent" }}
          >
            <X size={13} />
          </button>
        </div>
      ))}
    </div>
  );
}
