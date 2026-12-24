import { create } from "zustand";
import { useSettingsStore } from "./useSettingsStore";

export type NotificationSeverity = "info" | "success" | "warning" | "error";

export interface AppNotification {
  id: string;
  severity: NotificationSeverity;
  title: string;
  detail: string;
  timestamp: string;
  read: boolean;
  essential?: boolean;
}

interface NotificationStore {
  items: AppNotification[];
  toasts: AppNotification[];
  notify: (params: {
    severity: NotificationSeverity;
    title: string;
    detail: string;
    essential?: boolean;
  }) => void;
  markAllRead: () => void;
  markRead: (id: string) => void;
  dismiss: (id: string) => void;
  dismissToast: (id: string) => void;
  clearAll: () => void;
}

export const useNotificationStore = create<NotificationStore>((set, get) => ({
  items: [],
  toasts: [],

  notify: ({ severity, title, detail, essential = false }) => {
    const allowNonEssential =
      useSettingsStore.getState().settings.nonEssentialNotifications;
    if (!essential && !allowNonEssential && severity !== "error") {
      return;
    }

    const entry: AppNotification = {
      id: `n_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      severity,
      title,
      detail,
      timestamp: new Date().toLocaleTimeString(),
      read: false,
      essential,
    };

    set({
      items: [entry, ...get().items].slice(0, 50),
      toasts: [entry, ...get().toasts].slice(0, 3),
    });

    window.setTimeout(() => {
      set({ toasts: get().toasts.filter((t) => t.id !== entry.id) });
    }, 4200);
  },

  markAllRead: () =>
    set({ items: get().items.map((n) => ({ ...n, read: true })) }),

  markRead: (id) =>
    set({
      items: get().items.map((n) => (n.id === id ? { ...n, read: true } : n)),
    }),

  dismiss: (id) =>
    set({
      items: get().items.filter((n) => n.id !== id),
      toasts: get().toasts.filter((t) => t.id !== id),
    }),

  dismissToast: (id) =>
    set({ toasts: get().toasts.filter((t) => t.id !== id) }),

  clearAll: () => set({ items: [], toasts: [] }),
}));
