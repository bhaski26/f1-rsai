import {
  BarChart3,
  Bell,
  ChevronRight,
  Compass,
  FlaskConical,
  GitBranch,
  Home,
  LineChart,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Radio,
  Search,
  Settings,
  X,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import { useStrategy } from "../app/StrategyContext";
import { CommandPalette } from "../components/CommandPalette";
import { NotificationDrawer, ToastStack } from "../components/NotificationCenter";
import { StatusPill } from "../components/StatusPill";
import { ThemeQuickSwitcher } from "../components/ThemeQuickSwitcher";
import { DecisionTimelineBar } from "../features/playback/DecisionTimelineBar";
import { useNotificationStore } from "../stores/useNotificationStore";
import { useSettingsStore } from "../stores/useSettingsStore";
import { fmtPretty } from "../utils/format";

interface NavChild {
  to: string;
  label: string;
}

interface NavGroup {
  id: string;
  label: string;
  icon: LucideIcon;
  defaultPath: string;
  children?: NavChild[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    id: "home",
    label: "Home",
    icon: Home,
    defaultPath: "/",
  },
  {
    id: "race-centre",
    label: "Race Centre",
    icon: Radio,
    defaultPath: "/command",
    children: [
      { to: "/command", label: "Race Command Centre" },
      { to: "/historical", label: "Historical Race Explorer" },
    ],
  },
  {
    id: "strategy",
    label: "Strategy",
    icon: GitBranch,
    defaultPath: "/strategy",
    children: [
      { to: "/strategy", label: "Strategy Intelligence" },
      { to: "/explanations", label: "Decision Explanations" },
    ],
  },
  {
    id: "analytics",
    label: "Analytics",
    icon: LineChart,
    defaultPath: "/telemetry",
    children: [
      { to: "/telemetry", label: "Telemetry" },
      { to: "/tyres", label: "Tyres & Stints" },
    ],
  },
  {
    id: "simulation",
    label: "Simulation",
    icon: BarChart3,
    defaultPath: "/simulation",
    children: [
      { to: "/simulation", label: "Race Simulation" },
      { to: "/scenarios", label: "Scenario Analysis" },
    ],
  },
  {
    id: "research",
    label: "Research",
    icon: FlaskConical,
    defaultPath: "/history",
    children: [
      { to: "/history", label: "Decision History" },
      { to: "/experiments", label: "Experiments & Reports" },
      { to: "/data", label: "Data Library" },
      { to: "/integrity", label: "Model & Data Integrity" },
    ],
  },
  {
    id: "settings",
    label: "Settings",
    icon: Settings,
    defaultPath: "/settings",
    children: [
      { to: "/settings", label: "Preferences" },
      { to: "/help", label: "Help & Documentation" },
    ],
  },
];

function findActiveContext(pathname: string): { group: NavGroup; pageLabel: string } {
  for (const group of NAV_GROUPS) {
    if (!group.children && group.defaultPath === pathname) {
      return { group, pageLabel: "Overview" };
    }
    const child = group.children?.find((c) => c.to === pathname);
    if (child) {
      return { group, pageLabel: child.label };
    }
  }
  return { group: NAV_GROUPS[0]!, pageLabel: "Overview" };
}

export function AppShell({ children }: { children: ReactNode }) {
  const { catalog, frame, selectedDriverId, selectDriver } = useStrategy();

  const desktopCollapsed = useSettingsStore(
    (s) => s.settings.sidebarCollapsed,
  );

  const [isMobile, setIsMobile] = useState(
    () =>
      typeof window.matchMedia === "function" &&
      window.matchMedia("(max-width: 1024px)").matches,
  );

  const collapsed = !isMobile && desktopCollapsed;
  const updateSetting = useSettingsStore((s) => s.update);
  const unreadCount = useNotificationStore((s) => s.items.filter((i) => !i.read).length);

  const location = useLocation();
  const navigate = useNavigate();

  const activeCtx = useMemo(() => findActiveContext(location.pathname), [location.pathname]);

  const [expandedGroupId, setExpandedGroupId] = useState<string>(activeCtx.group.id);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);

  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;

    const media = window.matchMedia("(max-width: 1024px)");

    const syncViewport = () => {
      setIsMobile(media.matches);
      if (!media.matches) setMobileOpen(false);
    };

    syncViewport();
    media.addEventListener("change", syncViewport);

    return () => {
      media.removeEventListener("change", syncViewport);
    };
  }, []);

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!isMobile || !mobileOpen) return;

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMobileOpen(false);
    };

    window.addEventListener("keydown", closeOnEscape);

    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", closeOnEscape);
    };
  }, [isMobile, mobileOpen]);

  // Automatically expand only the active primary section when route changes
  useEffect(() => {
    setExpandedGroupId(activeCtx.group.id);
  }, [activeCtx.group.id]);

  // Global Ctrl+K / Cmd+K shortcut for Command Palette
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const isHistoricalRoute = location.pathname === "/historical";
  const isHomeRoute = location.pathname === "/";
  const isSettingsRoute = location.pathname === "/settings" || location.pathname === "/help";
  const showReplayDock = !isHistoricalRoute && !isHomeRoute && !isSettingsRoute;
  const showDriverSelector =
    !isHistoricalRoute && !isSettingsRoute && Boolean(catalog && selectedDriverId);

  const sources = frame?.observations.evidence_source_modes
    .map((m) => fmtPretty(m).toUpperCase())
    .join(", ");

  return (
    <div className={`app-shell ${collapsed ? "sidebar-collapsed" : ""}`}>
      <div className="top-accent-line" aria-hidden="true" />

      {isMobile && mobileOpen && (
        <button
          type="button"
          className="mobile-nav-backdrop"
          aria-label="Dismiss navigation menu"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <aside
        id="primary-navigation"
        className={`sidebar ${mobileOpen ? "mobile-open" : ""}`}
        aria-label="Primary navigation"
        inert={isMobile && !mobileOpen}
        aria-hidden={isMobile && !mobileOpen ? true : undefined}
      >
        <div className="sidebar-brand">
          <div
            className="brand-lockup"
            style={{ cursor: "pointer" }}
            onClick={() => {
              navigate("/");
              setMobileOpen(false);
            }}
          >
            <div className="brand-blades" aria-hidden="true">
              <span className="brand-blade-red" />
              <span className="brand-blade-white" />
            </div>
            {!collapsed && (
              <div className="brand-wordmark">
                <div className="brand-title">
                  F1<span>RSAI</span>
                </div>
                <div className="brand-sub">Studio · v1.0</div>
              </div>
            )}
          </div>
          <button
            type="button"
            className="mobile-sidebar-close"
            aria-label="Close navigation"
            onClick={() => setMobileOpen(false)}
          >
            <X size={18} />
          </button>

          <button
            type="button"
            className="desktop-sidebar-toggle"
            onClick={() =>
              updateSetting("sidebarCollapsed", !desktopCollapsed)
            }
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            style={{ padding: "5px 7px", background: "transparent", borderColor: "transparent" }}
          >
            {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="Application sections">
          {NAV_GROUPS.map((group) => {
            const Icon = group.icon;
            const isGroupActive = activeCtx.group.id === group.id;
            const isOpen = expandedGroupId === group.id;

            if (!group.children) {
              return (
                <div key={group.id} className="nav-group">
                  <NavLink
                    to={group.defaultPath}
                    end
                    className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
                    onClick={() => setMobileOpen(false)}
                    title={collapsed ? group.label : undefined}
                  >
                    <Icon size={17} style={{ flexShrink: 0 }} />
                    {!collapsed && <span>{group.label}</span>}
                  </NavLink>
                </div>
              );
            }

            return (
              <div key={group.id} className="nav-group">
                <button
                  type="button"
                  className={`nav-group-trigger ${isGroupActive ? "active" : ""}`}
                  aria-expanded={!collapsed && isOpen}
                  title={collapsed ? group.label : undefined}
                  onClick={() => {
                    if (collapsed) {
                      navigate(group.defaultPath);
                      setMobileOpen(false);
                      return;
                    }
                    if (!isOpen) {
                      setExpandedGroupId(group.id);
                      if (!isGroupActive && !isMobile) {
                        navigate(group.defaultPath);
                      }
                    } else {
                      setExpandedGroupId("");
                    }
                  }}
                >
                  <span className="nav-group-left">
                    <Icon size={17} style={{ flexShrink: 0 }} />
                    {!collapsed && <span>{group.label}</span>}
                  </span>
                  {!collapsed && (
                    <ChevronRight
                      size={14}
                      className={`nav-chevron ${isOpen ? "open" : ""}`}
                      aria-hidden="true"
                    />
                  )}
                </button>

                {!collapsed && isOpen && (
                  <div className="nav-group-children">
                    {group.children.map((child) => (
                      <NavLink
                        key={child.to}
                        to={child.to}
                        className={({ isActive }) =>
                          `nav-link nav-sublink ${isActive ? "active" : ""}`
                        }
                        onClick={() => setMobileOpen(false)}
                      >
                        <span>{child.label}</span>
                      </NavLink>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="sidebar-footer">
            <div className="research-pill-block">
              <strong>Research Only · Read-Only</strong>
              Research platform. Not authorized for operational race decisions.
            </div>
          </div>
        )}
      </aside>

      <div className="shell-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileOpen((v) => !v)}
              aria-label={mobileOpen ? "Close menu" : "Open menu"}
              aria-expanded={mobileOpen}
              aria-controls="primary-navigation"
            >
              {mobileOpen ? <X size={16} /> : <Menu size={16} />}
            </button>

            <div className="topbar-breadcrumb" aria-label="Breadcrumb">
              <span className="topbar-breadcrumb-group">{activeCtx.group.label}</span>
              <span className="topbar-breadcrumb-sep">/</span>
              <span className="topbar-breadcrumb-page">{activeCtx.pageLabel}</span>
            </div>

            {showDriverSelector && catalog && selectedDriverId && (
              <>
                <span className="topbar-divider topbar-hide-tablet" aria-hidden="true" />
                <label
                  className="topbar-driver-selector"
                  style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
                >
                  <span className="sr-only">Selected Driver</span>
                  <select
                    aria-label="Selected Driver"
                    value={selectedDriverId}
                    onChange={(e) => selectDriver(e.target.value)}
                    className="mono"
                    style={{ padding: "5px 10px", fontWeight: 600 }}
                  >
                    {catalog.drivers.map((d) => (
                      <option key={d.driver_id} value={d.driver_id}>
                        Car {d.driver_id}
                      </option>
                    ))}
                  </select>
                </label>
              </>
            )}
          </div>

          <div className="topbar-right">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label="Open global search and command palette"
              title="Search & Commands (Ctrl+K)"
              style={{ background: "var(--bg-inset)" }}
            >
              <Search size={14} />
              <span className="topbar-hide-mobile">Search</span>
              <span className="kbd-chip topbar-hide-tablet">Ctrl+K</span>
            </button>

            <button
              type="button"
              className="topbar-hide-tablet"
              onClick={() => navigate(isHistoricalRoute ? "/command" : "/historical")}
              title={
                isHistoricalRoute
                  ? "Switch to Synthetic Strategy Command Centre"
                  : "Switch to Real Historical Formula 1 Archive Explorer"
              }
            >
              <Compass size={14} />
              <span>{isHistoricalRoute ? "Strategy Sim" : "Historical F1"}</span>
            </button>

            <ThemeQuickSwitcher />

            <button
              type="button"
              onClick={() => setNotifOpen(true)}
              aria-label="Open notifications"
              title="Activity & Notification Centre"
              style={{ padding: "7px 9px" }}
            >
              <Bell size={15} />
              {unreadCount > 0 && <StatusPill variant="red">{unreadCount}</StatusPill>}
            </button>

            <StatusPill variant={isHistoricalRoute ? "cyan" : "amber"}>
              {isHistoricalRoute ? "MODE: HISTORICAL EXPLORER" : "DATA: " + (sources ?? "PENDING")}
            </StatusPill>
          </div>
        </header>

        <main className="page-content">{children}</main>
        {showReplayDock && <DecisionTimelineBar />}
      </div>

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
      <NotificationDrawer open={notifOpen} onClose={() => setNotifOpen(false)} />
      <ToastStack />
    </div>
  );
}
