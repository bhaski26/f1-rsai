import type { ReactNode } from "react";

interface PanelProps {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  accent?: "none" | "red" | "cyan" | "purple";
  className?: string;
  children: ReactNode;
}

export function Panel({
  title,
  subtitle,
  actions,
  accent = "none",
  className = "",
  children,
}: PanelProps) {
  const accentCls =
    accent === "red"
      ? "panel-accent-red"
      : accent === "cyan"
        ? "panel-accent-cyan"
        : accent === "purple"
          ? "panel-accent-purple"
          : "";

  return (
    <section className={`panel ${accentCls} ${className}`.trim()}>
      {(title || actions) && (
        <header className="panel-header">
          <div>
            {title && <h2 className="panel-title">{title}</h2>}
            {subtitle && <div className="panel-subtitle">{subtitle}</div>}
          </div>
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}
