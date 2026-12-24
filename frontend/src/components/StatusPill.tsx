import type { ReactNode } from "react";

export type PillVariant = "default" | "red" | "cyan" | "purple" | "green" | "amber" | "danger";

interface StatusPillProps {
  variant?: PillVariant;
  children: ReactNode;
  title?: string;
}

export function StatusPill({ variant = "default", children, title }: StatusPillProps) {
  const cls = variant === "default" ? "pill" : `pill pill-${variant}`;
  return (
    <span className={cls} title={title}>
      {children}
    </span>
  );
}
