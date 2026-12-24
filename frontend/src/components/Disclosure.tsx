import { ChevronRight } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

interface DisclosureProps {
  title: ReactNode;
  summary?: string;
  badge?: ReactNode;
  defaultOpen?: boolean;
  children: ReactNode;
}

export function Disclosure({
  title,
  summary,
  badge,
  defaultOpen = false,
  children,
}: DisclosureProps) {
  const [open, setOpen] = useState(defaultOpen);

  useEffect(() => {
    setOpen(defaultOpen);
  }, [defaultOpen]);

  return (
    <section className="disclosure">
      <button
        type="button"
        className="disclosure-trigger"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <div className="disclosure-title-wrap">
          <span className="disclosure-title">
            <ChevronRight
              size={15}
              className={`nav-chevron ${open ? "open" : ""}`}
              aria-hidden="true"
            />
            {title}
          </span>
          {summary && <span className="disclosure-summary">{summary}</span>}
        </div>
        {badge && <div style={{ flexShrink: 0 }}>{badge}</div>}
      </button>
      {open && <div className="disclosure-body">{children}</div>}
    </section>
  );
}
