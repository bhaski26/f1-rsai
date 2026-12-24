import { AlertTriangle, RefreshCw } from "lucide-react";

export function WorkstationSkeleton() {
  return (
    <div className="command-grid" aria-busy="true" aria-label="Loading race strategy workstation">
      <div className="skeleton-block" style={{ height: 420 }} />
      <div className="stack">
        <div className="skeleton-block" style={{ height: 150 }} />
        <div className="skeleton-block" style={{ height: 260 }} />
      </div>
      <div className="skeleton-block" style={{ height: 420 }} />
    </div>
  );
}

export function ErrorStateBanner({
  title,
  message,
  onRetry,
}: {
  title: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="state-banner error" role="alert">
      <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700 }}>
        <AlertTriangle size={16} className="text-bad" />
        <span>{title}</span>
      </div>
      <p className="text-muted">{message}</p>
      {onRetry && (
        <div>
          <button type="button" onClick={onRetry}>
            <RefreshCw size={13} /> Retry Request
          </button>
        </div>
      )}
    </div>
  );
}

export function EmptyStateBox({
  title,
  detail,
}: {
  title: string;
  detail: string;
}) {
  return (
    <div className="state-banner">
      <strong>{title}</strong>
      <p className="text-muted">{detail}</p>
    </div>
  );
}
