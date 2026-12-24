import type { TyreCompound } from "../types/dashboard";
import { getCompoundStyle } from "../utils/format";

interface CompoundBadgeProps {
  compound: TyreCompound | null | undefined;
  ageLaps?: number | null;
  showLabel?: boolean;
  setId?: string | null;
}

export function CompoundBadge({
  compound,
  ageLaps,
  showLabel = false,
  setId,
}: CompoundBadgeProps) {
  const style = getCompoundStyle(compound);
  const titleParts = [style.label];
  if (setId) titleParts.push(`Set: ${setId}`);
  if (ageLaps !== null && ageLaps !== undefined) titleParts.push(`Age: ${ageLaps} laps`);

  return (
    <span className="compound-wrap" title={titleParts.join(" · ")}>
      <span className={`compound-ring ${style.className}`} aria-label={style.label}>
        {style.letter}
      </span>
      {showLabel && <span className="mono">{style.label.toUpperCase()}</span>}
      {ageLaps !== null && ageLaps !== undefined && (
        <span className="mono text-muted" style={{ fontSize: "10.5px" }}>
          {ageLaps}L
        </span>
      )}
    </span>
  );
}
