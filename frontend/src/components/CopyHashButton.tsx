import { Check, Copy } from "lucide-react";
import { useState } from "react";

export function CopyHashButton({ value, label }: { value: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable in insecure context
    }
  };

  return (
    <button
      type="button"
      onClick={() => void handleCopy()}
      title={`Copy ${label ?? "fingerprint"}`}
      aria-label={`Copy ${label ?? "fingerprint"}`}
      style={{ padding: "3px 7px", fontSize: "11px" }}
    >
      {copied ? <Check size={12} className="text-good" /> : <Copy size={12} />}
      <span>{copied ? "Copied" : "Copy"}</span>
    </button>
  );
}
