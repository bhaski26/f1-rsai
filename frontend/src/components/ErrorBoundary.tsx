import { AlertTriangle, RefreshCw } from "lucide-react";
import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error captured and displayed via accessible fallback UI
  }

  render() {
    if (this.state.error) {
      return (
        <div className="state-banner error" role="alert" style={{ margin: 20 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 800 }}>
            <AlertTriangle size={18} className="text-bad" />
            <span>F1-RSAI Studio View Recovery</span>
          </div>
          <p className="text-muted">
            An unexpected rendering error occurred: {this.state.error.message}
          </p>
          <div>
            <button
              type="button"
              onClick={() => this.setState({ error: null })}
            >
              <RefreshCw size={13} /> Recover View
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
