import { motion } from "framer-motion";
import { BookOpen, Keyboard, Sparkles } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { Panel } from "../components/Panel";
import { StatusPill } from "../components/StatusPill";
import { useSettingsStore } from "../stores/useSettingsStore";
import { useWorkspaceStore } from "../stores/useWorkspaceStore";

export function HelpPage() {
  const navigate = useNavigate();
  const reducedMotion = useSettingsStore((s) => s.settings.reducedMotion);
  const setOnboardingCompleted = useWorkspaceStore((s) => s.setOnboardingCompleted);

  return (
    <motion.div
      initial={reducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="stack"
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">Help, Shortcuts &amp; Research Methodology</h1>
          <p className="page-desc">
            Operational guide to F1-RSAI Studio terminology, causal replay invariants, and
            keyboard workflows.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            setOnboardingCompleted(false);
            navigate("/");
          }}
        >
          <Sparkles size={13} /> Reopen Guided Tour
        </button>
      </div>

      <div className="grid-2col">
        <Panel
          title={
            <>
              <Keyboard size={14} /> Keyboard Shortcuts
            </>
          }
          accent="cyan"
        >
          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-key">Open Global Search &amp; Command Palette</span>
              <span className="kbd-chip">Ctrl + K</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Previous Historical Decision</span>
              <span className="kbd-chip">Arrow Left (←)</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Next Historical Decision</span>
              <span className="kbd-chip">Arrow Right (→)</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Play / Pause Decision Replay</span>
              <span className="kbd-chip">Space</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Jump to Latest Decision</span>
              <span className="kbd-chip">End</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Close Modal / Command Palette</span>
              <span className="kbd-chip">Escape</span>
            </div>
          </div>
        </Panel>

        <Panel
          title={
            <>
              <BookOpen size={14} /> Evidence &amp; Data Classification
            </>
          }
          accent="red"
        >
          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-key">
                <StatusPill variant="cyan">OBSERVED</StatusPill>
              </span>
              <span className="kv-val">
                Reconstructed strictly from telemetry available at or before decision cutoff
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-key">
                <StatusPill variant="purple">MODELED</StatusPill>
              </span>
              <span className="kv-val">
                Paired Monte Carlo trial summaries, risk-adjusted gains &amp; stress tests
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-key">
                <StatusPill variant="amber">SYNTHETIC</StatusPill>
              </span>
              <span className="kv-val">
                Deterministic demonstration generated via TimedRaceEngine (not live F1)
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-key">
                <StatusPill>INTEGRITY</StatusPill>
              </span>
              <span className="kv-val">
                SHA-256 digests verify artifact reproducibility; not digital signatures
              </span>
            </div>
          </div>
        </Panel>
      </div>

      <Panel title="Strategy Evaluation & Accounting Conventions">
        <div className="grid-2col">
          <div>
            <strong style={{ display: "block", marginBottom: 6 }}>
              Reference vs. Robust Selection
            </strong>
            <p className="text-muted">
              The <strong>Reference</strong> call is the highest risk-adjusted gain candidate that
              passes all 4 Phase 8 eligibility gates under the reference future-event configuration.
              The <strong>Robust</strong> call ranks strategies across all supplied unweighted
              stress scenarios using minimax eligibility, worst-case risk-adjusted gain, and regret.
            </p>
          </div>
          <div>
            <strong style={{ display: "block", marginBottom: 6 }}>
              Completed-Distance Clock Accounting
            </strong>
            <p className="text-muted">
              Clock attribution measures <code>baseline duration − alternative duration</code> across
              comparable finished trials. Positive seconds indicate shorter modeled duration for the
              alternative. This is descriptive accounting, not proof of independent causal effects.
            </p>
          </div>
        </div>
      </Panel>
    </motion.div>
  );
}
