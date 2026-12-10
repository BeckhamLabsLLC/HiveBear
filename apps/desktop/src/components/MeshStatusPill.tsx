import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Network, Users, WifiOff } from "lucide-react";
import { useMeshPulse } from "../hooks/useMeshPulse";
import { getNetworkPeerCount } from "../lib/invoke";

/** Network-wide count; the Rust side caches it for five minutes. */
function useNetworkPeerCount(): number | null {
  const [count, setCount] = useState<number | null>(null);
  useEffect(() => {
    let cancelled = false;
    const tick = () => getNetworkPeerCount().then((n) => { if (!cancelled) setCount(n); }).catch(() => {});
    tick();
    const id = setInterval(tick, 300_000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);
  return count;
}

/**
 * Compact mesh-status widget for the Dashboard header.
 *
 * Shows one of:
 *   - "Mesh idle" with a muted dot (not running yet — CTA to enable)
 *   - "You're early" when registered but nobody else is online
 *   - "Mesh active · N peers" when running with peers
 *   - "Mesh unreachable" when the poll fails repeatedly
 *
 * This is the retention lever: users need to see that the mesh is
 * running and that they are connected to others.
 */
export default function MeshStatusPill() {
  const { status, loading, error } = useMeshPulse();
  const network = useNetworkPeerCount();
  const navigate = useNavigate();

  const { label, tone, icon, title } = describe(status, loading, error, network);

  return (
    <button
      onClick={() => navigate("/mesh")}
      className={[
        "interactive-hover group inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs",
        tone === "active"
          ? "border-success/30 bg-success/10 text-success hover:bg-success/15"
          : tone === "connecting"
          ? "border-paw-500/30 bg-paw-500/10 text-paw-400 hover:bg-paw-500/15"
          : tone === "error"
          ? "border-warning/30 bg-warning/10 text-warning hover:bg-warning/15"
          : "border-border bg-surface-overlay text-text-muted hover:text-text-secondary",
      ].join(" ")}
      aria-label={title ?? label}
      title={title}
    >
      {icon}
      <span className="font-medium">{label}</span>
    </button>
  );
}

export const EARLY_MESSAGE =
  "You're early — no peers online yet. Your machine will help others as the hive grows.";

function describe(
  status: ReturnType<typeof useMeshPulse>["status"],
  loading: boolean,
  error: boolean,
  network: number | null,
) {
  if (loading && !status) {
    return {
      label: "Mesh …",
      tone: "idle" as const,
      icon: <span className="h-1.5 w-1.5 rounded-full bg-text-muted" aria-hidden />,
    };
  }
  if (error) {
    return {
      label: "Mesh unreachable",
      tone: "error" as const,
      icon: <WifiOff size={12} aria-hidden />,
    };
  }
  if (!status || !status.running) {
    // Show who is out there: the local count is always 0 before joining.
    return {
      label: network ? `Mesh idle · ${network} online` : "Mesh idle",
      tone: "idle" as const,
      icon: <Network size={12} aria-hidden />,
      title: network
        ? `${network} peer${network === 1 ? " is" : "s are"} on the hive right now. Click to join.`
        : undefined,
    };
  }
  // Running locally but unregistered is not "connecting" — nothing will
  // change until the coordination server comes back, and an indefinite
  // "connecting" spinner is how this looked like a hang.
  if (!status.registered) {
    return {
      label: "Mesh offline",
      tone: "error" as const,
      icon: <WifiOff size={12} aria-hidden />,
      title: status.last_error ?? undefined,
    };
  }
  // Registered with nobody else online is a settled state, not a pending
  // one. Showing "connecting" here meant a spinner that never resolved.
  if (status.peer_count === 0) {
    return {
      label: "You're early · no peers yet",
      tone: "connecting" as const,
      icon: <Network size={12} aria-hidden />,
      title: EARLY_MESSAGE,
    };
  }
  return {
    label: `Mesh active · ${status.peer_count} peer${status.peer_count === 1 ? "" : "s"}`,
    tone: "active" as const,
    icon: <Users size={12} aria-hidden />,
  };
}
