/**
 * Shared primitives.
 *
 * `Metric` and `EstimateValue` carry the product's core rule into the markup:
 * an uncalibrated number is visibly an estimate, and a metric that is missing
 * because nobody supplied run data says so instead of showing a zero.
 */

import clsx from "clsx";
import type { ReactNode } from "react";

import { UNKNOWN, formatEstimate } from "@/lib/format";
import type { Estimate } from "@/lib/types";

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

export function Card({
  title,
  subtitle,
  action,
  children,
  className,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={clsx(
        "rounded-xl border border-ground-line bg-ground-card/60 p-5 animate-fade-in",
        className,
      )}
    >
      {(title || action) && (
        <header className="mb-4 flex items-start justify-between gap-4">
          <div>
            {title && (
              <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-200">
                {title}
              </h2>
            )}
            {subtitle && <p className="mt-1 text-xs text-slate-400">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function SectionHeading({
  title,
  description,
}: {
  title: string;
  description?: string;
}) {
  return (
    <div className="mb-5">
      <h1 className="text-2xl font-semibold text-white">{title}</h1>
      {description && <p className="mt-1 max-w-3xl text-sm text-slate-400">{description}</p>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

export function Metric({
  label,
  value,
  hint,
  unavailable,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  /**
   * Why this metric has no value. Setting it renders a dash plus the reason,
   * which is the only correct way to show a run-dependent metric with no runs.
   */
  unavailable?: string;
  tone?: "default" | "estimate" | "good" | "warn";
}) {
  const toneClass = {
    default: "text-white",
    estimate: "text-estimate",
    good: "text-bat",
    warn: "text-alert",
  }[tone];

  return (
    <div className="rounded-lg border border-ground-line bg-ground-soft/60 px-4 py-3">
      <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
        {label}
      </p>
      <p className={clsx("mt-1 text-xl font-semibold tabular-nums", unavailable ? "text-slate-500" : toneClass)}>
        {unavailable ? UNKNOWN : value}
      </p>
      {(unavailable || hint) && (
        <p className="mt-1 text-[11px] leading-snug text-slate-500">{unavailable ?? hint}</p>
      )}
    </div>
  );
}

/**
 * Renders a physical quantity with its unit, and flags it when the camera is
 * uncalibrated. Spec sections 23, 39 and 57 are emphatic that a pixel
 * measurement must not be presented as though it were metres per second.
 */
export function EstimateValue({
  estimate,
  digits,
  showBadge = true,
}: {
  estimate: Estimate | null | undefined;
  digits?: number;
  showBadge?: boolean;
}) {
  if (!estimate) return <span className="text-slate-500">{UNKNOWN}</span>;

  return (
    <span className="inline-flex items-baseline gap-2">
      <span className={estimate.calibrated ? "text-white" : "text-estimate"}>
        {formatEstimate(estimate, digits)}
      </span>
      {showBadge && !estimate.calibrated && (
        <Badge tone="estimate" title={estimate.note}>
          estimate
        </Badge>
      )}
    </span>
  );
}

export function Badge({
  children,
  tone = "neutral",
  title,
}: {
  children: ReactNode;
  tone?: "neutral" | "estimate" | "good" | "warn" | "info";
  title?: string;
}) {
  const tones = {
    neutral: "border-slate-600 bg-slate-800/70 text-slate-300",
    estimate: "border-estimate/40 bg-estimate/10 text-estimate",
    good: "border-bat/40 bg-bat/10 text-bat",
    warn: "border-alert/40 bg-alert/10 text-alert",
    info: "border-pitch/40 bg-pitch/10 text-pitch",
  };
  return (
    <span
      title={title}
      className={clsx(
        "inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide",
        tones[tone],
      )}
    >
      {children}
    </span>
  );
}

/**
 * A caveat attached to a panel. Used wherever a stage produced results under a
 * limitation the reader needs to know about.
 */
export function Caveat({
  children,
  tone = "info",
}: {
  children: ReactNode;
  tone?: "info" | "warn";
}) {
  return (
    <p
      className={clsx(
        "rounded-lg border px-3 py-2 text-xs leading-relaxed",
        tone === "warn"
          ? "border-alert/30 bg-alert/5 text-alert/90"
          : "border-pitch/25 bg-pitch/5 text-slate-300",
      )}
    >
      {children}
    </p>
  );
}

/**
 * What a panel shows when it has nothing to show. Always names the reason and,
 * where there is one, the action that would produce data — an empty chart with
 * no explanation reads as a bug.
 */
export function EmptyState({
  title,
  reason,
  action,
}: {
  title: string;
  reason?: string;
  action?: ReactNode;
}) {
  return (
    <div className="rounded-lg border border-dashed border-ground-line bg-ground-soft/40 px-5 py-8 text-center">
      <p className="text-sm font-medium text-slate-300">{title}</p>
      {reason && (
        <p className="mx-auto mt-2 max-w-md text-xs leading-relaxed text-slate-500">{reason}</p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="rounded-lg border border-alert/30 bg-alert/5 px-5 py-4">
      <p className="text-sm font-medium text-alert">Something went wrong</p>
      <p className="mt-1 break-words text-xs text-slate-400">{message}</p>
      {onRetry && (
        <Button className="mt-3" variant="ghost" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 px-1 py-6 text-sm text-slate-400">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-600 border-t-pitch" />
      {label ?? "Loading…"}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

export function Button({
  children,
  onClick,
  variant = "primary",
  disabled,
  type = "button",
  className,
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "primary" | "secondary" | "ghost" | "danger";
  disabled?: boolean;
  type?: "button" | "submit";
  className?: string;
  title?: string;
}) {
  const variants = {
    primary: "bg-pitch text-slate-950 hover:bg-pitch-dim disabled:bg-slate-700 disabled:text-slate-500",
    secondary:
      "border border-ground-line bg-ground-soft text-slate-200 hover:border-slate-500 disabled:text-slate-600",
    ghost: "text-slate-300 hover:bg-ground-soft disabled:text-slate-600",
    danger: "border border-alert/40 text-alert hover:bg-alert/10",
  };
  return (
    <button
      type={type}
      title={title}
      onClick={onClick}
      disabled={disabled}
      className={clsx(
        "inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed",
        variants[variant],
        className,
      )}
    >
      {children}
    </button>
  );
}

export function ProgressBar({
  value,
  tone = "default",
}: {
  /** Fraction in [0, 1]. */
  value: number;
  tone?: "default" | "warn";
}) {
  const pct = Math.max(0, Math.min(100, value * 100));
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-ground-line">
      <div
        className={clsx(
          "h-full rounded-full transition-[width] duration-500 ease-out",
          tone === "warn" ? "bg-alert" : "bg-pitch",
        )}
        style={{ width: `${pct}%` }}
      />
    </div>
  );
}

export function StatusPill({ status }: { status: string }) {
  const map: Record<string, { tone: Parameters<typeof Badge>[0]["tone"]; label: string }> = {
    uploaded: { tone: "neutral", label: "Uploaded" },
    queued: { tone: "info", label: "Queued" },
    processing: { tone: "info", label: "Processing" },
    analysed: { tone: "good", label: "Analysed" },
    failed: { tone: "warn", label: "Failed" },
    pending: { tone: "info", label: "Queued" },
    running: { tone: "info", label: "Running" },
    completed: { tone: "good", label: "Complete" },
    cancelled: { tone: "neutral", label: "Cancelled" },
    not_started: { tone: "neutral", label: "Not analysed" },
  };
  const entry = map[status] ?? { tone: "neutral" as const, label: status };
  return <Badge tone={entry.tone}>{entry.label}</Badge>;
}

export function Table({
  head,
  children,
  className,
}: {
  head: ReactNode[];
  children: ReactNode;
  className?: string;
}) {
  return (
    // Wide tables scroll inside their own container; the page itself never
    // scrolls sideways.
    <div className={clsx("-mx-1 overflow-x-auto px-1", className)}>
      <table className="w-full min-w-[36rem] border-collapse text-sm">
        <thead>
          <tr className="border-b border-ground-line text-left">
            {head.map((cell, index) => (
              <th
                key={index}
                className="whitespace-nowrap px-3 py-2 text-[11px] font-semibold uppercase tracking-wide text-slate-400"
              >
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-ground-line/70">{children}</tbody>
      </table>
    </div>
  );
}
