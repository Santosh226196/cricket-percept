"use client";

import clsx from "clsx";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

import { api } from "@/lib/api";
import type { Health } from "@/lib/types";

const LINKS = [
  { href: "/", label: "Home" },
  { href: "/videos", label: "Videos" },
  { href: "/players", label: "Players" },
  { href: "/system", label: "System" },
];

export function Nav() {
  const pathname = usePathname();
  const [health, setHealth] = useState<Health | null>(null);
  const [reachable, setReachable] = useState(true);

  useEffect(() => {
    let cancelled = false;
    const check = () =>
      api
        .health()
        .then((value) => {
          if (cancelled) return;
          setHealth(value);
          setReachable(true);
        })
        .catch(() => !cancelled && setReachable(false));

    check();
    // The backend can be restarted underneath a long-lived tab; a slow poll
    // means the header stops claiming everything is fine.
    const timer = window.setInterval(check, 30000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  return (
    <header className="sticky top-0 z-30 border-b border-ground-line bg-ground/95 backdrop-blur">
      <div className="mx-auto flex w-full max-w-7xl flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-2.5">
          <span aria-hidden className="text-lg">
            🏏
          </span>
          <span className="text-sm font-semibold tracking-tight text-white">
            CricketVision <span className="text-pitch">AI</span>
          </span>
        </Link>

        <nav className="flex items-center gap-1">
          {LINKS.map((link) => {
            const active =
              link.href === "/" ? pathname === "/" : pathname.startsWith(link.href);
            return (
              <Link
                key={link.href}
                href={link.href}
                className={clsx(
                  "rounded-lg px-3 py-1.5 text-sm transition-colors",
                  active
                    ? "bg-ground-card text-white"
                    : "text-slate-400 hover:bg-ground-soft hover:text-slate-200",
                )}
              >
                {link.label}
              </Link>
            );
          })}
        </nav>

        <div className="ml-auto flex items-center gap-3 text-xs">
          {!reachable ? (
            <span className="flex items-center gap-1.5 text-alert">
              <span className="h-1.5 w-1.5 rounded-full bg-alert" />
              API unreachable
            </span>
          ) : health ? (
            <>
              <span
                className="flex items-center gap-1.5 text-slate-400"
                title={health.gpu_name ?? "No CUDA device detected"}
              >
                <span
                  className={clsx(
                    "h-1.5 w-1.5 rounded-full",
                    health.gpu_available ? "bg-bat" : "bg-slate-600",
                  )}
                />
                {health.gpu_available ? "GPU" : "CPU"}
              </span>
              {health.detector_is_fallback && (
                <span className="text-estimate" title="Running pretrained COCO weights">
                  fallback detector
                </span>
              )}
              <span className="hidden text-slate-600 sm:inline">v{health.version}</span>
            </>
          ) : (
            <span className="text-slate-600">checking…</span>
          )}
        </div>
      </div>
    </header>
  );
}
