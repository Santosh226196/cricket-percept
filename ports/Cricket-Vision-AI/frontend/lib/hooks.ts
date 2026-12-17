"use client";

/** Data-fetching and live-progress hooks. */

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, jobSocketUrl } from "./api";
import type { JobProgressFrame, JobStatusPayload } from "./types";

export interface AsyncState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  reload: () => void;
}

/**
 * Run an async loader on mount and whenever `deps` change.
 *
 * A 404 is passed through as `null` data with no error, because across this
 * API "not found" usually means "not analysed yet" — a state the UI should
 * explain, not report as a failure.
 */
export function useAsync<T>(
  loader: () => Promise<T>,
  deps: unknown[] = [],
  { treat404AsEmpty = true }: { treat404AsEmpty?: boolean } = {},
): AsyncState<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    loader()
      .then((value) => {
        if (!cancelled) setData(value);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (treat404AsEmpty && err instanceof ApiError && err.isNotFound) {
          setData(null);
        } else {
          setError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  return { data, error, loading, reload };
}

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

/**
 * Live analysis progress.
 *
 * Subscribes to the job WebSocket, and *also* polls on a slow timer. The poll
 * is not redundant: a proxy that drops WebSocket upgrades, or a socket that
 * dies mid-analysis, would otherwise leave the progress bar frozen at 40% for
 * several minutes with no indication anything is still happening. With both,
 * the socket gives second-by-second updates and the poll guarantees the UI
 * eventually reaches the truth.
 */
export function useJobProgress(
  videoId: string | null,
  initial: JobStatusPayload | null,
  { onComplete }: { onComplete?: () => void } = {},
) {
  const [status, setStatus] = useState<JobStatusPayload | null>(initial);
  const [live, setLive] = useState(false);
  const completedRef = useRef(false);

  useEffect(() => setStatus(initial), [initial]);

  const finish = useCallback(() => {
    if (completedRef.current) return;
    completedRef.current = true;
    onComplete?.();
  }, [onComplete]);

  // --- WebSocket ------------------------------------------------------------
  useEffect(() => {
    const jobId = status?.job_id;
    if (!jobId || !status || TERMINAL.has(status.status)) return;

    let socket: WebSocket | null = null;
    try {
      socket = new WebSocket(jobSocketUrl(jobId));
    } catch {
      return; // fall back to polling
    }

    socket.onopen = () => setLive(true);
    socket.onmessage = (event) => {
      const frame: JobProgressFrame = JSON.parse(event.data);
      if (frame.type === "ping") return;
      setStatus((current) =>
        current
          ? {
              ...current,
              status: frame.status ?? current.status,
              progress: frame.progress ?? current.progress,
              stage: frame.stage ?? current.stage,
              message: frame.message ?? current.message,
              error: frame.error ?? current.error,
            }
          : current,
      );
      if (frame.status && TERMINAL.has(frame.status)) finish();
    };
    socket.onclose = () => setLive(false);
    socket.onerror = () => setLive(false);

    return () => {
      socket?.close();
      setLive(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status?.job_id]);

  // --- polling backstop -----------------------------------------------------
  useEffect(() => {
    if (!videoId || !status || TERMINAL.has(status.status)) return;

    // Slow while the socket is healthy; brisk when it is the only signal.
    const interval = live ? 15000 : 2500;
    const timer = window.setInterval(async () => {
      try {
        const { api } = await import("./api");
        const next = await api.status(videoId);
        setStatus(next);
        if (TERMINAL.has(next.status)) finish();
      } catch {
        /* transient; the next tick will retry */
      }
    }, interval);

    return () => window.clearInterval(timer);
  }, [videoId, status, live, finish]);

  const running =
    Boolean(status) && !TERMINAL.has(status!.status) && status!.status !== "not_started";

  return { status, live, running, setStatus };
}

/** Persist a small piece of UI state (an open tab, a filter) per browser. */
export function useLocalState<T>(key: string, fallback: T) {
  const [value, setValue] = useState<T>(fallback);

  useEffect(() => {
    try {
      const stored = window.localStorage.getItem(key);
      if (stored !== null) setValue(JSON.parse(stored) as T);
    } catch {
      /* private mode or blocked storage: the default is fine */
    }
  }, [key]);

  const update = useCallback(
    (next: T) => {
      setValue(next);
      try {
        window.localStorage.setItem(key, JSON.stringify(next));
      } catch {
        /* not worth surfacing: this is a convenience, not state */
      }
    },
    [key],
  );

  return [value, update] as const;
}
