/**
 * Typed client for the CricketVision API.
 *
 * Every request goes to a relative `/api/...` path. `next.config.mjs` rewrites
 * those onto the FastAPI backend, so the browser only ever sees one origin:
 * no CORS preflight, and the same code works in `next dev`, in a Docker
 * compose stack and behind a reverse proxy without rebuilding.
 */

import type {
  Analytics,
  BallTrajectory,
  Capabilities,
  Comparison,
  CricketEvent,
  Delivery,
  DeliveryBulkUpdateItem,
  DeliveryBulkUpdateResult,
  DeliveryUpdate,
  DetectionsResponse,
  Health,
  Job,
  JobStatusPayload,
  Player,
  PlayerStatistics,
  Shot,
  Track,
  Video,
  VideoList,
  AnalyseRequest,
} from "./types";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string,
    readonly path: string,
  ) {
    super(`${status} ${detail}`);
    this.name = "ApiError";
  }

  /** True when the resource genuinely does not exist yet, e.g. "not analysed". */
  get isNotFound(): boolean {
    return this.status === 404;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init?.body && !(init.body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : {}),
      ...init?.headers,
    },
    cache: "no-store",
  });

  if (!response.ok) {
    // FastAPI returns {detail: string} for HTTPException and a list of field
    // errors for a 422; both are worth surfacing verbatim rather than
    // collapsing to "request failed".
    let detail = response.statusText;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        detail = body.detail
          .map((e: any) => `${(e.loc ?? []).slice(1).join(".")}: ${e.msg}`)
          .join("; ");
      }
    } catch {
      /* non-JSON error body; the status text will do */
    }
    throw new ApiError(response.status, detail, path);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

/** Resolve a promise to `null` on 404 instead of throwing. */
export async function orNull<T>(promise: Promise<T>): Promise<T | null> {
  try {
    return await promise;
  } catch (error) {
    if (error instanceof ApiError && error.isNotFound) return null;
    throw error;
  }
}

export const api = {
  // --- system ---------------------------------------------------------------
  health: () => request<Health>("/api/health"),
  capabilities: () => request<Capabilities>("/api/capabilities"),
  worker: () => request<Record<string, unknown>>("/api/worker"),

  // --- videos ---------------------------------------------------------------
  listVideos: (limit = 50, offset = 0) =>
    request<VideoList>(`/api/videos?limit=${limit}&offset=${offset}`),

  getVideo: (id: string) => request<Video>(`/api/videos/${id}`),

  deleteVideo: (id: string) =>
    request<void>(`/api/videos/${id}`, { method: "DELETE" }),

  /**
   * Uploads with XHR rather than fetch: only XHR exposes upload progress, and
   * a match video is large enough that a progress bar is not optional.
   */
  uploadVideo: (
    file: File,
    onProgress?: (fraction: number) => void,
  ): Promise<Video> =>
    new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);

      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/videos/upload");
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(event.loaded / event.total);
        }
      });
      xhr.addEventListener("load", () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText) as Video);
        } else {
          let detail = xhr.statusText;
          try {
            detail = JSON.parse(xhr.responseText).detail ?? detail;
          } catch {
            /* keep the status text */
          }
          reject(new ApiError(xhr.status, detail, "/api/videos/upload"));
        }
      });
      xhr.addEventListener("error", () =>
        reject(new ApiError(0, "Network error during upload", "/api/videos/upload")),
      );
      xhr.send(form);
    }),

  analyse: (id: string, options: AnalyseRequest = {}) =>
    request<Job>(`/api/videos/${id}/analyze`, {
      method: "POST",
      body: JSON.stringify(options),
    }),

  status: (id: string) => request<JobStatusPayload>(`/api/videos/${id}/status`),
  jobs: (id: string) => request<Job[]>(`/api/videos/${id}/jobs`),

  detections: (id: string, frame?: number, limit = 4000) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (frame !== undefined) params.set("frame", String(frame));
    return request<DetectionsResponse>(`/api/videos/${id}/detections?${params}`);
  },

  tracking: (id: string) => request<Track[]>(`/api/videos/${id}/tracking`),
  ball: (id: string) => request<BallTrajectory[]>(`/api/videos/${id}/ball`),
  shots: (id: string) => request<Shot[]>(`/api/videos/${id}/shots`),
  events: (id: string) => request<CricketEvent[]>(`/api/videos/${id}/events`),
  deliveries: (id: string) => request<Delivery[]>(`/api/videos/${id}/deliveries`),
  analytics: (id: string) => request<Analytics>(`/api/videos/${id}/analytics`),

  /** The only route by which runs enter the system (spec sections 34, 36). */
  updateDelivery: (videoId: string, deliveryId: number, update: DeliveryUpdate) =>
    request<Delivery>(`/api/videos/${videoId}/deliveries/${deliveryId}`, {
      method: "PATCH",
      body: JSON.stringify(update),
    }),

  /**
   * Score several deliveries in one request.
   *
   * The single-delivery route re-aggregates the whole analytics payload after
   * every row, so saving a scored innings one PATCH at a time makes the server
   * do the same work once per delivery. This sends the set and the server
   * recomputes once.
   */
  updateDeliveries: (videoId: string, updates: DeliveryBulkUpdateItem[]) =>
    request<DeliveryBulkUpdateResult>(`/api/videos/${videoId}/deliveries`, {
      method: "PATCH",
      body: JSON.stringify({ updates }),
    }),

  streamUrl: (id: string, annotated = true) =>
    `/api/videos/${id}/stream?annotated=${annotated}`,

  artefactUrl: (id: string, name: string) =>
    `/api/videos/${id}/artefacts/${encodeURIComponent(name)}`,

  // --- players --------------------------------------------------------------
  listPlayers: () => request<Player[]>("/api/players"),

  createPlayer: (payload: {
    name: string;
    role?: string;
    handedness?: string;
    team?: string;
  }) =>
    request<Player>("/api/players", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  playerStatistics: (id: string) =>
    request<PlayerStatistics>(`/api/players/${id}/statistics`),

  linkTrack: (playerId: string, videoId: string, trackId: number) =>
    request<Player>(`/api/players/${playerId}/link/${videoId}/${trackId}`, {
      method: "POST",
    }),

  compare: (videoIds: string[], labels?: string[]) =>
    request<Comparison>("/api/players/compare", {
      method: "POST",
      body: JSON.stringify({ video_ids: videoIds, labels }),
    }),
};

/**
 * WebSocket URL for live job progress.
 *
 * This one URL is absolute rather than relative, because Next's `rewrites`
 * proxy HTTP but not the WebSocket upgrade — a relative `/ws/...` would be
 * answered by the Next dev server, which knows nothing about jobs. So it
 * targets the API directly when `NEXT_PUBLIC_API_URL` is set, and falls back
 * to the current origin for a single-origin deployment behind a proxy that
 * does forward upgrades.
 *
 * The progress hook polls if this connection fails, so a deployment where
 * WebSockets are blocked degrades to a slower progress bar rather than none.
 */
export function jobSocketUrl(jobId: string): string {
  if (typeof window === "undefined") return "";

  const configured = process.env.NEXT_PUBLIC_API_URL;
  const base = configured ? new URL(configured) : new URL(window.location.origin);
  const protocol = base.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${base.host}/ws/jobs/${jobId}`;
}
