/**
 * Mirrors `api/schemas/__init__.py`.
 *
 * The type that matters most here is `Estimate`. The backend refuses to let a
 * number reach the client without its unit and a `calibrated` flag, and these
 * types carry that guarantee into the UI: there is no way to render a speed
 * without also having the information needed to caveat it.
 */

export interface Estimate {
  value: number;
  unit: string;
  calibrated: boolean;
  confidence: number;
  note: string;
}

export type VideoStatus = "uploaded" | "queued" | "processing" | "analysed" | "failed";
export type JobStatus = "pending" | "running" | "completed" | "failed" | "cancelled";

export interface Video {
  id: string;
  filename: string;
  original_name: string;
  size_bytes: number;
  duration: number;
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  codec: string;
  status: VideoStatus;
  uploaded_at: string;
  notes: string;
}

export interface VideoList {
  videos: Video[];
  total: number;
}

export interface AnalyseRequest {
  max_frames?: number | null;
  frame_skip?: number;
  write_video?: boolean;
  enable_pose?: boolean;
  enable_shots?: boolean;
  enable_events?: boolean;
  calibration_path?: string | null;
}

export interface Job {
  id: string;
  video_id: string;
  status: JobStatus;
  progress: number;
  stage: string;
  message: string;
  error: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  options: Record<string, unknown>;
  stages: Record<string, any>;
  timings: Record<string, number>;
  output_video: string;
  artefacts: Record<string, string>;
}

export interface JobStatusPayload {
  video_id: string;
  video_status: VideoStatus | string;
  job_id: string | null;
  status: JobStatus | "not_started";
  progress: number;
  stage: string;
  message: string;
  error: string;
}

/** Live WebSocket frame from `/ws/jobs/{id}`. `type: "ping"` is a keep-alive. */
export interface JobProgressFrame {
  type?: "ping";
  job_id?: string;
  video_id?: string;
  status?: JobStatus;
  progress?: number;
  stage?: string;
  message?: string;
  error?: string;
}

export interface Track {
  track_id: number;
  class_name: string;
  role: string;
  role_confidence: number;
  first_frame: number;
  last_frame: number;
  n_points: number;
  distance: number;
  distance_unit: string;
  mean_speed: number;
  max_speed: number;
  calibrated: boolean;
  path: [number, number][];
}

export interface Detection {
  frame: number;
  track_id: number | null;
  class_name: string;
  label: string;
  confidence: number;
  /** [x1, y1, x2, y2] in source-video pixels. */
  bbox: [number, number, number, number];
}

export interface DetectionsResponse {
  video_id: string;
  n_detections: number;
  truncated: boolean;
  detections: Detection[];
}

export interface BallPoint {
  frame: number;
  timestamp: number;
  x: number;
  y: number;
  confidence: number;
  /** True when reconstructed rather than observed — drawn hollow. */
  interpolated: boolean;
  radius: number;
}

export interface SpeedProfile {
  trajectory_id?: number;
  release_speed: Estimate;
  mean_speed: Estimate;
  max_speed: Estimate;
  n_samples?: number;
  calibrated?: boolean;
}

export interface BallTrajectory {
  trajectory_id: number;
  start_frame: number;
  end_frame: number;
  n_points: number;
  observed_points: number;
  /** Fraction actually observed. The honest quality metric for ball tracking. */
  detection_rate: number;
  bounce_frames: number[];
  points: BallPoint[];
  speed: SpeedProfile | Record<string, never>;
}

/** What `analyse_trajectory()` returns inside the analytics payload. */
/**
 * The ball stage's own account of what it did, from `job.stages.ball`.
 *
 * Present so that an empty ball panel can distinguish "the detector never found
 * the ball" from "the detector found it but the tracker rejected the
 * detections" — two different problems with two different fixes.
 */
export interface BallStage {
  enabled: boolean;
  raw_ball_detections?: number;
  /** The ball's own untracked detection pass: what ByteTrack kept, and what
   *  the pass recovered on top of it. */
  detection_pass?: {
    enabled: boolean;
    from_tracker: number;
    recovered: number;
  };
  n_trajectories?: number;
  mean_detection_rate?: number;
  n_bounces?: number;
  detections_accepted?: number;
  detections_rejected_by_gate?: number;
  runs_formed?: number;
  runs_too_short?: number;
}

export interface BallAnalysis {
  trajectory_id: number;
  start_frame: number;
  end_frame: number;
  n_points: number;
  detection_rate: number;
  points: BallPoint[];
  bounces: { frame: number; x: number; y: number }[];
  speed: SpeedProfile;
}

export interface Shot {
  shot_id: number;
  track_id: number | null;
  start_frame: number;
  end_frame: number;
  start_time: number;
  end_time: number;
  shot_type: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface CricketEvent {
  event_id: number;
  event_type: string;
  frame: number;
  timestamp: number;
  confidence: number;
  metadata: Record<string, any>;
}

export interface Delivery {
  delivery_id: number;
  start_time: number;
  end_time: number;
  start_frame: number;
  end_frame: number;
  bowler_track_id: number | null;
  batsman_track_id: number | null;
  shot_type: string | null;
  shot_confidence: number | null;
  ball_speed_px_s: number | null;
  ball_speed_kmh: number | null;
  bounce_x: number | null;
  bounce_y: number | null;
  length: string | null;
  line: string | null;
  contact_frame: number | null;
  /** Null until a human supplies it. Never inferred from video. */
  runs: number | null;
  outcome: string | null;
}

export interface DeliveryUpdate {
  runs?: number | null;
  outcome?: string | null;
  shot_type?: string | null;
}

export interface DeliveryBulkUpdateItem extends DeliveryUpdate {
  delivery_id: number;
}

export interface DeliveryBulkUpdateResult {
  updated: number;
  /** IDs the server did not recognise. The rest of the batch still applied. */
  not_found: number[];
  deliveries: Delivery[];
}

export interface ShotStat {
  shot_type: string;
  display_name: string;
  count: number;
  share_pct: number;
  mean_confidence: number;
  balls_with_runs: number;
  total_runs: number | null;
  average_runs: number | null;
  boundary_pct: number | null;
  dot_ball_pct: number | null;
  runs_available: boolean;
}

export interface BattingSummary {
  track_id: number | null;
  label: string;
  balls_faced: number;
  shots_classified: number;
  /** Keyed by display name, e.g. "Cover Drive". */
  shot_distribution: Record<string, number>;
  shot_stats: ShotStat[];
  attacking_shot_pct: number;
  defensive_shot_pct: number;
  mean_shot_confidence: number;
  runs: number | null;
  strike_rate: number | null;
  fours: number | null;
  sixes: number | null;
  runs_coverage_pct: number;
  runs_available: boolean;
  note: string | null;
}

export interface PitchMapEntry {
  image_x: number;
  image_y: number;
  pitch_x_m?: number;
  distance_from_striker_m?: number;
  normalised_x?: number;
  normalised_y?: number;
  length: string | null;
  line: string | null;
  calibrated: boolean;
  note?: string;
}

export interface BowlingSummary {
  track_id: number | null;
  label: string;
  deliveries: number;
  calibrated: boolean;
  /** Whether the *speeds* are in km/h. A calibrated video can still report
   *  px/s: the homography maps the ground plane, so a trajectory implying a
   *  speed no ball reaches is refused rather than published. */
  speed_calibrated?: boolean;
  speeds_rejected?: number;
  mean_speed: Estimate | null;
  max_speed: Estimate | null;
  speed_samples: number[];
  length_distribution: Record<string, number>;
  line_distribution: Record<string, number>;
  pitch_map: PitchMapEntry[];
  dot_balls: number | null;
  boundaries_conceded: number | null;
  runs_conceded: number | null;
  economy: number | null;
  note: string | null;
}

export interface PlayerMovement {
  track_id: number;
  label: string;
  display_name: string;
  frames_tracked: number;
  duration_s: number;
  distance: Estimate;
  mean_speed: Estimate;
  max_speed: Estimate;
  average_position: [number, number];
  direction_deg: number;
  calibrated: boolean;
  positions: [number, number][];
}

export interface MovementSummary {
  /**
   * Null on edited footage. A track cannot cross a cut and people are not
   * re-identified across one, so on a multi-scene video the count of tracks is
   * not a count of people — and claiming it is would be false, not imprecise.
   */
  n_players: number | null;
  n_tracks?: number;
  n_shots?: number;
  edited?: boolean;
  calibrated?: boolean;
  unit?: string;
  total_distance?: number;
  mean_distance?: number;
  max_distance?: number;
  mean_speed?: number;
  most_active?: string;
  note?: string | null;
}

export interface MovementHeatmap {
  grid: number;
  frame_width: number;
  frame_height: number;
  total_samples: number;
  peak_cell: number;
  /** Row-major, normalised to [0, 1]. */
  cells: number[][];
}

export interface FieldingPosition {
  track_id: number;
  label: string;
  display_name: string;
  x: number;
  y: number;
  activity: number;
  unit: string;
}

export interface TechniqueScore {
  available: boolean;
  reason?: string;
  components?: Record<string, number>;
  overall?: number;
  confidence?: number;
  /** Always false: the score has not been checked against expert assessment. */
  validated: boolean;
  note?: string;
}

export interface ShotTimelineEntry {
  shot_id: number;
  time: number;
  end_time: number;
  shot: string;
  shot_key: string;
  confidence: number;
  attacking: boolean;
}

export interface DeliveryRow {
  video_id: string;
  delivery_id: number;
  start_time: number;
  end_time: number;
  bowler_track_id: number | null;
  batsman_track_id: number | null;
  shot_type: string | null;
  shot_confidence: number | null;
  ball_speed_px_s: number | null;
  ball_speed_kmh: number | null;
  bounce_x: number | null;
  bounce_y: number | null;
  length: string | null;
  line: string | null;
  contact_frame: number | null;
  detection_rate: number | null;
  runs: number | null;
  [key: string]: unknown;
}

/**
 * One hypothesis test, as `analytics.statistics.tests` actually sends it.
 *
 * `valid` is whether the test could be run at all, and `significant` is `null`
 * — not `false` — when it could not. The two are different claims: "not
 * significant" means the test ran and found no effect, while a test that never
 * ran has no finding. This interface previously declared `available` and
 * `reason`, which the API has never sent, so every test read as "not
 * significant" including the ones that were never run.
 */
export interface StatTest {
  name: string;
  question?: string;
  statistic?: number | null;
  p_value?: number | null;
  valid?: boolean;
  significant?: boolean | null;
  conclusion?: string;
  detail?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface Statistics {
  exploratory: Record<string, any>;
  tests: StatTest[];
}

export interface Analytics {
  video_id: string;
  calibrated: boolean;
  batting: BattingSummary | Record<string, never>;
  bowling: BowlingSummary | Record<string, never>;
  movement: PlayerMovement[];
  movement_summary: MovementSummary;
  technique_score: TechniqueScore | Record<string, never>;
  shot_timeline: ShotTimelineEntry[];
  statistics: Statistics | Record<string, never>;
  ball_trajectories: BallAnalysis[];
  fielding_positions: FieldingPosition[];
  movement_heatmap: MovementHeatmap | Record<string, never>;
  delivery_table: DeliveryRow[];
}

export interface Player {
  id: string;
  name: string;
  role: string;
  handedness: string;
  team: string;
}

export interface PlayerStatistics {
  player: Player;
  videos_analysed: number;
  balls_faced: number;
  shots_classified: number;
  shot_distribution: Record<string, number>;
  aggregate: Record<string, any>;
  note: string;
}

export interface ComparisonRow {
  metric: string;
  values: Record<string, number | null>;
  unit?: string;
  higher_is_better: boolean | null;
  comparable?: boolean;
  note?: string | null;
  [key: string]: unknown;
}

export interface Comparison {
  available?: boolean;
  reason?: string;
  players?: string[];
  rows?: ComparisonRow[];
  [key: string]: unknown;
}

export interface Health {
  status: "ok" | "degraded";
  version: string;
  database: boolean;
  gpu_available: boolean;
  gpu_name: string | null;
  detector_ready: boolean;
  detector_is_fallback: boolean;
  shot_classifier_ready: boolean;
  worker: string;
}

export interface Capability {
  available: boolean;
  trained?: boolean;
  mode?: string;
  note?: string;
  tracker?: string;
  backend?: string;
  trained_detector?: boolean;
  /** Ball tracking only: whether the ball gets its own untracked detection
   *  pass. Off means its detections are whatever the player tracker's
   *  association step happened to keep. */
  detection_pass?: boolean;
}

export interface Capabilities {
  detection: Capability;
  tracking: Capability;
  ball_tracking: Capability;
  pose: Capability;
  shot_classification: Capability;
  events: Capability;
  physical_units: Capability;
  runs_and_scoring: Capability;
}
