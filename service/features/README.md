# Service feature architecture

New service-facing work is grouped by cricket capability under `features/`:

- `ball_detection/` exposes ball detection, clip analysis and tracking.
- `batter_detection/` exposes player selection, batter tracking and bat evidence.
- `pose_detection/` owns pose inference entry points and crop refinement policy.
- `shot_detection/` exposes shot classification and local model training.

The existing top-level service modules remain the implementation and compatibility
entry points for current scripts and tests. API wiring and new feature-specific
logic should go through these packages; this avoids duplicate implementations
while allowing the service to migrate feature by feature. The reference ports
remain untouched and are not separate runtime applications.