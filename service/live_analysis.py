"""Frame-by-frame ball and event analysis for the live service."""
from broadcast_video import camera_motion, detect_wicket
from metrics import pace, shot_from_track
from features.ball_detection import live_ball_track as analyze
from features.batter_detection import analyse_players


def analyse_live_frames(grays, times, colors, detector=None, camera_end=None):
    """Analyse one live capture and retain events even if the ball was lost."""
    if len(grays) < 5 or len(times) != len(grays):
        return None

    height, width = grays[0].shape[:2]
    colors = colors if colors is not None and len(colors) == len(grays) else None
    track = analyze(grays, times, width, colors=colors, detector=detector)

    wicket = None
    if colors:
        try:
            wicket = detect_wicket(colors, times)
        except Exception:  # noqa: BLE001 - event detection must not lose the ball
            pass

    pace_reading = None
    shot = None
    players = None
    motion = None
    if track:
        pace_reading = pace(track, width=width, height=height)
        shot = shot_from_track(
            track, width=width, height=height,
            pace_kmh=pace_reading['kmh'] if pace_reading else None,
        )
        if colors:
            try:
                players = analyse_players(colors, times, track['pts'], scale=1.0, camera_end=camera_end)
            except Exception as exc:  # noqa: BLE001 - optional player analysis
                players = {'error': str(exc)}

        start = track['pts'][0]['t'] - 0.3
        end = track['pts'][-1]['t'] + 0.3
        indices = [i for i, t in enumerate(times) if start <= t <= end]
        if len(indices) >= 2:
            try:
                motion = camera_motion(grays, indices[0], indices[-1] + 1)
            except Exception:  # noqa: BLE001 - camera motion is a quality hint
                motion = None
        if motion and motion.get('moving') and pace_reading:
            pace_reading = {**pace_reading, 'trusted': False}

    if not track and not wicket:
        return None
    return {
        'track': track,
        'pace': pace_reading,
        'shot': shot,
        'players': players,
        'wicket': wicket,
        'cameraMotion': motion,
    }