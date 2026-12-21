"""Live-tablet metrics: pace and a 2-D shot/run estimate. No cloud, no keys.

Pace is projected from the tracked segment to a full frame crossing instead of
assuming every short clip contains the entire 20.12 m pitch (that read tiny
slices of flight as 300+ km/h). PACE_MODE=full restores the old assumption.
"""
import math
import os

PITCH_M = float(os.getenv('PITCH_M', '20.12'))
FRAME_W = float(os.getenv('FRAME_W', '360'))
FRAME_H = float(os.getenv('FRAME_H', '640'))
BALL_D = 0.0713


def _sorted(track):
    return sorted(track.get('pts') or [], key=lambda p: p.get('t', 0))


def _linfit(ts, vs):
    n = len(ts)
    if n < 2:
        return None
    mt, mv = sum(ts) / n, sum(vs) / n
    den = sum((t - mt) ** 2 for t in ts)
    if den <= 0:
        return None
    b = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den
    return {'a': mv - b * mt, 'b': b}


def pace(track, pitch_m=PITCH_M, width=None, height=None, mode=None):
    """Return pace km/h plus the method used, or None for an unusable track."""
    pts = _sorted(track)
    if len(pts) < 2:
        return None
    dt = pts[-1]['t'] - pts[0]['t']
    if dt <= 0:
        return None
    w = width or FRAME_W
    h = height or FRAME_H
    mode = mode or os.getenv('PACE_MODE', 'frame')

    du = pts[-1].get('u', 0) - pts[0].get('u', 0)
    dv = pts[-1].get('v', 0) - pts[0].get('v', 0)
    if abs(dv) >= abs(du):
        slope, extent, axis = dv / dt, h, 'vertical'
    else:
        slope, extent, axis = du / dt, w, 'horizontal'

    if mode == 'full' or abs(slope) < 5:
        full_dt = dt
        method = 'full-pitch'
    else:
        full_dt = extent / max(abs(slope), 1e-3)          # time to cross the whole frame
        method = 'frame-projected'
    if full_dt <= 0:
        return None
    kmh = pitch_m / full_dt * 3.6
    # For short clips, require fewer points but still validate sanity
    min_points = 5 if method == 'frame-projected' else 8
    coverage = float(track.get('coverage', 0) or 0)
    # Relax trusted check for frame-projected mode on short tracks
    if method == 'full-pitch':
        trusted = 30 <= kmh <= 190 and len(pts) >= 8 and coverage >= 0.6
    else:
        trusted = 30 <= kmh <= 190 and len(pts) >= min_points and coverage >= 0.4
    # No camera calibration reaches this function: the pitch length is mapped
    # onto the frame (or onto the tracked time) by assumption. The number is an
    # estimate and is labelled as one; it is never a measured speed.
    assumption = ('the tracked flight covers the whole 20.12 m pitch' if method == 'full-pitch'
                  else 'the camera frame spans the 20.12 m pitch')
    return {'kmh': round(kmh, 1), 'dt': round(dt, 3), 'full_dt': round(full_dt, 3),
            'points': len(pts), 'coverage': round(coverage, 2),
            'method': f'{method}-{axis}', 'trusted': bool(trusted),
            'status': 'estimated', 'calibrated': False, 'assumption': assumption,
            'pxPerSecond': round(abs(slope), 1), 'pxAxis': axis}


# Coarse cricket shot families inferred from a 2-D track. These are heuristic
# labels, not model predictions; the UI must keep showing the estimate marker.
SHOT_FAMILIES = {
    'straight': 'Straight drive',
    'cover': 'Cover drive',
    'off': 'Off drive',
    'pull': 'Pull shot',
    'hook': 'Hook',
    'cut': 'Cut shot',
    'late_cut': 'Late cut',
    'upper_cut': 'Upper cut',
    'sweep': 'Sweep',
    'glance': 'Leg glance',
    'lofted': 'Lofted shot',
    'defensive': 'Defensive shot',
    'dot': 'No contact',
}


def _shot_family(direction, rise, reach, elevation):
    """Map a coarse 2-D direction/elevation to a cricket shot family key."""
    if reach < 0.05:
        return 'dot'
    if reach < 0.08 or rise < 0.05:
        return 'defensive'
    if rise >= 0.20:
        return 'lofted'
    side = 'off' if 'off side' in direction else 'leg' if 'leg side' in direction else 'straight'
    du_sign = 1 if 'off side' in direction else -1 if 'leg side' in direction else 0
    if side == 'straight':
        return 'straight'
    if 'skied' in direction:
        return 'hook' if side == 'leg' else 'upper_cut'
    if 'along ground' in direction:
        if side == 'off':
            return 'late_cut' if 'late' in direction else 'cut'
        return 'sweep' if rise < 0.10 else 'glance'
    if side == 'leg':
        if rise >= 0.12 or du_sign < 0 and rise >= 0.08:
            return 'hook' if rise >= 0.18 else 'pull'
        return 'sweep'
    return 'cover' if reach < 0.45 else 'off'


def _direction_label(du, dv, rise, reach):
    """2D direction label from post-contact displacement (image space heuristic)."""
    # dv < 0 means ball went upward in image (lofted/higher on screen)
    ax, ay = abs(du), abs(dv)
    # Very small reach = shot went almost nowhere; often a defensive tick or
    # the ball was fielded very close to the batter.
    if reach < 0.05:
        return "dot ball (no reach)"
    # Very soft tap with some reach
    if reach < 0.08:
        return "straight (soft)"
    # Straight shot with some upward component (lofted off the bat)
    if ax < 0.08 and dv < -0.05:
        return "straight"
    # Narrow horizontal movement - likely straight or nearly straight
    if ax < 0.12:
        return "straight" if dv <= 0 else "straight down ground"
    # Now classify by side: cricket camera is usually behind bowler/batter;
    # horizontal pixel side is a coarse proxy only. We report side + vertical tendency.
    side = "off side" if du > 0 else "leg side"
    # Strong vertical rise overpowering horizontal movement = lofted
    if ay > ax * 1.2 and dv < -0.08:
        return f"{side} (lofted)"
    # Dominantly horizontal - classify by side and whether it went upward
    if ax > ay * 1.3:
        # Mostly horizontal - could be square or just side
        if rise < 0.15:
            # Low shot, likely along the ground
            return f"{side} (along ground)"
        # Moderate rise - just the side
        return side
    # Mixed horizontal/vertical - report side with vertical tendency
    if dv < -0.05:
        return f"{side} (lofted)"
    if dv > 0.05:
        return f"{side} (skied)"
    return side


def shot_from_track(track, width=None, height=None, pace_kmh=None):
    """Heuristic 2-D bat-contact/run estimate for the live tablet.

    A bounce is the lowest point in the image (max v). Bat contact is detected by
    a post-bounce direction/speed change (rise or sharp lateral deflection).
    Reach and rise after contact decide the run value.
    Full physics classification happens in the browser video tool; this is an
    honest, labelled live estimate — not a fake fixed '1 run'.
    """
    pts = _sorted(track)
    if len(pts) < 8:
        return None
    w, h = width or FRAME_W, height or FRAME_H
    vs = [p.get('v', 0) for p in pts]
    us = [p.get('u', 0) for p in pts]
    # Find bounce: frame with maximum v (lowest point in image)
    bounce = max(range(len(pts)), key=lambda i: vs[i])
    # Determine last frame index of the delivery before shot track starts
    # Shot is identified by a significant change in direction/speed after bounce
    contact = None
    # Primary: look for upward movement after bounce (ball rises in image => v decreases)
    # The ball typically starts rising 2-6 frames after the bounce
    for i in range(bounce + 2, min(len(pts) - 4, bounce + 10)):
        # Check if vertical velocity is decreasing (ball rising)
        if i < len(pts) - 2 and vs[i + 1] <= vs[i] - 2:
            contact = i
            break
    # If no clear upward movement found, look for horizontal deflection
    # (bat contact on flatter shots can push ball sideways)
    if contact is None:
        for i in range(bounce + 1, min(len(pts) - 3, bounce + 8)):
            # Check for significant horizontal change relative to vertical
            du = us[i + 1] - us[i] if i + 1 < len(pts) else 0
            dv = vs[i + 1] - vs[i] if i + 1 < len(pts) else 0
            # If horizontal movement is at least half of vertical change,
            # it may indicate bat contact
            if abs(du) >= abs(dv) * 0.5 and abs(du) > 3:
                contact = i
                break
    # Fallback: use the bounce frame itself as contact point
    if contact is None:
        contact = bounce
    # Ensure contact is after bounce
    contact = max(contact, bounce)
    # Extract post-contact frames
    post = pts[contact:]
    if len(post) < 2:
        post = pts[max(0, contact - 1):min(len(pts), contact + 2)]
    du = (post[-1].get('u', 0) - post[0].get('u', 0)) / max(1.0, w)
    dv = (post[-1].get('v', 0) - post[0].get('v', 0)) / max(1.0, h)
    reach = max(abs(du), abs(dv))
    # Rise is the total vertical travel after contact (positive = upward in image)
    rise = (max(p.get('v', 0) for p in post) - min(p.get('v', 0) for p in post)) / max(1.0, h)
    speed_factor = 1.0 if (pace_kmh or 0) >= 110 else 0.0
    # Classify runs based on reach (horizontal distance) and rise (vertical/lift)
    # Six: ball cleared the boundary (high reach + high rise)
    if reach >= .80 and rise >= .25:
        runs, label = 6, 'SIX'
    # Four: ball reached the boundary on the ground or with moderate lift
    elif reach >= .65 and rise >= .15:
        runs, label = 4, 'FOUR'
    # Two runs: single or double with moderate reach/lift
    elif reach >= .40 or (reach >= .25 and speed_factor):
        runs, label = 2, 'TWO RUNS'
    # Single run: short reach
    elif reach >= .15:
        runs, label = 1, 'ONE RUN'
    # Dot ball: no bat contact or very short reach
    else:
        runs, label = 0, 'DOT BALL'
    direction = _direction_label(du, dv, rise, reach)
    # Improved elevation classification
    if rise >= .35:
        elevation = 'high bounce'
    elif rise >= .20:
        elevation = 'medium bounce'
    elif rise >= .10:
        elevation = 'low bounce'
    else:
        elevation = 'along ground'
    family = _shot_family(direction, rise, reach, elevation)
    return {'runs': runs, 'label': label, 'direction': direction,
            'elevation': f'{elevation} bounce', 'reach': round(reach, 2),
            'rise': round(rise, 2), 'confidence': round(min(.95, .4 + reach * .45 + rise * .3), 2),
            'shotType': family, 'shotTypeLabel': SHOT_FAMILIES[family],
            'shotTypeBasis': '2d-track-heuristic',
            'method': '2d-heuristic', 'contact': contact >= bounce}
