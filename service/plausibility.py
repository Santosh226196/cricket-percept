"""Central plausibility gate for server-side clip results.

This mirrors the key web gates so held/partial decisions are consistent.
It must never invent values; only flags/holds.
"""
from __future__ import annotations
import math


def _n(v):
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def evaluate(ball: dict, warnings=None):
    warnings = warnings or []
    reasons = []
    b = ball or {}
    players = b.get('players') or {}
    contact = players.get('contact') or {}
    batter = players.get('batter')
    pts = b.get('points') or b.get('path') or []
    swing_t = _n(players.get('swingT'))
    has_full_swing = bool((players.get('swing') or {}).get('count', 0) >= 4 or len(players.get('batterTrack') or []) >= 4 or swing_t is not None)
    quality = str(b.get('quality') or '').lower()
    timing = str(b.get('timing') or '').lower()
    footwork = str(b.get('footwork') or (b.get('batterMove') or {}).get('footwork') or '').lower()
    made_contact = b.get('contact') is True or 'contact' in str(b.get('shot') or '').lower()
    clean_timing = ('clean' in quality or 'clean' in timing or 'well timed' in timing)
    mistimed = ('mistimed' in quality or 'mistimed' in timing or 'late' in timing or 'early' in timing)
    stayed_crease = ('stayed in crease' in footwork or 'no stride' in footwork)
    stepped_out = ('stepped out' in footwork or 'down the track' in footwork or 'charged' in footwork)
    short_track = 0 < len(pts) < 8
    warn_blob = ' '.join([str((w or {}).get('label','')) + ' ' + str((w or {}).get('detail','')) for w in warnings]).lower()
    unusual_launch = ('unusual launch' in warn_blob)
    # Compute preContactCount explicitly from track when missing. Unknown means "not proven", not "absent".
    pre_contact_count = _n(players.get('preContactCount', b.get('preContactCount')))
    # A measured contact at t=0 is real evidence, not "missing". Truthiness here
    # would fall through to the swing hint and invent a different contact time.
    contact_raw = contact.get('t')
    if contact_raw is None:
        contact_raw = b.get('contactT')
    if contact_raw is None:
        contact_raw = swing_t
    contact_t = _n(contact_raw)
    if pre_contact_count is None and contact_t is not None and len(pts) > 0:
        pre_contact_count = sum(1 for p in pts if isinstance(p, dict) and isinstance(p.get('t'), (int, float)) and p['t'] < contact_t - 0.02)
    has_pre_contact = (pre_contact_count > 0) if pre_contact_count is not None else None
    no_pre_contact_evidence = (has_pre_contact is False)  # unknown is NOT absent

    # contact > ~2m from batter (image-space heuristic when only pixels known)
    if contact and batter and len(batter) >= 4:
        bx = (float(batter[0]) + float(batter[2])) / 2
        by = (float(batter[1]) + float(batter[3])) / 2
        bh = max(1.0, float(batter[3]) - float(batter[1]))
        approx_m_per_px = 1.7 / bh
        dist_m = math.hypot(float(contact.get('u', bx)) - bx, float(contact.get('v', by)) - by) * approx_m_per_px
        if dist_m > 2.0:
            reasons.append(f'Contact point is {dist_m:.1f}m from batter (too far from stumps/batter)')

    launch = _n((b.get('angles') or {}).get('bat', {}).get('launchDeg'))
    max_h = _n((b.get('angles') or {}).get('bat', {}).get('maxHeightM'))
    carry = _n(b.get('carry'))
    if launch is not None and max_h is not None and carry is not None:
        if launch >= 30 and max_h < 1.5 and carry < 20:
            reasons.append('Launch angle, max height and carry disagree')
        if launch <= 12 and (carry > 45 or max_h > 8):
            reasons.append('Launch/height/carry disagree for a low launch')

    exit_speed = _n(b.get('exitSpeed') or b.get('speed'))
    if exit_speed is not None and exit_speed < 15 and has_full_swing and made_contact:
        reasons.append(f'Exit speed {exit_speed:.0f} km/h is too low for a full swing/contact')

    if short_track:
        reasons.append(f'Ball track too short ({len(pts)} points)')

    if clean_timing and mistimed:
        reasons.append('Timing labels contradict (clean and mistimed)')
    if stayed_crease and stepped_out:
        reasons.append('Footwork labels contradict (stayed in crease and stepped out)')

    # Size/depth artifact / missing pre-contact evidence affects speed/carry/power credibility only,
    # not whether the whole result is held. Direction/launch may remain shown.
    size_depth_artifact = bool(launch is not None and launch > 60 and ((carry is not None and carry < 5) or (exit_speed is not None and exit_speed < 40)))
    speed_carry_unavailable = bool(short_track or no_pre_contact_evidence or size_depth_artifact)
    conf_cap = None
    if short_track or ('short track' in warn_blob) or unusual_launch:
        conf_cap = 'medium'
    if short_track or speed_carry_unavailable:
        conf_cap = 'low'
    return {'held': bool(reasons), 'reasons': reasons, 'confidenceCap': conf_cap, 'speedCarryUnavailable': speed_carry_unavailable, 'noPreContactEvidence': no_pre_contact_evidence, 'sizeDepthArtifact': size_depth_artifact, 'preContactCount': pre_contact_count}
