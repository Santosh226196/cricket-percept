"""Evidence contract for every analysis result.

A result is either measured, held, unavailable or failed. It is never an
"accuracy" claim: there is no ground truth for user-uploaded clips, so the only
honest promise is that weak evidence is labelled and stronger evidence is not
overstated. Every path — success, hold, no-delivery and engine failure — gets
the same schema.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def _number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def _contact_time(players: Dict[str, Any]) -> Optional[float]:
    contact = players.get('contact') or {}
    return _number(contact.get('t') if isinstance(contact, dict) else None)


def summarise(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Attach a single, machine-checkable quality verdict to a service result."""
    r = result or {}
    players = r.get('players') if isinstance(r.get('players'), dict) else {}
    points = r.get('points') or []
    evidence: List[str] = []
    limitations: List[str] = []
    reasons: List[str] = []

    reason = r.get('reason')
    if isinstance(reason, str) and reason:
        reasons.append(reason)

    if r.get('ok') and not r.get('held'):
        status = 'measured'
        evidence.append('ball track')
        if len(points) >= 12:
            evidence.append('dense track')
        else:
            limitations.append(f'short ball track ({len(points)} points)')
        if players.get('batter') and players.get('batterUnreliable') is not True:
            evidence.append('verified striker')
        else:
            limitations.append('no verified striker')
        if players.get('ballReachedBatter') is True:
            evidence.append('ball reached batter')
        contact = players.get('contact') if isinstance(players.get('contact'), dict) else {}
        if _contact_time(players) is not None:
            evidence.append('timed bat contact')
            soft = contact.get('kind') == 'soft' or (
                _number(contact.get('turnDeg')) is not None and _number(contact.get('turnDeg')) < 35
                and _number(contact.get('speedGain')) is not None and _number(contact.get('speedGain')) < 1.4
            )
            if soft:
                limitations.append('soft contact: direction is not firmly measured')
        else:
            limitations.append('bat contact time not measured')
        for w in r.get('warnings') or []:
            label = str((w or {}).get('label') or '')
            if label:
                limitations.append(label)
    elif r.get('held') or str(reason or '').startswith(('Held:', 'Range too long', 'Batter detection unreliable', 'Ball did not reach')):
        status = 'held'
        limitations.extend(reasons or ['quality gate held the result'])
    elif reason:
        status = 'unavailable'
        limitations.extend(reasons)
    else:
        status = 'failed'
        limitations.append('no analysis result')

    if status == 'measured':
        if 'no verified striker' in limitations or 'bat contact time not measured' in limitations or any('soft contact' in item for item in limitations):
            confidence = 'medium'
        elif any('short ball track' in item for item in limitations):
            confidence = 'medium'
        elif any('approximate' in str(w).lower() for w in (r.get('warnings') or [])):
            confidence = 'medium'
        else:
            confidence = 'high'
    elif status == 'held':
        confidence = 'low'
    else:
        confidence = 'none'

    return {
        'status': status,
        'confidence': confidence,
        'evidence': evidence,
        'limitations': limitations,
        'accuracyClaim': False,
        'reason': reason if isinstance(reason, str) else None,
    }


def attach(result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the result with its quality block, tolerating non-dict inputs."""
    if not isinstance(result, dict):
        return result
    try:
        result['quality'] = summarise(result)
    except Exception:  # noqa: BLE001 - quality must never invalidate an analysis
        result['quality'] = {
            'status': 'failed', 'confidence': 'none', 'evidence': [],
            'limitations': ['quality summary unavailable'], 'accuracyClaim': False,
            'reason': None,
        }
    return result
