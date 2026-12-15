"""Builds the spoken call. Fields that are not measured yet (None) are skipped."""

RUNS_WORDS = {0: 'Dot ball', 1: 'One run', 2: 'Two runs', 3: 'Three runs',
              4: 'Four', 6: 'Six'}


def build_call(b):
    s = b.get('shot')
    out = []
    if s and s.get('runs') is not None:
        runs = s['runs']
        out.append(RUNS_WORDS.get(runs, f'{runs} runs'))
    if b.get('length') and b.get('line'):
        out.append(b['length'] + ', ' + b['line'].lower())
    if b.get('pace_kmh'):
        # Uncalibrated live pace is an estimate and is spoken as one.
        about = '' if (b.get('quality') or {}).get('calibrated') else 'about '
        out.append(about + str(round(b['pace_kmh'])) + ' kilometres per hour')
    if s:
        if s.get('elevation') and s['elevation'] != 'no lift':
            out.append(s['elevation'])
        if s.get('direction') and s['direction'] != 'no bat contact':
            out.append(s['direction'])
    return '. '.join(out) + '.' if out else 'No ball found.'
