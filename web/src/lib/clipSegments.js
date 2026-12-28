const MERGE_GAP_SECONDS = 0.85;

/** Group overlapping or nearby ball-track candidates into reviewable clip ranges. */
export function clipSegmentsFromTracks(res, { mergeGapSeconds = MERGE_GAP_SECONDS, maxSegments = 6, startSeconds = null, endSeconds = null } = {}) {
  const rawTracks = [res?.pts, ...(res?.alternatives || []).map((track) => (Array.isArray(track) ? track : track?.pts))];
  const hasWindow = Number.isFinite(startSeconds) && Number.isFinite(endSeconds) && endSeconds > startSeconds;
  const windowCandidates = rawTracks.map((raw) => (Array.isArray(raw) ? raw : [])
    .filter((point) => point && [point.t, point.u, point.v, point.d].every(Number.isFinite) && point.t >= 0 && point.d > 0)
    .filter((point) => !hasWindow || (point.t >= startSeconds - 0.25 && point.t <= endSeconds + 0.25))
    .sort((a, b) => a.t - b.t));

  const splitFlightWindows = (points, maxDur = 1.5) => {
    if (points.length < 4) return [];
    const out = [];
    let cur = [];
    for (const p of points) {
      if (!cur.length) { cur = [p]; continue; }
      const gap = p.t - cur[cur.length - 1].t;
      const dur = p.t - cur[0].t;
      if (gap > 0.45 || dur > maxDur) {
        if (cur.length >= 4 && (cur[cur.length - 1].t - cur[0].t) <= maxDur + 0.2) out.push(cur);
        // start new window from last point if close, else current
        cur = gap > 0.45 ? [p] : [ ...cur.filter((x) => p.t - x.t <= maxDur), p ];
      } else {
        cur.push(p);
      }
    }
    if (cur.length >= 4) out.push(cur);
    // Ensure hard cap by trimming oversized windows.
    return out.flatMap((w) => {
      const dur = w[w.length - 1].t - w[0].t;
      if (dur <= maxDur + 0.2) return [w];
      const trimmed = [];
      let i = 0;
      for (let j = 0; j < w.length; j++) {
        while (i < j && w[j].t - w[i].t > maxDur) i++;
        const slice = w.slice(i, j + 1);
        if (slice.length >= 4 && (slice[slice.length - 1].t - slice[0].t) >= 0.1) trimmed.push(slice);
      }
      // pick densest trimmed slice
      trimmed.sort((a,b)=> (b.length/(b[b.length-1].t-a[0].t+0.01)) - (a.length/(a[a.length-1].t-b[0].t+0.01)));
      return trimmed.length ? [trimmed[0]] : [w.slice(0, Math.max(4, Math.floor(w.length/2)))];
    });
  };

  const candidates = windowCandidates
    .flatMap((points) => splitFlightWindows(points, 1.5))
    .filter((points) => points.length >= 4 && points[points.length - 1].t - points[0].t >= 0.05)
    .map((points) => ({
      start: points[0].t,
      end: points[points.length - 1].t,
      trackCount: 1,
      pointTimes: new Set(points.map((point) => Math.round(point.t * 1000))),
    }))
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const groups = [];
  // Never let nearby tracks merge into a multi-delivery blob: a candidate
  // window is one delivery, ~1.5 s at most.
  const maxGroupSeconds = 1.6;
  for (const candidate of candidates) {
    const previous = groups[groups.length - 1];
    const mergedEnd = previous ? Math.max(previous.end, candidate.end) : 0;
    if (previous && candidate.start <= previous.end + mergeGapSeconds && mergedEnd - previous.start <= maxGroupSeconds) {
      previous.end = mergedEnd;
      previous.trackCount += 1;
      for (const time of candidate.pointTimes) previous.pointTimes.add(time);
    } else groups.push(candidate);
  }

  return groups.slice(0, maxSegments).map((segment, index) => ({
    id: `clip-delivery-${index + 1}`,
    start: segment.start,
    end: segment.end,
    trackCount: segment.trackCount,
    pointCount: segment.pointTimes.size,
  }));
}
/** Deliveries the engine recognised, ready to analyse as they are (no padding). */
export function deliverySegments(res) {
  return (res?.deliveries || [])
    .filter((d) => Number.isFinite(d?.start) && Number.isFinite(d?.end) && d.end > d.start)
    .map((d, i) => ({ id: `delivery-${i + 1}`, start: d.start, end: d.end, exact: true, trackCount: 1, pointCount: null, contactT: d.contactT ?? null }));
}
