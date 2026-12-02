"""Ball detection: 3-frame differencing -> small blobs. No ML model, no API."""
import numpy as np
import cv2


def candidates(prev, cur, nxt, thr=22):
    c = cur.astype(np.int16)
    m = ((np.abs(c - prev.astype(np.int16)) > thr) & (np.abs(c - nxt.astype(np.int16)) > thr)).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
    h, w = cur.shape
    max_area = max(40, w * h * 0.0012)
    out = []
    for i in range(1, n):
        bw, bh, area = int(st[i][2]), int(st[i][3]), int(st[i][4])
        if area < 3 or area > max_area:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(bw * bh)
        if aspect > 5 or fill < 0.25:      # people and edges are large or elongated
            continue
        out.append({'u': float(cen[i][0]), 'v': float(cen[i][1]),
                    'area': area, 'd': float(np.sqrt(4 * area / np.pi))})
    return out
