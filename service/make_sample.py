"""Creates sample.mp4: a synthetic 'delivery' so you can test with no camera."""
import numpy as np
import cv2

W, H, FPS, N = 360, 640, 30, 90
rng = np.random.default_rng(3)
out = cv2.VideoWriter('sample.mp4', cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
for f in range(N):
    img = (90 + rng.integers(0, 8, (H, W))).astype(np.uint8)
    img[60:130, 40 + f // 2: 70 + f // 2] = 200                  # a slow-moving 'bowler'
    k = f - 30
    if 0 <= k < 25:                                              # ball: 25 frames = 0.833 s over the pitch
        y, x = int(90 + k * 22), int(180 + k * 1.2)
        cv2.circle(img, (x, y), 3, 245, -1)
    out.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
out.release()
print('wrote sample.mp4')
