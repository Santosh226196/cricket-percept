// detector.js — plug automatic ball detection in here.
// The UI only needs:  detect(videoFrame) -> { u, v, d } | null   (pixels, d = ball diameter)
//
// Option A (browser):  onnxruntime-web + a YOLOv8n model fine-tuned on cricket balls
// Option B (server):   POST frames / the clip to a Python service (OpenCV + YOLO + Kalman)
// Option C (MVP):      return null and let the user tap the ball (what CricketTracker does today)

export async function detectBall(/* imageBitmap */) {
  return null;
}
