/**
 * What the player does when the browser cannot decode the file.
 *
 * This is the failure that shipped for the life of the project: the pipeline
 * wrote MPEG-4 Part 2 (OpenCV's `mp4v` default), which no browser decodes, and
 * the player rendered a black box with no message. Everything else about the
 * page was correct — the layout, the stats, the tabs — so nothing flagged it,
 * and the screenshot pass could not either, because a <video> that fails to
 * decode still occupies its box at full size.
 *
 * jsdom never decodes anything, so these tests fire the `error` event the
 * browser would fire. What they pin is the response to it, which is the part
 * that was missing.
 */

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { VideoPlayer } from "@/components/VideoPlayer";
import type { Video } from "@/lib/types";

const video: Video = {
  id: "v1",
  filename: "reel.mp4",
  original_name: "reel.mp4",
  size_bytes: 1024,
  duration: 30,
  fps: 25,
  width: 1280,
  height: 720,
  frame_count: 763,
  codec: "FMP4",
  status: "analysed",
  uploaded_at: new Date().toISOString(),
  notes: "",
};

function renderPlayer(hasAnnotated = true) {
  return render(
    <VideoPlayer
      video={video}
      detections={[]}
      ballTrajectories={[]}
      shots={[]}
      hasAnnotated={hasAnnotated}
    />,
  );
}

describe("when the browser cannot decode the video", () => {
  it("says so instead of leaving a black rectangle", () => {
    const { container } = renderPlayer();
    const element = container.querySelector("video");
    expect(element).not.toBeNull();

    expect(screen.queryByText(/cannot decode this file/i)).toBeNull();
    fireEvent.error(element!);
    expect(screen.getByText(/cannot decode this file/i)).toBeTruthy();
  });

  it("names the codec of the uploaded file rather than saying 'unsupported'", () => {
    const { container } = renderPlayer(false);
    fireEvent.error(container.querySelector("video")!);
    expect(screen.getByText(/FMP4/)).toBeTruthy();
  });

  it("keeps the analysis credible — the numbers did not come from the browser", () => {
    const { container } = renderPlayer(false);
    fireEvent.error(container.querySelector("video")!);
    expect(screen.getByText(/analysis is unaffected/i)).toBeTruthy();
  });

  it("clears the message once a source loads", () => {
    const { container } = renderPlayer();
    const element = container.querySelector("video")!;
    fireEvent.error(element);
    expect(screen.getByText(/cannot decode this file/i)).toBeTruthy();

    fireEvent.loadedData(element);
    expect(screen.queryByText(/cannot decode this file/i)).toBeNull();
  });
});
