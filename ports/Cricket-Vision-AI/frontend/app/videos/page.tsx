"use client";

import { VideoList } from "@/components/VideoList";
import { Card, SectionHeading } from "@/components/ui";

export default function VideosPage() {
  return (
    <div className="space-y-6">
      <SectionHeading
        title="Videos"
        description="Every uploaded video and the state of its analysis. Open one to see the annotated footage, ball trajectories, shot analysis and the delivery table."
      />
      <Card>
        <VideoList limit={200} />
      </Card>
    </div>
  );
}
