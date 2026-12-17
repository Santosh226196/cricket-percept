"use client";

import Link from "next/link";

import { CapabilityGrid } from "@/components/Capabilities";
import { Upload } from "@/components/Upload";
import { VideoList } from "@/components/VideoList";
import { Button, Card, SectionHeading } from "@/components/ui";

const PIPELINE = [
  { label: "Detect", detail: "Ball, batsman, bowler, fielders, wicket, keeper, umpire" },
  { label: "Track", detail: "Persistent IDs across frames, then geometric role assignment" },
  { label: "Ball path", detail: "Trajectory reconstruction, gap filling and bounce detection" },
  { label: "Pose", detail: "Keypoints and batting technique features" },
  { label: "Shots", detail: "Video action recognition over the contact window" },
  { label: "Analytics", detail: "Deliveries, distributions, statistics and charts" },
];

export default function HomePage() {
  return (
    <div className="space-y-8">
      <SectionHeading
        title="Turn cricket video into analytics"
        description="Upload a match or training video. The pipeline detects and tracks players and the ball, reconstructs the ball's path, reads batting pose, classifies shots where a model is available, and turns all of it into a structured delivery-by-delivery dataset you can query."
      />

      <div className="grid gap-6 lg:grid-cols-[1.6fr,1fr]">
        <Card title="Upload a video" subtitle="Analysis starts as soon as the upload finishes">
          <Upload />
        </Card>

        <div className="space-y-6">
          <CapabilityGrid compact />

          <Card title="What runs on each video">
            <ol className="space-y-2.5">
              {PIPELINE.map((stage, index) => (
                <li key={stage.label} className="flex gap-3">
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-ground-soft text-[10px] font-semibold text-pitch">
                    {index + 1}
                  </span>
                  <span>
                    <span className="block text-sm font-medium text-slate-200">
                      {stage.label}
                    </span>
                    <span className="mt-0.5 block text-xs leading-snug text-slate-500">
                      {stage.detail}
                    </span>
                  </span>
                </li>
              ))}
            </ol>
          </Card>
        </div>
      </div>

      <Card
        title="Recent videos"
        action={
          <Link href="/videos">
            <Button variant="secondary">View all</Button>
          </Link>
        }
      >
        <VideoList limit={8} />
      </Card>
    </div>
  );
}
