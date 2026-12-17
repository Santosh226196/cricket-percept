import type { Metadata } from "next";

import { Nav } from "@/components/Nav";

import "./globals.css";

export const metadata: Metadata = {
  title: "CricketVision AI",
  description:
    "Turn cricket video into structured analytics: detection, tracking, ball trajectory, pose, shot classification and statistics.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-ground text-slate-200">
        <Nav />
        <main className="mx-auto w-full max-w-7xl px-4 py-8 sm:px-6 lg:px-8">{children}</main>
        <footer className="mx-auto w-full max-w-7xl px-4 pb-10 pt-4 text-xs leading-relaxed text-slate-500 sm:px-6 lg:px-8">
          <p>
            CricketVision AI produces <strong className="text-slate-400">estimates</strong> from a
            single camera. Speeds and distances are image-plane values unless a pitch calibration
            is supplied, runs are never inferred from video, and the technique score is an
            unvalidated prototype. Figures are for analysis, not officiating.
          </p>
        </footer>
      </body>
    </html>
  );
}
