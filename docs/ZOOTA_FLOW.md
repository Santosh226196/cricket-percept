# Zoota APK — scraped flow, screens and calculations

Source: `~/Downloads/Zoota.apk` (`zoota.cricket.ai`, versionName 1.0.30, versionCode 104)
plus the public site (zoota.co, /how-it-works, /faq, blog). Extracted with the Android
SDK `aapt` (no apktool/jadx), the nav graph, and Android string resources.

> These are estimates from one phone camera, for training/entertainment — not
> certified measurements and not an umpiring decision.

## App shell & navigation

`res/navigation/main_nav_graph.xml` — single `MainActivity`, NavHostFragment, start
destination `HomeFragment`. Bottom navigation + drawer.

```
HomeFragment ──► RecordSessionFragment ──► CalibrationFragment ──► SessionResultFragment
     │                │                                            └─► DrsReviewFragment
     │                │                                            └─► FullscreenPlayerFragment
     │                │                                            └─► StadiumRendering3DFragment (3D World)
     │                └─► ShareToFeedFragment
     ├─► ProAnalyticsFragment  (Analytics)
     ├─► LeaderboardFragment
     ├─► ClubFragment ─► ViewClubFragment ─► ClubTeamFragment / CreateClub / UpdateClub
     ├─► MessagesFragment ─► ChatFragment / SendNewMessage
     ├─► NotificationFragment / NotificationSettings
     ├─► ExploreMapFragment (nearby players / clubs)
     ├─► CoachPortalFragment / MyPlayersFragment
     ├─► ViewProfile / EditProfile / OtherUserProfile / FollowUser / FollowList
     └─► SettingFragment ─► AccountPrivacy / ChangePassword / DeleteAccount /
                            HelpCenter / ReportProblem / BlockedUser / MyCoaches
```

Core cricket screens: **Record Session, Calibration, Session Result, DRS Review,
Pro Analytics, 3D World, Fullscreen Player**. Everything else is social/club/coach.

## The three-step session (from zoota.co/how-it-works)

1. **Set up** — tripod 4 m behind the bowler's stumps, lens 1.5–1.8 m, both sets
   of stumps fully in frame. Zoota calibrates off the stumps (20.12 m pitch).
2. **Bowl** — the app finds release and tracks the ball; speed is called out
   seconds after the ball.
3. **Review** — ball by ball in the app, and live on the web for coaches.

## What each ball measures (ten measures)

Labels found in the APK string table and the site:

| Group | Measure | Unit / meaning |
| --- | --- | --- |
| From the hand | Speed | km/h, calibrated to the real 20.12 m pitch from the stumps |
| From the hand | Release | release height / point / angle |
| From the hand | Bowling style | pace / swing / spin, arm & action |
| In flight | Swing | swing factor (sf) |
| In flight | Spin | degrees (deg) |
| On the pitch | Length | metres from the stumps (yorker → bouncer) |
| On the pitch | Line | metres / off–leg channel |
| On the pitch | Bounce | bounce point, angle off the pitch |
| At the stumps | Arrival | projected stumps verdict (DRS/LBW) |
| At the stumps | 3D trajectory | ball flight rendered in 3D |

From the website "What the numbers mean": **km/h speed, sf swing factor, deg spin,
m length, m line**. Additional labels in the APK: *Speed, Release, Bowling style,
Swing, Spin, Length, Line, Bounce, Arrival* and *3D World*.

## Batting

Zoota "follows the ball off the bat as closely as onto it, then plays each shot out
to the rope and scores it." Result screens: **Shot by shot, Shot mix, All shots,
Bowl again, Next ball, Start New Over, End of over N**.

## Session result & analytics

- **Pitch map** (`zoota_pitch_map.webp`, `pitchmap_cool.webp`) and **release**
  (`zoota_release.webp`, `release_cool.webp`) visuals.
- **Length mix, Lines bowled, Lengths bowled, Shot mix, Fav length, Avg swing,
  Avg spin, Avg km/h, Top speed, Last N km/h**.
- **Over summary**: `End of over %d · score · overs`, `Perfect over`,
  `PERFECT OVER`, `FINAL BALL`, `LAST BALL`.
- **3D World**: "Every measured ball of this session in 3D"; DRS verdict "measured
  from the trajectory, not from the video".
- Ball detail bottom sheet (`sheet_ball_detail.xml`), pitch-zone bottom sheet
  (`bottomsheet_pitch_zones.xml`), analytics calendar
  (`sheet_analytics_calendar.xml`).

## Monetisation / limits found in strings

- Free: **30 balls and 30 videos a month**; Pro **500 balls a month**; Coach
  **1,000 tracked balls a month**. Ball packs 100/200 balls.
- `All %d free balls used. Resets …, or pick a plan.`

## How this repo mirrors it

| Zoota | This repo (web + mobile) |
| --- | --- |
| Home → Record → Result | `web/src/components/ZootaHome.jsx` → `MatchCentre.jsx` |
| Record session | camera / video drop / gallery (mobile `expo-image-picker` → `/analyse-clip`) |
| Calibration off the stumps | `web/src/lib/stumpCalib.js`, `StumpCalibration.jsx` |
| Speed / release / style | `cricketMath.js`, `delivery.js`, `match.js` |
| Swing / spin / bounce | `delivery.js`, `analytics.js` |
| Length / line | `pitch.js`, `PitchMap.jsx` |
| DRS / LBW | `hawkeye.js`, `BallTracking.jsx` |
| Shot scoring / power | `runPredict.js`, `shotFix.js`, `shortShot.js` |
| 3D World | `track3d.js`, `Field3D.jsx`, `GameView.jsx` |
| Pro Analytics | `LiveAnalyticsPanel.jsx`, `BattingCharts.jsx`, `WagonField.jsx` |
| React Native APK | `mobile/App.tsx` (native record + full web app in a WebView) |

Run the web app: `bash run-all.sh` then open `http://localhost:5173/zoota`.
Build the APK: see `mobile/README.md`.
