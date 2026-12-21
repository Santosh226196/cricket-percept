# Reliability contract

This project does **not** claim perfect accuracy on arbitrary video. There is no
ground-truth label source for uploaded clips, so any numeric “accuracy” figure
would be invented. The professional guarantee is different and stronger in
practice: **the system never presents weak evidence as a firm measurement**. It
holds, labels, or refuses when it cannot support a claim.

## Evidence levels

Every service result now carries a `quality` block:

| `status` | Meaning |
| --- | --- |
| `measured` | A ball track, a verified striker and a contact time were measured. |
| `held` | Evidence contradicted itself or a gate fired (far contact, short range, no batter-end person). No result is logged. |
| `unavailable` | The clip could not support an analysis, with an explicit reason. |
| `failed` | The engine did not return a usable result. |

`confidence` is `high`, `medium`, `low` or `none`. `evidence` and `limitations`
are explicit string lists. `accuracyClaim` is always `false`.

The same schema is attached to success, refusal, no-delivery and engine-failure
paths by a wrapper in `service/clip.py`. Callers branch on `quality.status`
instead of reverse-engineering each failure path.

## Model provenance

The shipped shot classifier is a **base** head: its probabilities are estimates
and are marked `estimate: true`, `verifiedOnThisCamera: false`. A custom head
trained on the operator's own clips is the only one treated as verified. The web
fusion layer keeps model labels separate from measured-ball heuristics and
never turns a model-only answer into a ground-truth claim.

## Central thresholds

`service/config.py` is the single source of truth for the operating points that
decide whether evidence is strong enough:

- `PERSON_CONF` (default `0.12`) — keeps the small far-end batter visible.
- `PERSON_HIRES_SIDE` (default `2400`) — the far batter is lost at the ball model's 1600 px pass.
- `CAMERA_END_BOUNDARY` (default `0.75`) — separates near bowler from far batter.
- `FLICKER_FLOOR` (default `0.15`) — rejects one-off person detections.
- `CONTACT_HINT_TOLERANCE` (default `0.09 s`) — how close a measured contact must be to a tracked frame.
- `MIN_BALL_POINTS` (default `4`).
- `LONG_RANGE_S` (default `4.2 s`) — a longer selection is ambiguous **only when
  tracking found several deliveries**. One coherent isolated flight is accepted
  as the delivery and labelled with the measured window; the system no longer
  says “No single delivery selected” while returning a candidate.

Changing one value here changes every caller; thresholds cannot drift between
the ball, person and batter passes.

## No invented scores or events

- A wicket detection by itself is **not** a delivery: with no ball track the
  service holds the clip instead of reporting a successful analysis.
- When carried-derived speed/carry is withdrawn, the run fields become
  `null`/unverified. A dot ball is a positive scorecard claim and is never
  invented from missing run evidence.
- A rebuilt 3D bowl flight needs a **measured** pace. There is no default speed.
- A measured bat contact at `t = 0` is kept as evidence rather than being
  mistaken for a missing value.

## Release gate

`service/validate_corpus.py` runs the real clip folder (default
`~/Desktop/test-video`) and asserts the invariants:

1. every result carries the quality contract and makes no accuracy claim;
2. an `ok` result has a verified batter, at least four ball points, and cannot
   say the ball never reached the batter;
3. a batter-end refusal never names a batter;
4. a genuinely ambiguous long selection is never logged as one delivery;
5. speed/carry marked unavailable never carries a numeric value;
6. a model-only prediction is marked unverified;
7. a genuine engine diagnosis is never replaced by the browser fallback text;
8. the web replay never promotes a refused service result to a delivery.

Run it from `service/`:

```bash
python3 validate_corpus.py --out ../corpus_report.json
python3 validate_corpus.py IMG_3353 --replay-web
```

The report records evidence and failures, not accuracy. Exit status is `0` only
when every invariant passes.

## Known limits

- Camera-end, lighting, zoom and occlusion change detectability. The person
  pass uses source-resolution frames because the far batter disappears at the
  ball tracker's working resolution.
- Direction from a single phone camera is approximate when the depth cue is
  weak. The UI says so instead of sharpening the answer.
- Runs and carry are held when plausibility gates disagree; an `unverified`
  label is not a run/shot accuracy claim.
- No system can guarantee perfect measurement on unseen footage. This design
  makes the failure modes explicit, consistent and testable, which is the
  professional way to approach that goal.
