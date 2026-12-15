# Cricket Percept: Paid vs Free Direction Analysis

**Generated:** 2026-12-08
**Project:** Cricket Percept – AI-Powered Cricket Batting & Bowling Analysis

---

## Executive Summary

This project is **100% free and local** by default — it runs entirely on the user's computer with no cloud, no API keys, and no ongoing costs. The YOLOv8 cricket-ball model (6.25 MB, MIT-licensed checkpoint) downloads automatically on first run. However, the codebase is architected to easily add paid/optional cloud enhancements if desired.

This document analyzes the three directional options, current implementation, third-party service options, model choices, implementation effort, and consequences of each path.

---

## 1. Current Project State

### 1.1 What's Already In Use

| Component | Current Choice | Details |
|-----------|---------------|---------|
| **Ball detection** | YOLOv8 cricket-ball checkpoint | `service/models/cricket-ball-yolov8.pt` (6.25 MB), downloads auto on first start |
| **Person/bat detection** | OpenCV HOG (fallback) or optional YOLOv11n/s/pose | OpenCV HOG when no YOLO person model provided |
| **Inference engine** | Python FastAPI service + React tablet app | Fully local, no network calls for analysis |
| **Third-party services** | **None** | README explicitly: *"Runs fully on your own computer. No cloud, no API keys."* |
| **Environment variables** | `BALL_MODEL`, `BALL_CONF`, `BALL_IMGSZ`, `PERSON_MODEL`, `POSE_MODEL`, `BALL_ASSIST`, etc. | All local configuration, no API keys |
| **License situation** | Ultralytics YOLO AGPL-3.0 | If modifying/distributing YOLO, must comply with AGPL-3.0 source-code availability |

### 1.2 How It Runs Today

```bash
# One command starts everything locally
bash run-all.sh          # Mac/Linux: service (8000) + web app (3000)
# Or Windows:
run-all.bat

# Or separately:
bash run-service.sh      # Python service on 8000
bash run-web.sh          # React app on 3000
```

### 1.3 Key Files Governing the Model Choice

- `service/requirements.txt` — `ultralytics>=8.4,<9`
- `service/yolo.py` — Ball detector configured via `BALL_MODEL` env var
- `service/main.py` — `SOURCE = os.getenv('SOURCE', 'sample.mp4')`, model env vars throughout
- `service/fetch_model.py` — Model download logic
- `README.md` — "No cloud, no API keys" philosophy

---

## 2. Direction Options

### Option A: Keep Completely Free/Local (Recommended)

**What stays the same:**
- Current YOLOv8 ball detector
- Motion fallback when model unavailable
- All processing local on user's machine
- No API keys, no cloud costs

**Pros:**
- ✅ **Zero ongoing costs** — no API fees, no server costs
- ✅ **Full privacy** — video data never leaves user's device
- ✅ **Works offline** — no network dependency
- ✅ **No AGPL compliance worries** if you don't distribute modified YOLO
- ✅ **Current codebase works immediately** — no integration needed

**Cons:**
- ❌ Limited by user's hardware (CPU speed, GPU memory)
- ❌ Model accuracy capped by YOLOv8 cricket training
- ❌ No cloud-based features (user accounts, storage, sharing)
- ❌ Scalability limited to individual machines

**Best for:** Internal tools, privacy-sensitive apps, no-budget projects, offline-first requirements

---

### Option B: Add Paid Subscription Tier with Cloud Enhancements

**What you'd add:**
- Stripe/Billing integration for subscriptions
- Cloud analysis API (OpenAI vision, AWS SageMaker, or custom YOLO hosting)
- User accounts, clip storage, shared reports
- Premium features: higher-res models, 3D reconstruction, batch processing

**Third-party services to consider:**

| Service | Purpose | Cost Estimate |
|---------|---------|---------------|
| **Stripe** | Subscription payments, billing | ~2.9% + 30¢ per transaction + monthly fees |
| **OpenAI Vision** | Enhanced ball/shot analysis via GPT-4o | ~$5-$10 per 1M images + processing |
| **Anthropic Claude 3.5 Sonnet** | Alternative LLM for analysis | ~$3 per 1M tokens |
| **Supabase** | User auth, storage, PostgreSQL | Free tier available, paid scales with usage |
| **AWS S3** | Clip/video storage | $0.023/GB/month first 50TB |
| **Vercel/Netlify** | Hosting web app | Free tier, paid for custom domains/bandwidth |

**Pros:**
- ✅ **Revenue stream** — can monetize the project
- ✅ **Better accuracy** — cloud models often more accurate than local YOLO
- ✅ **Scalability** — handle more users/compute on cloud
- ✅ **User features** — accounts, saved clips, sharing, reports
- ✅ **Regular updates** — cloud models can be updated without user intervention

**Cons:**
- ❌ **Ongoing costs** — API fees, hosting, Stripe fees
- ❌ **API keys management** — users (or you) need to provide them
- ❌ **Privacy concerns** — videos sent to cloud
- ❌ **Network dependency** — doesn't work offline
- ❌ **AGPL compliance** — if modifying YOLO and distributing
- ❌ **Complexity** — billing, auth, cloud infrastructure

**Best for:** Commercial products, SaaS, projects with funding/budget

---

### Option C: Hybrid Model (Free Basic + Paid Premium)

**Free tier:**
- Basic ball tracking with YOLOv8
- Motion fallback
- Local analysis only
- Simple reports

**Paid premium:**
- Cloud-enhanced analysis (OpenAI vision)
- Higher-resolution models (YOLOv11)
- Clip storage and sharing
- Batch processing
- Advanced metrics (wagon wheel, field placement recommendations)
- Email reports, export to CSV/JSON

**Implementation approach:**
1. Keep current free local analysis working
2. Add optional cloud endpoint that users can enable
3. Stripe subscription for premium features
4. Supabase for user accounts + clip storage

---

## 3. Model Choices Comparison

| Model | Size | Accuracy | Cost | Licensing | Use Case |
|-------|------|----------|------|-----------|----------|
| **YOLOv8 cricket-ball** (current) | 6.25 MB | Good for ball detection | Free (download once) | Ultralytics AGPL-3.0 | Default free local tier |
| **YOLOv11n** | ~3 MB | Better than v8, faster | Free download | AGPL-3.0 | Enhanced local option |
| **YOLOv11s** | ~6 MB | Sports ball class, good assist | Free download | AGPL-3.0 | Better ball tracking assist |
| **YOLOv11s-pose** | ~6 MB | Wrist/bat detection | Free download | AGPL-3.0 | Bat swing/pose estimation |
| **OpenAI GPT-4o Vision** | N/A (API) | State-of-art multi-modal | Pay per use | Proprietary | Cloud premium tier |
| **Anthropic Claude 3.5 Sonnet** | N/A (API) | Strong reasoning | Pay per use | Proprietary | Cloud premium tier LLM analysis |

**Model Recommendation:**
- **Free local:** YOLOv8 cricket-ball (current, works great)
- **Enhanced local:** Add YOLOv11s + yolo11s-pose (still free, better accuracy, ~0.3s/frame on Mac CPU)
- **Cloud premium:** OpenAI GPT-4o Vision or Anthropic Claude 3.5 Sonnet (pay per use, best accuracy)

---

## 4. Can This Be Done by Coding?

**Yes — the entire project is already code-based.** Here's what achieving each direction looks like:

### 4.1 To Keep It Free/Local (minimal coding):

- ✅ **Zero changes needed** — it already works this way
- ✅ Just run `bash run-all.sh` and it functions completely locally
- ✅ No API keys required, no cloud setup

### 4.2 To Add Paid Subscriptions (moderate coding):

| Task | Estimated Effort |
|------|------------------|
| Stripe integration | 2-3 days |
| User authentication (Supabase/NextAuth) | 1-2 days |
| Cloud analysis endpoint | 2-3 days |
| Premium feature flags in React | 1 day |
| **Total** | **~6-9 days** |

### 4.3 To Add Cloud Enhancements (moderate coding):

| Task | Estimated Effort |
|------|------------------|
| Create `/api/analyse-clip` endpoint forwarding to OpenAI vision | 2-3 days |
| Image preprocessing (frame extraction, resizing) | 1 day |
| Parse LLM response into project's ball/shot metrics | 1-2 days |
| Fallback to local YOLO if cloud fails | 1 day |
| **Total** | **~5-7 days** |

### 4.4 Hybrid Model (free basic + paid premium):

1. Keep current free local analysis working (0 days — already done)
2. Add optional cloud analysis endpoint (2-3 days)
3. Add Stripe subscription and user auth (3-4 days)
4. Add premium feature flags in React components (1 day)
5. Add clip storage in Supabase (1-2 days)
6. **Total: ~7-10 days**

---

## 5. Step-by-Step Plan to "Clear" This Project

### Phase 1: Audit & Document Current State (1 day)
- [ ] Confirm current free/local setup works: `bash run-all.sh` → verify service + web app start
- [ ] Test analysis flow: upload a clip or use camera → get ball tracking results
- [ ] Document which env vars are used (`BALL_MODEL`, `BALL_CONF`, `PERSON_MODEL`, etc.)
- [ ] Note: AGPL-3.0 license check for any YOLO modifications/distribution

### Phase 2: Decide Direction (½ day)
Choose one:
- **A) Keep fully free/local** — no code changes needed, document as-is
- **B) Add optional cloud/paid tier** — proceed to Phase 3
- **C) Hybrid free/paid** — proceed to Phase 3 with hybrid plan

### Phase 3: If Adding Paid/Cloud Features (5-10 days)

**Step 3a: Set up billing (Stripe)** (2-3 days)
- Create Stripe account, add product for subscription
- Add `STRIPE_PUBLIC_KEY` and `STRIPE_SECRET_KEY` to `.env`
- Implement auth flow in React (login/signup)
- Add premium feature flags in `App.jsx`

**Step 3b: Add cloud analysis endpoint** (2-3 days)
```python
# In service/main.py, add new endpoint:
@app.post('/analyse-clip-cloud')
async def analyse_clip_cloud(request: Request):
    body = await request.body()
    # Send to OpenAI vision or Anthropic
    # Parse response into project's ball/shot metrics
    # Return same format as local /analyse-clip
```

**Step 3c: Add user accounts + storage** (1-2 days with Supabase)
```bash
# supabase init
# Set up users table, storage bucket for clips
# Add auth flow (login with email/password or Google)
# Store analyzed clips in Supabase Storage
```

**Step 3d: Premium features in React** (1-2 days)
```jsx
// In LiveTablet/CricketTracker components:
// - Add "Upgrade to Premium" badge/lock
// - Show cloud analysis option when subscribed
// - Add share/export buttons for premium users
```

### Phase 4: Testing & Documentation (2-3 days)
- [ ] Test both free and paid paths
- [ ] Verify AGPL-3.0 compliance if modifying YOLO
- [ ] Update `PROJECT_PLAN.md` and `README.md`
- [ ] Test with real cricket footage (net/turf sessions as project plan recommends)
- [ ] Document how to switch between free/paid modes

### Phase 5: Release Decision (ongoing)
- [ ] Set pricing (if paid): monthly/annual amounts
- [ ] Free trial period?
- [ ] Launch announcement plan
- [ ] Ongoing model retraining schedule

---

## 6. Consequences: Free vs Paid

### If Stays **Free/Local**:

| Aspect | Consequence |
|--------|-------------|
| **Cost to users** | $0 — free forever |
| **Cost to you** | $0 — no ongoing expenses |
| **Privacy** | ✅ Videos never leave user devices |
| **Offline support** | ✅ Works without internet |
| **Accuracy** | ⚠️ Limited to YOLOv8 cricket training |
| **Scalability** | ⚠️ One user per machine |
| **Features** | ⚠️ Basic tracking only |
| **Revenue** | ❌ None |
| **AGPL compliance** | ✅ No issue if not distributing modified YOLO |

### If Goes **Paid/Cloud**:

| Aspect | Consequence |
|--------|-------------|
| **Cost to users** | Subscription fee + possible API key costs |
| **Cost to you** | Stripe fees + cloud API costs (OpenAI/Anthropic) |
| **Privacy** | ⚠️ Videos sent to cloud for analysis |
| **Offline support** | ❌ Requires internet connection |
| **Accuracy** | ✅ Can be state-of-art (GPT-4o, Claude 3.5) |
| **Scalability** | ✅ Handle hundreds/thousands of users |
| **Features** | ✅ Accounts, saved clips, sharing, reports |
| **Revenue** | ✅ Potential recurring revenue |
| **AGPL compliance** | ⚠️ Must comply if modifying/distributing YOLO |
| **Complexity** | ❌ Billing, auth, error handling, uptime monitoring |

### If Goes **Hybrid (Free + Paid Premium)**:

| Aspect | Consequence |
|--------|-------------|
| **Cost to users** | Free tier available; premium costs money |
| **Cost to you** | Cloud API costs only for paying users |
| **Privacy** | ✅ Free tier private; optional cloud for premium |
| **Offline support** | ✅ Free tier works offline |
| **Accuracy** | ✅ Free: YOLOv8; Premium: cloud models |
| **Scalability** | ✅ Free: individual machines; Premium: cloud |
| **Features** | ✅ Basic free; Premium: advanced + cloud |
| **Revenue** | ✅ Optional revenue stream |
| **AGPL compliance** | ✅ Same as free tier only |

---

## 7. Recommended Path for This Project

Given the codebase is **already fully functional and free**, the recommended approach is:

### **Keep free/local as the primary mode**, with **optional cloud enhancement**:

1. **Default to YOLOv8 local detection** — no changes needed, works great
2. **Add YOLOv11s + yolo11s-pose as "enhanced local" option** — download better models, still free, no cloud needed
3. **Offer optional OpenAI vision integration** as an opt-in feature for users who want cloud-level accuracy
4. **No billing required** — keep it free, or add a voluntary "buy me a coffee" link if users want to support
5. **Focus on real-footage testing** (the 60-day plan's net/turf sessions) — that'll improve the local model more than adding paid features

**This gives you:**
- ✅ Zero ongoing costs
- ✅ Full privacy by default
- ✅ Optionally better accuracy for those who enable it
- ✅ No AGPL distribution issues (models stay local)
- ✅ The project's core philosophy preserved ("Runs fully on your own computer. No cloud, no API keys.")
- ✅ Users can try before they commit to any paid tier

---

## 8. Implementation Checklist

### If Choosing **Free/Local Only**:
- [ ] Document current setup in `README.md`
- [ ] Add AGPL-3.0 license note if distributing modified YOLO
- [ ] Test with real cricket footage per 60-day plan
- [ ] No code changes needed

### If Choosing **Paid/Cloud Tier**:
- [ ] Set up Stripe account and product
- [ ] Add Stripe env vars to `.env`
- [ ] Implement React auth flow
- [ ] Create cloud analysis endpoint in `service/main.py`
- [ ] Set up Supabase for user accounts + clip storage
- [ ] Add premium feature flags in React components
- [ ] Test end-to-end paid flow
- [ ] Document how to disable premium features

### If Choosing **Hybrid Free/Paid**:
- [ ] All above, plus:
- [ ] Feature flag: show cloud option only when subscribed
- [ ] Free tier uses local YOLOv8 only
- [ ] Premium tier can upgrade to cloud models
- [ ] Graceful degradation if cloud API fails

---

## 9. License & Compliance Notes

### Ultralytics YOLO AGPL-3.0

The project uses Ultralytics YOLO for ball/person/pose detection. **Important licensing considerations:**

| Scenario | Requirement |
|----------|-------------|
| **Use YOLO locally (not distributed)** | No compliance issue — keep to yourself |
| **Modify YOLO and distribute the modified version** | Must comply with AGPL-3.0: provide source code to recipients |
| **Distribute unmodified YOLO checkpoint** | MIT-licensed checkpoint, but the framework is AGPL-3.0 |
| **Use only the pre-trained weights without modifying** | Generally fine, but verify each model's specific license |

**Recommendation:** 
- Keep models local only (don't distribute modified YOLO)
- If users need to use their own YOLO models, make them provide the `.pt` file path via `BALL_MODEL` env var
- Add license note to `README.md` and `service/requirements.txt`

### Third-Party Licenses (if adding paid cloud)

| Service | License | Compliance |
|---------|---------|------------|
| **OpenAI GPT-4o** | Proprietary API terms | Follow OpenAI's acceptable use policy |
| **Anthropic Claude 3.5** | Proprietary API terms | Follow Anthropic's terms |
| **Stripe** | Billing platform terms | Follow Stripe's ToS |
| **Supabase** | Apache 2.0 (self-hosted) | Minimal compliance |

---

## 10. Quick Reference: Environment Variables

### Current (Free/Local) Env Vars

| Var | Default | Description |
|-----|---------|-------------|
| `SOURCE` | `sample.mp4` | Video source path or `camera:0` |
| `BALL_MODEL` | auto-download | Path to YOLO ball model `.pt` file; `off` to disable |
| `BALL_CONF` | `0.25` | Confidence threshold for ball detection |
| `BALL_IMGSZ` | `960` | Inference image size (pixels) |
| `BALL_ASSIST` | `` (off) | Use YOLOv11s sports ball assist |
| `BALL_ASSIST_CONF` | `0.1` | Assist detection confidence |
| `BALL_ASSIST_IMGSZ` | `1280` | Assist model input size |
| `PERSON_MODEL` | `` (fallback OpenCV HOG) | Path to YOLO person model |
| `POSE_MODEL` | `` (off) | Path to YOLO pose model for wrist/bat detection |
| `PITCH_M` | `20.12` | Pitch length in meters |
| `FRAME_W` | `360` | Frame width for metrics |
| `FRAME_H` | `640` | Frame height for metrics |
| `PACE_MODE` | `frame` | Pace calculation mode |

### If Adding Cloud/Paid

| Additional Var | Description |
|----------------|-------------|
| `STRIPE_PUBLIC_KEY` | Stripe publishable key |
| `STRIPE_SECRET_KEY` | Stripe secret key |
| `OPENAI_API_KEY` | OpenAI API key (for vision) |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_ANON_KEY` | Supabase anon key |
| `CLOUD_ANALYSIS_ENABLED` | Feature flag (true/false) |

---

## 11. Next Steps

**Where to from here:**

1. **Read this file** — `PAID_FREE_DIRECTION.md` now exists in your project
2. **Decide direction** — Options A, B, or C as described
3. **If A (free/local):** Start testing with real cricket footage (net/turf sessions)
4. **If B or C:** Begin Phase 1 audit (1 day), then proceed through the implementation phases

**Want me to help implement any of these directions?** I can:
- Set up enhanced local YOLOv11 models
- Add optional cloud analysis endpoint with OpenAI vision
- Integrate Stripe for a paid subscription tier
- Or document the current free setup for your team

Just say which direction you'd like to pursue!