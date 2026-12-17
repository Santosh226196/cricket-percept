# DESIGN.md — “Velodrome” Analytics Dashboard Style

> Instructions for any design/frontend skill or agent: build every page, component and screen in this visual language. When this file and a request conflict on *content*, follow the request. When they conflict on *look and feel*, follow this file.

## 1. Design Essence

A calm, premium SaaS analytics dashboard: a cinematic, motion-blurred nature photograph as the page header, with crisp white floating cards underneath. The mood is fresh, organic, high-trust — fintech clarity with botanical, slightly editorial warmth.

- Dark organic hero → light airy workspace.
- Big numbers, quiet labels.
- Lime-green primary accent, violet secondary data accent; everything else neutral.
- Soft, rounded, glassy: large radii, soft shadows, frosted tooltips/pills.
- Lots of whitespace inside cards, tight tidy typography.

Keywords: fresh, organic, glassy, rounded, editorial, data-forward, minimal, premium.

## 2. Layout Structure

```
┌───────────────────────────────────────────────────────────┐
│ HERO (photo, rounded top corners, ~220px tall)            │
│  date · greeting · status pills        icons + avatar     │
│  [tabs: Overview Analytics …]    [dropdowns] [Search]     │
├───────────────────────────────────────────────────────────┤
│ CANVAS (#F1F1F3) — padding 20–24px                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐   ← 3-col card row│
│  │ KPI card │ │ KPI card │ │ KPI card │                   │
│  └──────────┘ └──────────┘ └──────────┘                   │
│  ┌──────────────────────────────────────────┐             │
│  │ Table card                               │             │
│  └──────────────────────────────────────────┘             │
└───────────────────────────────────────────────────────────┘
```

- Whole app in a rounded container (radius ~24px), hero flush to top.
- Card grid: 3 equal columns on desktop, 2 on tablet, 1 on mobile; gap 16–20px.
- Active tab merges into canvas with white rounded top corners.
- Floating-card variant allowed for marketing shots.

## 3. Color Palette

### Neutrals
| Token | Hex | Use |
|---|---|---|
| `--bg-canvas` | `#F1F1F3` | Page background under hero |
| `--bg-card` | `#FFFFFF` | Cards, table container |
| `--bg-subtle` | `#F3F6F8` | Inset panels, table header, chips |
| `--bg-chip` | `#F1F3F6` | Delta chips, icon tiles |
| `--track` | `#E4E6EA` | Progress tracks, inactive bars |
| `--border-hairline` | `rgba(0,0,0,0.06)` | Card edges, dividers |
| `--text-primary` | `#0E0E10` | Big numbers, headings |
| `--text-secondary` | `#6B6F76` | Labels, subtext |
| `--text-tertiary` | `#A3A7AD` | Axis ticks, muted prefixes |
| `--ink-black` | `#0A0A0A` | Primary buttons, hero pills |

### Brand — Lime / Olive Green
| Token | Hex | Use |
|---|---|---|
| `--lime-500` | `#9CBC3C` | Primary accent |
| `--lime-400` | `#B5D23F` | Gradient light end |
| `--lime-700` | `#647C24` | Gradient dark end / pressed state |
| `--lime-soft` | `rgba(156,188,60,0.18)` | Soft badge backgrounds |
| Gradient | `linear-gradient(90deg,#647C24,#9CBC3C 60%,#B5D23F)` | Progress fills |

### Secondary — Violet
| Token | Hex | Use |
|---|---|---|
| `--violet-500` | `#6B4FC4` | Line chart stroke, links |
| `--violet-300` | `#B7A6E8` | Tooltip badge tint |
| `--line-ghost` | `#C9CBD0` | Comparison line |

Hero palette: deep forest `#142414` → olive `#4C5414`/`#64641C` → lime highlights `#C8D04A`, with vertical motion-blur streaks and a dark left overlay.

Semantic: positive = lime; neutral change = dark arrow in grey chip; errors = muted red `#D4574E`.

## 4. Typography

Family: `Geist`, `Inter Tight`, `Inter`, `ui-sans-serif`, system fallback. Tabular numbers everywhere.

| Role | Size / Line | Weight | Tracking | Color |
|---|---|---|---|---|
| Hero greeting | 40–56px / 1.05 | 300–400 | −0.02em | white |
| Hero name | same | 700 italic | −0.02em | white |
| Hero date | 12–13px | 400 | 0 | white @ 65% |
| KPI value | 30–36px / 1.1 | 500 | −0.03em | primary |
| Section heading | 18–20px | 500 | −0.01em | primary |
| Card label | 12px | 400 | 0 | secondary |
| Subtext | 11–12px | 400, figure 600 | 0 | secondary |
| Chip | 10–11px | 500 | 0 | primary |
| Table header/cell | 11–13px | 400 | 0 | secondary/primary |
| Axis ticks | 9–10px | 400 | 0 | tertiary |

Rules: huge black number next to tiny grey label; light + bold-italic hero pairing; bold only the figure in a muted sentence; correct spelling always.

## 5. Shape, Spacing & Elevation

- Radii: app/hero 24px, cards 20–24px, inset panels 16px, buttons/pills 999px, icon tiles 10px.
- Spacing: card padding 20px; header→value 16–20px; value→subtext 8px; chart→stats 16px; grid gap 16–20px.
- Shadows:
  - card `0 1px 2px rgba(16,24,12,.04), 0 8px 24px rgba(16,24,12,.06)`
  - float `0 24px 60px rgba(0,0,0,.28)`
  - tooltip `0 6px 20px rgba(16,24,12,.14)`

## 6. Components

### 6.1 Hero header
Motion-blur nature photo, dark left gradient, date + greeting + status pills, circular glass icon buttons and avatar, glass dropdown pills, white search/action pill.

### 6.2 Tabs
Text-only 13px white; active tab white/translucent with rounded top corners joined to canvas; 150–250ms transitions.

### 6.3 KPI card
Icon tile + muted label + tiny Avg/value row; big metric + delta chip + decorative glyph; muted subtext with bold figure; visualization; optional 3-column footer stats.

### 6.4 Segmented progress bar with tooltip
20px rounded bar, lime gradient fill, hatched projected region, plain track remainder, ruler ticks, lime marker + glass tooltip.

### 6.5 Line chart
Violet current line, grey ghost line, no grid, baseline + 2–3 y labels, first/last x labels, dashed hover guide with glass tooltip. Straight rounded joins, no splines.

### 6.6 Mini bar chart
~20 slim rounded bars, track default, lime peak window, organic wave, large stat + grey chip + arrow button.

### 6.7 Glass tooltip
White translucent gradient, backdrop blur, white border, soft shadow, pill radius, value + colored mini badge.

### 6.8 Inset info panel
Subtle background, 16px radius, 3 columns of label/value, muted footer with violet link.

### 6.9 Buttons & controls
Dark primary pill; white primary-on-photo pill; outline secondary pill; glass only on hero; 36px icon buttons. Hover lift 1px; focus 2px lime outline; disabled 40%.

### 6.10 Data table
White card, heading + Filter outline + Export CSV dark; rounded subtle header bar; 56px rows, hairline separators, no zebra/vertical lines; status pills; hover subtle.

### 6.11 Chips / badges
Grey delta chip, lime/violet solid highlight badge, inline mini progress pill.

## 7. Iconography & Decorative Glyphs

16px icons, 1.5px stroke, rounded caps, monochrome black; small filled category glyphs. Each KPI card has an icon tile. Decorative lime radial burst and violet dot cluster used sparingly.

## 8. Motion & Interaction

Easing `cubic-bezier(.2,.7,.2,1)`; hover 150ms, tab 250ms, chart draw 600–800ms. Charts animate; tooltips follow cursor; hero drift ≤20px; respect `prefers-reduced-motion`; tab switch cross-fade + 8px slide.

## 9. Imagery Guidelines

Abstract natural motion-blurred vertical streaks (forest/bamboo/reeds/grass), green→yellow-lime, dark on text side. No people, offices or busy detail. Re-tint with brand changes.

## 10. Page Recipes

- Landing: full-bleed blurred photo, light + bold-italic headline, pills, floating KPI cards, full-width feature card.
- App dashboard: hero header with greeting/tabs/filters, canvas, 3-up KPI row, full-width table(s).
- Detail/settings: reduced hero ~140px, white cards on canvas.
- Forms/modals: white card 24px radius, pill inputs with lime focus, dark primary, outline secondary.
- Empty states: muted glyph, 14px secondary text, dark pill CTA.

## 11. Do / Don't

Do: light grey canvas, white cards, lime only strong brand color, violet for charts/links, huge numbers + tiny grey labels, pills, minimal charts, tabular numbers, responsive 3→2→1, reduced motion and focus states.

Don't: heavy borders/shadows/sharp corners, extra saturated decoration, more than two weights per component, dense photo text without overlay, reference typos.

## 12. CSS Token Starter

```css
:root {
  --bg-canvas:#F1F1F3; --bg-card:#FFFFFF; --bg-subtle:#F3F6F8; --bg-chip:#F1F3F6; --track:#E4E6EA;
  --text-primary:#0E0E10; --text-secondary:#6B6F76; --text-tertiary:#A3A7AD; --ink:#0A0A0A;
  --lime-400:#B5D23F; --lime-500:#9CBC3C; --lime-700:#647C24;
  --violet-500:#6B4FC4; --violet-300:#B7A6E8; --line-ghost:#C9CBD0;
  --border-hairline:rgba(0,0,0,.06);
  --r-app:24px; --r-card:22px; --r-panel:16px; --r-tile:10px; --r-pill:999px;
  --shadow-card:0 1px 2px rgba(16,24,12,.04),0 8px 24px rgba(16,24,12,.06);
  --shadow-float:0 24px 60px rgba(0,0,0,.28);
  --shadow-tip:0 6px 20px rgba(16,24,12,.14);
  --font-sans:"Geist","Inter Tight","Inter",ui-sans-serif,system-ui,sans-serif;
  --grad-lime:linear-gradient(90deg,var(--lime-700),var(--lime-500) 60%,var(--lime-400));
}
body { background:var(--bg-canvas); color:var(--text-primary); font-family:var(--font-sans);
       font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased; }
.card { background:var(--bg-card); border-radius:var(--r-card); padding:20px;
        border:1px solid var(--border-hairline); box-shadow:var(--shadow-card); }
.metric { font-size:32px; font-weight:500; letter-spacing:-.03em; line-height:1.1; }
.label { font-size:12px; color:var(--text-secondary); }
.chip { display:inline-flex; align-items:center; gap:4px; padding:2px 8px; font-size:11px; font-weight:500;
        background:var(--bg-chip); border-radius:var(--r-pill); }
.btn-dark { background:var(--ink); color:#fff; border-radius:var(--r-pill); height:36px; padding:0 14px;
            font:500 13px var(--font-sans); display:inline-flex; align-items:center; gap:8px; }
.glass { background:rgba(20,30,15,.45); backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,.12);
         color:#fff; border-radius:var(--r-pill); }
```

## 13. Checklist Before Shipping a Screen

- [ ] Canvas `#F1F1F3`, cards white, radius ≥ 20px
- [ ] One hero photo or clear gradient fallback, legible white text
- [ ] Every metric: big black number + muted label + grey delta chip
- [ ] Lime primary; violet only charts/links
- [ ] All buttons/chips/dropdowns are pills
- [ ] Charts have no gridlines; glass tooltips
- [ ] Tabular numerals everywhere
- [ ] Responsive 3 → 2 → 1 columns, table scrolls horizontally on mobile
- [ ] Reduced-motion and focus-visible states handled
