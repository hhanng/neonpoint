# neonpoint

A browser-based two-handed drawing tool. Your mirrored webcam feed drives a
live neon-line skeleton of each hand glowing on a black background — point
with your right hand to draw a persistent glowing trail with your index
fingertip, and grab the drawing with an open left palm to drag it around.

## How it works

- **Right hand, pointing gesture** (index finger extended, other three not
  extended, thumb relaxed) — the index fingertip leaves a persistent
  glowing neon trail as it moves, like a light pen, in whatever color is
  currently selected. Opening the hand (or it leaving frame) ends that
  stroke; pointing again starts a new one, appended to the same drawing.
  The neon hand skeleton stays visible the whole time, drawing or not.
- **Left hand, open palm** (all 5 fingers not curled) — grabs and drags
  the entire existing drawing as a group, following the palm's
  frame-to-frame movement for as long as the palm stays open and moving.
  Letting go leaves the drawing wherever it was dropped.
- **`C` key** — clears all drawn neon strokes immediately (the live hand
  skeleton keeps rendering, unaffected).
- **Color picker** (top-right) — a row of preset neon swatches plus a
  custom color wheel. Picking a color changes what *new* strokes are drawn
  in; strokes already on screen keep the color they were drawn with.

## Status

The core interaction, plus a round of tracking/visual/color upgrades, is
fully implemented:

- Every detected hand (up to 2) is rendered as a glowing neon-tube
  skeleton — MediaPipe's standard 21-point hand connections, drawn with a
  3-layer additive glow (wide/soft → narrow/bright) plus a crisp core line
  and small glowing joint dots, always in a fixed red/pink regardless of
  the trail color picker. It always renders on top of the drawing and
  never disappears
- Coordinates are mapped from the video's own frame to the full-screen
  canvas with `object-fit: cover`-style scaling (so it looks right
  regardless of window aspect ratio) and mirrored, so everything moves
  the way your hand actually moves when you look at the screen like a
  mirror
- `HandLandmarker` runs with slightly lowered detection/presence/tracking
  confidence thresholds (0.4 instead of the 0.5 default) so hands are
  picked up faster and tracked through brief motion blur or occlusion
  instead of dropping out
- Each hand's gesture is classified every frame as "pointing" (index
  extended, middle/ring/pinky not extended), "open palm" (no finger
  curled), or "none", from finger-tip-to-palm-center distance ratios.
  Each finger's extended/curled bucket uses **hysteresis** (separate
  enter/exit ratios) so it doesn't flicker in and out right at a boundary,
  and the base thresholds are deliberately loose enough to trigger
  reliably without requiring an exaggerated pose. Handedness comes from
  MediaPipe's classification output, swapped left/right to match the
  mirrored display
- The drawn fingertip position is smoothed with a light exponential moving
  average to cut down on raw landmark jitter, and each stroke's core line
  varies in width based on drawing speed — slower movement draws a
  thicker line, faster movement a thinner one, for a light-painting/brush
  feel
- Each stroke pulses gently in brightness over time (phase-shifted per
  stroke, so multiple strokes don't pulse in sync) so the drawing feels
  alive without being distracting
- Pointing with the right hand draws a persistent neon trail in the
  currently-selected color; an open left palm drags the entire drawing by
  its frame-to-frame movement; the `C` key clears it
- The color picker (top-right) offers 6 preset neon colors plus a native
  color-wheel input; new strokes pick up whatever's currently selected,
  and a near-white core tint is auto-derived from any glow color (preset
  or custom) so the neon-tube look stays consistent
- A small debug panel in the top-left shows each hand's live gesture plus
  a per-finger ratio/state readout (e.g. `ix:1.65E md:0.59C`) — left in
  place since it's handy for demoing what the tracker is seeing and for
  tuning the gesture thresholds against real hand poses
- Webcam permission is requested and mirrored in a small corner preview —
  it's a debug aid, not the main visual
- MediaPipe `HandLandmarker` runs in `VIDEO` mode, tracking up to 2 hands

## Stack

- Plain HTML/CSS/JS, no build step
- [MediaPipe Tasks Vision](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (`HandLandmarker`, via jsdelivr CDN) for two-hand tracking
- Canvas 2D for the neon rendering

Mirrors the architecture of [condensate](../condensate) (a sibling project)
— same CDN/model setup and module structure — but is otherwise a separate,
standalone project.

## Running locally

Webcam access requires HTTPS or `localhost`, so open this over a local
static server rather than as a `file://` URL.

```bash
npx serve .
```

or

```bash
python3 -m http.server 8000
```

Then open the printed local URL (e.g. `http://localhost:3000` or
`http://localhost:8000`) in a browser and grant camera access when
prompted — your hand(s) should render as a glowing neon skeleton.

## Files

- `index.html` — page structure: full-screen canvas, corner webcam preview, status bar
- `style.css` — full-bleed black layout and styling
- `script.js` — webcam init, canvas setup, MediaPipe hand tracking, and the neon skeleton renderer
