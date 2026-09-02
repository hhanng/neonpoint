# neonpoint

A browser-based two-handed drawing tool. Your mirrored webcam feed drives a
live neon-line skeleton of each hand glowing on a black background — extend
your left index finger to draw a persistent glowing trail, and grab the
drawing with an open right palm to drag it around.

## How it works

- **Left hand, index finger extended** (fingertip farther from the palm
  center than its own base knuckle, regardless of what the other fingers
  are doing) — hold that pose for a full second (a small progress ring
  appears at the fingertip so you can see it registering) and the index
  fingertip starts leaving a persistent glowing neon trail as it moves,
  like a light pen, in whatever color is currently selected. Requiring a
  real 1-second hold — not just a single frame crossing the threshold —
  is what keeps the finger briefly straightening during normal hand
  motion from leaving an accidental mark. Two ways to pause a stroke, both
  instant, no delay: curl the finger back (or let the hand leave frame),
  or touch that same hand's thumb and index tip together in a pinch — a
  pinch pauses immediately even if the finger still looks fully extended.
  Re-extending (with the thumb clear of the index again) **within about
  0.6 seconds** picks the pen back up instantly, no hold required, so a
  quick reposition (pause, move your hand, put it back down) stays snappy;
  waiting longer than that before resuming falls back to the full
  one-second hold again. Either way a new stroke starts appended to the
  same drawing, with no connecting line drawn across the pause. The neon
  hand skeleton stays visible the whole time, drawing, holding, or idle.
- **Right hand, open palm** (no finger curled) — grabs and drags the
  entire existing drawing as a group, following the palm's frame-to-frame
  movement for as long as the palm stays open and moving. Letting go
  leaves the drawing wherever it was dropped.
- **`C` key or the on-screen Clear button** — clears all drawn neon
  strokes immediately (the live hand skeleton keeps rendering, unaffected).
- **Color picker** (top-right) — a row of preset neon swatches plus a
  custom color wheel. Picking a color changes what *new* strokes are drawn
  in, including their glow; strokes already on screen keep the color (core
  + glow) they were drawn with.

## Status

The core interaction, plus a round of tracking/visual/color upgrades, is
fully implemented:

- Every detected hand (up to 2) is rendered as a glowing neon-tube
  skeleton — MediaPipe's standard 21-point hand connections, drawn with a
  3-layer additive glow (wide/soft → narrow/bright) plus a crisp core line
  and small glowing joint dots, always in a fixed red/pink regardless of
  the trail color picker. It always renders on top of the drawing and
  never disappears, for either hand
- Coordinates are mapped from the video's own frame to the full-screen
  canvas with `object-fit: cover`-style scaling (so it looks right
  regardless of window aspect ratio) and mirrored, so everything moves
  the way your hand actually moves when you look at the screen like a
  mirror. Handedness comes from MediaPipe's classification output, swapped
  left/right to account for that mirroring, so "left hand draws, right
  hand drags" matches what actually feels like your own left/right hand
- `HandLandmarker` runs with slightly lowered detection/presence/tracking
  confidence thresholds (0.4 instead of the 0.5 default) so hands are
  picked up faster and tracked through brief motion blur or occlusion
  instead of dropping out
- **Drawing (left hand)** uses a deliberately simple, single-finger
  trigger: the index fingertip just needs to be farther from the palm
  center than its own base knuckle by some margin, regardless of the other
  three fingers — faster and more forgiving than requiring a tight
  fist-plus-point pose. It has its own hysteresis (separate start/stop
  ratios) so it doesn't flicker on/off right at the boundary. On top of
  that, the pose has to be held continuously for a full second before ink
  actually appears — a fingertip progress ring shows the hold building up
  — so a brief, accidental extension can't leave a stray mark; letting go
  before the hold completes resets it, so the next attempt needs its own
  full second, not a resumed one. Once a stroke has started, though,
  pausing and picking it back up within ~0.6s skips the hold entirely —
  otherwise even a quick "lift the pen to reposition" would feel sluggish
- **Pausing (left hand)** also works via a thumb+index pinch, as an
  alternative to curling the whole finger back — same distance-in-pixel-
  space detection (with its own hysteresis) as photobooth's capture pinch.
  It overrides the extension ratio entirely, so it pauses the instant it's
  detected even if the finger still reads as "extended"; releasing it
  feeds the same fast-resume grace window as curling the finger does
- **Dragging (right hand)** still uses the fuller 5-finger open-palm
  classifier (every finger not curled), with per-finger hysteresis and
  loosened curled thresholds so it triggers reliably across different hand
  sizes and distances from the camera
- The drawn fingertip position is smoothed with a light exponential moving
  average to cut down on raw landmark jitter, and each stroke's core line
  varies in width based on drawing speed — slower movement draws a
  thicker line, faster movement a thinner one, for a light-painting/brush
  feel
- Each stroke pulses gently in brightness over time (phase-shifted per
  stroke, so multiple strokes don't pulse in sync) so the drawing feels
  alive without being distracting
- The color picker (top-right) offers 6 preset neon colors plus a native
  color-wheel input; new strokes pick up whatever's currently selected
  (core *and* glow), and a near-white core tint is auto-derived from any
  glow color (preset or custom) so the neon-tube look stays consistent
- A small debug panel in the top-left shows live diagnostics for both
  hands — the left hand's index-extension ratio and drawing on/off state,
  and the right hand's full per-finger ratio/state readout (e.g.
  `ix:1.65E md:0.59C`) — handy for demoing what the tracker is seeing and
  for tuning thresholds against real hand poses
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

- `index.html` — page structure: full-screen canvas, corner webcam preview, status bar, color picker, Clear button
- `style.css` — full-bleed black layout and styling
- `script.js` — webcam init, canvas setup, MediaPipe hand tracking, gesture/draw-trigger detection, and the neon renderer
