# neonpoint

A browser-based two-handed drawing tool. Your mirrored webcam feed drives a
live neon-line skeleton of each hand glowing on a black background — point
with your right hand to draw a persistent glowing trail with your index
fingertip, and grab the drawing with an open left palm to drag it around.

## How it works

- **Right hand, pointing gesture** (index finger extended, other three
  curled, thumb relaxed) — the index fingertip leaves a persistent glowing
  cyan neon trail as it moves, like a light pen. Opening the hand (or it
  leaving frame) ends that stroke; pointing again starts a new one,
  appended to the same drawing. The neon hand skeleton stays visible the
  whole time, drawing or not.
- **Left hand, open palm** (all 5 fingers extended) — grabs and drags the
  entire existing drawing as a group, following the palm's frame-to-frame
  movement for as long as the palm stays open and moving. Letting go
  leaves the drawing wherever it was dropped.
- **`C` key** — clears all drawn neon strokes immediately (the live hand
  skeleton keeps rendering, unaffected).

## Status

The core interaction is fully implemented:

- Every detected hand (up to 2) is rendered as a glowing neon-tube
  skeleton — MediaPipe's standard 21-point hand connections, drawn as a
  bright core line with a soft additive red/magenta glow built up from
  stacked wide-to-narrow strokes, plus small glowing joint dots. It
  always renders on top of the drawing and never disappears
- Coordinates are mapped from the video's own frame to the full-screen
  canvas with `object-fit: cover`-style scaling (so it looks right
  regardless of window aspect ratio) and mirrored, so everything moves
  the way your hand actually moves when you look at the screen like a
  mirror
- Each hand's gesture is classified every frame as "pointing" (index
  extended, middle/ring/pinky curled), "open palm" (all 5 fingers
  extended), or "none", based on finger-tip-to-palm-center distance
  ratios. Handedness comes from MediaPipe's classification output,
  swapped left/right to match the mirrored display
- Pointing with the right hand draws a persistent cyan neon trail
  (visually distinct from the red/pink skeleton) following the index
  fingertip; an open left palm drags the entire drawing by its
  frame-to-frame movement; the `C` key clears it
- A small debug panel in the top-left still shows each hand's live
  gesture ("Right: Pointing" / "Left: Open Palm" / etc.) — left in place
  since it's handy for demoing what the tracker is seeing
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
