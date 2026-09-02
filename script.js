import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// --- Hand tracking ---------------------------------------------------------
const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const MAX_HANDS = 2;

// MediaPipe's standard 21-landmark hand skeleton: wrist(0) to each finger's
// base, then each finger's own joint chain, plus the palm-closing link
// (0-17). Index into the landmark array returned per detected hand.
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], // thumb
  [0, 5], [5, 6], [6, 7], [7, 8], // index
  [5, 9], [9, 10], [10, 11], [11, 12], // middle
  [9, 13], [13, 14], [14, 15], [15, 16], // ring
  [13, 17], [17, 18], [18, 19], [19, 20], // pinky
  [0, 17], // closes the palm
];

// --- Shared neon "glow" rendering -------------------------------------------
// Both the hand skeleton and the drawn trail use the same layered-bloom
// technique: several wide, soft, additively-blended passes build up a
// colored glow, then a bright, crisp core line on top reads as the "hot"
// filament — like a real neon tube. Three layers (rather than the original
// two) gives a richer, more gradual falloff instead of one flat halo.
const GLOW_LAYERS = [
  { width: 22, blur: 40, alpha: 0.14 },
  { width: 13, blur: 24, alpha: 0.26 },
  { width: 7, blur: 13, alpha: 0.48 },
];
const CORE_WIDTH = 2.4;
const CORE_BLUR = 6;
const JOINT_RADIUS = 2.6;

const NEON_GLOW_COLOR = "#ff1258"; // skeleton's saturated red/magenta glow
const NEON_CORE_COLOR = "#fff2f6"; // skeleton's near-white core "filament"
// -------------------------------------------------------------------------

// --- Trail animation & brush feel -------------------------------------
// A slow per-stroke brightness pulse (phase-shifted per stroke so multiple
// strokes don't pulse in lockstep) keeps the drawing feeling alive without
// being distracting. Kept cheap: it only scales layer alpha, never
// recomputes geometry.
const PULSE_PERIOD_MS = 3200;
const PULSE_DEPTH = 0.15; // fraction of brightness the pulse swings by

// Light-painting brush feel: faster fingertip movement -> thinner line,
// slower/more deliberate movement -> thicker line. Only the core line
// varies in width (drawn in small batches below); the glow layers stay a
// fixed width for performance, since re-stroking a large blurred layer
// once per batch (instead of once per whole stroke) would be far more
// expensive for long strokes.
const MIN_TRAIL_WIDTH = 1.4;
const MAX_TRAIL_WIDTH = 4.5;
const SPEED_AT_MIN_WIDTH = 3.2; // px/ms — at/above this speed, thinnest line
const SPEED_AT_MAX_WIDTH = 0.12; // px/ms — at/below this speed, thickest line
const CORE_WIDTH_BATCH_SIZE = 5; // points per width-batched core segment
// -------------------------------------------------------------------------

// --- Trail color picker ----------------------------------------------------
const DEFAULT_TRAIL_GLOW = "#00e0ff";
const CORE_LIGHTEN_AMOUNT = 0.88; // how far toward white the core tint is mixed

const PRESET_TRAIL_COLORS = [
  { name: "Cyan", glow: "#00e0ff" },
  { name: "Magenta", glow: "#ff2fd0" },
  { name: "Yellow", glow: "#ffe135" },
  { name: "Green", glow: "#39ff6a" },
  { name: "Orange", glow: "#ff8a1e" },
  { name: "White", glow: "#ffffff" },
];
// -------------------------------------------------------------------------

// --- Gesture detection (right hand: open-palm drag) -------------------
// A finger's "openness" is how much farther its tip sits from the palm
// center compared to its own middle (PIP) joint: extended fingers keep
// growing that distance all the way to the tip, curled ones fold the tip
// back in toward the palm past the PIP.
//
// Each bucket has separate enter/exit ratios, creating hysteresis: once a
// finger has settled into "extended" it takes a bigger backward swing
// (below the EXIT ratio, not just below the ENTER ratio) to leave it, and
// likewise for "curled". Without this, a ratio hovering right at a single
// boundary flickers the gesture in and out every other frame.
//
// Only the open-palm (drag) gesture uses this system now — it only cares
// whether a finger counts as "curled" (open-palm requires none of them
// to), so the curled thresholds are loosened specifically to make
// dragging trigger reliably across different hand sizes/distances from
// the camera. The extended thresholds are kept only for the debug panel's
// diagnostic readout.
const FINGER_EXTENDED_ENTER = 1.15;
const FINGER_EXTENDED_EXIT = 1.05;
const FINGER_CURLED_ENTER = 0.8;
const FINGER_CURLED_EXIT = 0.9;

// [pip-equivalent, tip] landmark indices per finger. Thumb uses its IP
// joint (3) in place of a PIP, since it only has two non-wrist joints.
const FINGER_JOINTS = {
  thumb: [3, 4],
  index: [6, 8],
  middle: [10, 12],
  ring: [14, 16],
  pinky: [18, 20],
};
const PALM_CENTER_LANDMARKS = [0, 5, 9, 13, 17]; // wrist + the four finger MCPs
// -------------------------------------------------------------------------

// --- Draw trigger (left hand: index-extended) ---------------------------
// Drawing starts whenever the index fingertip (8) is simply farther from
// the palm center than the index's own base knuckle (5) by some margin —
// regardless of what the other three fingers are doing. This is
// deliberately simpler (and faster/more forgiving to trigger) than the
// old fist-plus-point gesture, which required a tight curl on three other
// fingers at the same time. Hysteresis (separate enter/exit ratios) keeps
// drawing from flickering on/off right at the boundary.
const INDEX_DRAW_ENTER_RATIO = 1.2;
const INDEX_DRAW_EXIT_RATIO = 1.0;

// The index finger has to stay continuously extended for this long before
// ink actually appears -- a single frame crossing the enter ratio isn't
// enough to tell a deliberate "start drawing" pose apart from the finger
// briefly straightening out during normal hand motion. While waiting, a
// small progress ring at the fingertip (see drawHoldProgress) shows the
// hold registering; breaking the pose before it completes resets the
// timer, so it has to be one continuous hold, not several short ones
// added together. Same idea as photobooth's pinch-and-hold capture.
const DRAW_HOLD_MS = 1000;
const DRAW_HOLD_PROGRESS_RADIUS = 16;

// Pausing mid-drawing (curling the finger back briefly to reposition, or
// the hand dipping out of frame for a moment) shouldn't cost a full fresh
// hold to resume -- that would make even a quick "lift the pen, move,
// put it back down" feel sluggish. So re-extending within this grace
// window of the pause skips the hold entirely and resumes drawing right
// away (a new, disconnected stroke -- no line jumps across the gap).
// Only a pause longer than this falls back to requiring the full
// DRAW_HOLD_MS again, which is where the "no accidental start" guarantee
// actually matters.
const DRAW_RESUME_GRACE_MS = 600;
// -------------------------------------------------------------------------

// --- Draw pause (left hand: thumb+index pinch) ---------------------------
// A second, more deliberate way to pause besides curling the whole finger
// back: touching the left hand's thumb tip (4) to its index tip (8) pauses
// drawing immediately, for as long as the pinch is held -- same distance-
// in-video-pixel-space approach as photobooth's capture pinch, with
// hysteresis so it doesn't flicker right at the boundary. It feeds the
// exact same pause/fast-resume machinery as curling the finger (see
// DRAW_RESUME_GRACE_MS above): release the pinch quickly and drawing picks
// back up instantly; wait longer and it needs the full hold again.
const PINCH_STOP_ENTER_THRESHOLD_PX = 42;
const PINCH_STOP_EXIT_THRESHOLD_PX = 58;
// -------------------------------------------------------------------------

const Webcam = {
  stream: null,
  videoEl: null,

  async init() {
    this.videoEl = document.getElementById("webcam-preview");
    setStatus("webcam-status", "webcam: requesting...", null);

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      });
      this.videoEl.srcObject = this.stream;
      setStatus("webcam-status", "webcam: live", "ok");
      return true;
    } catch (err) {
      setStatus("webcam-status", "webcam: denied", "error");
      console.error("Webcam permission error:", err);
      return false;
    }
  },
};

// Full-screen black canvas the neon skeleton/trails render onto.
const Canvas = {
  canvas: null,
  ctx: null,
  width: 0,
  height: 0,
  dpr: 1,

  init() {
    this.canvas = document.getElementById("neon-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.resize();
    window.addEventListener("resize", () => this.resize());
  },

  resize() {
    this.dpr = window.devicePixelRatio || 1;
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.canvas.width = this.width * this.dpr;
    this.canvas.height = this.height * this.dpr;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  },

  clear() {
    this.ctx.fillStyle = "#000";
    this.ctx.fillRect(0, 0, this.width, this.height);
  },
};

const HandTracker = {
  landmarker: null,
  lastVideoTime: -1,
  _lastResult: [],

  async init() {
    try {
      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: MAX_HANDS,
        // MediaPipe's defaults are all 0.5. Nudging them down trades a
        // small amount of false-positive risk for hands being detected
        // sooner and tracked through brief motion blur/occlusion instead
        // of dropping out and flickering the skeleton off.
        minHandDetectionConfidence: 0.4,
        minHandPresenceConfidence: 0.4,
        minTrackingConfidence: 0.4,
      });
      setStatus("hand-status", "hand: ready", "ok");
      return true;
    } catch (err) {
      setStatus("hand-status", "hand: failed", "error");
      console.error("HandLandmarker init error:", err);
      return false;
    }
  },

  // Returns an array of hands (each 21 landmarks) detected in the most
  // recent new video frame, alongside their left/right handedness. Returns
  // the cached previous result if the video hasn't advanced to a new frame
  // since the last call.
  detect(videoEl, nowMs) {
    if (!this.landmarker || videoEl.readyState < 2 || !videoEl.videoWidth) return this._lastResult;
    if (videoEl.currentTime === this.lastVideoTime) return this._lastResult;
    this.lastVideoTime = videoEl.currentTime;

    const result = this.landmarker.detectForVideo(videoEl, nowMs);
    if (!result.landmarks || result.landmarks.length === 0) {
      setStatus("hand-status", "hand: no hands", null);
      this._lastResult = [];
      return this._lastResult;
    }

    setStatus("hand-status", `hand: ${result.landmarks.length} detected`, "ok");
    this._lastResult = result.landmarks.map((landmarks, i) => ({
      landmarks,
      handedness: resolveHandedness(result.handednesses[i]?.[0]?.categoryName),
    }));
    return this._lastResult;
  },
};

// MediaPipe's handedness classifier assumes a mirrored (selfie-style) input
// image — its "Left"/"Right" label is backwards unless the frame fed to it
// was pre-flipped. We feed the raw, unmirrored video frame (only the
// *display* is mirrored, via mapVideoToCanvas below), so the raw label is
// the opposite of what the user would call their own hand — swap it here,
// once, so everything downstream (rendering, gestures) already sees
// handedness the way the user would describe it themselves.
function resolveHandedness(rawLabel) {
  if (rawLabel === "Left") return "Right";
  if (rawLabel === "Right") return "Left";
  return "unknown";
}

// Distance between two {x, y} points (works for normalized landmark space
// or canvas pixel space — it's the same formula either way).
function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

// Centroid of the palm-defining landmarks in normalized video space —
// shared reference point for both the open-palm finger-state system and
// the simplified index-extended draw trigger below.
function palmCenter(landmarks) {
  let x = 0;
  let y = 0;
  for (const i of PALM_CENTER_LANDMARKS) {
    x += landmarks[i].x;
    y += landmarks[i].y;
  }
  return { x: x / PALM_CENTER_LANDMARKS.length, y: y / PALM_CENTER_LANDMARKS.length };
}

// Hysteresis state machine for one finger's extended/curled/neutral
// bucket — see the FINGER_*_ENTER/EXIT comment above for why this exists.
function fingerStateWithHysteresis(ratio, prevState) {
  if (prevState === "extended") {
    if (ratio >= FINGER_EXTENDED_EXIT) return "extended";
    return ratio <= FINGER_CURLED_ENTER ? "curled" : "neutral";
  }
  if (prevState === "curled") {
    if (ratio <= FINGER_CURLED_EXIT) return "curled";
    return ratio >= FINGER_EXTENDED_ENTER ? "extended" : "neutral";
  }
  if (ratio >= FINGER_EXTENDED_ENTER) return "extended";
  if (ratio <= FINGER_CURLED_ENTER) return "curled";
  return "neutral";
}

const GestureDetector = {
  // Returns { thumb, index, middle, ring, pinky }, each { ratio, state }
  // where state is "extended", "curled", or "neutral". Pass the previous
  // frame's result as `prevStates` to get hysteresis; omit it (or pass
  // null) to classify from a clean slate.
  fingerStates(landmarks, prevStates) {
    const palm = palmCenter(landmarks);
    const states = {};
    for (const [name, [pipIndex, tipIndex]] of Object.entries(FINGER_JOINTS)) {
      const pipDist = distance(landmarks[pipIndex], palm);
      const tipDist = distance(landmarks[tipIndex], palm);
      const ratio = tipDist / pipDist;
      const prevState = prevStates?.[name]?.state ?? "neutral";
      states[name] = { ratio, state: fingerStateWithHysteresis(ratio, prevState) };
    }
    return states;
  },

  // Returns "open_palm" or "none" from already-computed finger states
  // (see fingerStates above) — every finger just has to be not curled.
  classifyFromStates(f) {
    if ([f.thumb, f.index, f.middle, f.ring, f.pinky].every((finger) => finger.state !== "curled")) {
      return "open_palm";
    }
    return "none";
  },

  classify(landmarks) {
    return this.classifyFromStates(this.fingerStates(landmarks));
  },
};

// Ratio of the index fingertip's distance from the palm center to the
// index MCP's (landmark 5) distance from the palm center — the simplified,
// single-finger measure the left hand's draw trigger uses (see
// INDEX_DRAW_ENTER_RATIO/EXIT_RATIO above).
function indexExtendedRatio(landmarks) {
  const palm = palmCenter(landmarks);
  const mcpDist = distance(landmarks[5], palm);
  const tipDist = distance(landmarks[8], palm);
  return tipDist / mcpDist;
}

// Hysteresis for the draw trigger: once drawing has started it takes a
// bigger fold-back (below the exit ratio, not just below the enter ratio)
// to stop it.
function isIndexExtended(ratio, wasExtended) {
  return ratio >= (wasExtended ? INDEX_DRAW_EXIT_RATIO : INDEX_DRAW_ENTER_RATIO);
}

// Same distance-in-video-pixel-space approach as photobooth's capture
// pinch: thumb tip (4) and index tip (8) coming within the enter/exit
// threshold of each other, with hysteresis (see PINCH_STOP_*_THRESHOLD_PX
// above) so it doesn't flicker right at the boundary.
function isPinchingThumbIndex(landmarks, videoW, videoH, wasPinching) {
  const thumb = landmarks[4];
  const index = landmarks[8];
  const dxPx = (thumb.x - index.x) * videoW;
  const dyPx = (thumb.y - index.y) * videoH;
  const distPx = Math.hypot(dxPx, dyPx);
  return distPx <= (wasPinching ? PINCH_STOP_EXIT_THRESHOLD_PX : PINCH_STOP_ENTER_THRESHOLD_PX);
}

function formatGesture(gesture) {
  if (gesture === "open_palm") return "Open Palm (dragging)";
  return "None";
}

const FINGER_ABBR = { thumb: "th", index: "ix", middle: "md", ring: "rg", pinky: "pk" };
const STATE_ABBR = { extended: "E", curled: "C", neutral: "-" };

// Compact one-line dump of every finger's raw ratio + bucketed state, e.g.
// "th:1.40E ix:1.85E md:0.62C rg:0.58C pk:0.51C" — lets you read off real
// numbers against the finger thresholds while posing, instead of only
// seeing the final open_palm/none verdict.
function formatFingerStates(states) {
  return Object.entries(states)
    .map(([name, { ratio, state }]) => `${FINGER_ABBR[name]}:${ratio.toFixed(2)}${STATE_ABBR[state]}`)
    .join(" ");
}

// Updates the on-screen "Right: ..." / "Left: ..." debug labels. The two
// sides use different detection systems now (left draws via the simple
// index-extended ratio, right drags via the 5-finger open-palm
// classifier), so each gets its own readout format. A side with no hand
// present that frame is passed as null and shown as not detected rather
// than left stale.
function updateGestureDebugPanel(leftInfo, rightInfo) {
  const leftEl = document.getElementById("gesture-left");
  if (!leftInfo) {
    leftEl.textContent = "Left: not detected";
    leftEl.classList.remove("active");
  } else {
    const label = leftInfo.drawing
      ? "Drawing"
      : leftInfo.holdProgress > 0
      ? "Holding…"
      : leftInfo.pinching
      ? "Paused (pinch)"
      : "Idle";
    leftEl.textContent = `Left: ${label} — ix:${leftInfo.ratio.toFixed(2)}`;
    leftEl.classList.toggle("active", leftInfo.drawing);
  }

  const rightEl = document.getElementById("gesture-right");
  if (!rightInfo) {
    rightEl.textContent = "Right: not detected";
    rightEl.classList.remove("active");
  } else {
    rightEl.textContent = `Right: ${formatGesture(rightInfo.gesture)} — ${formatFingerStates(rightInfo.fingerStates)}`;
    rightEl.classList.toggle("active", rightInfo.gesture === "open_palm");
  }
}

// --- Color helpers (for deriving a near-white core tint from any glow
// color, preset or custom, so the neon-tube look stays consistent) --------
function hexToRgb(hex) {
  const clean = hex.replace("#", "");
  const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
  const num = parseInt(full, 16);
  return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
}

function rgbToHex(r, g, b) {
  return "#" + [r, g, b].map((c) => clamp(Math.round(c), 0, 255).toString(16).padStart(2, "0")).join("");
}

function lightenHex(hex, amount) {
  const { r, g, b } = hexToRgb(hex);
  const mix = (c) => c + (255 - c) * amount;
  return rgbToHex(mix(r), mix(g), mix(b));
}

// --- Trail color picker UI --------------------------------------------
const ColorPicker = {
  current: { glow: DEFAULT_TRAIL_GLOW, core: lightenHex(DEFAULT_TRAIL_GLOW, CORE_LIGHTEN_AMOUNT) },

  init() {
    const panel = document.getElementById("color-picker");
    const customInput = document.getElementById("color-custom");

    for (const { name, glow } of PRESET_TRAIL_COLORS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "color-swatch";
      btn.style.setProperty("--swatch-color", glow);
      btn.dataset.glow = glow.toLowerCase();
      btn.setAttribute("aria-label", name);
      btn.title = name;
      if (glow.toLowerCase() === DEFAULT_TRAIL_GLOW.toLowerCase()) btn.classList.add("active");
      btn.addEventListener("click", () => this.select(glow));
      panel.insertBefore(btn, customInput);
    }

    customInput.addEventListener("input", (e) => this.select(e.target.value));
  },

  select(glowHex) {
    this.current = { glow: glowHex, core: lightenHex(glowHex, CORE_LIGHTEN_AMOUNT) };
    const panel = document.getElementById("color-picker");
    const normalized = glowHex.toLowerCase();
    for (const btn of panel.querySelectorAll(".color-swatch")) {
      btn.classList.toggle("active", btn.dataset.glow === normalized);
    }
    document.getElementById("color-custom").classList.toggle("active", !panel.querySelector(`.color-swatch[data-glow="${normalized}"]`));
  },
};

// --- Drawing & drag state ---------------------------------------------
// `strokes` holds the persistent drawing: an array of stroke objects
// { points, glowColor, coreColor, phase }. `points` is an array of
// { x, y, t, width } in canvas pixel space (post object-fit-cover +
// mirror mapping), with `t` (the timestamp it was added) and `width` (its
// speed-derived brush width) used for the animated/brush-feel rendering
// below. `glowColor`/`coreColor` are captured from the color picker at
// the moment the stroke was started, so existing strokes keep their
// original color even after the picker selection changes. `currentStroke`
// is a reference to whichever stroke is actively growing while the left
// hand's index finger is extended (also present inside `strokes`) — null
// when it isn't.
const DrawingState = {
  strokes: [],
  currentStroke: null,
};

// Tracks the right palm's previous canvas position across frames while
// it's held open, so we can compute frame-to-frame movement deltas to drag
// the drawing by. Reset to null whenever the open-palm gesture isn't
// active, so the next grab doesn't jump using a stale position.
const InteractionState = {
  rightPalmPrev: null,
};

// Exponential-moving-average smoothing for the drawn fingertip position,
// so the trail doesn't visibly jitter from raw per-frame landmark noise.
// Reset to null whenever a stroke ends, so the next stroke starts exactly
// at the raw position instead of smoothing in from wherever the last
// stroke left off.
const SmoothingState = {
  leftTip: null,
};
const TIP_SMOOTHING_ALPHA = 0.45; // 0..1 — higher = snappier/less smoothing

function smoothTip(rawTip) {
  if (!SmoothingState.leftTip) {
    SmoothingState.leftTip = { x: rawTip.x, y: rawTip.y };
  } else {
    SmoothingState.leftTip.x += TIP_SMOOTHING_ALPHA * (rawTip.x - SmoothingState.leftTip.x);
    SmoothingState.leftTip.y += TIP_SMOOTHING_ALPHA * (rawTip.y - SmoothingState.leftTip.y);
  }
  // Return a copy — callers store this in the stroke's point list, and it
  // must not keep aliasing the mutable accumulator above (or every past
  // point would silently move along with it every frame).
  return { x: SmoothingState.leftTip.x, y: SmoothingState.leftTip.y };
}

// Maps a speed (canvas px per ms) to a brush width — slower movement reads
// as a thicker line, faster movement as a thinner one, like a real
// light-painting brush.
function widthForSpeed(speedPxPerMs) {
  const t = clamp((speedPxPerMs - SPEED_AT_MAX_WIDTH) / (SPEED_AT_MIN_WIDTH - SPEED_AT_MAX_WIDTH), 0, 1);
  return MAX_TRAIL_WIDTH + (MIN_TRAIL_WIDTH - MAX_TRAIL_WIDTH) * t;
}

// Tracks the right hand's finger states across frames (see
// fingerStateWithHysteresis) — reset to null whenever it's not in frame,
// so hysteresis doesn't carry over stale bias into a totally different
// pose next time a hand appears. (Only the right hand needs this now —
// the left hand's draw trigger uses its own simpler hysteresis, tracked
// in DrawTriggerState below.)
const GestureMemory = { Right: null };

// Whether the left hand's index finger was counted as "extended" last
// frame (see isIndexExtended's hysteresis above) — separate from whether
// drawing has actually been *confirmed* yet (see DRAW_HOLD_MS). leftPinching
// is the same kind of hysteresis state, but for the thumb+index pinch
// pause (see isPinchingThumbIndex) — tracked independently so the two
// gestures' own enter/exit thresholds don't interfere with each other.
// holdStartMs is when the current continuous "eligible to draw" streak
// (extended AND not pinching) began, or null if not currently eligible;
// confirmed latches true once that streak has lasted DRAW_HOLD_MS, so the
// hold only has to happen once per stroke, not be re-satisfied every frame
// while already drawing. lastDrawEndMs is when a *confirmed* stroke last
// stopped (curled finger, pinched, or hand out of frame) — used to grant
// the DRAW_RESUME_GRACE_MS fast-resume window above.
const DrawTriggerState = {
  leftExtended: false,
  leftPinching: false,
  holdStartMs: null,
  confirmed: false,
  lastDrawEndMs: null,
};

// Maps a normalized point in the *video's own frame* to a mirrored pixel
// position on the full-screen canvas, accounting for the object-fit: cover
// crop the video would undergo if it were displayed at the canvas's aspect
// ratio (which may differ from the camera's native one).
function mapVideoToCanvas(nx, ny, videoW, videoH, canvasW, canvasH) {
  const scale = Math.max(canvasW / videoW, canvasH / videoH);
  const dispW = videoW * scale;
  const dispH = videoH * scale;
  const offsetX = (canvasW - dispW) / 2;
  const offsetY = (canvasH - dispH) / 2;
  const screenX = offsetX + nx * dispW;
  const screenY = offsetY + ny * dispH;
  return { x: canvasW - screenX, y: screenY };
}

function pathHandConnections(ctx, points) {
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.moveTo(points[a].x, points[a].y);
    ctx.lineTo(points[b].x, points[b].y);
  }
}

function pathPolyline(ctx, points) {
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y);
  }
}

// Strokes `buildPath` several times with progressively wider/softer/more
// transparent settings, additively blended, to build up a colored glow.
// Shared by the hand skeleton and the drawn trail — only the color (and,
// for the trail, a brightness-pulse multiplier) differs between them.
function renderGlowLayers(ctx, buildPath, glowColor, alphaMultiplier = 1) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = glowColor;
  ctx.shadowColor = glowColor;
  ctx.globalCompositeOperation = "lighter";

  for (const layer of GLOW_LAYERS) {
    ctx.globalAlpha = layer.alpha * alphaMultiplier;
    ctx.lineWidth = layer.width;
    ctx.shadowBlur = layer.blur;
    buildPath();
    ctx.stroke();
  }

  ctx.restore();
}

// Draws one hand's skeleton as a glowing neon tube: the shared layered
// glow, then a bright core line (plus small joint dots) that reads as the
// "hot" tube itself.
function drawHandSkeleton(landmarks, videoW, videoH) {
  const ctx = Canvas.ctx;
  const points = landmarks.map((lm) => mapVideoToCanvas(lm.x, lm.y, videoW, videoH, Canvas.width, Canvas.height));
  const buildPath = () => pathHandConnections(ctx, points);

  renderGlowLayers(ctx, buildPath, NEON_GLOW_COLOR);

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.globalAlpha = 1;
  ctx.strokeStyle = NEON_CORE_COLOR;
  ctx.shadowColor = NEON_CORE_COLOR;
  ctx.shadowBlur = CORE_BLUR;
  ctx.lineWidth = CORE_WIDTH;
  buildPath();
  ctx.stroke();

  ctx.fillStyle = NEON_CORE_COLOR;
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, JOINT_RADIUS, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

// Small radial progress ring at the index fingertip while the draw-hold
// (see DRAW_HOLD_MS) is in progress but not yet confirmed — feedback that
// the pose is registering and roughly how much longer it needs to be
// held, in the currently-selected trail color so it visually previews
// what's about to start drawing.
function drawHoldProgress(canvasPoint, progress, color) {
  const ctx = Canvas.ctx;
  ctx.save();
  ctx.translate(canvasPoint.x, canvasPoint.y);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(0, 0, DRAW_HOLD_PROGRESS_RADIUS, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.arc(0, 0, DRAW_HOLD_PROGRESS_RADIUS, -Math.PI / 2, -Math.PI / 2 + clamp(progress, 0, 1) * Math.PI * 2);
  ctx.stroke();

  ctx.restore();
}

// Draws the crisp core of a trail stroke in small width-batched segments,
// so the line can visibly thicken/thin with drawing speed (see
// widthForSpeed) without needing a full stroke() call per point — only
// this cheap, small, low-blur layer varies width; the glow stays a fixed
// width for performance.
function drawStrokeCore(ctx, points, coreColor) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.globalAlpha = 1;
  ctx.strokeStyle = coreColor;
  ctx.shadowColor = coreColor;
  ctx.shadowBlur = CORE_BLUR;

  for (let i = 0; i < points.length - 1; i += CORE_WIDTH_BATCH_SIZE) {
    const end = Math.min(i + CORE_WIDTH_BATCH_SIZE, points.length - 1);
    ctx.lineWidth = points[end].width ?? CORE_WIDTH;
    ctx.beginPath();
    ctx.moveTo(points[i].x, points[i].y);
    for (let j = i + 1; j <= end; j++) ctx.lineTo(points[j].x, points[j].y);
    ctx.stroke();
  }

  ctx.restore();
}

// Draws one persistent stroke: the shared layered glow (brightness-pulsed
// over time, phase-shifted per stroke) plus the speed-varying core.
function drawStroke(stroke, nowMs) {
  const points = stroke.points;
  if (points.length < 2) return;
  const ctx = Canvas.ctx;

  const pulse = 1 - PULSE_DEPTH + PULSE_DEPTH * (0.5 + 0.5 * Math.sin((nowMs / PULSE_PERIOD_MS) * Math.PI * 2 + stroke.phase));
  renderGlowLayers(ctx, () => pathPolyline(ctx, points), stroke.glowColor, pulse);
  drawStrokeCore(ctx, points, stroke.coreColor);
}

function drawAllStrokes(nowMs) {
  for (const stroke of DrawingState.strokes) {
    drawStroke(stroke, nowMs);
  }
}

// Centroid of the palm-defining landmarks, in already-canvas-mapped points
// (see mapVideoToCanvas) rather than normalized video space — used to
// measure the palm's on-screen movement delta for dragging.
function canvasPalmCenter(points) {
  let x = 0;
  let y = 0;
  for (const i of PALM_CENTER_LANDMARKS) {
    x += points[i].x;
    y += points[i].y;
  }
  return { x: x / PALM_CENTER_LANDMARKS.length, y: y / PALM_CENTER_LANDMARKS.length };
}

function translateAllStrokes(dx, dy) {
  for (const stroke of DrawingState.strokes) {
    for (const p of stroke.points) {
      p.x += dx;
      p.y += dy;
    }
  }
}

function endCurrentStroke() {
  DrawingState.currentStroke = null;
  SmoothingState.leftTip = null;
}

// While the right hand is an open palm, translates every existing stroke
// by the palm's frame-to-frame movement delta, dragging the whole
// drawing. Resets the tracked previous position whenever the gesture
// isn't active (or no right hand is detected) so the next grab starts
// clean instead of jumping. Returns { gesture, fingerStates } (or null if
// no right hand was detected) for the debug panel.
function processRightHand(hand, videoW, videoH) {
  if (!hand) {
    InteractionState.rightPalmPrev = null;
    GestureMemory.Right = null;
    return null;
  }

  const fingerStates = GestureDetector.fingerStates(hand.landmarks, GestureMemory.Right);
  GestureMemory.Right = fingerStates;
  const gesture = GestureDetector.classifyFromStates(fingerStates);

  if (gesture === "open_palm") {
    const points = hand.landmarks.map((lm) => mapVideoToCanvas(lm.x, lm.y, videoW, videoH, Canvas.width, Canvas.height));
    const palm = canvasPalmCenter(points);
    if (InteractionState.rightPalmPrev) {
      translateAllStrokes(palm.x - InteractionState.rightPalmPrev.x, palm.y - InteractionState.rightPalmPrev.y);
    }
    InteractionState.rightPalmPrev = palm;
  } else {
    InteractionState.rightPalmPrev = null;
  }
  return { gesture, fingerStates };
}

// Whenever the left hand's index finger counts as "extended" (see
// isIndexExtended/INDEX_DRAW_*_RATIO above — independent of what the
// other three fingers are doing) AND the thumb and index tip are NOT
// pinched together (see isPinchingThumbIndex) AND that combined pose has
// either been held continuously for DRAW_HOLD_MS, or picked back up
// within DRAW_RESUME_GRACE_MS of a stroke that just paused, appends the
// index fingertip's current (smoothed) canvas position to the active
// stroke, starting a new one (with the currently-selected color) if
// needed. Extending the finger alone doesn't draw yet on a fresh start --
// the hold has to complete first, so a brief accidental straightening
// during normal hand motion can't leave a stray mark; but pausing
// mid-drawing (curl the finger back, pinch thumb+index, or reposition)
// and resuming quickly skips that hold, so a deliberate "lift the pen"
// gesture stays snappy. Otherwise — or if no left hand is detected — ends
// the current stroke, so the next confirmed hold starts a fresh one.
// Returns { drawing, ratio, holdProgress, tipCanvasPoint, pinching } (or
// null if no left hand was detected) for the debug panel and the
// hold-progress ring; tipCanvasPoint is only populated while holding (not
// yet drawing), for that ring to anchor on.
function processLeftHand(hand, videoW, videoH, nowMs) {
  if (!hand) {
    // A confirmed stroke ending here (hand left frame) still starts the
    // fast-resume grace window, same as curling the finger back below.
    if (DrawTriggerState.confirmed) DrawTriggerState.lastDrawEndMs = nowMs;
    endCurrentStroke();
    DrawTriggerState.leftExtended = false;
    DrawTriggerState.leftPinching = false;
    DrawTriggerState.holdStartMs = null;
    DrawTriggerState.confirmed = false;
    return null;
  }

  const ratio = indexExtendedRatio(hand.landmarks);
  const rawExtended = isIndexExtended(ratio, DrawTriggerState.leftExtended);
  DrawTriggerState.leftExtended = rawExtended;

  const pinching = isPinchingThumbIndex(hand.landmarks, videoW, videoH, DrawTriggerState.leftPinching);
  DrawTriggerState.leftPinching = pinching;

  // Pinching the thumb and index together is a second, more deliberate way
  // to pause -- it overrides the extension ratio entirely, so even a
  // fully-extended-looking finger stops drawing the instant it pinches.
  const extended = rawExtended && !pinching;

  let drawing = false;
  let holdProgress = 0;
  let tipCanvasPoint = null;

  if (extended) {
    if (DrawTriggerState.holdStartMs === null) {
      DrawTriggerState.holdStartMs = nowMs;
      // Re-extending shortly after a confirmed stroke paused -- this
      // reads as "lift the pen, reposition, put it back down", not a
      // fresh deliberate start, so skip the hold and resume immediately.
      const sincePause = DrawTriggerState.lastDrawEndMs === null ? Infinity : nowMs - DrawTriggerState.lastDrawEndMs;
      if (sincePause <= DRAW_RESUME_GRACE_MS) DrawTriggerState.confirmed = true;
    }
    if (DrawTriggerState.confirmed) {
      drawing = true;
    } else {
      const heldMs = nowMs - DrawTriggerState.holdStartMs;
      if (heldMs >= DRAW_HOLD_MS) {
        DrawTriggerState.confirmed = true;
        drawing = true;
      } else {
        holdProgress = heldMs / DRAW_HOLD_MS;
        tipCanvasPoint = mapVideoToCanvas(hand.landmarks[8].x, hand.landmarks[8].y, videoW, videoH, Canvas.width, Canvas.height);
      }
    }
  } else {
    // Any break -- finger folding back, a thumb+index pinch, or the hand
    // leaving frame -- ends a confirmed stroke and starts the fast-resume
    // grace window (see DRAW_RESUME_GRACE_MS); it has to be one continuous
    // extension (and no pinch) to stay in the SAME confirmed stroke, but a
    // quick pause-and-resume still skips the hold on the way back in.
    if (DrawTriggerState.confirmed) DrawTriggerState.lastDrawEndMs = nowMs;
    DrawTriggerState.holdStartMs = null;
    DrawTriggerState.confirmed = false;
  }

  if (drawing) {
    const rawTip = mapVideoToCanvas(hand.landmarks[8].x, hand.landmarks[8].y, videoW, videoH, Canvas.width, Canvas.height);
    const tip = smoothTip(rawTip);

    if (!DrawingState.currentStroke) {
      DrawingState.currentStroke = {
        points: [],
        glowColor: ColorPicker.current.glow,
        coreColor: ColorPicker.current.core,
        phase: Math.random() * Math.PI * 2,
      };
      DrawingState.strokes.push(DrawingState.currentStroke);
    }

    const points = DrawingState.currentStroke.points;
    const prevPoint = points[points.length - 1];
    let width = MAX_TRAIL_WIDTH;
    if (prevPoint) {
      const dt = Math.max(nowMs - prevPoint.t, 1);
      const speed = distance(tip, prevPoint) / dt;
      width = widthForSpeed(speed);
    }
    points.push({ x: tip.x, y: tip.y, t: nowMs, width });
  } else {
    endCurrentStroke();
  }
  return { drawing, ratio, holdProgress, tipCanvasPoint, pinching };
}

// Logs to the console only when a hand's state changes (drawing on/off
// for the left hand, gesture verdict for the right hand), so opening the
// console and trying the gestures shows a clean trail confirming what's
// actually being triggered — without spamming a line every frame.
const DebugLogState = { left: undefined, right: undefined };
function logIfChanged(side, stateKey, label, extra) {
  if (label === DebugLogState[stateKey]) return;
  DebugLogState[stateKey] = label;
  console.log(`[neonpoint] ${side} hand -> ${label}`, extra ?? "");
}

function setStatus(elementId, label, state) {
  const el = document.getElementById(elementId);
  el.textContent = label;
  el.classList.remove("ok", "error");
  if (state) el.classList.add(state);
}

function mainLoop(nowMs) {
  Canvas.clear();

  const video = Webcam.videoEl;
  const hands = video && video.readyState >= 2 && video.videoWidth ? HandTracker.detect(video, nowMs) : [];
  const videoW = video?.videoWidth || 0;
  const videoH = video?.videoHeight || 0;

  // Left hand draws, right hand drags (see the module-level comment in
  // resolveHandedness for why this handedness label already matches what
  // the user would call "my left hand" / "my right hand" while looking at
  // the mirrored display — no extra swap needed here).
  const rightHand = hands.find((h) => h.handedness === "Right") || null;
  const leftHand = hands.find((h) => h.handedness === "Left") || null;

  // Update the persistent drawing (new/continued trail points, or a drag
  // translation) before rendering, so the trail's newest point and this
  // frame's drag both show up in the same frame they're computed.
  const leftInfo = processLeftHand(leftHand, videoW, videoH, nowMs);
  const rightInfo = processRightHand(rightHand, videoW, videoH);
  const leftLabel = !leftInfo
    ? "no hand detected"
    : leftInfo.drawing
    ? "drawing"
    : leftInfo.holdProgress > 0
    ? "holding"
    : leftInfo.pinching
    ? "paused (pinch)"
    : "idle";
  logIfChanged("Left", "left", leftLabel, leftInfo ? `ix:${leftInfo.ratio.toFixed(2)}` : "");
  logIfChanged("Right", "right", rightInfo ? rightInfo.gesture : "no hand detected", rightInfo ? formatFingerStates(rightInfo.fingerStates) : "");

  // Drawn strokes render first, the live skeleton on top, so the hand
  // itself is always visible above the drawing it's making.
  drawAllStrokes(nowMs);
  for (const hand of hands) {
    drawHandSkeleton(hand.landmarks, videoW, videoH);
  }

  // On top of everything -- the hold-confirm ring, while the index finger
  // is extended but hasn't been held long enough yet to actually draw.
  if (leftInfo && leftInfo.tipCanvasPoint) {
    drawHoldProgress(leftInfo.tipCanvasPoint, leftInfo.holdProgress, ColorPicker.current.glow);
  }

  updateGestureDebugPanel(leftInfo, rightInfo);

  requestAnimationFrame(mainLoop);
}

// Clears the persistent drawing immediately — used by both the "C" key
// and the on-screen Clear button. The live hand skeleton is unaffected
// since it's rendered independently in mainLoop, not from DrawingState.
function clearDrawing() {
  DrawingState.strokes = [];
  DrawingState.currentStroke = null;
}

function setupKeyboardControls() {
  window.addEventListener("keydown", (e) => {
    if (e.key === "c" || e.key === "C") clearDrawing();
  });
}

function setupClearButton() {
  document.getElementById("clear-button").addEventListener("click", clearDrawing);
}

async function init() {
  Canvas.init();
  setupKeyboardControls();
  setupClearButton();
  ColorPicker.init();
  await Promise.all([Webcam.init(), HandTracker.init()]);
  requestAnimationFrame(mainLoop);
}

init();
