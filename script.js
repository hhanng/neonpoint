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

// --- Gesture detection -----------------------------------------------------
// A finger's "openness" is how much farther its tip sits from the palm
// center compared to its own middle (PIP) joint: extended fingers keep
// growing that distance all the way to the tip, curled ones fold the tip
// back in toward the palm past the PIP.
//
// Each bucket has separate enter/exit ratios, creating hysteresis: once a
// finger has settled into "extended" it takes a bigger backward swing
// (below the EXIT ratio, not just below the ENTER ratio) to leave it, and
// likewise for "curled". Without this, a ratio hovering right at a single
// boundary flickers the gesture in and out every other frame. The base
// thresholds are also deliberately a bit looser than a tight fist/full
// extension, so the gesture triggers reliably across different hand sizes
// and distances from the camera rather than requiring an exaggerated pose.
const FINGER_EXTENDED_ENTER = 1.15;
const FINGER_EXTENDED_EXIT = 1.05;
const FINGER_CURLED_ENTER = 0.9;
const FINGER_CURLED_EXIT = 1.0;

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
  _palmCenter(landmarks) {
    let x = 0;
    let y = 0;
    for (const i of PALM_CENTER_LANDMARKS) {
      x += landmarks[i].x;
      y += landmarks[i].y;
    }
    return { x: x / PALM_CENTER_LANDMARKS.length, y: y / PALM_CENTER_LANDMARKS.length };
  },

  // Returns { thumb, index, middle, ring, pinky }, each { ratio, state }
  // where state is "extended", "curled", or "neutral". Pass the previous
  // frame's result as `prevStates` to get hysteresis; omit it (or pass
  // null) to classify from a clean slate.
  fingerStates(landmarks, prevStates) {
    const palm = this._palmCenter(landmarks);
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

  // Returns "pointing", "open_palm", or "none" from already-computed
  // finger states (see fingerStates above).
  //
  // Pointing only requires index extended and middle/ring/pinky *not*
  // extended (curled OR neutral both count) rather than demanding a tight
  // fist-like curl on all three — real "point" poses rarely curl every
  // other finger all the way in, so requiring that made the gesture
  // unreliable. Open palm is the mirror image: every finger just has to
  // be not curled.
  classifyFromStates(f) {
    if (
      f.index.state === "extended" &&
      f.middle.state !== "extended" &&
      f.ring.state !== "extended" &&
      f.pinky.state !== "extended"
    ) {
      return "pointing";
    }
    if ([f.thumb, f.index, f.middle, f.ring, f.pinky].every((finger) => finger.state !== "curled")) {
      return "open_palm";
    }
    return "none";
  },

  classify(landmarks) {
    return this.classifyFromStates(this.fingerStates(landmarks));
  },
};

function formatGesture(gesture) {
  if (gesture === "pointing") return "Pointing";
  if (gesture === "open_palm") return "Open Palm";
  return "None";
}

const FINGER_ABBR = { thumb: "th", index: "ix", middle: "md", ring: "rg", pinky: "pk" };
const STATE_ABBR = { extended: "E", curled: "C", neutral: "-" };

// Compact one-line dump of every finger's raw ratio + bucketed state, e.g.
// "th:1.40E ix:1.85E md:0.62C rg:0.58C pk:0.51C" — lets you read off real
// numbers against the finger thresholds while posing, instead of only
// seeing the final pointing/open_palm/none verdict.
function formatFingerStates(states) {
  return Object.entries(states)
    .map(([name, { ratio, state }]) => `${FINGER_ABBR[name]}:${ratio.toFixed(2)}${STATE_ABBR[state]}`)
    .join(" ");
}

// Updates the on-screen "Right: ..." / "Left: ..." debug labels from the
// { gesture, fingerStates } computed this frame by
// processRightHand/processLeftHand — a side with no hand present that
// frame is passed as null and shown as not detected rather than left
// stale.
function updateGestureDebugPanel(sideInfo) {
  for (const side of ["Right", "Left"]) {
    const el = document.getElementById(`gesture-${side.toLowerCase()}`);
    const info = sideInfo[side];
    if (!info) {
      el.textContent = `${side}: not detected`;
      el.classList.remove("active");
      continue;
    }
    el.textContent = `${side}: ${formatGesture(info.gesture)} — ${formatFingerStates(info.fingerStates)}`;
    el.classList.toggle("active", info.gesture === "pointing" || info.gesture === "open_palm");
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
// is a reference to whichever stroke is actively growing while the right
// hand is pointing (also present inside `strokes`) — null when the right
// hand isn't currently pointing.
const DrawingState = {
  strokes: [],
  currentStroke: null,
};

// Tracks the left palm's previous canvas position across frames while it's
// held open, so we can compute frame-to-frame movement deltas to drag the
// drawing by. Reset to null whenever the open-palm gesture isn't active,
// so the next grab doesn't jump using a stale position.
const InteractionState = {
  leftPalmPrev: null,
};

// Exponential-moving-average smoothing for the drawn fingertip position,
// so the trail doesn't visibly jitter from raw per-frame landmark noise.
// Reset to null whenever a stroke ends, so the next stroke starts exactly
// at the raw position instead of smoothing in from wherever the last
// stroke left off.
const SmoothingState = {
  rightTip: null,
};
const TIP_SMOOTHING_ALPHA = 0.45; // 0..1 — higher = snappier/less smoothing

function smoothTip(rawTip) {
  if (!SmoothingState.rightTip) {
    SmoothingState.rightTip = { x: rawTip.x, y: rawTip.y };
  } else {
    SmoothingState.rightTip.x += TIP_SMOOTHING_ALPHA * (rawTip.x - SmoothingState.rightTip.x);
    SmoothingState.rightTip.y += TIP_SMOOTHING_ALPHA * (rawTip.y - SmoothingState.rightTip.y);
  }
  // Return a copy — callers store this in the stroke's point list, and it
  // must not keep aliasing the mutable accumulator above (or every past
  // point would silently move along with it every frame).
  return { x: SmoothingState.rightTip.x, y: SmoothingState.rightTip.y };
}

// Maps a speed (canvas px per ms) to a brush width — slower movement reads
// as a thicker line, faster movement as a thinner one, like a real
// light-painting brush.
function widthForSpeed(speedPxPerMs) {
  const t = clamp((speedPxPerMs - SPEED_AT_MAX_WIDTH) / (SPEED_AT_MIN_WIDTH - SPEED_AT_MAX_WIDTH), 0, 1);
  return MAX_TRAIL_WIDTH + (MIN_TRAIL_WIDTH - MAX_TRAIL_WIDTH) * t;
}

// Tracks each hand's finger states across frames (see fingerStateWithHysteresis)
// — reset to null whenever that side has no hand, so hysteresis doesn't
// carry over stale bias into a totally different pose next time a hand
// appears.
const GestureMemory = { Right: null, Left: null };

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
  SmoothingState.rightTip = null;
}

// While the right hand is pointing, appends the index fingertip's current
// (smoothed) canvas position to the active stroke (starting a new one,
// with the currently-selected color, if needed). Any other gesture — or
// no right hand at all — ends the current stroke, so the next pointing
// gesture starts a fresh one. Returns { gesture, fingerStates } (or null
// if no right hand was detected) for the debug panel.
function processRightHand(hand, videoW, videoH, nowMs) {
  if (!hand) {
    endCurrentStroke();
    GestureMemory.Right = null;
    return null;
  }

  const fingerStates = GestureDetector.fingerStates(hand.landmarks, GestureMemory.Right);
  GestureMemory.Right = fingerStates;
  const gesture = GestureDetector.classifyFromStates(fingerStates);

  if (gesture === "pointing") {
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
  return { gesture, fingerStates };
}

// While the left hand is an open palm, translates every existing stroke by
// the palm's frame-to-frame movement delta, dragging the whole drawing.
// Resets the tracked previous position whenever the gesture isn't active
// (or no left hand is detected) so the next grab starts clean instead of
// jumping. Returns { gesture, fingerStates } (or null if no left hand).
function processLeftHand(hand, videoW, videoH) {
  if (!hand) {
    InteractionState.leftPalmPrev = null;
    GestureMemory.Left = null;
    return null;
  }

  const fingerStates = GestureDetector.fingerStates(hand.landmarks, GestureMemory.Left);
  GestureMemory.Left = fingerStates;
  const gesture = GestureDetector.classifyFromStates(fingerStates);

  if (gesture === "open_palm") {
    const points = hand.landmarks.map((lm) => mapVideoToCanvas(lm.x, lm.y, videoW, videoH, Canvas.width, Canvas.height));
    const palm = canvasPalmCenter(points);
    if (InteractionState.leftPalmPrev) {
      translateAllStrokes(palm.x - InteractionState.leftPalmPrev.x, palm.y - InteractionState.leftPalmPrev.y);
    }
    InteractionState.leftPalmPrev = palm;
  } else {
    InteractionState.leftPalmPrev = null;
  }
  return { gesture, fingerStates };
}

// Logs to the console only when a hand's classified gesture changes, so
// opening the console and pointing/opening your hand shows a clean trail
// confirming (or disproving) that "pointing" is ever actually reached —
// without spamming a line every animation frame.
const DebugLogState = { lastRightGesture: undefined, lastLeftGesture: undefined };
function logGestureChange(side, info, stateKey) {
  const gesture = info ? info.gesture : null;
  if (gesture === DebugLogState[stateKey]) return;
  DebugLogState[stateKey] = gesture;
  console.log(
    `[neonpoint] ${side} hand gesture -> ${gesture ?? "no hand detected"}`,
    info ? formatFingerStates(info.fingerStates) : ""
  );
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

  const rightHand = hands.find((h) => h.handedness === "Right") || null;
  const leftHand = hands.find((h) => h.handedness === "Left") || null;

  // Update the persistent drawing (new/continued trail points, or a drag
  // translation) before rendering, so the trail's newest point and this
  // frame's drag both show up in the same frame they're computed.
  const rightInfo = processRightHand(rightHand, videoW, videoH, nowMs);
  const leftInfo = processLeftHand(leftHand, videoW, videoH);
  logGestureChange("Right", rightInfo, "lastRightGesture");
  logGestureChange("Left", leftInfo, "lastLeftGesture");

  // Drawn strokes render first, the live skeleton on top, so the hand
  // itself is always visible above the drawing it's making.
  drawAllStrokes(nowMs);
  for (const hand of hands) {
    drawHandSkeleton(hand.landmarks, videoW, videoH);
  }

  updateGestureDebugPanel({ Right: rightInfo, Left: leftInfo });

  requestAnimationFrame(mainLoop);
}

function setupKeyboardControls() {
  window.addEventListener("keydown", (e) => {
    if (e.key === "c" || e.key === "C") {
      DrawingState.strokes = [];
      DrawingState.currentStroke = null;
    }
  });
}

async function init() {
  Canvas.init();
  setupKeyboardControls();
  ColorPicker.init();
  await Promise.all([Webcam.init(), HandTracker.init()]);
  requestAnimationFrame(mainLoop);
}

init();
