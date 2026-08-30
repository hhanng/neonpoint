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

// --- Neon skeleton look ----------------------------------------------------
// Built from three stacked strokes per hand (wide/soft -> narrow/bright)
// blended additively, plus a bright core so overlaps don't blow out to a
// flat white blob — like a neon tube: colored glow around a hot filament.
const NEON_GLOW_COLOR = "#ff1258"; // saturated red/magenta glow
const NEON_CORE_COLOR = "#fff2f6"; // near-white core "filament"
const NEON_OUTER_WIDTH = 16;
const NEON_OUTER_BLUR = 30;
const NEON_OUTER_ALPHA = 0.3;
const NEON_MID_WIDTH = 7;
const NEON_MID_BLUR = 14;
const NEON_MID_ALPHA = 0.55;
const NEON_CORE_WIDTH = 2.4;
const NEON_CORE_BLUR = 6;
const NEON_JOINT_RADIUS = 2.6;
// -------------------------------------------------------------------------

// --- Neon trail look ---------------------------------------------------
// The drawn trail reuses the skeleton's stacked-stroke glow technique (see
// drawStroke below) but in a distinct cyan, so the persistent drawing
// reads as clearly separate from the live red/pink hand skeleton on top
// of it.
const TRAIL_GLOW_COLOR = "#00e0ff";
const TRAIL_CORE_COLOR = "#eafeff";
// -------------------------------------------------------------------------

// --- Gesture detection -----------------------------------------------------
// A finger's "openness" is how much farther its tip sits from the palm
// center compared to its own middle (PIP) joint: extended fingers keep
// growing that distance all the way to the tip, curled ones fold the tip
// back in toward the palm past the PIP. Separate extended/curled
// thresholds (rather than one midpoint) leave a dead zone for
// half-curled fingers, so ambiguous poses don't flicker between gestures.
const FINGER_EXTENDED_RATIO = 1.2;
const FINGER_CURLED_RATIO = 0.85;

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

// Full-screen black canvas the neon skeleton/trails will render onto in
// later steps. For now it's just sized correctly and cleared each frame.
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

// Distance between two {x, y} points in normalized landmark space.
function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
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
  // where state is "extended", "curled", or "neutral" (ambiguous, between
  // the two thresholds). The raw ratio is kept (not just the bucketed
  // state) so the debug panel can show real numbers for threshold tuning.
  fingerStates(landmarks) {
    const palm = this._palmCenter(landmarks);
    const states = {};
    for (const [name, [pipIndex, tipIndex]] of Object.entries(FINGER_JOINTS)) {
      const pipDist = distance(landmarks[pipIndex], palm);
      const tipDist = distance(landmarks[tipIndex], palm);
      const ratio = tipDist / pipDist;
      let state = "neutral";
      if (ratio >= FINGER_EXTENDED_RATIO) state = "extended";
      else if (ratio <= FINGER_CURLED_RATIO) state = "curled";
      states[name] = { ratio, state };
    }
    return states;
  },

  // Returns "pointing" (index extended, middle/ring/pinky curled — thumb
  // ignored), "open_palm" (all five fingers extended), or "none", from
  // already-computed finger states (see fingerStates above).
  classifyFromStates(f) {
    if (
      f.index.state === "extended" &&
      f.middle.state === "curled" &&
      f.ring.state === "curled" &&
      f.pinky.state === "curled"
    ) {
      return "pointing";
    }
    if (
      f.thumb.state === "extended" &&
      f.index.state === "extended" &&
      f.middle.state === "extended" &&
      f.ring.state === "extended" &&
      f.pinky.state === "extended"
    ) {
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
// numbers against FINGER_EXTENDED_RATIO/FINGER_CURLED_RATIO while posing,
// instead of only seeing the final pointing/open_palm/none verdict.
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

// --- Drawing & drag state ---------------------------------------------
// `strokes` holds the persistent drawing: an array of strokes, each an
// array of {x, y} points in canvas pixel space (post object-fit-cover +
// mirror mapping). `currentStroke` is a reference to whichever stroke is
// actively growing while the right hand is pointing (also present inside
// `strokes`) — null when the right hand isn't currently pointing.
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

function strokeHandConnections(ctx, points) {
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.moveTo(points[a].x, points[a].y);
    ctx.lineTo(points[b].x, points[b].y);
  }
  ctx.stroke();
}

// Draws one hand's skeleton as a glowing neon tube: two wide, soft,
// additively-blended passes build up the colored glow, then a bright core
// line (plus small joint dots) reads as the "hot" tube itself.
function drawHandSkeleton(landmarks, videoW, videoH) {
  const ctx = Canvas.ctx;
  const points = landmarks.map((lm) => mapVideoToCanvas(lm.x, lm.y, videoW, videoH, Canvas.width, Canvas.height));

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = NEON_GLOW_COLOR;
  ctx.shadowColor = NEON_GLOW_COLOR;
  ctx.globalCompositeOperation = "lighter";

  ctx.globalAlpha = NEON_OUTER_ALPHA;
  ctx.lineWidth = NEON_OUTER_WIDTH;
  ctx.shadowBlur = NEON_OUTER_BLUR;
  strokeHandConnections(ctx, points);

  ctx.globalAlpha = NEON_MID_ALPHA;
  ctx.lineWidth = NEON_MID_WIDTH;
  ctx.shadowBlur = NEON_MID_BLUR;
  strokeHandConnections(ctx, points);

  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.strokeStyle = NEON_CORE_COLOR;
  ctx.lineWidth = NEON_CORE_WIDTH;
  ctx.shadowBlur = NEON_CORE_BLUR;
  strokeHandConnections(ctx, points);

  ctx.fillStyle = NEON_CORE_COLOR;
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, NEON_JOINT_RADIUS, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function pathPolyline(ctx, points) {
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y);
  }
}

// Draws one persistent stroke using the same stacked-glow technique as
// drawHandSkeleton, in the distinct cyan trail color.
function drawStroke(points) {
  if (points.length < 2) return;
  const ctx = Canvas.ctx;

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = TRAIL_GLOW_COLOR;
  ctx.shadowColor = TRAIL_GLOW_COLOR;
  ctx.globalCompositeOperation = "lighter";

  ctx.globalAlpha = NEON_OUTER_ALPHA;
  ctx.lineWidth = NEON_OUTER_WIDTH;
  ctx.shadowBlur = NEON_OUTER_BLUR;
  pathPolyline(ctx, points);
  ctx.stroke();

  ctx.globalAlpha = NEON_MID_ALPHA;
  ctx.lineWidth = NEON_MID_WIDTH;
  ctx.shadowBlur = NEON_MID_BLUR;
  pathPolyline(ctx, points);
  ctx.stroke();

  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.strokeStyle = TRAIL_CORE_COLOR;
  ctx.lineWidth = NEON_CORE_WIDTH;
  ctx.shadowBlur = NEON_CORE_BLUR;
  pathPolyline(ctx, points);
  ctx.stroke();

  ctx.restore();
}

function drawAllStrokes() {
  for (const stroke of DrawingState.strokes) {
    drawStroke(stroke);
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
    for (const p of stroke) {
      p.x += dx;
      p.y += dy;
    }
  }
}

function endCurrentStroke() {
  DrawingState.currentStroke = null;
}

// While the right hand is pointing, appends the index fingertip's current
// canvas position to the active stroke (starting a new one if needed).
// Any other gesture — or no right hand at all — ends the current stroke,
// so the next pointing gesture starts a fresh one. Returns
// { gesture, fingerStates } (or null if no right hand was detected) for
// the debug panel.
function processRightHand(hand, videoW, videoH) {
  if (!hand) {
    endCurrentStroke();
    return null;
  }

  const fingerStates = GestureDetector.fingerStates(hand.landmarks);
  const gesture = GestureDetector.classifyFromStates(fingerStates);
  if (gesture === "pointing") {
    const tip = mapVideoToCanvas(hand.landmarks[8].x, hand.landmarks[8].y, videoW, videoH, Canvas.width, Canvas.height);
    if (!DrawingState.currentStroke) {
      DrawingState.currentStroke = [];
      DrawingState.strokes.push(DrawingState.currentStroke);
    }
    DrawingState.currentStroke.push(tip);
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
    return null;
  }

  const fingerStates = GestureDetector.fingerStates(hand.landmarks);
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
  const rightInfo = processRightHand(rightHand, videoW, videoH);
  const leftInfo = processLeftHand(leftHand, videoW, videoH);
  logGestureChange("Right", rightInfo, "lastRightGesture");
  logGestureChange("Left", leftInfo, "lastLeftGesture");

  // Drawn strokes render first, the live skeleton on top, so the hand
  // itself is always visible above the drawing it's making.
  drawAllStrokes();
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
  await Promise.all([Webcam.init(), HandTracker.init()]);
  requestAnimationFrame(mainLoop);
}

init();
