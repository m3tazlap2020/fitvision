export const SETTINGS = {
  colors: {
    idle: "rgba(255, 255, 255, 0.55)", // white  = no person / not training
    good: "rgba(34, 197, 94, 0.65)",   // green  = exercising correctly
    bad:  "rgba(239, 68, 68, 0.70)",   // red    = form error (wired in Step 5)
  },
  pose: {
    // Keep this version in sync with package.json's @mediapipe/tasks-vision version:
    wasmUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
    modelUrl:
      "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    minVisibility: 0.5,
  },
  motion: {
    // Motion = torso-lengths per second, measured over a ~0.5 s window.
    startThreshold: 0.3,  // idle → active
    keepThreshold: 0.15,  // stays active above this (hysteresis, no mid-rep flicker)
    idleDelayMs: 2500,    // quiet this long → back to white
  },
} as const;