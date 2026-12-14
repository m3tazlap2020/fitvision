import type { NormalizedLandmark } from "@mediapipe/tasks-vision";

export const LM = {
  L_SHOULDER: 11, R_SHOULDER: 12,
  L_ELBOW: 13,    R_ELBOW: 14,
  L_WRIST: 15,    R_WRIST: 16,
  L_HIP: 23,      R_HIP: 24,
  L_KNEE: 25,     R_KNEE: 26,
  L_ANKLE: 27,    R_ANKLE: 28,
} as const;

const TRACKED = Object.values(LM);
const vis = (p: NormalizedLandmark) => p.visibility ?? 0;

/** Angle at joint B formed by A-B-C, in degrees. Null if any joint is not confidently visible. */
export function angleDeg(
  a: NormalizedLandmark, b: NormalizedLandmark, c: NormalizedLandmark, minVis: number
): number | null {
  if (vis(a) < minVis || vis(b) < minVis || vis(c) < minVis) return null;
  const abx = a.x - b.x, aby = a.y - b.y;
  const cbx = c.x - b.x, cby = c.y - b.y;
  const mag = Math.hypot(abx, aby) * Math.hypot(cbx, cby);
  if (mag < 1e-6) return null;
  const cos = (abx * cbx + aby * cby) / mag;
  return (Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI;
}

export function jointAngles(lm: NormalizedLandmark[], minVis = 0.5): Record<string, number | null> {
  return {
    leftElbow:     angleDeg(lm[LM.L_SHOULDER], lm[LM.L_ELBOW],  lm[LM.L_WRIST],  minVis),
    rightElbow:    angleDeg(lm[LM.R_SHOULDER], lm[LM.R_ELBOW],  lm[LM.R_WRIST],  minVis),
    leftShoulder:  angleDeg(lm[LM.L_ELBOW],    lm[LM.L_SHOULDER], lm[LM.L_HIP],  minVis),
    rightShoulder: angleDeg(lm[LM.R_ELBOW],    lm[LM.R_SHOULDER], lm[LM.R_HIP],  minVis),
    leftHip:       angleDeg(lm[LM.L_SHOULDER], lm[LM.L_HIP],    lm[LM.L_KNEE],   minVis),
    rightHip:      angleDeg(lm[LM.R_SHOULDER], lm[LM.R_HIP],    lm[LM.R_KNEE],   minVis),
    leftKnee:      angleDeg(lm[LM.L_HIP],      lm[LM.L_KNEE],   lm[LM.L_ANKLE],  minVis),
    rightKnee:     angleDeg(lm[LM.R_HIP],      lm[LM.R_KNEE],   lm[LM.R_ANKLE],  minVis),
  };
}

/** Torso length used to make motion independent of distance from camera / body size. */
function torsoScale(lm: NormalizedLandmark[]): number {
  const sx = (lm[LM.L_SHOULDER].x + lm[LM.R_SHOULDER].x) / 2;
  const sy = (lm[LM.L_SHOULDER].y + lm[LM.R_SHOULDER].y) / 2;
  const hx = (lm[LM.L_HIP].x + lm[LM.R_HIP].x) / 2;
  const hy = (lm[LM.L_HIP].y + lm[LM.R_HIP].y) / 2;
  return Math.max(0.05, Math.hypot(sx - hx, sy - hy));
}

/** Motion velocity in torso-lengths per second, using the 4 most-moving tracked
 *  joints so localized movement isn't diluted by still joints. Call with a
 *  ~250–500 ms gap between prev and curr for jitter robustness. */
export function motionScore(prev: NormalizedLandmark[], curr: NormalizedLandmark[], dtMs: number): number {
  if (dtMs <= 0) return 0;
  const scale = torsoScale(curr);
  const speeds: number[] = [];
  for (const i of TRACKED) {
    if (vis(curr[i]) < 0.5 || vis(prev[i]) < 0.5) continue;
    speeds.push(Math.hypot(curr[i].x - prev[i].x, curr[i].y - prev[i].y));
  }
  if (!speeds.length) return 0;
  speeds.sort((a, b) => b - a);
  const top = speeds.slice(0, 4);
  const meanTop = top.reduce((s, v) => s + v, 0) / top.length;
  return meanTop / scale / (dtMs / 1000);
}


export function visibilityCheck(lm: NormalizedLandmark[], minVis: number): { ok: boolean; message: string } {
  const required = [
    LM.L_SHOULDER, LM.R_SHOULDER, LM.L_HIP, LM.R_HIP,
    LM.L_KNEE, LM.R_KNEE, LM.L_ANKLE, LM.R_ANKLE,
  ];
  if (required.some((i) => vis(lm[i]) < minVis))
    return { ok: false, message: "Step back so your whole body (including feet) is visible." };
  if (required.some((i) => lm[i].x < 0.02 || lm[i].x > 0.98 || lm[i].y < 0.02 || lm[i].y > 0.98))
    return { ok: false, message: "Move to the center of the frame." };
  return { ok: true, message: "" };
}