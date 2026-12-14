import { useEffect, useRef, useState } from "react";
import { DrawingUtils, FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { SETTINGS } from "./config";
import { jointAngles, motionScore, visibilityCheck } from "./pose";

type Border = "idle" | "active" | "bad";

interface Metrics {
  fps: number;
  person: boolean;
  guidance: string;
  border: Border;
  motion: number;
  angles: Record<string, number | null>;
}

const EMPTY: Metrics = {
  fps: 0, person: false, guidance: "Camera is off.", border: "idle", motion: 0, angles: {},
};
const fmt = (v?: number | null) => (v == null ? "—" : `${v.toFixed(0)}°`);

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const lastFrameTsRef = useRef(0);
  const historyRef = useRef<{ t: number; lm: NormalizedLandmark[] }[]>([]);
  const motionEmaRef = useRef(0);
  const lastActiveTsRef = useRef(0);
  const metricsRef = useRef<Metrics>({ ...EMPTY });

  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ui, setUi] = useState<Metrics>(EMPTY);

  async function createLandmarker(): Promise<PoseLandmarker> {
    const fileset = await FilesetResolver.forVisionTasks(SETTINGS.pose.wasmUrl);
    const opts = (delegate: "GPU" | "CPU") => ({
      baseOptions: { modelAssetPath: SETTINGS.pose.modelUrl, delegate },
      runningMode: "VIDEO" as const,
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try { return await PoseLandmarker.createFromOptions(fileset, opts("GPU")); }
    catch { return await PoseLandmarker.createFromOptions(fileset, opts("CPU")); }
  }

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current!;
      video.srcObject = stream;
      await video.play();
      if (stageRef.current)
        stageRef.current.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
      landmarkerRef.current = await createLandmarker();
      lastVideoTimeRef.current = -1;
      historyRef.current = [];
      motionEmaRef.current = 0;
      lastActiveTsRef.current = 0;
      setRunning(true);
      rafRef.current = requestAnimationFrame(loop);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      stop();
    } finally {
      setBusy(false);
    }
  }

  function stop() {
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    landmarkerRef.current?.close();
    landmarkerRef.current = null;
    metricsRef.current = { ...EMPTY };
    setUi({ ...EMPTY });
    setRunning(false);
    const c = canvasRef.current;
    c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
  }

  function loop() {
    const video = videoRef.current, canvas = canvasRef.current, landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker) return;
    const now = performance.now();

    if (video.readyState >= 2 && video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      const result = landmarker.detectForVideo(video, now);
      const ctx = canvas.getContext("2d")!;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const lm = result.landmarks?.[0] ?? null;

      const dt = now - (lastFrameTsRef.current || now);
      lastFrameTsRef.current = now;
      const m = metricsRef.current;
      if (dt > 0) m.fps = m.fps ? 0.9 * m.fps + 0.1 * (1000 / dt) : 1000 / dt;

      if (!lm) {
        m.person = false; m.border = "idle"; m.angles = {}; m.motion = 0;
        m.guidance = "No person detected — step into the frame.";
        historyRef.current = [];
        motionEmaRef.current = 0;
        lastActiveTsRef.current = 0;
      } else {
        m.person = true;
        const drawer = new DrawingUtils(ctx);
        drawer.drawConnectors(lm, PoseLandmarker.POSE_CONNECTIONS, { color: "rgba(255,255,255,0.9)", lineWidth: 3 });
        drawer.drawLandmarks(lm, { color: "#38BDF8", lineWidth: 1, radius: 3 });

        const check = visibilityCheck(lm, SETTINGS.pose.minVisibility);
        m.angles = jointAngles(lm);

        // Motion over a sliding ~0.5 s window (robust to jitter and camera FPS)
        const hist = historyRef.current;
        hist.push({ t: now, lm });
        while (hist.length && hist[0].t < now - 500) hist.shift();
        const base = hist.find((s) => s.t <= now - 250);
        if (base) {
          const raw = motionScore(base.lm, lm, now - base.t);
          motionEmaRef.current = 0.7 * motionEmaRef.current + 0.3 * raw;
        }
        m.motion = motionEmaRef.current;

        const threshold = m.border === "active"
          ? SETTINGS.motion.keepThreshold
          : SETTINGS.motion.startThreshold;
        if (m.motion > threshold) lastActiveTsRef.current = now;
        const active = now - lastActiveTsRef.current < SETTINGS.motion.idleDelayMs;

        // Placement affects guidance text only — never the color.
        m.border = active ? "active" : "idle";
        m.guidance = !check.ok
          ? check.message
          : active
            ? "Great position. Tracking your movement…"
            : "Standing by — start your exercise when ready.";
      }
    }
    rafRef.current = requestAnimationFrame(loop);
  }

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(
      () => setUi({ ...metricsRef.current, angles: { ...metricsRef.current.angles } }), 250);
    return () => window.clearInterval(id);
  }, [running]);

  useEffect(() => () => stop(), []);

  const borderColor =
    ui.border === "active" ? SETTINGS.colors.good :
    ui.border === "bad" ? SETTINGS.colors.bad : SETTINGS.colors.idle;

  return (
    <div className="app">
      <header>
        <h1>FitVision <span>· Step 1: Pose MVP</span></h1>
        <button onClick={running ? stop : start} disabled={busy}>
          {busy ? "Loading model…" : running ? "Stop camera" : "Open camera"}
        </button>
      </header>
      {error && <div className="error">⚠ {error}</div>}
      <main>
        <div className="stage" ref={stageRef}>
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
          <div className="edge" style={{ boxShadow: `inset 0 0 0 6px ${borderColor}, inset 0 0 42px ${borderColor}` }} />
          {!running && <div className="placeholder">Camera off — press “Open camera”</div>}
        </div>
        <aside>
          <div className="card">
            <h3>Status</h3>
            <p>{ui.guidance}</p>
            <p className="fps">
              {running ? `${ui.fps.toFixed(0)} FPS` : "—"} · {ui.person ? "person detected" : "no person"} · motion {ui.motion.toFixed(2)}
            </p>
          </div>
          <div className="card">
            <h3>Joint angles (debug)</h3>
            <table>
              <thead><tr><th>Joint</th><th>Left</th><th>Right</th></tr></thead>
              <tbody>
                {(["Elbow", "Shoulder", "Hip", "Knee"] as const).map((j) => (
                  <tr key={j}><td>{j}</td><td>{fmt(ui.angles["left" + j])}</td><td>{fmt(ui.angles["right" + j])}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="card note">
            <p><b>Privacy:</b> pose estimation runs in your browser. No video is saved or uploaded.</p>
            <p><b>Note:</b> green currently means “moving”. Real form checking (green/red) arrives in Step 5.</p>
          </div>
        </aside>
      </main>
    </div>
  );
}