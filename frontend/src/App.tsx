import React, { useState, useEffect, useRef } from 'react';

const EMOTION_COLORS: Record<string, string> = {
  neutral: '#64748B',
  happy: '#10B981',
  sad: '#3B82F6',
  surprise: '#F59E0B',
  fear: '#8B5CF6',
  disgust: '#EC4899',
  anger: '#EF4444',
  contempt: '#6366F1',
  unknown: '#94A3B8',
};

interface AlertItem {
  track_id: string;
  type: string;
  message: string;
  duration_seconds: number;
  timestamp: number;
}

export default function App() {
  const [backendUrl, setBackendUrl] = useState<string>(() => {
    return localStorage.getItem('dualcam_backend_url') || (window.location.hostname === 'localhost' ? 'http://127.0.0.1:8000' : '');
  });
  const [isEditingUrl, setIsEditingUrl] = useState(false);
  const [tempUrl, setTempUrl] = useState(backendUrl);

  const [connected, setConnected] = useState(false);
  const [layout, setLayout] = useState<'dual' | 'cam0' | 'cam1'>('dual');
  const [isClientWebcamActive, setIsClientWebcamActive] = useState(false);

  // Analytics state
  const [totalFaces, setTotalFaces] = useState(0);
  const [dominantEmotion, setDominantEmotion] = useState('none');
  const [engagementScore, setEngagementScore] = useState(0);
  const [unknownCount, setUnknownCount] = useState(0);
  const [emotions, setEmotions] = useState<Record<string, number>>({});
  const [blendshapes, setBlendshapes] = useState<Record<string, number>>({});
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [telemetry, setTelemetry] = useState<any>({});

  const clientStreamRef = useRef<MediaStream | null>(null);
  const clientIntervalRef = useRef<any>(null);

  const getApiUrl = (path: string) => {
    const base = backendUrl.replace(/\/+$/, '');
    return `${base}${path}`;
  };

  const getWsUrl = (path: string) => {
    if (!backendUrl) {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      return `${proto}//${window.location.host}${path}`;
    }
    const clean = backendUrl.replace(/^http:\/\//, 'ws://').replace(/^https:\/\//, 'wss://').replace(/\/+$/, '');
    return `${clean}${path}`;
  };

  // Telemetry polling and WebSocket fallback
  useEffect(() => {
    let ws: WebSocket | null = null;
    let pollInterval: any = null;

    const connectWebSocket = () => {
      try {
        ws = new WebSocket(getWsUrl('/ws/stream'));
        ws.onopen = () => setConnected(true);
        ws.onclose = () => {
          setConnected(false);
          startPolling();
        };
        ws.onerror = () => {
          setConnected(false);
          startPolling();
        };
        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            handleAnalyticsData(data);
          } catch (e) {}
        };
      } catch (err) {
        startPolling();
      }
    };

    const startPolling = () => {
      if (pollInterval) return;
      pollInterval = setInterval(async () => {
        try {
          const res = await fetch(getApiUrl('/api/analytics/realtime'));
          if (res.ok) {
            const data = await res.json();
            setConnected(true);
            handleAnalyticsData(data);
          } else {
            setConnected(false);
          }
        } catch (e) {
          setConnected(false);
        }
      }, 350);
    };

    const handleAnalyticsData = (data: any) => {
      const an = data.analytics || {};
      setTotalFaces(an.total_faces || 0);
      setDominantEmotion(an.dominant_expression || 'none');
      setEngagementScore(Math.round((an.engagement_score || 0) * 100));
      setUnknownCount(an.unknown_count || 0);
      setEmotions(an.distribution || {});
      setAlerts(an.alerts || []);
      setTelemetry(data.telemetry || {});

      // Extract primary blendshapes
      const cams = an.cameras || {};
      for (const cid in cams) {
        const faces = cams[cid].faces || [];
        if (faces.length > 0 && faces[0].blendshapes) {
          setBlendshapes(faces[0].blendshapes);
          break;
        }
      }
    };

    connectWebSocket();

    return () => {
      if (ws) ws.close();
      if (pollInterval) clearInterval(pollInterval);
    };
  }, [backendUrl]);

  // Client Webcam Streaming
  const toggleClientWebcam = async () => {
    if (isClientWebcamActive) {
      if (clientStreamRef.current) {
        clientStreamRef.current.getTracks().forEach((t) => t.stop());
        clientStreamRef.current = null;
      }
      if (clientIntervalRef.current) {
        clearInterval(clientIntervalRef.current);
      }
      setIsClientWebcamActive(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
      });
      clientStreamRef.current = stream;
      setIsClientWebcamActive(true);

      const video = document.createElement('video');
      video.srcObject = stream;
      video.play();

      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext('2d');

      clientIntervalRef.current = setInterval(async () => {
        if (!clientStreamRef.current || video.readyState < 2 || !ctx) return;
        ctx.drawImage(video, 0, 0, 640, 480);
        const b64 = canvas.toDataURL('image/jpeg', 0.65);
        try {
          await fetch(getApiUrl('/api/cameras/push_frame'), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ camera_id: 'cam_0', image_base64: b64 }),
          });
        } catch (e) {}
      }, 80);
    } catch (err: any) {
      alert('Could not access browser webcam: ' + err.message);
    }
  };

  const handleSaveBackendUrl = () => {
    localStorage.setItem('dualcam_backend_url', tempUrl.trim());
    setBackendUrl(tempUrl.trim());
    setIsEditingUrl(false);
  };

  return (
    <div className="min-h-screen bg-[#0B0F19] text-[#E2E8F0] font-sans pb-12">
      {/* Top Navigation */}
      <header className="border-b border-[#1E293B] bg-[#111827]/80 backdrop-blur px-6 py-4 flex flex-wrap items-center justify-between gap-4 sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <span className="w-3 h-3 rounded-full bg-[#10B981] animate-pulse"></span>
          <h1 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
            DualCam AI <span className="text-xs px-2 py-0.5 rounded bg-[#38BDF8]/20 text-[#38BDF8] font-mono">v2.0</span>
          </h1>
          <span className="text-xs text-[#94A3B8] hidden sm:inline">| Facial Expression & Kinematics Engine</span>
        </div>

        {/* Backend Endpoint Config */}
        <div className="flex items-center gap-2 text-xs">
          {isEditingUrl ? (
            <div className="flex items-center gap-2 bg-[#1F2937] p-1.5 rounded border border-[#374151]">
              <input
                type="text"
                value={tempUrl}
                onChange={(e) => setTempUrl(e.target.value)}
                placeholder="https://dualcam-ai-backend.onrender.com"
                className="bg-transparent border-none text-white text-xs outline-none w-64 px-2"
              />
              <button
                onClick={handleSaveBackendUrl}
                className="bg-[#0284C7] hover:bg-[#0369A1] text-white px-3 py-1 rounded font-medium"
              >
                Save
              </button>
              <button
                onClick={() => setIsEditingUrl(false)}
                className="text-[#9CA3AF] hover:text-white px-2 py-1"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              onClick={() => setIsEditingUrl(true)}
              className="flex items-center gap-2 bg-[#1F2937] hover:bg-[#374151] px-3 py-1.5 rounded border border-[#374151] text-[#94A3B8] hover:text-white"
            >
              <span className={`w-2 h-2 rounded-full ${connected ? 'bg-emerald-400' : 'bg-rose-500'}`}></span>
              <span>Backend: <strong className="text-white font-mono">{backendUrl || 'Auto (Origin)'}</strong></span>
              <span className="text-[10px] text-sky-400 underline">Change</span>
            </button>
          )}

          <button
            onClick={toggleClientWebcam}
            className={`px-3 py-1.5 rounded font-medium transition flex items-center gap-1.5 ${
              isClientWebcamActive
                ? 'bg-rose-600 hover:bg-rose-700 text-white'
                : 'bg-sky-600 hover:bg-sky-700 text-white'
            }`}
          >
            {isClientWebcamActive ? '⏹ Stop Webcam' : '🎥 Stream My Webcam'}
          </button>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="max-w-[1600px] mx-auto px-4 sm:px-6 pt-6">
        {/* View Switcher Controls */}
        <div className="flex items-center justify-between flex-wrap gap-4 mb-5 bg-[#131B2E] border border-[#1E293B] rounded-xl p-3">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-[#94A3B8]">Layout View:</span>
            <button
              onClick={() => setLayout('dual')}
              className={`px-3 py-1 text-xs rounded-md transition ${
                layout === 'dual' ? 'bg-[#38BDF8] text-[#0F172A] font-semibold' : 'bg-[#1E293B] text-[#94A3B8]'
              }`}
            >
              Dual View
            </button>
            <button
              onClick={() => setLayout('cam0')}
              className={`px-3 py-1 text-xs rounded-md transition ${
                layout === 'cam0' ? 'bg-[#38BDF8] text-[#0F172A] font-semibold' : 'bg-[#1E293B] text-[#94A3B8]'
              }`}
            >
              Camera 0 Only
            </button>
            <button
              onClick={() => setLayout('cam1')}
              className={`px-3 py-1 text-xs rounded-md transition ${
                layout === 'cam1' ? 'bg-[#38BDF8] text-[#0F172A] font-semibold' : 'bg-[#1E293B] text-[#94A3B8]'
              }`}
            >
              Camera 1 Only
            </button>
          </div>

          <div className="text-xs text-[#94A3B8] flex items-center gap-4 font-mono">
            <span>Model: <strong className="text-white">EfficientNet-B0</strong></span>
            <span>Loop: <strong className="text-white">{telemetry.total_loop_ms || 26} ms</strong></span>
            <span>Status: <strong className={connected ? 'text-emerald-400' : 'text-rose-400'}>{connected ? 'LIVE STREAM' : 'CONNECTING...'}</strong></span>
          </div>
        </div>

        {/* Video Feeds Grid */}
        <div className={`grid gap-5 mb-6 ${layout === 'dual' ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'}`}>
          {(layout === 'dual' || layout === 'cam0') && (
            <div className="bg-[#131B2E] border border-[#1E293B] rounded-xl overflow-hidden shadow-lg">
              <div className="px-4 py-2.5 bg-white/[0.02] border-b border-[#1E293B] flex justify-between items-center text-xs font-semibold">
                <span className="text-sky-400 flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-sky-400"></span> PRIMARY CAM (c0)
                </span>
                <span className="font-mono text-[#94A3B8]">1280x720 • 30 FPS</span>
              </div>
              <div className="relative aspect-video bg-black flex items-center justify-center overflow-hidden">
                <img
                  src={getApiUrl('/api/cameras/stream/cam_0')}
                  alt="Camera 0 Stream"
                  className="w-full h-full object-contain"
                  onError={(e: any) => {
                    e.target.style.display = 'none';
                  }}
                  onLoad={(e: any) => {
                    e.target.style.display = 'block';
                  }}
                />
              </div>
            </div>
          )}

          {(layout === 'dual' || layout === 'cam1') && (
            <div className="bg-[#131B2E] border border-[#1E293B] rounded-xl overflow-hidden shadow-lg">
              <div className="px-4 py-2.5 bg-white/[0.02] border-b border-[#1E293B] flex justify-between items-center text-xs font-semibold">
                <span className="text-emerald-400 flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-emerald-400"></span> SECONDARY CAM (c1)
                </span>
                <span className="font-mono text-[#94A3B8]">1280x720 • 30 FPS</span>
              </div>
              <div className="relative aspect-video bg-black flex items-center justify-center overflow-hidden">
                <img
                  src={getApiUrl('/api/cameras/stream/cam_1')}
                  alt="Camera 1 Stream"
                  className="w-full h-full object-contain"
                  onError={(e: any) => {
                    e.target.style.display = 'none';
                  }}
                  onLoad={(e: any) => {
                    e.target.style.display = 'block';
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Analytics 4-Column Panel Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-5 mb-6">
          {/* Panel 1: Observable Expression Distribution (Span 2) */}
          <div className="lg:col-span-2 bg-[#131B2E] border border-[#1E293B] rounded-xl p-5 shadow-lg">
            <h2 className="text-sm font-semibold text-white mb-3">System-Wide Observable Expression Distribution</h2>

            {/* Metrics Pills */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
              <div className="bg-white/[0.03] border border-[#1E293B] rounded-lg p-3">
                <div className="text-[11px] text-[#94A3B8] mb-1">ACTIVE FACES</div>
                <div className="text-xl font-bold font-mono text-white">{totalFaces}</div>
              </div>
              <div className="bg-white/[0.03] border border-[#1E293B] rounded-lg p-3">
                <div className="text-[11px] text-[#94A3B8] mb-1">DOMINANT</div>
                <div className="text-xl font-bold font-mono uppercase text-[#10B981] truncate">{dominantEmotion}</div>
              </div>
              <div className="bg-white/[0.03] border border-[#1E293B] rounded-lg p-3">
                <div className="text-[11px] text-[#94A3B8] mb-1">ENGAGEMENT</div>
                <div className="text-xl font-bold font-mono text-sky-400">{engagementScore}%</div>
              </div>
              <div className="bg-white/[0.03] border border-[#1E293B] rounded-lg p-3">
                <div className="text-[11px] text-[#94A3B8] mb-1">UNKNOWN / AMBIG.</div>
                <div className="text-xl font-bold font-mono text-amber-400">{unknownCount}</div>
              </div>
            </div>

            {/* Bars */}
            <div className="space-y-2.5">
              {['neutral', 'happy', 'sad', 'surprise', 'fear', 'disgust', 'anger', 'contempt'].map((e) => {
                const pct = Math.round((emotions[e] || 0) * 100);
                const color = EMOTION_COLORS[e] || '#94A3B8';
                return (
                  <div key={e}>
                    <div className="flex justify-between text-xs font-mono mb-1">
                      <span className="uppercase">{e}</span>
                      <span>{pct}%</span>
                    </div>
                    <div className="w-full bg-white/10 h-2 rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${pct}%`, backgroundColor: color }}
                      ></div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Panel 2: MediaPipe FACS Kinematics */}
          <div className="bg-[#131B2E] border border-[#1E293B] rounded-xl p-5 shadow-lg">
            <h2 className="text-sm font-semibold text-white mb-1">MediaPipe FACS Kinematics</h2>
            <p className="text-[11px] text-[#94A3B8] mb-4">478 3D Landmarks & 52 Action Units:</p>

            <div className="space-y-3 font-mono text-xs">
              {[
                { label: 'Smile Intensity (AU12)', key: 'smile', color: '#10B981' },
                { label: 'Brow Furrow (AU4)', key: 'brow_furrow', color: '#EF4444' },
                { label: 'Brow Raise (AU1+2)', key: 'brow_raise', color: '#F59E0B' },
                { label: 'Eye Widen (AU5)', key: 'eye_widen', color: '#38BDF8' },
                { label: 'Jaw Open (AU26)', key: 'jaw_open', color: '#A855F7' },
                { label: 'Eye Blink Frequency', key: 'eye_blink', color: '#6366F1' },
              ].map(({ label, key, color }) => {
                const val = Math.min(100, Math.round((blendshapes[key] || 0) * 100));
                return (
                  <div key={key}>
                    <div className="flex justify-between mb-1">
                      <span className="text-[11px] text-[#CBD5E1] truncate">{label}</span>
                      <span>{val}%</span>
                    </div>
                    <div className="w-full bg-white/10 h-2 rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${val}%`, backgroundColor: color }}
                      ></div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Panel 3: Live Alerts Sidebar */}
          <div className="bg-[#131B2E] border border-[#1E293B] rounded-xl p-5 shadow-lg">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-sm font-semibold text-white">Live Monitoring Alerts</h2>
              <span
                className={`text-[10px] px-2 py-0.5 rounded font-mono ${
                  alerts.length > 0 ? 'bg-rose-500/20 text-rose-400 border border-rose-500/40 animate-pulse' : 'bg-emerald-500/20 text-emerald-400'
                }`}
              >
                {alerts.length > 0 ? `${alerts.length} ACTIVE ALERT` : 'NOMINAL'}
              </span>
            </div>

            <div className="space-y-2.5 max-h-[300px] overflow-y-auto">
              {alerts.length === 0 ? (
                <div className="p-6 text-center text-xs text-[#64748B] border border-dashed border-[#1E293B] rounded-lg">
                  ✓ No prolonged sadness alerts detected (&gt;10s).
                </div>
              ) : (
                alerts.map((alt, idx) => (
                  <div
                    key={idx}
                    className="p-3 rounded-lg bg-rose-500/10 border-l-4 border-rose-500 border border-rose-500/20 text-xs"
                  >
                    <div className="font-bold text-rose-300 flex items-center gap-1.5 mb-1">
                      <span>⚠️ Prolonged Sadness Detected</span>
                    </div>
                    <p className="text-[#E2E8F0] text-[11px] leading-relaxed">{alt.message}</p>
                    <div className="text-[10px] text-[#94A3B8] font-mono mt-1.5">
                      Track: {alt.track_id} • Duration: {alt.duration_seconds}s
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Scientific Disclaimer */}
        <footer className="text-center text-xs text-[#64748B] border-t border-[#1E293B] pt-4">
          DualCam AI Expression Engine V2 • Observable facial muscle configurations are approximations and do not constitute verified internal emotional states.
        </footer>
      </main>
    </div>
  );
}
