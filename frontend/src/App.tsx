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

interface HardwareCamera {
  index: number;
  name: string;
  device_path: string;
  resolution: string;
  fps: number;
}

export default function App() {
  const [backendUrl, setBackendUrl] = useState<string>(() => {
    const saved = localStorage.getItem('dualcam_backend_url');
    if (saved) return saved;
    if ((import.meta as any).env?.VITE_BACKEND_URL) return (import.meta as any).env.VITE_BACKEND_URL;
    if (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') {
      return 'http://127.0.0.1:8000';
    }
    return 'https://dualcam-ai-backend.onrender.com';
  });
  const [isEditingUrl, setIsEditingUrl] = useState(false);
  const [tempUrl, setTempUrl] = useState(backendUrl);

  const [connected, setConnected] = useState(false);
  const [layout, setLayout] = useState<'dual' | 'cam0' | 'cam1'>('dual');
  const [streamTimestamp, setStreamTimestamp] = useState<number>(Date.now());

  // Hardware Camera Switching State
  const [availableCameras, setAvailableCameras] = useState<HardwareCamera[]>([]);
  const [currentSources, setCurrentSources] = useState<{ cam_0?: any; cam_1?: any }>({});
  const [selectedCam0, setSelectedCam0] = useState<number | string>(0);
  const [selectedCam1, setSelectedCam1] = useState<number | string>(3);
  const [isSwitching, setIsSwitching] = useState(false);
  const [switchStatus, setSwitchStatus] = useState<string>('');

  // Browser Client Webcam State
  const [isClientWebcamActive, setIsClientWebcamActive] = useState(false);
  const [browserVideoDevices, setBrowserVideoDevices] = useState<MediaDeviceInfo[]>([]);
  const [browserCam0Device, setBrowserCam0Device] = useState<string>('');
  const [browserCam1Device, setBrowserCam1Device] = useState<string>('');
  const clientStreamsRef = useRef<{ cam0?: MediaStream | null; cam1?: MediaStream | null }>({});
  const clientIntervalsRef = useRef<{ cam0?: any; cam1?: any }>({});

  // Analytics state
  const [totalFaces, setTotalFaces] = useState(0);
  const [dominantEmotion, setDominantEmotion] = useState('none');
  const [engagementScore, setEngagementScore] = useState(0);
  const [unknownCount, setUnknownCount] = useState(0);
  const [emotions, setEmotions] = useState<Record<string, number>>({});
  const [blendshapes, setBlendshapes] = useState<Record<string, number>>({});
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [telemetry, setTelemetry] = useState<any>({});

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

  // Fetch available hardware cameras from backend
  const loadAvailableCameras = async (refresh = false) => {
    try {
      const res = await fetch(getApiUrl(`/api/cameras/available${refresh ? '?refresh=true' : ''}`));
      if (res.ok) {
        const data = await res.json();
        const cams: HardwareCamera[] = data.available_cameras || [];
        setAvailableCameras(cams);
        if (data.current_sources) {
          setCurrentSources(data.current_sources);
          if (data.current_sources.cam_0 !== undefined) setSelectedCam0(data.current_sources.cam_0);
          if (data.current_sources.cam_1 !== undefined) setSelectedCam1(data.current_sources.cam_1);
        }
      }
    } catch (err) {
      console.warn('Could not load hardware cameras:', err);
    }
  };

  // Switch camera hardware dynamically
  const applyCameraSwitch = async (override0?: number, override1?: number) => {
    setIsSwitching(true);
    setSwitchStatus('Switching camera hardware...');
    const c0 = override0 !== undefined ? override0 : Number(selectedCam0);
    const c1 = override1 !== undefined ? override1 : Number(selectedCam1);

    try {
      const res = await fetch(getApiUrl('/api/cameras/select'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cam_0: c0, cam_1: c1 }),
      });
      const data = await res.json();
      if (data.status === 'success') {
        setSwitchStatus('✓ Camera sources updated successfully!');
        setStreamTimestamp(Date.now());
        if (data.current_sources) {
          setCurrentSources(data.current_sources);
        }
        await loadAvailableCameras(true);
      } else {
        setSwitchStatus('Switch failed: ' + (data.message || 'Error'));
      }
    } catch (e: any) {
      setSwitchStatus('Switch error: ' + e.message);
    } finally {
      setIsSwitching(false);
      setTimeout(() => setSwitchStatus(''), 4000);
    }
  };

  // Load available browser media devices
  const enumerateBrowserDevices = async () => {
    try {
      if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = devices.filter((d) => d.kind === 'videoinput');
        setBrowserVideoDevices(videoInputs);
        if (videoInputs.length > 0 && !browserCam0Device) {
          setBrowserCam0Device(videoInputs[0].deviceId);
        }
        if (videoInputs.length > 1 && !browserCam1Device) {
          setBrowserCam1Device(videoInputs[1].deviceId);
        } else if (videoInputs.length > 0 && !browserCam1Device) {
          setBrowserCam1Device(videoInputs[0].deviceId);
        }
      }
    } catch (err) {
      console.warn('Failed to enumerate browser media devices:', err);
    }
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
    loadAvailableCameras();
    enumerateBrowserDevices();

    return () => {
      if (ws) ws.close();
      if (pollInterval) clearInterval(pollInterval);
    };
  }, [backendUrl]);

  // Client Dual Browser Webcam Streaming
  const toggleClientWebcams = async () => {
    if (isClientWebcamActive) {
      // Stop all streams
      if (clientStreamsRef.current.cam0) {
        clientStreamsRef.current.cam0.getTracks().forEach((t) => t.stop());
        clientStreamsRef.current.cam0 = null;
      }
      if (clientStreamsRef.current.cam1) {
        clientStreamsRef.current.cam1.getTracks().forEach((t) => t.stop());
        clientStreamsRef.current.cam1 = null;
      }
      if (clientIntervalsRef.current.cam0) clearInterval(clientIntervalsRef.current.cam0);
      if (clientIntervalsRef.current.cam1) clearInterval(clientIntervalsRef.current.cam1);
      setIsClientWebcamActive(false);
      return;
    }

    try {
      // Start Cam 0
      const constraints0: MediaStreamConstraints = {
        video: browserCam0Device
          ? { deviceId: { exact: browserCam0Device }, width: { ideal: 640 }, height: { ideal: 480 } }
          : { width: { ideal: 640 }, height: { ideal: 480 } },
      };
      const stream0 = await navigator.mediaDevices.getUserMedia(constraints0);
      clientStreamsRef.current.cam0 = stream0;

      const video0 = document.createElement('video');
      video0.srcObject = stream0;
      video0.play();

      const canvas0 = document.createElement('canvas');
      canvas0.width = 640;
      canvas0.height = 480;
      const ctx0 = canvas0.getContext('2d');

      clientIntervalsRef.current.cam0 = setInterval(async () => {
        if (!clientStreamsRef.current.cam0 || video0.readyState < 2 || !ctx0) return;
        ctx0.drawImage(video0, 0, 0, 640, 480);
        const b64 = canvas0.toDataURL('image/jpeg', 0.65);
        try {
          await fetch(getApiUrl('/api/cameras/push_frame'), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ camera_id: 'cam_0', image_base64: b64 }),
          });
        } catch (e) {}
      }, 70);

      // Start Cam 1 if second device selected or available
      if (browserCam1Device && browserCam1Device !== browserCam0Device) {
        try {
          const stream1 = await navigator.mediaDevices.getUserMedia({
            video: { deviceId: { exact: browserCam1Device }, width: { ideal: 640 }, height: { ideal: 480 } },
          });
          clientStreamsRef.current.cam1 = stream1;
          const video1 = document.createElement('video');
          video1.srcObject = stream1;
          video1.play();

          const canvas1 = document.createElement('canvas');
          canvas1.width = 640;
          canvas1.height = 480;
          const ctx1 = canvas1.getContext('2d');

          clientIntervalsRef.current.cam1 = setInterval(async () => {
            if (!clientStreamsRef.current.cam1 || video1.readyState < 2 || !ctx1) return;
            ctx1.drawImage(video1, 0, 0, 640, 480);
            const b64 = canvas1.toDataURL('image/jpeg', 0.65);
            try {
              await fetch(getApiUrl('/api/cameras/push_frame'), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ camera_id: 'cam_1', image_base64: b64 }),
              });
            } catch (e) {}
          }, 70);
        } catch (err2) {
          console.warn('Could not open second browser camera simultaneously, mirroring primary:', err2);
          clientIntervalsRef.current.cam1 = setInterval(async () => {
            if (!clientStreamsRef.current.cam0 || video0.readyState < 2 || !ctx0) return;
            ctx0.drawImage(video0, 0, 0, 640, 480);
            const b64 = canvas0.toDataURL('image/jpeg', 0.65);
            try {
              await fetch(getApiUrl('/api/cameras/push_frame'), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ camera_id: 'cam_1', image_base64: b64 }),
              });
            } catch (e) {}
          }, 70);
        }
      } else {
        // Single browser webcam: mirror stream0 to cam_1 so BOTH feeds reflect user live face!
        clientIntervalsRef.current.cam1 = setInterval(async () => {
          if (!clientStreamsRef.current.cam0 || video0.readyState < 2 || !ctx0) return;
          ctx0.drawImage(video0, 0, 0, 640, 480);
          const b64 = canvas0.toDataURL('image/jpeg', 0.65);
          try {
            await fetch(getApiUrl('/api/cameras/push_frame'), {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ camera_id: 'cam_1', image_base64: b64 }),
            });
          } catch (e) {}
        }, 70);
      }

      setIsClientWebcamActive(true);
      await enumerateBrowserDevices();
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
      <header className="border-b border-[#1E293B] bg-[#111827]/90 backdrop-blur px-6 py-3.5 flex flex-wrap items-center justify-between gap-4 sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <span className="w-3 h-3 rounded-full bg-[#10B981] animate-pulse"></span>
          <h1 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
            DualCam AI <span className="text-xs px-2 py-0.5 rounded bg-[#38BDF8]/20 text-[#38BDF8] font-mono">v2.0</span>
          </h1>
          <span className="text-xs text-[#94A3B8] hidden sm:inline">| Live Dual-Webcam Facial Analytics</span>
        </div>

        {/* Backend Endpoint Config & Streaming Toggle */}
        <div className="flex items-center gap-2 text-xs flex-wrap">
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
              <button onClick={() => setIsEditingUrl(false)} className="text-[#9CA3AF] hover:text-white px-2 py-1">
                Cancel
              </button>
            </div>
          ) : (
            <button
              onClick={() => setIsEditingUrl(true)}
              className="flex items-center gap-2 bg-[#1F2937] hover:bg-[#374151] px-3 py-1.5 rounded border border-[#374151] text-[#94A3B8] hover:text-white"
            >
              <span className={`w-2 h-2 rounded-full ${connected ? 'bg-emerald-400' : 'bg-rose-500'}`}></span>
              <span>
                Backend: <strong className="text-white font-mono">{backendUrl || 'Auto (Origin)'}</strong>
              </span>
              <span className="text-[10px] text-sky-400 underline">Edit</span>
            </button>
          )}

          <button
            onClick={toggleClientWebcams}
            className={`px-3 py-1.5 rounded font-medium transition flex items-center gap-1.5 shadow-sm ${
              isClientWebcamActive
                ? 'bg-rose-600 hover:bg-rose-700 text-white'
                : 'bg-emerald-600 hover:bg-emerald-700 text-white'
            }`}
          >
            {isClientWebcamActive ? '⏹ Stop Browser Webcam' : '🎥 Stream Browser Webcams'}
          </button>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="max-w-[1600px] mx-auto px-4 sm:px-6 pt-5">
        {/* Cloud Deployment Active Banner */}
        {window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1' && !isClientWebcamActive && (
          <div className="mb-5 bg-gradient-to-r from-sky-950/70 to-emerald-950/70 border border-sky-500/40 rounded-xl p-3.5 flex items-center justify-between flex-wrap gap-3 shadow-lg">
            <div className="flex items-center gap-3">
              <span className="text-2xl">🌐</span>
              <div>
                <div className="text-xs font-bold text-white flex items-center gap-2">
                  Cloud Deployment Active (Vercel + Render)
                  <span className="px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 text-[10px] font-mono">
                    ONLINE
                  </span>
                </div>
                <p className="text-[11px] text-[#94A3B8]">
                  To access your laptop/device webcams on this deployed site, click{' '}
                  <strong className="text-emerald-400">Stream Browser Webcams</strong>. Both cameras will stream your real live face!
                </p>
              </div>
            </div>
            <button
              onClick={toggleClientWebcams}
              className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-xs transition shadow-md flex items-center gap-1.5"
            >
              🎥 Stream Browser Webcams
            </button>
          </div>
        )}

        {/* Hardware Camera Selector & Control Bar */}
        <section className="mb-5 bg-[#131B2E] border border-[#1E293B] rounded-xl p-4 shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-[#1E293B]/70 mb-3">
            <div className="flex items-center gap-2.5">
              <span className="text-base">📹</span>
              <div>
                <h2 className="text-sm font-bold text-white flex items-center gap-2">
                  Camera Hardware Sources & Dynamic Switching
                  <span className="text-[10px] font-normal px-2 py-0.5 rounded bg-sky-500/20 text-sky-400">
                    Dual Active
                  </span>
                </h2>
                <p className="text-xs text-[#94A3B8]">
                  Select physical laptop/USB cameras for Camera 0 and Camera 1. Switch at any moment without server restart.
                </p>
              </div>
            </div>

            {/* Quick Action Presets */}
            <div className="flex items-center gap-2 flex-wrap">
              <button
                onClick={() => applyCameraSwitch(0, 3)}
                className="text-xs bg-[#1E293B] hover:bg-[#334155] text-[#38BDF8] px-2.5 py-1.5 rounded border border-[#38BDF8]/30 font-medium transition"
              >
                ⚡ Preset: External (0) + Internal (3)
              </button>
              <button
                onClick={() => applyCameraSwitch(0, 0)}
                className="text-xs bg-[#1E293B] hover:bg-[#334155] text-amber-300 px-2.5 py-1.5 rounded border border-amber-400/30 font-medium transition"
              >
                🪞 Preset: Mirror Cam 0
              </button>
              <button
                onClick={() => loadAvailableCameras(true)}
                className="text-xs bg-[#1E293B] hover:bg-[#334155] text-[#94A3B8] hover:text-white px-2.5 py-1.5 rounded border border-[#374151] transition"
              >
                🔄 Refresh Devices
              </button>
            </div>
          </div>

          {/* Camera Selectors Grid */}
          <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
            {/* Cam 0 Dropdown */}
            <div className="md:col-span-4 bg-[#0F172A] p-2.5 rounded-lg border border-[#1E293B]">
              <label className="block text-[11px] font-semibold text-sky-400 uppercase tracking-wider mb-1">
                Primary Camera 0 (c0)
              </label>
              <select
                value={selectedCam0}
                onChange={(e) => setSelectedCam0(Number(e.target.value))}
                className="w-full bg-[#1E293B] text-white text-xs rounded p-2 border border-[#334155] outline-none focus:border-sky-500 cursor-pointer"
              >
                {availableCameras.length === 0 ? (
                  <option value={0}>Camera Index 0 (Auto Default)</option>
                ) : (
                  availableCameras.map((cam) => (
                    <option key={`c0-${cam.index}`} value={cam.index}>
                      {cam.name} ({cam.resolution})
                    </option>
                  ))
                )}
              </select>
              <div className="mt-1 text-[10px] text-[#94A3B8] font-mono">
                Active Source: Index {currentSources.cam_0 ?? 0}
              </div>
            </div>

            {/* Cam 1 Dropdown */}
            <div className="md:col-span-4 bg-[#0F172A] p-2.5 rounded-lg border border-[#1E293B]">
              <label className="block text-[11px] font-semibold text-emerald-400 uppercase tracking-wider mb-1">
                Secondary Camera 1 (c1)
              </label>
              <select
                value={selectedCam1}
                onChange={(e) => setSelectedCam1(Number(e.target.value))}
                className="w-full bg-[#1E293B] text-white text-xs rounded p-2 border border-[#334155] outline-none focus:border-emerald-500 cursor-pointer"
              >
                {availableCameras.length === 0 ? (
                  <option value={3}>Camera Index 3 (ACER HD / Secondary)</option>
                ) : (
                  availableCameras.map((cam) => (
                    <option key={`c1-${cam.index}`} value={cam.index}>
                      {cam.name} ({cam.resolution})
                    </option>
                  ))
                )}
              </select>
              <div className="mt-1 text-[10px] text-[#94A3B8] font-mono">
                Active Source: Index {currentSources.cam_1 ?? 3}
              </div>
            </div>

            {/* Apply Switch Button & Status */}
            <div className="md:col-span-4 flex flex-col justify-center">
              <button
                onClick={() => applyCameraSwitch()}
                disabled={isSwitching}
                className={`w-full py-2.5 px-4 rounded-lg font-semibold text-xs tracking-wide transition shadow-md flex items-center justify-center gap-2 ${
                  isSwitching
                    ? 'bg-sky-800 text-sky-200 cursor-wait'
                    : 'bg-gradient-to-r from-sky-500 to-emerald-500 hover:from-sky-400 hover:to-emerald-400 text-slate-950 font-bold'
                }`}
              >
                {isSwitching ? (
                  <>
                    <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin"></span>
                    <span>Switching Cameras...</span>
                  </>
                ) : (
                  <span>🚀 Apply Camera Switch</span>
                )}
              </button>
              {switchStatus && (
                <div
                  className={`mt-1.5 text-center text-xs font-medium ${
                    switchStatus.startsWith('✓') ? 'text-emerald-400' : 'text-amber-400'
                  }`}
                >
                  {switchStatus}
                </div>
              )}
            </div>
          </div>

          {/* Browser Webcams Sub-bar if client streaming active */}
          {browserVideoDevices.length > 0 && (
            <div className="mt-3 pt-3 border-t border-[#1E293B] flex items-center justify-between flex-wrap gap-2 text-xs text-[#94A3B8]">
              <span className="font-semibold text-white">Browser Local Cameras:</span>
              <div className="flex items-center gap-3 flex-wrap">
                <label className="flex items-center gap-1.5">
                  <span className="text-sky-400">Cam 0:</span>
                  <select
                    value={browserCam0Device}
                    onChange={(e) => setBrowserCam0Device(e.target.value)}
                    className="bg-[#1E293B] text-white text-xs rounded p-1 border border-[#334155]"
                  >
                    {browserVideoDevices.map((d, i) => (
                      <option key={d.deviceId || i} value={d.deviceId}>
                        {d.label || `Browser Camera ${i + 1}`}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex items-center gap-1.5">
                  <span className="text-emerald-400">Cam 1:</span>
                  <select
                    value={browserCam1Device}
                    onChange={(e) => setBrowserCam1Device(e.target.value)}
                    className="bg-[#1E293B] text-white text-xs rounded p-1 border border-[#334155]"
                  >
                    {browserVideoDevices.map((d, i) => (
                      <option key={d.deviceId || i} value={d.deviceId}>
                        {d.label || `Browser Camera ${i + 1}`}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
          )}
        </section>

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

          <div className="text-xs text-[#94A3B8] flex items-center gap-4 font-mono flex-wrap">
            <span>
              Model: <strong className="text-white">EfficientNet-B0</strong>
            </span>
            <span>
              Loop: <strong className="text-white">{telemetry.total_loop_ms || 26} ms</strong>
            </span>
            <span>
              Latency:{' '}
              <strong className="text-white">
                Det {telemetry.detection_latency_ms || 4}ms | Inf {telemetry.inference_latency_ms || 22}ms
              </strong>
            </span>
            <span>
              Status:{' '}
              <strong className={connected ? 'text-emerald-400' : 'text-rose-400'}>
                {connected ? 'LIVE STREAM' : 'CONNECTING...'}
              </strong>
            </span>
          </div>
        </div>

        {/* Video Feeds Grid */}
        <div className={`grid gap-5 mb-6 ${layout === 'dual' ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'}`}>
          {(layout === 'dual' || layout === 'cam0') && (
            <div className="bg-[#131B2E] border border-[#1E293B] rounded-xl overflow-hidden shadow-lg">
              <div className="px-4 py-2.5 bg-white/[0.02] border-b border-[#1E293B] flex justify-between items-center text-xs font-semibold">
                <span className="text-sky-400 flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-sky-400 animate-pulse"></span> PRIMARY CAM (c0) — Live
                  Hardware Feed
                </span>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[#94A3B8]">1280x720 • 30 FPS</span>
                  <button
                    onClick={() => setStreamTimestamp(Date.now())}
                    title="Reload Stream"
                    className="text-[#94A3B8] hover:text-white px-1.5 py-0.5 rounded bg-white/5 text-[10px]"
                  >
                    ↺ Reload
                  </button>
                </div>
              </div>
              <div className="relative aspect-video bg-black flex items-center justify-center overflow-hidden">
                <img
                  src={`${getApiUrl('/api/cameras/stream/cam_0')}?t=${streamTimestamp}`}
                  alt="Camera 0 Stream"
                  className="w-full h-full object-contain"
                  loading="eager"
                  onError={(e: any) => {
                    // Try to reconnect stream on temporary network hiccup
                    setTimeout(() => {
                      if (e.target) e.target.src = `${getApiUrl('/api/cameras/stream/cam_0')}?t=${Date.now()}`;
                    }, 1000);
                  }}
                />
              </div>
            </div>
          )}

          {(layout === 'dual' || layout === 'cam1') && (
            <div className="bg-[#131B2E] border border-[#1E293B] rounded-xl overflow-hidden shadow-lg">
              <div className="px-4 py-2.5 bg-white/[0.02] border-b border-[#1E293B] flex justify-between items-center text-xs font-semibold">
                <span className="text-emerald-400 flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span> SECONDARY CAM (c1) — Live
                  Hardware Feed
                </span>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[#94A3B8]">1280x720 • 30 FPS</span>
                  <button
                    onClick={() => setStreamTimestamp(Date.now())}
                    title="Reload Stream"
                    className="text-[#94A3B8] hover:text-white px-1.5 py-0.5 rounded bg-white/5 text-[10px]"
                  >
                    ↺ Reload
                  </button>
                </div>
              </div>
              <div className="relative aspect-video bg-black flex items-center justify-center overflow-hidden">
                <img
                  src={`${getApiUrl('/api/cameras/stream/cam_1')}?t=${streamTimestamp}`}
                  alt="Camera 1 Stream"
                  className="w-full h-full object-contain"
                  loading="eager"
                  onError={(e: any) => {
                    setTimeout(() => {
                      if (e.target) e.target.src = `${getApiUrl('/api/cameras/stream/cam_1')}?t=${Date.now()}`;
                    }, 1000);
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
                  alerts.length > 0
                    ? 'bg-rose-500/20 text-rose-400 border border-rose-500/40 animate-pulse'
                    : 'bg-emerald-500/20 text-emerald-400'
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
          DualCam AI Expression Engine V2 • Observable facial muscle configurations are approximations and do not
          constitute verified internal emotional states.
        </footer>
      </main>
    </div>
  );
}
