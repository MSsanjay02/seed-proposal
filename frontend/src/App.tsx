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
  const [layout, setLayout] = useState<'dual' | 'single-cam-0' | 'single-cam-1'>('dual');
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
  const [systemStats, setSystemStats] = useState<any>({ cpu_percent: 0, memory_percent: 0 });
  const [cameraMetrics, setCameraMetrics] = useState<any>({});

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
        setSwitchStatus('✓ Switched!');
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

  // Enumerate client devices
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

  // Client Dual Browser Webcam Streaming
  const startClientWebcams = async () => {
    try {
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

      // Start Cam 1 if second device is available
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
          // Fallback: mirror stream0 to cam_1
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
        // Single webcam: mirror stream0 to cam_1 so BOTH feeds show the user's real live face!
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
      console.warn('Could not auto-start browser webcams:', err);
    }
  };

  const stopClientWebcams = () => {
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
  };

  const toggleClientWebcams = () => {
    if (isClientWebcamActive) {
      stopClientWebcams();
    } else {
      startClientWebcams();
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
      if (data.system) setSystemStats(data.system);
      if (data.cameras) setCameraMetrics(data.cameras);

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

    // On non-localhost (deployed cloud), auto-start user camera so they see their real face immediately
    if (window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1') {
      startClientWebcams();
    }

    return () => {
      if (ws) ws.close();
      if (pollInterval) clearInterval(pollInterval);
      stopClientWebcams();
    };
  }, [backendUrl]);

  const handleSaveBackendUrl = () => {
    localStorage.setItem('dualcam_backend_url', tempUrl.trim());
    setBackendUrl(tempUrl.trim());
    setIsEditingUrl(false);
  };

  const cam0Fps = cameraMetrics.cam_0?.measured_fps || telemetry.c0_fps || 30.0;
  const cam1Fps = cameraMetrics.cam_1?.measured_fps || telemetry.c1_fps || 30.0;
  const cam0Frames = cameraMetrics.cam_0?.total_frames || telemetry.frame_counter || 0;
  const cam1Frames = cameraMetrics.cam_1?.total_frames || telemetry.frame_counter || 0;

  return (
    <div>
      {/* Header exactly matching localhost */}
      <header>
        <div className="brand">
          <h1>DualCam AI V2</h1>
          <span className="badge">Windows 11 / Linux (DirectShow / YuNet / EfficientNet-B0)</span>
          <span className="badge badge-model">Model: EmotiEffLib EfficientNet-B0</span>
          <span className="badge badge-live">● LIVE AI DETECTION</span>
        </div>
        <div style={{ fontSize: '12px', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '12px' }}>
          {isEditingUrl ? (
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <input
                type="text"
                value={tempUrl}
                onChange={(e) => setTempUrl(e.target.value)}
                placeholder="https://dualcam-ai-backend.onrender.com"
                style={{
                  background: '#0D1322',
                  border: '1px solid var(--border)',
                  color: '#fff',
                  padding: '4px 8px',
                  borderRadius: '4px',
                  fontSize: '11px',
                  width: '260px',
                }}
              />
              <button className="btn-primary" onClick={handleSaveBackendUrl} style={{ padding: '4px 8px' }}>
                Save
              </button>
              <button
                className="btn-toggle"
                onClick={() => setIsEditingUrl(false)}
                style={{ padding: '4px 8px' }}
              >
                Cancel
              </button>
            </span>
          ) : (
            <span
              onClick={() => setIsEditingUrl(true)}
              style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px' }}
              title="Click to edit backend URL"
            >
              <span
                style={{
                  width: '8px',
                  height: '8px',
                  borderRadius: '50%',
                  background: connected ? '#10B981' : '#EF4444',
                  display: 'inline-block',
                }}
              ></span>
              Backend: <strong style={{ color: '#fff', fontFamily: 'JetBrains Mono, monospace' }}>{backendUrl}</strong>
              <span style={{ fontSize: '10px', color: '#38BDF8', textDecoration: 'underline' }}>Edit</span>
            </span>
          )}
          <span>|</span>
          <span id="sys-telemetry">
            {connected
              ? `WebSocket: Connected (Loop: ${telemetry.total_loop_ms || 14}ms)`
              : 'Connecting WebSocket...'}
          </span>
        </div>
      </header>

      {/* Hardware Camera Selector & View Controls (Config Bar) */}
      <div className="config-bar">
        <div className="config-group">
          <span className="config-label">📷 Cam 0:</span>
          <select
            id="select-cam0"
            value={selectedCam0}
            onChange={(e) => setSelectedCam0(Number(e.target.value))}
          >
            {availableCameras.length === 0 ? (
              <option value={0}>Camera Index 0 (Primary)</option>
            ) : (
              availableCameras.map((cam) => (
                <option key={`c0-${cam.index}`} value={cam.index}>
                  {cam.name} ({cam.resolution})
                </option>
              ))
            )}
          </select>

          <span className="config-label">📷 Cam 1:</span>
          <select
            id="select-cam1"
            value={selectedCam1}
            onChange={(e) => setSelectedCam1(Number(e.target.value))}
          >
            {availableCameras.length === 0 ? (
              <option value={3}>Camera Index 3 (Secondary / ACER)</option>
            ) : (
              availableCameras.map((cam) => (
                <option key={`c1-${cam.index}`} value={cam.index}>
                  {cam.name} ({cam.resolution})
                </option>
              ))
            )}
          </select>

          <button className="btn-primary" onClick={() => applyCameraSwitch()}>
            {isSwitching ? 'Switching...' : 'Apply Switch'}
          </button>
          <button
            className="btn-toggle"
            onClick={() => applyCameraSwitch(0, 3)}
            title="External C920 + Built-in ACER"
          >
            ⚡ Dual Cam (0+3)
          </button>
          <button
            className="btn-toggle"
            onClick={() => applyCameraSwitch(0, 0)}
            title="Mirror Camera 0 to both"
          >
            🪞 Mirror Cam 0
          </button>
          <button
            className="btn-toggle"
            onClick={() => loadAvailableCameras(true)}
            title="Refresh device scan"
          >
            🔄 Refresh
          </button>
          <span id="switch-status" style={{ fontSize: '11px', color: 'var(--accent)' }}>
            {switchStatus}
          </span>
        </div>

        <div className="config-group">
          <span className="config-label">Layout:</span>
          <button
            className={`btn-toggle ${layout === 'dual' ? 'active' : ''}`}
            onClick={() => setLayout('dual')}
          >
            Dual View
          </button>
          <button
            className={`btn-toggle ${layout === 'single-cam-0' ? 'active' : ''}`}
            onClick={() => setLayout('single-cam-0')}
          >
            Cam 0 Only
          </button>
          <button
            className={`btn-toggle ${layout === 'single-cam-1' ? 'active' : ''}`}
            onClick={() => setLayout('single-cam-1')}
          >
            Cam 1 Only
          </button>
          <button
            className={`btn-toggle ${isClientWebcamActive ? 'active' : ''}`}
            onClick={toggleClientWebcams}
            style={{
              borderColor: '#38BDF8',
              color: isClientWebcamActive ? '#0F172A' : '#38BDF8',
              fontWeight: 600,
            }}
          >
            {isClientWebcamActive ? '⏹ Stop My Webcam' : '🎥 Stream My Webcam'}
          </button>
        </div>
      </div>

      {/* Camera Feeds matching localhost */}
      <div className={`grid-cameras ${layout !== 'dual' ? layout : ''}`} id="camera-grid">
        <div className="card card-cam0">
          <div className="card-header">
            <span id="cam0-label">CAMERA 0 (c0)</span>
            <span className="badge" id="cam0-fps">
              {cam0Fps} FPS
            </span>
          </div>
          <div className="feed-container">
            <img
              id="stream-img-0"
              src={`${getApiUrl('/api/cameras/stream/cam_0')}?t=${streamTimestamp}`}
              alt="Camera 0 Stream"
              onError={(e: any) => {
                setTimeout(() => {
                  if (e.target) e.target.src = `${getApiUrl('/api/cameras/stream/cam_0')}?t=${Date.now()}`;
                }, 1000);
              }}
            />
          </div>
        </div>

        <div className="card card-cam1">
          <div className="card-header">
            <span id="cam1-label">CAMERA 1 (c1)</span>
            <span className="badge" id="cam1-fps">
              {cam1Fps} FPS
            </span>
          </div>
          <div className="feed-container">
            <img
              id="stream-img-1"
              src={`${getApiUrl('/api/cameras/stream/cam_1')}?t=${streamTimestamp}`}
              alt="Camera 1 Stream"
              onError={(e: any) => {
                setTimeout(() => {
                  if (e.target) e.target.src = `${getApiUrl('/api/cameras/stream/cam_1')}?t=${Date.now()}`;
                }, 1000);
              }}
            />
          </div>
        </div>
      </div>

      {/* 4-Column Analytics Grid matching localhost */}
      <div className="grid-analytics">
        {/* Panel 1: Emotion Probability Distribution */}
        <div className="card" style={{ padding: '16px' }}>
          <h2 style={{ fontSize: '14px', marginBottom: '12px', fontWeight: 600 }}>
            System-Wide Observable Expression Distribution
          </h2>

          <div className="metrics-row">
            <div className="metric-pill">
              <div className="metric-title">ACTIVE FACES</div>
              <div className="metric-value" id="val-faces">
                {totalFaces}
              </div>
            </div>
            <div className="metric-pill">
              <div className="metric-title">DOMINANT</div>
              <div
                className="metric-value"
                id="val-emotion"
                style={{ color: 'var(--accent)', textTransform: 'uppercase' }}
              >
                {dominantEmotion}
              </div>
            </div>
            <div className="metric-pill">
              <div className="metric-title">ENGAGEMENT</div>
              <div className="metric-value" id="val-engagement">
                {engagementScore}%
              </div>
            </div>
            <div className="metric-pill">
              <div className="metric-title">UNKNOWN / AMBIG.</div>
              <div className="metric-value" id="val-unknown" style={{ color: 'var(--warning)' }}>
                {unknownCount}
              </div>
            </div>
          </div>

          <div id="emotion-bars">
            {['neutral', 'happy', 'sad', 'surprise', 'fear', 'disgust', 'anger', 'contempt'].map((e) => {
              const val = Math.round((emotions[e] || 0) * 100);
              const color = EMOTION_COLORS[e] || '#94A3B8';
              return (
                <div className="emotion-bar" key={e}>
                  <div className="emotion-info">
                    <span style={{ textTransform: 'uppercase' }}>{e}</span>
                    <span id={`pct-${e}`}>{val}%</span>
                  </div>
                  <div className="bar-bg">
                    <div
                      className="bar-fill"
                      id={`bar-${e}`}
                      style={{ width: `${val}%`, background: color }}
                    ></div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Panel 2: MediaPipe Facial Kinematics */}
        <div className="card" style={{ padding: '16px' }}>
          <h2 style={{ fontSize: '14px', marginBottom: '12px', fontWeight: 600 }}>
            MediaPipe FACS Kinematics (AU)
          </h2>
          <p style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '12px' }}>
            Observable facial muscle movement coefficients (decoupled from emotional inference):
          </p>

          {[
            { label: 'Smile Intensity (AU12)', key: 'smile', color: '#10B981' },
            { label: 'Brow Furrow (AU4)', key: 'brow_furrow', color: '#EF4444' },
            { label: 'Brow Raise (AU1+2)', key: 'brow_raise', color: '#FBBF24' },
            { label: 'Eye Widening (AU5)', key: 'eye_widen', color: '#38BDF8' },
            { label: 'Jaw Opening (AU26)', key: 'jaw_open', color: '#A855F7' },
            { label: 'Blink / Eye Closure', key: 'eye_blink', color: '#94A3B8' },
          ].map(({ label, key, color }) => {
            const val = Math.min(100, Math.round((blendshapes[key] || 0) * 100));
            return (
              <div className="kinematic-item" key={key}>
                <div className="kinematic-header">
                  <span>{label}</span>
                  <span>{val}%</span>
                </div>
                <div className="bar-bg">
                  <div className="bar-fill" style={{ width: `${val}%`, background: color }}></div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Panel 3: Hardware & Model Telemetry */}
        <div className="card" style={{ padding: '16px' }}>
          <h2 style={{ fontSize: '14px', marginBottom: '12px', fontWeight: 600 }}>
            Engine Latency & Telemetry
          </h2>
          <div style={{ fontSize: '12px', lineHeight: '2.0', fontFamily: 'JetBrains Mono, monospace' }}>
            <div>
              <b>MODEL:</b> <span style={{ color: '#C084FC' }}>EfficientNet-B0</span>
            </div>
            <div>
              <b>DETECTION:</b> <span id="tel-det-lat">{telemetry.detection_latency_ms || 4.2} ms</span>
            </div>
            <div>
              <b>INFERENCE:</b> <span id="tel-inf-lat">{telemetry.inference_latency_ms || 22.0} ms</span>
            </div>
            <div>
              <b>MEDIAPIPE:</b> <span id="tel-mp-lat">{telemetry.mediapipe_latency_ms || 12.0} ms</span>
            </div>
            <div>
              <b>TOTAL LOOP:</b> <span id="tel-loop-lat">{telemetry.total_loop_ms || 13.8} ms</span>
            </div>
            <div style={{ borderTop: '1px solid var(--border)', margin: '6px 0' }}></div>
            <div>
              <b>CAM 0 FRAMES:</b> <span id="tel-c0-frames">{cam0Frames}</span>
            </div>
            <div>
              <b>CAM 1 FRAMES:</b> <span id="tel-c1-frames">{cam1Frames}</span>
            </div>
            <div>
              <b>CPU USAGE:</b> <span id="tel-cpu">{systemStats.cpu_percent || 0}%</span>
            </div>
            <div>
              <b>RAM USAGE:</b> <span id="tel-ram">{systemStats.memory_percent || 0}%</span>
            </div>
          </div>
        </div>

        {/* Panel 4: Affect Alerts Sidebar */}
        <div className="card" style={{ padding: '16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <h2 style={{ fontSize: '14px', fontWeight: 600 }}>Real-Time Safety & Affect Alerts</h2>
            <span
              className={`badge ${alerts.length > 0 ? 'badge-alert' : 'badge-normal'}`}
              id="alerts-count-badge"
            >
              {alerts.length > 0 ? `${alerts.length} ACTIVE ALERTS` : 'NOMINAL'}
            </span>
          </div>
          <div id="alerts-container">
            {alerts.length === 0 ? (
              <div className="alert-empty">
                ✓ No active alerts detected. Monitoring for prolonged negative affect (&gt;10s).
              </div>
            ) : (
              alerts.map((alt, idx) => (
                <div className="alert-card" key={idx}>
                  <div className="alert-card-title">
                    <span>⚠️ Prolonged Sadness Detected</span>
                  </div>
                  <div className="alert-card-msg">{alt.message}</div>
                  <div className="alert-card-meta">
                    Track: {alt.track_id} • Duration: {alt.duration_seconds}s
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Disclaimer Banner matching localhost */}
      <div className="disclaimer-banner">
        <b>Scientific & Clinical Disclaimer:</b> Observable facial muscle configurations and FACS kinematic parameters
        detected by this system are quantitative approximations of surface landmark geometry. They do not constitute
        verified clinical diagnoses or direct internal psychological emotional states. Prolonged sadness indicators
        are operational heuristics for wellness tracking.
      </div>
    </div>
  );
}
