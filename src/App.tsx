import { useState, useEffect, useRef, useCallback } from 'react';
import { io, Socket } from 'socket.io-client';
import { motion, AnimatePresence } from 'framer-motion';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Stars, Grid, Text, Box, Line, Trail, Float, PointMaterial, Points } from '@react-three/drei';
import * as THREE from 'three';
import { 
  Play, Pause, Camera, Activity, Zap, Shield, AlertTriangle, 
  CheckCircle, Database, Clock, BarChart3, Eye, Video,
  RefreshCw, Box as BoxIcon, Cpu
} from 'lucide-react';
import { Toaster, toast } from 'sonner';
import './styles/new.css';

// Types
interface FrameResult {
  frame_id: number;
  timestamp: number;
  fps: number;
  processing_time: number;
  slam_initialized: boolean;
  num_tracked: number;
  tracking_quality: number;
  degradation_detected: boolean;
  degradation_type: string;
  healing_active: boolean;
  confidence: number;
  pose: number[][];
  num_gaussians: number;
  output_image: string;
  reconstructed_image?: string;
  rendered_view: string;
  psnr?: number;
  ssim?: number;
  ate_mean?: number;
  ate_rmse?: number;
}

// WebSocket Service
class WSService {
  socket: Socket | null = null;
  onFrameResult: ((result: FrameResult) => void) | null = null;
  onConnect: (() => void) | null = null;
  onDisconnect: (() => void) | null = null;
  
  connect(url: string = 'http://localhost:5000') {
    this.socket = io(url, { 
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionAttempts: 5,
      timeout: 10000
    });
    
    this.socket.on('connect', () => {
      console.log('Connected to server');
      this.onConnect?.();
    });
    
    this.socket.on('disconnect', () => {
      console.log('Disconnected from server');
      this.onDisconnect?.();
    });
    
    this.socket.on('frame_result', (data) => {
      this.onFrameResult?.(data);
    });
  }
  
  disconnect() { this.socket?.disconnect(); }
  emit(event: string, data?: any) { this.socket?.emit(event, data); }
  isConnected() { return this.socket?.connected || false; }
}

const ws = new WSService();

// ==================== 3D COMPONENTS ====================

// Animated Gaussian Particles
function GaussianParticles({ count = 200 }: { count?: number }) {
  const meshRef = useRef<THREE.Points>(null);
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 10;
    positions[i * 3 + 1] = (Math.random() - 0.5) * 10;
    positions[i * 3 + 2] = (Math.random() - 0.5) * 10;
  }

  useFrame((state) => {
    if (meshRef.current) {
      meshRef.current.rotation.y = state.clock.elapsedTime * 0.1;
      meshRef.current.rotation.x = Math.sin(state.clock.elapsedTime * 0.05) * 0.1;
    }
  });

  return (
    <Points ref={meshRef} positions={positions} stride={3} frustumCulled={false}>
      <PointMaterial
        transparent
        color="#00d4ff"
        size={0.15}
        sizeAttenuation
        depthWrite={false}
        blending={THREE.AdditiveBlending}
        opacity={0.8}
      />
    </Points>
  );
}

// Camera Frustum Visualization
function CameraFrustum({ pose }: { pose?: number[][] }) {
  const groupRef = useRef<THREE.Group>(null);
  
  useFrame(() => {
    if (groupRef.current && pose) {
      const matrix = new THREE.Matrix4();
      const flat = pose.flat();
      matrix.set(
        flat[0], flat[1], flat[2], flat[3],
        flat[4], flat[5], flat[6], flat[7],
        flat[8], flat[9], flat[10], flat[11],
        flat[12], flat[13], flat[14], flat[15]
      );
      groupRef.current.position.setFromMatrixPosition(matrix);
      groupRef.current.rotation.setFromRotationMatrix(matrix);
    }
  });

  return (
    <group ref={groupRef}>
      {/* Camera body */}
      <Box args={[0.3, 0.2, 0.4]}>
        <meshStandardMaterial color="#00d4ff" emissive="#00d4ff" emissiveIntensity={0.5} />
      </Box>
      {/* Frustum lines */}
      <Line
        points={[[0,0,0], [1,0.75,2], [1,-0.75,2], [-1,-0.75,2], [-1,0.75,2], [0,0,0]]}
        color="#00d4ff"
        lineWidth={2}
      />
      <Line points={[[1,0.75,2], [1,-0.75,2]]} color="#00d4ff" lineWidth={1} />
      <Line points={[[-1,0.75,2], [-1,-0.75,2]]} color="#00d4ff" lineWidth={1} />
      <Line points={[[1,0.75,2], [-1,0.75,2]]} color="#00d4ff" lineWidth={1} />
      <Line points={[[1,-0.75,2], [-1,-0.75,2]]} color="#00d4ff" lineWidth={1} />
    </group>
  );
}

// Trajectory Path
function TrajectoryPath({ positions }: { positions: THREE.Vector3[] }) {
  if (positions.length < 2) return null;
  
  return (
    <Trail
      width={0.1}
      color="#a855f7"
      length={positions.length}
      decay={1}
      attenuation={(width) => width}
    >
      <Line points={positions.map(p => [p.x, p.y, p.z])} color="#a855f7" lineWidth={3} />
    </Trail>
  );
}

// Floating Metrics
function FloatingMetrics({ fps, gaussians }: { fps: number; gaussians: number }) {
  return (
    <Float speed={2} rotationIntensity={0.5} floatIntensity={0.5}>
      <group position={[-4, 3, 0]}>
        <Text
          color="#00d4ff"
          fontSize={0.3}
          anchorX="left"
          anchorY="middle"
        >
          FPS: {fps.toFixed(1)}
        </Text>
        <Text
          position={[0, -0.5, 0]}
          color="#a855f7"
          fontSize={0.25}
          anchorX="left"
          anchorY="middle"
        >
          Gaussians: {gaussians}
        </Text>
      </group>
    </Float>
  );
}

// Dynamic Grid Floor
function DynamicGrid() {
  const gridRef = useRef<THREE.GridHelper>(null);
  
  useFrame((state) => {
    if (gridRef.current) {
      gridRef.current.position.z = (state.clock.elapsedTime * 2) % 10 - 5;
    }
  });

  return (
    <>
      <Grid
        position={[0, -2, 0]}
        args={[20, 20]}
        cellSize={1}
        cellThickness={0.5}
        cellColor="#00d4ff"
        sectionSize={5}
        sectionThickness={1}
        sectionColor="#a855f7"
        fadeDistance={25}
        fadeStrength={1}
        infiniteGrid
      />
      <gridHelper ref={gridRef} args={[20, 20, '#00d4ff', '#1a1a2e']} position={[0, -2, 0]} />
    </>
  );
}

// Healing Effect
function HealingEffect({ active }: { active: boolean }) {
  const particlesRef = useRef<THREE.Points>(null);
  const [time, setTime] = useState(0);
  
  useFrame((state) => {
    setTime(state.clock.elapsedTime);
    if (particlesRef.current && active) {
      particlesRef.current.rotation.y += 0.02;
      particlesRef.current.scale.setScalar(1 + Math.sin(state.clock.elapsedTime * 3) * 0.1);
    }
  });

  if (!active) return null;

  const particleCount = 100;
  const positions = new Float32Array(particleCount * 3);
  for (let i = 0; i < particleCount; i++) {
    const angle = (i / particleCount) * Math.PI * 2;
    const radius = 2 + Math.random();
    positions[i * 3] = Math.cos(angle) * radius;
    positions[i * 3 + 1] = Math.sin(time + i) * 0.5;
    positions[i * 3 + 2] = Math.sin(angle) * radius;
  }

  return (
    <Points ref={particlesRef} positions={positions} stride={3}>
      <PointMaterial
        color="#22c55e"
        size={0.1}
        transparent
        opacity={0.8}
        blending={THREE.AdditiveBlending}
      />
    </Points>
  );
}

// Main 3D Scene
function Scene3D({ frameResult }: { frameResult: FrameResult | null }) {
  const [trajectory, setTrajectory] = useState<THREE.Vector3[]>([]);
  
  useEffect(() => {
    if (frameResult?.pose) {
      const pose = frameResult.pose;
      const pos = new THREE.Vector3(pose[0][3], pose[1][3], pose[2][3]);
      setTrajectory(prev => [...prev.slice(-50), pos]);
    }
  }, [frameResult]);

  return (
    <Canvas camera={{ position: [5, 5, 5], fov: 60 }}>
      <color attach="background" args={['#0a0a0f']} />
      <ambientLight intensity={0.3} />
      <pointLight position={[10, 10, 10]} intensity={1} color="#00d4ff" />
      <pointLight position={[-10, -10, -10]} intensity={0.5} color="#a855f7" />
      
      <Stars radius={100} depth={50} count={5000} factor={4} saturation={0} fade speed={1} />
      
      <DynamicGrid />
      
      <GaussianParticles count={frameResult?.num_gaussians || 500} />
      
      <CameraFrustum pose={frameResult?.pose} />
      
      {trajectory.length > 1 && <TrajectoryPath positions={trajectory} />}
      
      <FloatingMetrics 
        fps={frameResult?.fps || 0} 
        gaussians={frameResult?.num_gaussians || 0} 
      />
      
      <HealingEffect active={frameResult?.healing_active || false} />
      
      <OrbitControls 
        enablePan 
        enableZoom 
        enableRotate 
        autoRotate 
        autoRotateSpeed={0.5}
      />
    </Canvas>
  );
}

// ==================== UI COMPONENTS ====================

const StatusDot = ({ status }: { status: 'connected' | 'disconnected' | 'running' | 'stopped' | 'healing' | 'error' }) => {
  const colors = {
    connected: 'bg-emerald-500 shadow-emerald-500/50',
    disconnected: 'bg-red-500 shadow-red-500/50',
    running: 'bg-emerald-500 shadow-emerald-500/50',
    stopped: 'bg-gray-500',
    healing: 'bg-cyan-500 shadow-cyan-500/50 animate-pulse',
    error: 'bg-red-500 shadow-red-500/50 animate-pulse'
  };
  return <span className={`inline-block w-2.5 h-2.5 rounded-full ${colors[status]}`} />;
};

const MetricCard = ({ label, value, unit, icon: Icon, color }: any) => {
  const colorMap: Record<string, string> = {
    cyan: 'from-cyan-500/20 to-blue-500/10 border-cyan-500/30 text-cyan-400',
    green: 'from-emerald-500/20 to-green-500/10 border-emerald-500/30 text-emerald-400',
    purple: 'from-purple-500/20 to-violet-500/10 border-purple-500/30 text-purple-400',
    orange: 'from-orange-500/20 to-amber-500/10 border-orange-500/30 text-orange-400',
    red: 'from-red-500/20 to-rose-500/10 border-red-500/30 text-red-400'
  };
  
  return (
    <motion.div 
      className={`metric-card ${colorMap[color] || colorMap.cyan}`}
      whileHover={{ scale: 1.02 }}
      whileTap={{ scale: 0.98 }}
    >
      <div className="flex items-center justify-between">
        <div>
          <p className="text-xs uppercase tracking-wider opacity-70">{label}</p>
          <p className="text-2xl font-bold mt-1">
            {value}
            {unit && <span className="text-sm ml-1 opacity-70">{unit}</span>}
          </p>
        </div>
        <div className="p-2 rounded-lg bg-white/10">
          <Icon className="w-5 h-5" />
        </div>
      </div>
    </motion.div>
  );
};

const VideoPanel = ({ 
  title, 
  children,
  isLive = false,
  status = 'idle'
}: { 
  title: string; 
  children: React.ReactNode;
  isLive?: boolean;
  status?: 'idle' | 'active' | 'healing' | 'error';
}) => (
  <motion.div 
    className={`video-panel ${status === 'healing' ? 'healing' : ''} ${status === 'error' ? 'error' : ''}`}
    initial={{ opacity: 0, y: 20 }}
    animate={{ opacity: 1, y: 0 }}
    transition={{ duration: 0.3 }}
  >
    <div className="video-panel-header">
      <div className="flex items-center gap-2">
        <Video className="w-4 h-4" />
        <span className="font-medium">{title}</span>
      </div>
      <div className="flex items-center gap-2">
        {isLive && <span className="live-badge">LIVE</span>}
        {status === 'healing' && <span className="healing-badge">HEALING</span>}
        {status === 'error' && <span className="error-badge">ERROR</span>}
      </div>
    </div>
    <div className="video-panel-content">
      {children}
    </div>
  </motion.div>
);

// ==================== MAIN APP ====================

function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [activeTab, setActiveTab] = useState<'live' | 'scene' | 'analytics'>('live');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [frameResult, setFrameResult] = useState<FrameResult | null>(null);
  const [localVideoReady, setLocalVideoReady] = useState(false);
  const [fpsHistory, setFpsHistory] = useState<number[]>([]);
  const [latencyHistory, setLatencyHistory] = useState<number[]>([]);
  const [trackingHistory, setTrackingHistory] = useState<number[]>([]);
  
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const frameCount = useRef(0);
  
  // Connect WebSocket
  useEffect(() => {
    ws.onConnect = () => {
      setIsConnected(true);
      toast.success('Connected to Digital Twin Server');
      ws.emit('init_system', { config: {} });
    };
    
    ws.onDisconnect = () => {
      setIsConnected(false);
      toast.error('Disconnected from server');
    };
    
    ws.onFrameResult = (result) => {
      setFrameResult(result);
      setFpsHistory(prev => [...prev.slice(-50), result.fps]);
      setLatencyHistory(prev => [...prev.slice(-50), result.processing_time * 1000]);
      setTrackingHistory(prev => [...prev.slice(-50), result.tracking_quality * 100]);
      
      if (result.healing_active) {
        toast.warning(`Self-healing: ${result.degradation_type}`, { duration: 2000 });
      }
    };
    
    ws.connect();
    return () => ws.disconnect();
  }, []);
  
  // Start camera - FULLY FIXED VERSION
  const startCamera = useCallback(async () => {
    try {
      setCameraError(null);
      setLocalVideoReady(false);
      
      // Request camera with specific constraints
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          width: { ideal: 640, min: 320 }, 
          height: { ideal: 480, min: 240 },
          frameRate: { ideal: 30, min: 15 }
        },
        audio: false
      });
      
      streamRef.current = stream;
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        
        // Set up event handlers before playing
        const video = videoRef.current;
        
        video.onloadedmetadata = () => {
          console.log('Video metadata loaded');
          video.play().catch(e => console.error('Play error:', e));
        };
        
        video.oncanplay = () => {
          console.log('Video can play');
          setLocalVideoReady(true);
        };
        
        video.onloadeddata = () => {
          console.log('Video data loaded');
          setLocalVideoReady(true);
        };
        
        // Fallback: if video doesn't trigger events, check manually
        setTimeout(() => {
          if (video.readyState >= 2 && !localVideoReady) {
            console.log('Fallback: Video ready state check');
            setLocalVideoReady(true);
          }
        }, 1000);
      }
      
      // Initialize system first via REST API, then start streaming
      try {
        const initResponse = await fetch('http://localhost:5000/api/system/init', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({})
        });
        const initData = await initResponse.json();
        console.log('System init:', initData);
        
        const startResponse = await fetch('http://localhost:5000/api/system/start', {
          method: 'POST'
        });
        const startData = await startResponse.json();
        console.log('System start:', startData);
      } catch (apiErr) {
        console.warn('API init failed, using WebSocket fallback:', apiErr);
        ws.emit('start_system');
      }
      
      ws.emit('start_stream');
      setIsRunning(true);
      
      // Start frame capture loop with shorter interval for smoother feed
      intervalRef.current = setInterval(() => {
        captureAndSendFrame();
      }, 66); // ~15fps
      
      toast.success('Camera started successfully');
      
    } catch (err: any) {
      console.error('Camera error:', err);
      setCameraError(err.message || 'Camera access denied');
      toast.error('Camera access denied. Starting demo mode...');
      startDemoMode();
    }
  }, []);
  
  // Capture and send frame - FIXED
  const captureAndSendFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) return;
    
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    
    // Check video is actually playing and has data
    if (!ctx || video.readyState < 2 || video.paused || video.ended) {
      return;
    }
    
    // Ensure canvas matches video dimensions
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
    }
    
    // Draw video frame to canvas
    try {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    } catch (e) {
      console.warn('Draw image failed:', e);
      return;
    }
    
    // Convert to blob and send via WebSocket
    canvas.toBlob((blob) => {
      if (blob && ws.isConnected()) {
        const reader = new FileReader();
        reader.onloadend = () => {
          const base64 = (reader.result as string).split(',')[1];
          // Use correct event name that backend expects
          ws.emit('process_frame_ws', { image: base64 });
        };
        reader.onerror = (e) => {
          console.error('FileReader error:', e);
        };
        reader.readAsDataURL(blob);
      }
    }, 'image/jpeg', 0.8);
  }, []);
  
  // Demo mode
  const startDemoMode = useCallback(() => {
    ws.emit('start_system');
    ws.emit('start_stream');
    setIsRunning(true);
    
    intervalRef.current = setInterval(() => {
      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext('2d')!;
      
      const hue = (frameCount.current * 2) % 360;
      const gradient = ctx.createLinearGradient(0, 0, 640, 480);
      gradient.addColorStop(0, `hsl(${hue}, 60%, 20%)`);
      gradient.addColorStop(1, `hsl(${(hue + 60) % 360}, 60%, 15%)`);
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 640, 480);
      
      const x1 = 320 + Math.sin(frameCount.current * 0.05) * 150;
      const y1 = 240 + Math.cos(frameCount.current * 0.03) * 100;
      
      ctx.fillStyle = '#00d4ff';
      ctx.shadowColor = '#00d4ff';
      ctx.shadowBlur = 20;
      ctx.beginPath();
      ctx.arc(x1, y1, 25, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      
      const x2 = 200 + Math.cos(frameCount.current * 0.04) * 80;
      ctx.fillStyle = '#ff00ff';
      ctx.shadowColor = '#ff00ff';
      ctx.shadowBlur = 15;
      ctx.fillRect(x2, 350, 60, 60);
      ctx.shadowBlur = 0;
      
      if (frameCount.current % 100 < 15) {
        const imageData = ctx.getImageData(0, 0, 640, 480);
        for (let i = 0; i < imageData.data.length; i += 4) {
          const noise = (Math.random() - 0.5) * 60;
          imageData.data[i] = Math.max(0, Math.min(255, imageData.data[i] + noise));
          imageData.data[i + 1] = Math.max(0, Math.min(255, imageData.data[i + 1] + noise));
          imageData.data[i + 2] = Math.max(0, Math.min(255, imageData.data[i + 2] + noise));
        }
        ctx.putImageData(imageData, 0, 0);
      }
      
      canvas.toBlob((blob) => {
        if (blob && ws.isConnected()) {
          const reader = new FileReader();
          reader.onloadend = () => {
            const base64 = (reader.result as string).split(',')[1];
            ws.emit('process_frame_ws', { image: base64 });
          };
          reader.readAsDataURL(blob);
        }
      }, 'image/jpeg', 0.8);
      
      frameCount.current++;
    }, 66);
    
    toast.info('Demo mode active - synthetic frames');
  }, []);
  
  // Stop
  const stopCamera = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    
    setLocalVideoReady(false);
    ws.emit('stop_stream');
    ws.emit('stop_system');
    setIsRunning(false);
    toast.info('Stream stopped');
  }, []);
  
  const getVideoStatus = () => {
    if (!isRunning) return 'idle';
    if (frameResult?.healing_active) return 'healing';
    if (frameResult?.degradation_detected) return 'error';
    return 'active';
  };
  
  return (
    <div className="app-container">
      <Toaster position="top-right" richColors />
      
      {/* Header */}
      <header className="app-header">
        <div className="header-content">
          <div className="logo-section">
            <div className="logo-icon">
              <Activity className="w-6 h-6" />
            </div>
            <div>
              <h1 className="app-title">Digital Twin</h1>
              <p className="app-subtitle">Self-Healing Perception System v3.0</p>
            </div>
          </div>
          
          <div className="header-controls">
            <div className="status-pill">
              <StatusDot status={isConnected ? 'connected' : 'disconnected'} />
              <span>{isConnected ? 'Online' : 'Offline'}</span>
            </div>
            
            <div className={`status-pill ${isRunning ? 'active' : ''}`}>
              <StatusDot status={isRunning ? 'running' : 'stopped'} />
              <span>{isRunning ? 'Running' : 'Stopped'}</span>
            </div>
            
            <motion.button
              onClick={isRunning ? stopCamera : startCamera}
              className={`control-btn ${isRunning ? 'stop' : 'start'}`}
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
            >
              {isRunning ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              {isRunning ? 'Stop' : 'Start'}
            </motion.button>
          </div>
        </div>
      </header>
      
      {/* Main Content */}
      <main className="main-content">
        {/* Tabs */}
        <div className="tabs">
          <motion.button 
            className={`tab ${activeTab === 'live' ? 'active' : ''}`}
            onClick={() => setActiveTab('live')}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
          >
            <Camera className="w-4 h-4" />
            Live View
          </motion.button>
          <motion.button 
            className={`tab ${activeTab === 'scene' ? 'active' : ''}`}
            onClick={() => setActiveTab('scene')}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
          >
            <BoxIcon className="w-4 h-4" />
            3D Scene
          </motion.button>
          <motion.button 
            className={`tab ${activeTab === 'analytics' ? 'active' : ''}`}
            onClick={() => setActiveTab('analytics')}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
          >
            <BarChart3 className="w-4 h-4" />
            Analytics
          </motion.button>
        </div>
        
        <AnimatePresence mode="wait">
          {/* LIVE VIEW TAB */}
          {activeTab === 'live' && (
            <motion.div
              key="live"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="content-area"
            >
              {/* Metrics */}
              <div className="metrics-grid">
                <MetricCard label="FPS" value={frameResult?.fps.toFixed(1) || '0.0'} icon={Zap} color="cyan" />
                <MetricCard label="Latency" value={frameResult ? (frameResult.processing_time * 1000).toFixed(0) : '0'} unit="ms" icon={Clock} color="purple" />
                <MetricCard label="Gaussians" value={frameResult?.num_gaussians.toLocaleString() || '0'} icon={Database} color="green" />
                <MetricCard label="Features" value={frameResult?.num_tracked || 0} icon={Eye} color="orange" />
                <MetricCard label="Quality" value={frameResult ? (frameResult.tracking_quality * 100).toFixed(0) : '0'} unit="%" icon={CheckCircle} color={frameResult && frameResult.tracking_quality > 0.7 ? 'green' : 'cyan'} />
                <MetricCard label="Health" value={frameResult?.healing_active ? 'HEALING' : 'OK'} icon={frameResult?.healing_active ? AlertTriangle : Shield} color={frameResult?.healing_active ? 'red' : 'green'} />
                <MetricCard label="PSNR" value={frameResult?.psnr?.toFixed(1) || '0.0'} unit="dB" icon={BarChart3} color="purple" />
                <MetricCard label="SSIM" value={frameResult?.ssim?.toFixed(3) || '0.000'} icon={Activity} color="green" />
              </div>
              
              {cameraError && (
                <div className="error-banner">
                  <AlertTriangle className="w-5 h-5" />
                  <span>Camera error: {cameraError}. Using demo mode.</span>
                </div>
              )}
              
              {/* Video Feeds Grid */}
              <div className="video-grid">
                {/* CAMERA FEED - FIXED */}
                <VideoPanel title="Camera Feed" isLive={isRunning} status={getVideoStatus()}>
                  <div className="camera-container">
                    {/* ACTUAL VIDEO ELEMENT - NOW PROPERLY VISIBLE */}
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      style={{
                        width: '100%',
                        height: '100%',
                        objectFit: 'cover',
                        display: localVideoReady ? 'block' : 'none'
                      }}
                    />
                    
                    {/* Placeholder when no camera */}
                    {!localVideoReady && (
                      <div className="camera-placeholder">
                        <Camera className="w-16 h-16 mb-4 opacity-50" />
                        <p className="text-lg font-medium">Camera Not Active</p>
                        <p className="text-sm opacity-60 mt-2">Click Start to begin streaming</p>
                        {isRunning && !localVideoReady && (
                          <div className="mt-4 flex items-center gap-2 text-cyan-400">
                            <RefreshCw className="w-4 h-4 animate-spin" />
                            <span>Initializing...</span>
                          </div>
                        )}
                      </div>
                    )}
                    
                    {/* Scanlines overlay */}
                    <div className="scanlines" />
                    
                    {/* Corner brackets */}
                    <div className="corner-bracket top-left" />
                    <div className="corner-bracket top-right" />
                    <div className="corner-bracket bottom-left" />
                    <div className="corner-bracket bottom-right" />
                  </div>
                </VideoPanel>
                
                {/* Processed Output */}
                <VideoPanel title="Processed Output" isLive={isRunning} status={getVideoStatus()}>
                  {frameResult?.output_image ? (
                    <img 
                      src={`data:image/jpeg;base64,${frameResult.output_image}`} 
                      alt="Processed"
                      className="video-image"
                    />
                  ) : (
                    <div className="video-placeholder">
                      <Cpu className="w-12 h-12 mb-3 opacity-50" />
                      <p>Waiting for processing...</p>
                    </div>
                  )}
                </VideoPanel>
                
                {/* 3D Digital Twin */}
                <VideoPanel title="3D Digital Twin (Gaussian Splatting)" isLive={isRunning}>
                  {frameResult?.rendered_view ? (
                    <img 
                      src={`data:image/jpeg;base64,${frameResult.rendered_view}`} 
                      alt="3D Twin"
                      className="video-image"
                    />
                  ) : (
                    <div className="video-placeholder">
                      <BoxIcon className="w-12 h-12 mb-3 opacity-50" />
                      <p>3D reconstruction...</p>
                    </div>
                  )}
                </VideoPanel>
                
                {/* Reconstructed (if healing) */}
                {frameResult?.reconstructed_image && (
                  <VideoPanel title="Self-Healed Output" isLive={isRunning} status="healing">
                    <img 
                      src={`data:image/jpeg;base64,${frameResult.reconstructed_image}`} 
                      alt="Reconstructed"
                      className="video-image"
                    />
                  </VideoPanel>
                )}
              </div>
              
              {/* Hidden canvas for frame capture */}
              <canvas ref={canvasRef} style={{ display: 'none' }} />
            </motion.div>
          )}
          
          {/* 3D SCENE TAB */}
          {activeTab === 'scene' && (
            <motion.div
              key="scene"
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="scene-container"
            >
              <div className="scene-info">
                <h3 className="scene-title">
                  <BoxIcon className="w-5 h-5" />
                  Interactive 3D Scene
                </h3>
                <p className="scene-description">
                  Real-time Gaussian visualization with camera pose tracking. 
                  Drag to rotate, scroll to zoom.
                </p>
              </div>
              <div className="scene-canvas-wrapper">
                <Scene3D frameResult={frameResult} />
              </div>
              
              {/* Scene Stats */}
              <div className="scene-stats">
                <div className="scene-stat">
                  <span className="scene-stat-label">Camera X</span>
                  <span className="scene-stat-value">{frameResult?.pose?.[0]?.[3]?.toFixed(3) || '0.000'} m</span>
                </div>
                <div className="scene-stat">
                  <span className="scene-stat-label">Camera Y</span>
                  <span className="scene-stat-value">{frameResult?.pose?.[1]?.[3]?.toFixed(3) || '0.000'} m</span>
                </div>
                <div className="scene-stat">
                  <span className="scene-stat-label">Camera Z</span>
                  <span className="scene-stat-value">{frameResult?.pose?.[2]?.[3]?.toFixed(3) || '0.000'} m</span>
                </div>
                <div className="scene-stat">
                  <span className="scene-stat-label">Active Gaussians</span>
                  <span className="scene-stat-value">{frameResult?.num_gaussians?.toLocaleString() || '0'}</span>
                </div>
              </div>
            </motion.div>
          )}
          
          {/* ANALYTICS TAB */}
          {activeTab === 'analytics' && (
            <motion.div
              key="analytics"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="content-area"
            >
              <div className="charts-grid">
                <div className="chart-card">
                  <h4 className="chart-title">FPS History</h4>
                  <LiveChart data={fpsHistory} color="#00d4ff" label="FPS" />
                </div>
                <div className="chart-card">
                  <h4 className="chart-title">Latency (ms)</h4>
                  <LiveChart data={latencyHistory} color="#a855f7" label="ms" />
                </div>
                <div className="chart-card">
                  <h4 className="chart-title">Tracking Quality (%)</h4>
                  <LiveChart data={trackingHistory} color="#22c55e" label="%" />
                </div>
              </div>
              
              <div className="stats-card">
                <h3 className="stats-title">
                  <Activity className="w-5 h-5" />
                  System Statistics
                </h3>
                <div className="stats-grid">
                  <div className="stat-item">
                    <span className="stat-label">Total Frames</span>
                    <span className="stat-value">{frameResult?.frame_id || 0}</span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">SLAM Status</span>
                    <span className={`stat-value ${frameResult?.slam_initialized ? 'text-green-400' : 'text-yellow-400'}`}>
                      {frameResult?.slam_initialized ? 'Initialized' : 'Initializing...'}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Degradations</span>
                    <span className="stat-value text-red-400">
                      {frameResult?.degradation_detected ? frameResult.degradation_type : 'None'}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">ATE RMSE</span>
                    <span className="stat-value">{frameResult?.ate_rmse?.toFixed(4) || '0.0000'} m</span>
                  </div>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

// Live Chart Component
function LiveChart({ data, color, label }: { data: number[]; color: string; label: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || data.length < 2) return;
    
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
    
    const w = rect.width;
    const h = rect.height;
    
    ctx.clearRect(0, 0, w, h);
    
    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const y = (h / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    
    // Line
    const displayData = data.slice(-50);
    const maxVal = Math.max(...displayData, 1);
    const minVal = Math.min(...displayData, 0);
    const range = maxVal - minVal || 1;
    
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    
    displayData.forEach((val, i) => {
      const x = (i / Math.max(displayData.length - 1, 1)) * w;
      const y = h - ((val - minVal) / range) * h * 0.8 - h * 0.1;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    
    ctx.stroke();
    
    // Fill
    const gradient = ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, color + '40');
    gradient.addColorStop(1, color + '00');
    ctx.fillStyle = gradient;
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fill();
    
    // Label
    ctx.fillStyle = color;
    ctx.font = 'bold 11px sans-serif';
    const current = displayData[displayData.length - 1];
    ctx.fillText(`${label}: ${current?.toFixed(1) || 0}`, 8, 16);
  }, [data, color, label]);
  
  return <canvas ref={canvasRef} className="chart-canvas" />;
}

export default App;
