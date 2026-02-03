import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { io, Socket } from 'socket.io-client';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Stars, Grid, Sphere, Line, PointMaterial, Points } from '@react-three/drei';
import { motion, AnimatePresence } from 'framer-motion';
import * as THREE from 'three';
import { 
  Play, Pause, Camera, Activity, Zap, Shield, AlertTriangle, 
  CheckCircle, Database, Clock, Layers,
  Maximize2, Minimize2, Settings, BarChart3, Eye, Cpu,
  MapPin, Box as BoxIcon, Sparkles, Scan
} from 'lucide-react';
import { Toaster, toast } from 'sonner';

// ==================== TYPES ====================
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
}



// ==================== WEBSOCKET SERVICE ====================
class WebSocketService {
  socket: Socket | null = null;
  onFrameResult: ((result: FrameResult) => void) | null = null;
  onConnect: (() => void) | null = null;
  onDisconnect: (() => void) | null = null;
  
  connect(url: string = 'http://localhost:5000') {
    this.socket = io(url, { 
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionAttempts: 5
    });
    
    this.socket.on('connect', () => this.onConnect?.());
    this.socket.on('disconnect', () => this.onDisconnect?.());
    this.socket.on('frame_result', (data) => this.onFrameResult?.(data));
  }
  
  disconnect() { this.socket?.disconnect(); }
  emit(event: string, data?: any) { this.socket?.emit(event, data); }
  isConnected() { return this.socket?.connected || false; }
}

const wsService = new WebSocketService();

// ==================== 3D COMPONENTS ====================
function GaussianPointCloud({ count = 500, pose }: { count?: number; pose: number[][] | null }) {
  const points = useMemo(() => {
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      positions[i3] = (Math.random() - 0.5) * 10;
      positions[i3 + 1] = (Math.random() - 0.5) * 5;
      positions[i3 + 2] = (Math.random() - 0.5) * 10;
      
      const color = new THREE.Color();
      color.setHSL(Math.random() * 0.2 + 0.5, 0.8, 0.6);
      colors[i3] = color.r;
      colors[i3 + 1] = color.g;
      colors[i3 + 2] = color.b;
    }
    
    return { positions, colors };
  }, [count]);
  
  const meshRef = useRef<THREE.Points>(null);
  
  useFrame((state) => {
    if (meshRef.current) {
      meshRef.current.rotation.y = state.clock.elapsedTime * 0.05;
      if (pose) {
        meshRef.current.position.x = pose[0][3] * 0.5;
        meshRef.current.position.z = pose[2][3] * 0.5;
      }
    }
  });
  
  return (
    <Points ref={meshRef} positions={points.positions} colors={points.colors}>
      <PointMaterial size={0.08} vertexColors transparent opacity={0.8} sizeAttenuation />
    </Points>
  );
}

function CameraFrustum({ pose }: { pose: number[][] | null }) {
  const groupRef = useRef<THREE.Group>(null);
  
  useFrame(() => {
    if (groupRef.current && pose) {
      const position = new THREE.Vector3(pose[0][3] * 0.5, pose[1][3] * 0.5, pose[2][3] * 0.5);
      groupRef.current.position.copy(position);
      
      const rotation = new THREE.Matrix4();
      rotation.set(
        pose[0][0], pose[0][1], pose[0][2], 0,
        pose[1][0], pose[1][1], pose[1][2], 0,
        pose[2][0], pose[2][1], pose[2][2], 0,
        0, 0, 0, 1
      );
      groupRef.current.setRotationFromMatrix(rotation);
    }
  });
  
  const frustumPoints = useMemo(() => {
    return [
      [0, 0, 0],
      [-0.5, 0.3, 1],
      [0.5, 0.3, 1],
      [0, 0, 0],
      [-0.5, -0.3, 1],
      [0.5, -0.3, 1],
      [0, 0, 0],
    ].map(p => new THREE.Vector3(...p));
  }, []);
  
  return (
    <group ref={groupRef}>
      {/* Camera body */}
      <Sphere args={[0.1]}>
        <meshStandardMaterial color="#00d4ff" emissive="#00d4ff" emissiveIntensity={0.5} />
      </Sphere>
      
      {/* Frustum lines */}
      <Line points={frustumPoints} color="#00d4ff" lineWidth={2} />
      
      {/* Glow effect */}
      <pointLight color="#00d4ff" intensity={2} distance={3} />
    </group>
  );
}

function TrajectoryLine({ positions }: { positions: THREE.Vector3[] }) {
  const points = useMemo(() => positions, [positions]);
  
  return (
    <Line 
      points={points} 
      color="#ff00ff" 
      lineWidth={3}
      transparent
      opacity={0.6}
    />
  );
}

function Scene3D({ pose, trajectory }: { pose: number[][] | null; trajectory: THREE.Vector3[] }) {
  return (
    <Canvas camera={{ position: [5, 5, 5], fov: 60 }} style={{ background: 'linear-gradient(135deg, #0a0a1a 0%, #1a0a2e 100%)' }}>
      <ambientLight intensity={0.3} />
      <pointLight position={[10, 10, 10]} intensity={1} color="#ffffff" />
      <pointLight position={[-10, -10, -10]} intensity={0.5} color="#00d4ff" />
      
      <Stars radius={50} depth={50} count={1000} factor={4} saturation={0} fade speed={1} />
      
      <Grid 
        position={[0, -2, 0]} 
        args={[20, 20]} 
        cellSize={1} 
        cellThickness={0.5} 
        cellColor="#00d4ff"
        sectionSize={5}
        sectionThickness={1}
        sectionColor="#ff00ff"
        fadeDistance={25}
        fadeStrength={1}
        infiniteGrid
      />
      
      <GaussianPointCloud count={800} pose={pose} />
      <CameraFrustum pose={pose} />
      {trajectory.length > 1 && <TrajectoryLine positions={trajectory} />}
      
      <OrbitControls enablePan={true} enableZoom={true} enableRotate={true} />
    </Canvas>
  );
}

// ==================== UI COMPONENTS ====================
const GlassCard = ({ children, className = '', glow = false }: { children: React.ReactNode; className?: string; glow?: boolean }) => (
  <motion.div 
    initial={{ opacity: 0, y: 20 }}
    animate={{ opacity: 1, y: 0 }}
    className={`relative bg-slate-900/60 backdrop-blur-xl border border-white/10 rounded-2xl overflow-hidden ${className}`}
    style={glow ? { boxShadow: '0 0 40px rgba(0, 212, 255, 0.15), inset 0 1px 0 rgba(255,255,255,0.1)' } : {}}
  >
    <div className="absolute inset-0 bg-gradient-to-br from-white/5 to-transparent pointer-events-none" />
    {children}
  </motion.div>
);

const NeonBadge = ({ text, color = 'blue', pulse = false }: { text: string; color?: 'blue' | 'green' | 'red' | 'yellow' | 'purple' | 'cyan'; pulse?: boolean }) => {
  const colors: Record<string, string> = {
    blue: 'from-cyan-500 to-blue-600 shadow-cyan-500/50',
    cyan: 'from-cyan-400 to-cyan-600 shadow-cyan-500/50',
    green: 'from-emerald-500 to-green-600 shadow-emerald-500/50',
    red: 'from-red-500 to-rose-600 shadow-red-500/50',
    yellow: 'from-amber-500 to-yellow-600 shadow-amber-500/50',
    purple: 'from-violet-500 to-purple-600 shadow-violet-500/50',
  };
  
  return (
    <span className={`px-3 py-1 rounded-full text-xs font-bold bg-gradient-to-r ${colors[color]} text-white shadow-lg ${pulse ? 'animate-pulse' : ''}`}>
      {text}
    </span>
  );
};

const MetricValue = ({ value, label, unit = '', icon: Icon, trend, color = 'cyan' }: any) => {
  const colorClasses: Record<string, string> = {
    cyan: 'text-cyan-400',
    green: 'text-emerald-400',
    purple: 'text-purple-400',
    orange: 'text-orange-400',
    red: 'text-rose-400',
    yellow: 'text-yellow-400',
  };
  
  return (
    <div className="flex items-center gap-4 p-4">
      <div className={`p-3 rounded-xl bg-gradient-to-br from-white/10 to-white/5 ${colorClasses[color]}`}>
        <Icon className="w-6 h-6" />
      </div>
      <div>
        <p className="text-slate-400 text-xs uppercase tracking-wider">{label}</p>
        <div className="flex items-baseline gap-2">
          <span className={`text-2xl font-bold ${colorClasses[color]}`}>{value}</span>
          {unit && <span className="text-slate-500 text-sm">{unit}</span>}
        </div>
        {trend && (
          <span className={`text-xs ${trend > 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
            {trend > 0 ? '↑' : '↓'} {Math.abs(trend).toFixed(1)}%
          </span>
        )}
      </div>
    </div>
  );
};

const VideoFeed = ({ 
  title, 
  image, 
  status,
  overlay
}: { 
  title: string; 
  image: string | null; 
  status?: 'active' | 'warning' | 'error' | 'healing';
  overlay?: React.ReactNode;
}) => {
  const statusColors = {
    active: 'border-emerald-500/50 shadow-emerald-500/20',
    warning: 'border-amber-500/50 shadow-amber-500/20',
    error: 'border-rose-500/50 shadow-rose-500/20',
    healing: 'border-cyan-500/50 shadow-cyan-500/20',
  };
  
  return (
    <GlassCard className={`border-2 ${status ? statusColors[status] : 'border-white/10'}`} glow={status === 'healing'}>
      <div className="flex items-center justify-between px-4 py-3 border-b border-white/10">
        <h3 className="font-semibold text-sm text-slate-200">{title}</h3>
        {status === 'healing' && <NeonBadge text="HEALING ACTIVE" color="cyan" pulse />}
        {status === 'error' && <NeonBadge text="DEGRADED" color="red" pulse />}
        {status === 'active' && <NeonBadge text="LIVE" color="green" />}
      </div>
      <div className="relative aspect-video bg-black">
        {image ? (
          <>
            <img 
              src={`data:image/jpeg;base64,${image}`} 
              alt={title}
              className="w-full h-full object-contain"
            />
            {/* Scanline overlay */}
            <div className="absolute inset-0 pointer-events-none opacity-10"
              style={{
                background: 'repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.3) 2px, rgba(0,0,0,0.3) 4px)'
              }}
            />
            {/* Corner brackets */}
            <div className="absolute top-2 left-2 w-4 h-4 border-l-2 border-t-2 border-cyan-500/60" />
            <div className="absolute top-2 right-2 w-4 h-4 border-r-2 border-t-2 border-cyan-500/60" />
            <div className="absolute bottom-2 left-2 w-4 h-4 border-l-2 border-b-2 border-cyan-500/60" />
            <div className="absolute bottom-2 right-2 w-4 h-4 border-r-2 border-b-2 border-cyan-500/60" />
          </>
        ) : (
          <div className="flex flex-col items-center justify-center h-full text-slate-500">
            <Camera className="w-12 h-12 mb-2 opacity-50" />
            <span className="text-sm">Waiting for camera...</span>
          </div>
        )}
        {overlay}
      </div>
    </GlassCard>
  );
};

const LiveChart = ({ data, color = '#00d4ff', label }: { data: number[]; color?: string; label: string }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  useEffect(() => {
    if (!canvasRef.current || data.length < 2) return;
    
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    
    const w = canvas.width;
    const h = canvas.height;
    
    ctx.clearRect(0, 0, w, h);
    
    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 4; i++) {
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
      const x = (i / (Math.max(displayData.length - 1, 1))) * w;
      const y = h - ((val - minVal) / range) * h * 0.8 - h * 0.1;
      
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    
    ctx.stroke();
    
    // Fill
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = color + '20';
    ctx.fill();
    
    // Current value
    ctx.fillStyle = color;
    ctx.font = 'bold 12px sans-serif';
    const current = displayData[displayData.length - 1];
    ctx.fillText(`${label}: ${current?.toFixed(1) || 0}`, 10, 20);
    
  }, [data, color, label]);
  
  return <canvas ref={canvasRef} className="w-full h-24" />;
};

// ==================== MAIN APP ====================
function App() {
  // State
  const [isRunning, setIsRunning] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [activeTab, setActiveTab] = useState<'live' | 'analytics' | 'settings'>('live');
  const [isFullscreen, setIsFullscreen] = useState(false);
  
  // Frame data
  const [frameResult, setFrameResult] = useState<FrameResult | null>(null);
  
  // History for charts
  const [fpsHistory, setFpsHistory] = useState<number[]>([]);
  const [latencyHistory, setLatencyHistory] = useState<number[]>([]);
  const [trackingHistory, setTrackingHistory] = useState<number[]>([]);
  const [gaussianHistory, setGaussianHistory] = useState<number[]>([]);
  
  // 3D trajectory
  const [trajectory, setTrajectory] = useState<THREE.Vector3[]>([]);
  
  // Camera refs
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationRef = useRef<number | null>(null);
  const lastFrameTime = useRef<number>(0);
  
  // Connect WebSocket
  useEffect(() => {
    wsService.onConnect = () => {
      setIsConnected(true);
      toast.success('Connected to Digital Twin Server');
      wsService.emit('init_system', { config: {} });
    };
    
    wsService.onDisconnect = () => {
      setIsConnected(false);
      toast.error('Disconnected from server');
    };
    
    wsService.onFrameResult = (result) => {
      setFrameResult(result);
      setFpsHistory(prev => [...prev.slice(-60), result.fps]);
      setLatencyHistory(prev => [...prev.slice(-60), result.processing_time * 1000]);
      setTrackingHistory(prev => [...prev.slice(-60), result.tracking_quality * 100]);
      setGaussianHistory(prev => [...prev.slice(-60), result.num_gaussians]);
      
      // Update trajectory
      if (result.pose) {
        const pos = new THREE.Vector3(result.pose[0][3] * 0.5, result.pose[1][3] * 0.5, result.pose[2][3] * 0.5);
        setTrajectory(prev => [...prev.slice(-100), pos]);
      }
      
      if (result.healing_active) {
        toast.warning(`Self-healing: ${result.degradation_type}`, { duration: 2000 });
      }
    };
    
    wsService.connect();
    
    return () => wsService.disconnect();
  }, []);
  
  // Start camera stream
  const startStream = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, frameRate: 30 }
      });
      
      streamRef.current = stream;
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      
      wsService.emit('start_system');
      wsService.emit('start_stream');
      setIsRunning(true);
      
      // Capture frames at 15fps
      const capture = () => {
        const now = performance.now();
        if (now - lastFrameTime.current < 66) { // ~15fps
          animationRef.current = requestAnimationFrame(capture);
          return;
        }
        lastFrameTime.current = now;
        
        if (videoRef.current && canvasRef.current) {
          const video = videoRef.current;
          const canvas = canvasRef.current;
          const ctx = canvas.getContext('2d');
          
          if (ctx && video.readyState === 4) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);
            
            canvas.toBlob((blob) => {
              if (blob && wsService.isConnected()) {
                const reader = new FileReader();
                reader.onloadend = () => {
                  const base64 = (reader.result as string).split(',')[1];
                  wsService.emit('process_frame', { image: base64 });
                };
                reader.readAsDataURL(blob);
              }
            }, 'image/jpeg', 0.7);
          }
        }
        
        animationRef.current = requestAnimationFrame(capture);
      };
      
      capture();
      toast.success('Camera stream started');
      
    } catch (err) {
      toast.error('Camera access denied. Using demo mode.');
      // Start demo mode
      startDemoMode();
    }
  }, []);
  
  // Demo mode with synthetic frames
  const startDemoMode = useCallback(() => {
    wsService.emit('start_system');
    wsService.emit('start_stream');
    setIsRunning(true);
    
    let frameCount = 0;
    const demoCapture = () => {
      // Generate synthetic frame
      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext('2d')!;
      
      // Animated background
      const gradient = ctx.createLinearGradient(0, 0, 640, 480);
      gradient.addColorStop(0, `hsl(${frameCount % 360}, 50%, 20%)`);
      gradient.addColorStop(1, `hsl(${(frameCount + 60) % 360}, 50%, 10%)`);
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 640, 480);
      
      // Moving objects
      const x = 320 + Math.sin(frameCount * 0.05) * 150;
      const y = 240 + Math.cos(frameCount * 0.03) * 100;
      
      ctx.fillStyle = '#00d4ff';
      ctx.beginPath();
      ctx.arc(x, y, 30, 0, Math.PI * 2);
      ctx.fill();
      
      ctx.fillStyle = '#ff00ff';
      ctx.fillRect(100 + Math.sin(frameCount * 0.02) * 50, 350, 80, 60);
      
      // Add noise occasionally
      if (frameCount % 60 < 10) {
        const imageData = ctx.getImageData(0, 0, 640, 480);
        for (let i = 0; i < imageData.data.length; i += 4) {
          const noise = (Math.random() - 0.5) * 50;
          imageData.data[i] += noise;
          imageData.data[i + 1] += noise;
          imageData.data[i + 2] += noise;
        }
        ctx.putImageData(imageData, 0, 0);
      }
      
      canvas.toBlob((blob) => {
        if (blob && wsService.isConnected()) {
          const reader = new FileReader();
          reader.onloadend = () => {
            const base64 = (reader.result as string).split(',')[1];
            wsService.emit('process_frame', { image: base64 });
          };
          reader.readAsDataURL(blob);
        }
      }, 'image/jpeg', 0.7);
      
      frameCount++;
      animationRef.current = setTimeout(demoCapture, 100) as unknown as number;
    };
    
    demoCapture();
    toast.info('Demo mode active - synthetic frames');
  }, []);
  
  // Stop stream
  const stopStream = useCallback(() => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      clearTimeout(animationRef.current);
    }
    
    streamRef.current?.getTracks().forEach(t => t.stop());
    
    wsService.emit('stop_stream');
    wsService.emit('stop_system');
    setIsRunning(false);
    toast.info('Stream stopped');
  }, []);
  
  // Toggle fullscreen
  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen();
      setIsFullscreen(true);
    } else {
      document.exitFullscreen();
      setIsFullscreen(false);
    }
  };
  
  // Get video status
  const getVideoStatus = () => {
    if (!frameResult) return undefined;
    if (frameResult.healing_active) return 'healing';
    if (frameResult.degradation_detected) return 'error';
    if (isRunning) return 'active';
    return undefined;
  };
  
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-purple-950 text-white overflow-hidden">
      <Toaster position="top-right" richColors />
      
      {/* Animated background particles */}
      <div className="fixed inset-0 pointer-events-none overflow-hidden">
        {[...Array(20)].map((_, i) => (
          <motion.div
            key={i}
            className="absolute w-1 h-1 bg-cyan-500/30 rounded-full"
            initial={{ 
              x: Math.random() * window.innerWidth, 
              y: Math.random() * window.innerHeight 
            }}
            animate={{ 
              y: [null, -100],
              opacity: [0, 1, 0]
            }}
            transition={{ 
              duration: 5 + Math.random() * 5,
              repeat: Infinity,
              delay: Math.random() * 5
            }}
          />
        ))}
      </div>
      
      {/* Header */}
      <motion.header 
        initial={{ y: -100 }}
        animate={{ y: 0 }}
        className="relative z-50 border-b border-white/10 bg-slate-950/80 backdrop-blur-xl"
      >
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <motion.div 
                animate={{ rotate: 360 }}
                transition={{ duration: 20, repeat: Infinity, ease: 'linear' }}
                className="w-12 h-12 rounded-xl bg-gradient-to-br from-cyan-500 to-purple-600 flex items-center justify-center shadow-lg shadow-cyan-500/30"
              >
                <Sparkles className="w-6 h-6 text-white" />
              </motion.div>
              <div>
                <h1 className="text-2xl font-bold bg-gradient-to-r from-cyan-400 to-purple-400 bg-clip-text text-transparent">
                  Digital Twin
                </h1>
                <p className="text-xs text-slate-400">Self-Healing Perception System v2.0</p>
              </div>
            </div>
            
            <div className="flex items-center gap-4">
              {/* Status indicators */}
              <div className="flex items-center gap-3 px-4 py-2 bg-white/5 rounded-full border border-white/10">
                <div className={`w-2 h-2 rounded-full ${isConnected ? 'bg-emerald-500 shadow-lg shadow-emerald-500/50' : 'bg-rose-500'} animate-pulse`} />
                <span className="text-sm text-slate-300">{isConnected ? 'Connected' : 'Offline'}</span>
              </div>
              
              <div className={`flex items-center gap-3 px-4 py-2 rounded-full border ${isRunning ? 'bg-emerald-500/10 border-emerald-500/30' : 'bg-white/5 border-white/10'}`}>
                <div className={`w-2 h-2 rounded-full ${isRunning ? 'bg-emerald-500' : 'bg-slate-500'}`} />
                <span className="text-sm text-slate-300">{isRunning ? 'Running' : 'Stopped'}</span>
              </div>
              
              {/* Control button */}
              <motion.button
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                onClick={isRunning ? stopStream : startStream}
                className={`flex items-center gap-2 px-6 py-3 rounded-xl font-semibold transition-all ${
                  isRunning 
                    ? 'bg-rose-500 hover:bg-rose-600 shadow-lg shadow-rose-500/30' 
                    : 'bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 shadow-lg shadow-cyan-500/30'
                }`}
              >
                {isRunning ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />}
                {isRunning ? 'Stop' : 'Start'}
              </motion.button>
              
              <motion.button
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                onClick={toggleFullscreen}
                className="p-3 bg-white/5 hover:bg-white/10 rounded-xl border border-white/10 transition-colors"
              >
                {isFullscreen ? <Minimize2 className="w-5 h-5" /> : <Maximize2 className="w-5 h-5" />}
              </motion.button>
            </div>
          </div>
        </div>
      </motion.header>
      
      {/* Main Content */}
      <main className="relative z-10 container mx-auto px-4 py-6">
        {/* Navigation Tabs */}
        <div className="flex gap-2 mb-6">
          {[
            { id: 'live', label: 'Live View', icon: Camera },
            { id: 'analytics', label: 'Analytics', icon: BarChart3 },
            { id: 'settings', label: 'Settings', icon: Settings },
          ].map(({ id, label, icon: Icon }) => (
            <motion.button
              key={id}
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
              onClick={() => setActiveTab(id as any)}
              className={`flex items-center gap-2 px-6 py-3 rounded-xl font-medium transition-all ${
                activeTab === id 
                  ? 'bg-gradient-to-r from-cyan-500/20 to-purple-500/20 text-white border border-cyan-500/30 shadow-lg shadow-cyan-500/10' 
                  : 'bg-white/5 text-slate-400 hover:text-white hover:bg-white/10 border border-white/5'
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </motion.button>
          ))}
        </div>
        
        <AnimatePresence mode="wait">
          {/* LIVE VIEW */}
          {activeTab === 'live' && (
            <motion.div
              key="live"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="space-y-6"
            >
              {/* Metrics Row */}
              <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
                <GlassCard>
                  <MetricValue 
                    value={frameResult?.fps.toFixed(1) || '0.0'} 
                    label="FPS" 
                    icon={Zap} 
                    color="cyan"
                  />
                </GlassCard>
                <GlassCard>
                  <MetricValue 
                    value={frameResult ? (frameResult.processing_time * 1000).toFixed(0) : '0'}
                    unit="ms"
                    label="Latency" 
                    icon={Clock} 
                    color="purple"
                  />
                </GlassCard>
                <GlassCard>
                  <MetricValue 
                    value={frameResult?.num_gaussians.toLocaleString() || '0'}
                    label="Gaussians" 
                    icon={Database} 
                    color="green"
                  />
                </GlassCard>
                <GlassCard>
                  <MetricValue 
                    value={frameResult?.num_tracked || 0}
                    label="Features" 
                    icon={Scan} 
                    color="orange"
                  />
                </GlassCard>
                <GlassCard>
                  <MetricValue 
                    value={frameResult ? (frameResult.tracking_quality * 100).toFixed(0) : '0'}
                    unit="%"
                    label="Quality" 
                    icon={CheckCircle} 
                    color={frameResult && frameResult.tracking_quality > 0.7 ? 'green' : 'cyan'}
                  />
                </GlassCard>
                <GlassCard>
                  <MetricValue 
                    value={frameResult?.healing_active ? 'ACTIVE' : 'OK'}
                    label="Health" 
                    icon={frameResult?.healing_active ? AlertTriangle : Shield}
                    color={frameResult?.healing_active ? 'red' : 'green'}
                  />
                </GlassCard>
              </div>
              
              {/* Video Feeds */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <VideoFeed 
                  title="Camera Input" 
                  image={frameResult?.output_image || null}
                  status={getVideoStatus()}
                />
                <VideoFeed 
                  title={frameResult?.healing_active ? 'Reconstructed Output' : 'Processed Output'}
                  image={frameResult?.reconstructed_image || frameResult?.output_image || null}
                  status={frameResult?.healing_active ? 'healing' : isRunning ? 'active' : undefined}
                />
              </div>
              
              {/* 3D Scene and Digital Twin */}
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div className="lg:col-span-2">
                  <VideoFeed 
                    title="3D Digital Twin (Gaussian Splatting)" 
                    image={frameResult?.rendered_view || null}
                    status="active"
                  />
                </div>
                
                {/* 3D Interactive Scene */}
                <GlassCard className="h-80" glow>
                  <div className="absolute top-4 left-4 z-10">
                    <h3 className="font-semibold text-sm text-slate-200 flex items-center gap-2">
                      <BoxIcon className="w-4 h-4 text-cyan-400" />
                      Interactive 3D Scene
                    </h3>
                    <p className="text-xs text-slate-500 mt-1">Drag to rotate • Scroll to zoom</p>
                  </div>
                  <Scene3D pose={frameResult?.pose || null} trajectory={trajectory} />
                </GlassCard>
              </div>
              
              {/* Pose Info */}
              {frameResult?.pose && (
                <GlassCard className="p-4">
                  <h3 className="font-semibold text-sm mb-3 flex items-center gap-2">
                    <MapPin className="w-4 h-4 text-cyan-400" />
                    Camera Pose (World Coordinates)
                  </h3>
                  <div className="grid grid-cols-3 gap-4">
                    <div className="bg-white/5 rounded-lg p-3">
                      <span className="text-xs text-slate-500">Position X</span>
                      <p className="text-lg font-mono text-cyan-400">{frameResult.pose[0][3].toFixed(3)} m</p>
                    </div>
                    <div className="bg-white/5 rounded-lg p-3">
                      <span className="text-xs text-slate-500">Position Y</span>
                      <p className="text-lg font-mono text-purple-400">{frameResult.pose[1][3].toFixed(3)} m</p>
                    </div>
                    <div className="bg-white/5 rounded-lg p-3">
                      <span className="text-xs text-slate-500">Position Z</span>
                      <p className="text-lg font-mono text-emerald-400">{frameResult.pose[2][3].toFixed(3)} m</p>
                    </div>
                  </div>
                </GlassCard>
              )}
            </motion.div>
          )}
          
          {/* ANALYTICS */}
          {activeTab === 'analytics' && (
            <motion.div
              key="analytics"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="space-y-6"
            >
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                <GlassCard className="p-4">
                  <LiveChart data={fpsHistory} color="#00d4ff" label="FPS" />
                </GlassCard>
                <GlassCard className="p-4">
                  <LiveChart data={latencyHistory} color="#a855f7" label="Latency (ms)" />
                </GlassCard>
                <GlassCard className="p-4">
                  <LiveChart data={trackingHistory} color="#22c55e" label="Tracking %" />
                </GlassCard>
                <GlassCard className="p-4">
                  <LiveChart data={gaussianHistory} color="#f59e0b" label="Gaussians" />
                </GlassCard>
              </div>
              
              <GlassCard className="p-6">
                <h3 className="text-lg font-semibold mb-6 flex items-center gap-2">
                  <Activity className="w-5 h-5 text-cyan-400" />
                  System Statistics
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {[
                    { label: 'Total Frames', value: frameResult?.frame_id || 0, color: 'cyan' },
                    { label: 'Reconstructed', value: frameResult?.frame_id ? Math.floor(frameResult.frame_id * 0.1) : 0, color: 'purple' },
                    { label: 'Degradations', value: frameResult?.frame_id ? Math.floor(frameResult.frame_id * 0.05) : 0, color: 'rose' },
                    { label: 'Keyframes', value: Math.floor((frameResult?.frame_id || 0) / 10), color: 'emerald' },
                  ].map(({ label, value, color }) => (
                    <div key={label} className="bg-white/5 rounded-xl p-4 border border-white/5">
                      <p className="text-sm text-slate-400">{label}</p>
                      <p className={`text-3xl font-bold mt-1 text-${color}-400`}>{value.toLocaleString()}</p>
                    </div>
                  ))}
                </div>
              </GlassCard>
              
              {/* Performance Metrics */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <GlassCard className="p-6">
                  <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                    <Cpu className="w-5 h-5 text-purple-400" />
                    Processing Performance
                  </h3>
                  <div className="space-y-4">
                    {[
                      { label: 'Average FPS', value: fpsHistory.length > 0 ? (fpsHistory.reduce((a, b) => a + b, 0) / fpsHistory.length).toFixed(1) : '0.0', max: '60' },
                      { label: 'Average Latency', value: latencyHistory.length > 0 ? (latencyHistory.reduce((a, b) => a + b, 0) / latencyHistory.length).toFixed(0) : '0', unit: 'ms', max: '100' },
                      { label: 'Tracking Rate', value: frameResult ? (frameResult.tracking_quality * 100).toFixed(0) : '0', unit: '%', max: '100' },
                    ].map(({ label, value, unit, max }) => (
                      <div key={label} className="flex items-center justify-between">
                        <span className="text-slate-400">{label}</span>
                        <div className="flex items-center gap-3">
                          <div className="w-32 h-2 bg-white/10 rounded-full overflow-hidden">
                            <motion.div 
                              initial={{ width: 0 }}
                              animate={{ width: `${(parseFloat(value) / parseFloat(max)) * 100}%` }}
                              className="h-full bg-gradient-to-r from-cyan-500 to-purple-500"
                            />
                          </div>
                          <span className="text-cyan-400 font-mono w-20 text-right">{value}{unit}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </GlassCard>
                
                <GlassCard className="p-6">
                  <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                    <Layers className="w-5 h-5 text-emerald-400" />
                    Scene Complexity
                  </h3>
                  <div className="space-y-4">
                    {[
                      { label: 'Active Gaussians', value: frameResult?.num_gaussians || 0, max: 50000 },
                      { label: 'Map Points', value: (frameResult?.num_tracked || 0) * 3, max: 5000 },
                      { label: 'Keyframes', value: Math.floor((frameResult?.frame_id || 0) / 10), max: 100 },
                    ].map(({ label, value, max }) => (
                      <div key={label} className="flex items-center justify-between">
                        <span className="text-slate-400">{label}</span>
                        <div className="flex items-center gap-3">
                          <div className="w-32 h-2 bg-white/10 rounded-full overflow-hidden">
                            <motion.div 
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.min((value / max) * 100, 100)}%` }}
                              className="h-full bg-gradient-to-r from-emerald-500 to-cyan-500"
                            />
                          </div>
                          <span className="text-emerald-400 font-mono w-20 text-right">{value.toLocaleString()}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </GlassCard>
              </div>
            </motion.div>
          )}
          
          {/* SETTINGS */}
          {activeTab === 'settings' && (
            <motion.div
              key="settings"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="max-w-3xl space-y-6"
            >
              <GlassCard className="p-6">
                <h3 className="text-xl font-semibold mb-6 flex items-center gap-2">
                  <Settings className="w-6 h-6 text-cyan-400" />
                  System Configuration
                </h3>
                
                <div className="space-y-6">
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <label className="text-sm text-slate-400 block mb-2">Camera Width</label>
                      <input 
                        type="number" 
                        defaultValue={640}
                        className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl focus:outline-none focus:border-cyan-500/50 focus:ring-2 focus:ring-cyan-500/20 transition-all"
                      />
                    </div>
                    <div>
                      <label className="text-sm text-slate-400 block mb-2">Camera Height</label>
                      <input 
                        type="number" 
                        defaultValue={480}
                        className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl focus:outline-none focus:border-cyan-500/50 focus:ring-2 focus:ring-cyan-500/20 transition-all"
                      />
                    </div>
                  </div>
                  
                  <div>
                    <label className="text-sm text-slate-400 block mb-2">Initial Gaussians: 5,000</label>
                    <input 
                      type="range" 
                      min="1000" 
                      max="50000" 
                      defaultValue="5000"
                      className="w-full h-2 bg-white/10 rounded-lg appearance-none cursor-pointer accent-cyan-500"
                    />
                    <div className="flex justify-between text-xs text-slate-500 mt-1">
                      <span>1K</span>
                      <span>25K</span>
                      <span>50K</span>
                    </div>
                  </div>
                  
                  <div>
                    <label className="text-sm text-slate-400 block mb-2">Degradation Threshold: 0.3</label>
                    <input 
                      type="range" 
                      min="0.1" 
                      max="0.9" 
                      step="0.1"
                      defaultValue="0.3"
                      className="w-full h-2 bg-white/10 rounded-lg appearance-none cursor-pointer accent-purple-500"
                    />
                  </div>
                  
                  <div className="flex gap-4 pt-4">
                    <motion.button
                      whileHover={{ scale: 1.02 }}
                      whileTap={{ scale: 0.98 }}
                      className="flex-1 py-3 bg-gradient-to-r from-cyan-500 to-purple-600 rounded-xl font-semibold shadow-lg shadow-cyan-500/30"
                    >
                      Apply Settings
                    </motion.button>
                    <motion.button
                      whileHover={{ scale: 1.02 }}
                      whileTap={{ scale: 0.98 }}
                      className="px-6 py-3 bg-white/5 border border-white/10 rounded-xl font-semibold hover:bg-white/10 transition-colors"
                    >
                      Reset
                    </motion.button>
                  </div>
                </div>
              </GlassCard>
              
              <GlassCard className="p-6">
                <h3 className="text-xl font-semibold mb-4 flex items-center gap-2">
                  <Eye className="w-6 h-6 text-purple-400" />
                  About
                </h3>
                <p className="text-slate-400 leading-relaxed mb-4">
                  Self-Healing Monocular Digital Twins via 3D Gaussian Splatting for Autonomous Edge Systems. 
                  This system provides real-time 3D scene reconstruction with intelligent self-healing capabilities 
                  to maintain perception continuity during sensor degradation.
                </p>
                <div className="grid grid-cols-2 gap-4 text-sm">
                  <div className="bg-white/5 rounded-lg p-3">
                    <span className="text-slate-500">Version</span>
                    <p className="text-cyan-400 font-semibold">2.0.0</p>
                  </div>
                  <div className="bg-white/5 rounded-lg p-3">
                    <span className="text-slate-500">Backend</span>
                    <p className="text-purple-400 font-semibold">Python + PyTorch</p>
                  </div>
                </div>
                <div className="mt-4 pt-4 border-t border-white/10">
                  <p className="text-sm text-slate-500">Team: Shivam Goel, Ayush Upadhyay, Divyanshu Patel</p>
                </div>
              </GlassCard>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
      
      {/* Hidden video and canvas elements */}
      <video ref={videoRef} className="hidden" playsInline muted />
      <canvas ref={canvasRef} className="hidden" />
    </div>
  );
}

export default App;
