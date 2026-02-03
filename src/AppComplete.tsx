import { useState, useEffect, useRef, useCallback } from 'react';
import { io, Socket } from 'socket.io-client';
import { 
  Play, Pause, Settings, Activity, Camera, 
  Shield, Zap, BarChart3, Info,
  Database, Wifi, AlertTriangle, CheckCircle,
  TrendingUp, Clock, Layers
} from 'lucide-react';
import { Toaster, toast } from 'sonner';

// Types
interface SystemStats {
  frame_id: number;
  is_running: boolean;
  is_initialized: boolean;
  avg_fps: number;
  avg_latency: number;
  num_gaussians: number;
  num_keyframes: number;
  healing_stats: {
    reconstructed_frames: number;
    total_degradations: number;
  };
}

interface FrameResult {
  frame_id: number;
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

// WebSocket Service
class WebSocketService {
  socket: Socket | null = null;
  onFrameResult: ((result: FrameResult) => void) | null = null;
  onConnect: (() => void) | null = null;
  onDisconnect: (() => void) | null = null;
  
  connect(url: string = 'http://localhost:5000') {
    this.socket = io(url, { transports: ['websocket', 'polling'] });
    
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
  
  disconnect() {
    this.socket?.disconnect();
  }
  
  emit(event: string, data?: any) {
    this.socket?.emit(event, data);
  }
  
  isConnected() {
    return this.socket?.connected || false;
  }
}

const wsService = new WebSocketService();

// Components
const StatusBadge = ({ status, text }: { status: 'active' | 'inactive' | 'warning' | 'error'; text: string }) => (
  <div className="flex items-center gap-2">
    <div className={`status-dot status-${status}`} />
    <span className="text-sm font-medium">{text}</span>
  </div>
);

const MetricCard = ({ 
  label, 
  value, 
  unit = '', 
  icon: Icon, 
  color = 'blue',
  trend
}: { 
  label: string; 
  value: string | number; 
  unit?: string;
  icon: any;
  color?: 'blue' | 'purple' | 'green' | 'orange' | 'red' | 'yellow';
  trend?: { value: number; positive: boolean };
}) => {
  const colorClasses = {
    blue: 'from-blue-500/20 to-blue-600/10 border-blue-500/30',
    purple: 'from-purple-500/20 to-purple-600/10 border-purple-500/30',
    green: 'from-green-500/20 to-green-600/10 border-green-500/30',
    orange: 'from-orange-500/20 to-orange-600/10 border-orange-500/30',
    red: 'from-red-500/20 to-red-600/10 border-red-500/30',
    yellow: 'from-yellow-500/20 to-yellow-600/10 border-yellow-500/30',
  };
  
  return (
    <div className={`metric-card bg-gradient-to-br ${colorClasses[color]} border`}>
      <div className="flex items-start justify-between">
        <div>
          <p className="metric-label">{label}</p>
          <p className="metric-value mt-1">
            {value}
            {unit && <span className="text-lg ml-1 text-muted-foreground">{unit}</span>}
          </p>
          {trend && (
            <div className={`flex items-center gap-1 mt-2 text-sm ${trend.positive ? 'text-green-400' : 'text-red-400'}`}>
              <TrendingUp className="w-4 h-4" />
              <span>{trend.value}%</span>
            </div>
          )}
        </div>
        <div className={`p-3 rounded-lg bg-${color}-500/20`}>
          <Icon className={`w-5 h-5 text-${color}-400`} />
        </div>
      </div>
    </div>
  );
};

const VideoPanel = ({ 
  title, 
  image, 
  badge,
  badgeColor = 'blue'
}: { 
  title: string; 
  image: string | null;
  badge?: string;
  badgeColor?: 'blue' | 'green' | 'yellow' | 'red' | 'purple';
}) => {
  const badgeClasses = {
    blue: 'bg-blue-500/80 text-blue-100',
    green: 'bg-green-500/80 text-green-100',
    yellow: 'bg-yellow-500/80 text-yellow-100',
    red: 'bg-red-500/80 text-red-100',
    purple: 'bg-purple-500/80 text-purple-100',
  };
  
  return (
    <div className="glass-card overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 border-b border-white/10">
        <h3 className="font-semibold text-sm">{title}</h3>
        {badge && (
          <span className={`px-2 py-1 rounded text-xs font-medium ${badgeClasses[badgeColor]}`}>
            {badge}
          </span>
        )}
      </div>
      <div className="video-frame aspect-video">
        {image ? (
          <img 
            src={`data:image/jpeg;base64,${image}`} 
            alt={title}
            className="w-full h-full object-contain"
          />
        ) : (
          <div className="flex flex-col items-center justify-center h-full text-muted-foreground">
            <Camera className="w-12 h-12 mb-2 opacity-50" />
            <span className="text-sm">No signal</span>
          </div>
        )}
      </div>
    </div>
  );
};

const Scene3D = ({ pose }: { pose: number[][] | null }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  useEffect(() => {
    if (!canvasRef.current) return;
    
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    
    // Clear
    ctx.fillStyle = '#0a0a0f';
    ctx.fillRect(0, 0, w, h);
    
    // Grid
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.15)';
    ctx.lineWidth = 1;
    
    for (let i = -10; i <= 10; i++) {
      const x = cx + i * 30;
      const y = cy + i * 30;
      
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
      
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    
    // Camera
    if (pose) {
      const camX = cx + pose[0][3] * 15;
      const camY = cy + pose[2][3] * 15;
      
      // Camera body
      ctx.fillStyle = '#3b82f6';
      ctx.beginPath();
      ctx.arc(camX, camY, 6, 0, Math.PI * 2);
      ctx.fill();
      
      // Glow
      ctx.shadowColor = '#3b82f6';
      ctx.shadowBlur = 20;
      ctx.stroke();
      ctx.shadowBlur = 0;
      
      // Direction
      const rot = pose.slice(0, 3).map(r => r.slice(0, 3));
      const forward = [rot[0][2], rot[2][2]];
      
      ctx.strokeStyle = '#60a5fa';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(camX, camY);
      ctx.lineTo(camX + forward[0] * 40, camY + forward[1] * 40);
      ctx.stroke();
      
      // FOV cone
      ctx.fillStyle = 'rgba(59, 130, 246, 0.1)';
      ctx.beginPath();
      ctx.moveTo(camX, camY);
      ctx.lineTo(camX + forward[0] * 80 - 30, camY + forward[1] * 80 + 30);
      ctx.lineTo(camX + forward[0] * 80 + 30, camY + forward[1] * 80 + 30);
      ctx.closePath();
      ctx.fill();
    }
    
    // Axes
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + 40, cy);
    ctx.stroke();
    ctx.fillStyle = '#ef4444';
    ctx.fillText('X', cx + 45, cy);
    
    ctx.strokeStyle = '#3b82f6';
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx, cy + 40);
    ctx.stroke();
    ctx.fillStyle = '#3b82f6';
    ctx.fillText('Z', cx, cy + 55);
    
  }, [pose]);
  
  return (
    <div className="glass-card overflow-hidden">
      <div className="px-4 py-3 border-b border-white/10">
        <h3 className="font-semibold text-sm flex items-center gap-2">
          <Layers className="w-4 h-4" />
          3D Scene View
        </h3>
      </div>
      <canvas 
        ref={canvasRef}
        className="w-full h-48"
      />
    </div>
  );
};

const LiveChart = ({ 
  data, 
  color = '#3b82f6',
  maxPoints = 50 
}: { 
  data: number[]; 
  color?: string;
  maxPoints?: number;
}) => {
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
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 4; i++) {
      const y = (h / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    
    // Line
    const displayData = data.slice(-maxPoints);
    const maxVal = Math.max(...displayData, 1);
    const minVal = Math.min(...displayData, 0);
    const range = maxVal - minVal || 1;
    
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    
    displayData.forEach((val, i) => {
      const x = (i / (maxPoints - 1)) * w;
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
    
  }, [data, color, maxPoints]);
  
  return (
    <canvas 
      ref={canvasRef}
      className="w-full h-24"
    />
  );
};

// Main App
function App() {
  // State
  const [isInitialized, setIsInitialized] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [activeTab, setActiveTab] = useState<'live' | 'analytics' | 'settings'>('live');
  
  // Frame data
  const [frameResult, setFrameResult] = useState<FrameResult | null>(null);
  const [stats] = useState<SystemStats | null>(null);
  
  // History for charts
  const [fpsHistory, setFpsHistory] = useState<number[]>([]);
  const [latencyHistory, setLatencyHistory] = useState<number[]>([]);
  const [trackingHistory, setTrackingHistory] = useState<number[]>([]);
  
  // Refs
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationRef = useRef<number | null>(null);
  
  // Connect WebSocket
  useEffect(() => {
    wsService.onConnect = () => {
      setIsConnected(true);
      toast.success('Connected to Digital Twin Server');
    };
    
    wsService.onDisconnect = () => {
      setIsConnected(false);
      toast.error('Disconnected from server');
    };
    
    wsService.onFrameResult = (result) => {
      setFrameResult(result);
      setFpsHistory(prev => [...prev.slice(-49), result.fps]);
      setLatencyHistory(prev => [...prev.slice(-49), result.processing_time * 1000]);
      setTrackingHistory(prev => [...prev.slice(-49), result.tracking_quality]);
      
      if (result.healing_active) {
        toast.warning(`Self-healing: ${result.degradation_type}`, { duration: 2000 });
      }
    };
    
    wsService.connect();
    
    // Initialize system
    wsService.emit('init_system', { config: {} });
    setIsInitialized(true);
    
    return () => {
      wsService.disconnect();
    };
  }, []);
  
  // Fetch stats periodically
  useEffect(() => {
    if (!isRunning) return;
    
    const interval = setInterval(() => {
      wsService.emit('get_stats');
    }, 1000);
    
    return () => clearInterval(interval);
  }, [isRunning]);
  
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
      
      // Capture frames
      const capture = () => {
        if (!isRunning) return;
        
        if (videoRef.current && canvasRef.current) {
          const video = videoRef.current;
          const canvas = canvasRef.current;
          const ctx = canvas.getContext('2d');
          
          if (ctx && video.readyState === 4) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);
            
            canvas.toBlob((blob) => {
              if (blob) {
                const reader = new FileReader();
                reader.onloadend = () => {
                  const base64 = (reader.result as string).split(',')[1];
                  wsService.emit('process_frame', { image: base64 });
                };
                reader.readAsDataURL(blob);
              }
            }, 'image/jpeg', 0.8);
          }
        }
        
        animationRef.current = requestAnimationFrame(capture);
      };
      
      capture();
      
    } catch (err) {
      toast.error('Camera access denied');
    }
  }, [isRunning]);
  
  // Stop stream
  const stopStream = useCallback(() => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
    }
    
    streamRef.current?.getTracks().forEach(t => t.stop());
    
    wsService.emit('stop_stream');
    wsService.emit('stop_system');
    setIsRunning(false);
  }, []);
  
  return (
    <div className="min-h-screen bg-background grid-bg">
      <Toaster position="top-right" richColors />
      
      {/* Header */}
      <header className="border-b border-white/10 bg-background/80 backdrop-blur-xl sticky top-0 z-50">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center neon-blue">
                <Activity className="w-5 h-5 text-white" />
              </div>
              <div>
                <h1 className="text-xl font-bold gradient-text">Digital Twin</h1>
                <p className="text-xs text-muted-foreground">Self-Healing Perception System v2.0</p>
              </div>
            </div>
            
            <div className="flex items-center gap-6">
              <StatusBadge 
                status={isConnected ? 'active' : 'error'} 
                text={isConnected ? 'Connected' : 'Disconnected'} 
              />
              <StatusBadge 
                status={isRunning ? 'active' : 'inactive'} 
                text={isRunning ? 'Running' : 'Stopped'} 
              />
              
              <button
                onClick={isRunning ? stopStream : startStream}
                disabled={!isInitialized}
                className={`btn-primary flex items-center gap-2 ${!isInitialized && 'opacity-50 cursor-not-allowed'}`}
              >
                {isRunning ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                {isRunning ? 'Stop' : 'Start'}
              </button>
            </div>
          </div>
        </div>
      </header>
      
      {/* Main Content */}
      <main className="container mx-auto px-4 py-6">
        {/* Tabs */}
        <div className="flex gap-1 p-1 bg-white/5 rounded-xl w-fit mb-6">
          {[
            { id: 'live', label: 'Live View', icon: Camera },
            { id: 'analytics', label: 'Analytics', icon: BarChart3 },
            { id: 'settings', label: 'Settings', icon: Settings },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id as any)}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
                activeTab === id 
                  ? 'bg-white/10 text-white' 
                  : 'text-muted-foreground hover:text-white hover:bg-white/5'
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </button>
          ))}
        </div>
        
        {/* Live View */}
        {activeTab === 'live' && (
          <div className="space-y-6 animate-slide-in">
            {/* Metrics */}
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
              <MetricCard 
                label="FPS" 
                value={frameResult?.fps.toFixed(1) || '0.0'} 
                icon={Zap} 
                color="blue" 
              />
              <MetricCard 
                label="Latency" 
                value={frameResult ? (frameResult.processing_time * 1000).toFixed(0) : '0'}
                unit="ms"
                icon={Clock} 
                color="purple" 
              />
              <MetricCard 
                label="Gaussians" 
                value={frameResult?.num_gaussians.toLocaleString() || '0'}
                icon={Database} 
                color="green" 
              />
              <MetricCard 
                label="Tracking" 
                value={frameResult?.num_tracked || 0}
                icon={Wifi} 
                color="orange" 
              />
              <MetricCard 
                label="Quality" 
                value={frameResult ? (frameResult.tracking_quality * 100).toFixed(0) : '0'}
                unit="%"
                icon={CheckCircle} 
                color={frameResult && frameResult.tracking_quality > 0.7 ? 'green' : 'yellow'} 
              />
              <MetricCard 
                label="Health" 
                value={frameResult?.healing_active ? 'HEALING' : 'OK'}
                icon={frameResult?.healing_active ? AlertTriangle : Shield}
                color={frameResult?.healing_active ? 'red' : 'green'}
              />
            </div>
            
            {/* Video Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <VideoPanel 
                title="Camera Input" 
                image={frameResult?.output_image || null}
                badge={frameResult?.degradation_detected ? frameResult.degradation_type.toUpperCase() : undefined}
                badgeColor={frameResult?.degradation_detected ? 'red' : 'blue'}
              />
              <VideoPanel 
                title={frameResult?.healing_active ? 'Reconstructed Output' : 'Processed Output'}
                image={frameResult?.reconstructed_image || frameResult?.output_image || null}
                badge={frameResult?.healing_active ? 'HEALING ACTIVE' : undefined}
                badgeColor="green"
              />
            </div>
            
            {/* Bottom Row */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2">
                <VideoPanel 
                  title="3D Digital Twin (Gaussian Splatting)" 
                  image={frameResult?.rendered_view || null}
                  badge="GS RENDER"
                  badgeColor="purple"
                />
              </div>
              <Scene3D pose={frameResult?.pose || null} />
            </div>
          </div>
        )}
        
        {/* Analytics */}
        {activeTab === 'analytics' && (
          <div className="space-y-6 animate-slide-in">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="glass-card p-4">
                <h3 className="text-sm font-medium mb-4 flex items-center gap-2">
                  <Zap className="w-4 h-4 text-blue-400" />
                  FPS History
                </h3>
                <LiveChart data={fpsHistory} color="#3b82f6" />
              </div>
              <div className="glass-card p-4">
                <h3 className="text-sm font-medium mb-4 flex items-center gap-2">
                  <Clock className="w-4 h-4 text-purple-400" />
                  Latency (ms)
                </h3>
                <LiveChart data={latencyHistory} color="#a855f7" />
              </div>
              <div className="glass-card p-4">
                <h3 className="text-sm font-medium mb-4 flex items-center gap-2">
                  <CheckCircle className="w-4 h-4 text-green-400" />
                  Tracking Quality
                </h3>
                <LiveChart data={trackingHistory.map(v => v * 100)} color="#22c55e" />
              </div>
            </div>
            
            {/* Stats Grid */}
            <div className="glass-card p-6">
              <h3 className="text-lg font-semibold mb-4">System Statistics</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="p-4 bg-white/5 rounded-lg">
                  <p className="text-sm text-muted-foreground">Total Frames</p>
                  <p className="text-2xl font-bold">{frameResult?.frame_id || 0}</p>
                </div>
                <div className="p-4 bg-white/5 rounded-lg">
                  <p className="text-sm text-muted-foreground">Reconstructed</p>
                  <p className="text-2xl font-bold">{stats?.healing_stats.reconstructed_frames || 0}</p>
                </div>
                <div className="p-4 bg-white/5 rounded-lg">
                  <p className="text-sm text-muted-foreground">Degradations</p>
                  <p className="text-2xl font-bold">{stats?.healing_stats.total_degradations || 0}</p>
                </div>
                <div className="p-4 bg-white/5 rounded-lg">
                  <p className="text-sm text-muted-foreground">Keyframes</p>
                  <p className="text-2xl font-bold">{stats?.num_keyframes || 0}</p>
                </div>
              </div>
            </div>
          </div>
        )}
        
        {/* Settings */}
        {activeTab === 'settings' && (
          <div className="space-y-6 animate-slide-in">
            <div className="glass-card p-6 max-w-2xl">
              <h3 className="text-lg font-semibold mb-6 flex items-center gap-2">
                <Settings className="w-5 h-5" />
                System Configuration
              </h3>
              
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="text-sm text-muted-foreground block mb-2">Camera Width</label>
                    <input 
                      type="number" 
                      defaultValue={640}
                      className="w-full px-4 py-2 bg-white/5 border border-white/10 rounded-lg focus:outline-none focus:border-blue-500"
                    />
                  </div>
                  <div>
                    <label className="text-sm text-muted-foreground block mb-2">Camera Height</label>
                    <input 
                      type="number" 
                      defaultValue={480}
                      className="w-full px-4 py-2 bg-white/5 border border-white/10 rounded-lg focus:outline-none focus:border-blue-500"
                    />
                  </div>
                </div>
                
                <div>
                  <label className="text-sm text-muted-foreground block mb-2">Initial Gaussians</label>
                  <input 
                    type="range" 
                    min="1000" 
                    max="50000" 
                    defaultValue="5000"
                    className="w-full"
                  />
                  <div className="flex justify-between text-xs text-muted-foreground mt-1">
                    <span>1K</span>
                    <span>50K</span>
                  </div>
                </div>
                
                <div>
                  <label className="text-sm text-muted-foreground block mb-2">Degradation Threshold</label>
                  <input 
                    type="range" 
                    min="0.1" 
                    max="0.9" 
                    step="0.1"
                    defaultValue="0.3"
                    className="w-full"
                  />
                </div>
                
                <div className="pt-4">
                  <button className="btn-primary w-full">
                    Apply Settings
                  </button>
                </div>
              </div>
            </div>
            
            {/* About */}
            <div className="glass-card p-6 max-w-2xl">
              <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                <Info className="w-5 h-5" />
                About
              </h3>
              <p className="text-muted-foreground leading-relaxed">
                Self-Healing Monocular Digital Twins via 3D Gaussian Splatting for Autonomous Edge Systems.
                This system provides real-time 3D scene reconstruction with intelligent self-healing capabilities
                to maintain perception continuity during sensor degradation.
              </p>
              <div className="mt-4 pt-4 border-t border-white/10">
                <p className="text-sm text-muted-foreground">Team: Shivam Goel, Ayush Upadhyay, Divyanshu Patel</p>
                <p className="text-sm text-muted-foreground">Version: 2.0.0</p>
              </div>
            </div>
          </div>
        )}
      </main>
      
      {/* Hidden elements */}
      <video ref={videoRef} className="hidden" playsInline muted />
      <canvas ref={canvasRef} className="hidden" />
    </div>
  );
}

export default App;
