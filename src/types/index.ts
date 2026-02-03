export interface SystemConfig {
  camera_width: number;
  camera_height: number;
  camera_fx: number;
  camera_fy: number;
  num_gaussians: number;
  target_fps: number;
  degradation_threshold: number;
  use_neural_healing?: boolean;
  enable_training?: boolean;
  dataset_type?: string;
}

export interface SystemStats {
  frame_id: number;
  is_running: boolean;
  is_initialized: boolean;
  avg_processing_time: number;
  avg_fps: number;
  num_gaussians: number;
  num_keyframes: number;
  healing_stats: HealingStats;
  slam?: SLAMMetrics;
  reconstruction?: ReconstructionMetrics;
  system?: PerformanceMetrics;
}

export interface HealingStats {
  is_healing: boolean;
  healing_duration: number;
  reconstructed_frames: number;
  memory_size: number;
  degradation_history: number[];
}

export interface SLAMMetrics {
  ate_mean: number;
  ate_rmse: number;
  ate_max: number;
  rpe_mean: number;
  rpe_rmse: number;
  tracking_lost_count: number;
  tracking_quality: number;
}

export interface ReconstructionMetrics {
  psnr: number;
  ssim: number;
  lpips: number;
  chamfer_distance: number;
  num_gaussians: number;
  coverage: number;
}

export interface PerformanceMetrics {
  fps: number;
  latency_ms: number;
  memory_mb: number;
  gpu_utilization: number;
  power_consumption: number;
}

export interface FrameResult {
  frame_id: number;
  timestamp: number;
  processing_time: number;
  fps: number;
  slam_initialized: boolean;
  degradation_detected: boolean;
  degradation_type?: string;
  healing_active: boolean;
  confidence?: number;
  pose: number[][];
  output_image: string;
  reconstructed_image?: string;
  rendered_view?: string;
  health_status?: HealthStatus;
  metrics?: SystemStats;
}

export interface HealthStatus {
  timestamp: number;
  camera_status: boolean;
  tracking_quality: number;
  num_tracked_features: number;
  reconstruction_quality: number;
  degradation_detected: boolean;
  degradation_type: string | null;
  confidence: number;
}

export interface Pose3D {
  position: { x: number; y: number; z: number };
  rotation: { roll: number; pitch: number; yaw: number };
}
