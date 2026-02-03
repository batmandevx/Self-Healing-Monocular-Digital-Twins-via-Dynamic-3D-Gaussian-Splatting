"""
Enhanced Self-Healing Digital Twin System
Complete production-ready implementation
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from collections import deque
import time
import threading
from queue import Queue

# Import enhanced components
from core.gaussian_model_v2 import DynamicGaussianModelV2
from core.trainer import GaussianTrainer, TrainingConfig
from gaussian_splatting.renderer import GaussianRasterizer
from slam.visual_odometry import SLAMSystem
from self_healing.neural_healing import NeuralSelfHealing, HealingConfig
from data.datasets import DataLoaderManager
from evaluation.metrics import MetricsTracker, BenchmarkSuite


@dataclass
class EnhancedSystemConfig:
    """Configuration for Enhanced Digital Twin System"""
    # Camera parameters
    camera_width: int = 640
    camera_height: int = 480
    camera_fx: float = 500.0
    camera_fy: float = 500.0
    camera_cx: float = 320.0
    camera_cy: float = 240.0
    
    # Gaussian Splatting
    num_initial_gaussians: int = 10000
    sh_degree: int = 3
    gaussian_lr: float = 0.01
    
    # SLAM
    min_features: int = 100
    keyframe_interval: int = 5
    
    # Self-healing
    degradation_threshold: float = 0.3
    healing_timeout: float = 5.0
    use_neural_healing: bool = True
    
    # Performance
    target_fps: float = 30.0
    enable_dynamic_objects: bool = True
    enable_training: bool = True
    
    # Dataset
    dataset_type: str = 'synthetic'
    dataset_config: Dict = field(default_factory=dict)
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class EnhancedDigitalTwinSystem:
    """
    Production-ready Self-Healing Digital Twin System
    """
    
    def __init__(self, config: Optional[EnhancedSystemConfig] = None):
        self.config = config or EnhancedSystemConfig()
        self.device = self.config.device
        
        print(f"[EnhancedDigitalTwin] Initializing on device: {self.device}")
        
        # Initialize camera matrix
        self.K = np.array([
            [self.config.camera_fx, 0, self.config.camera_cx],
            [0, self.config.camera_fy, self.config.camera_cy],
            [0, 0, 1]
        ])
        
        # Initialize components
        self._init_gaussian_model()
        self._init_renderer()
        self._init_slam()
        self._init_self_healing()
        self._init_trainer()
        self._init_metrics()
        
        # System state
        self.is_running = False
        self.is_initialized = False
        self.current_pose = np.eye(4)
        self.current_frame_id = 0
        self.current_timestamp = 0.0
        
        # Training state
        self.training_enabled = self.config.enable_training
        self.training_buffer = deque(maxlen=10)
        
        # Output callbacks
        self.on_frame_processed: Optional[Callable] = None
        self.on_pose_update: Optional[Callable] = None
        self.on_healing_event: Optional[Callable] = None
        
        print("[EnhancedDigitalTwin] Initialization complete")
    
    def _init_gaussian_model(self):
        """Initialize enhanced Gaussian model"""
        print("[EnhancedDigitalTwin] Initializing Gaussian Model V2...")
        
        self.gaussian_model = DynamicGaussianModelV2(
            num_gaussians=self.config.num_initial_gaussians,
            sh_degree=self.config.sh_degree,
            device=self.device
        )
        
        print(f"[EnhancedDigitalTwin] Gaussian Model initialized with {self.config.num_initial_gaussians} Gaussians")
    
    def _init_renderer(self):
        """Initialize Gaussian renderer"""
        print("[EnhancedDigitalTwin] Initializing Renderer...")
        
        self.renderer = GaussianRasterizer(
            tile_size=16,
            device=self.device
        )
        
        print("[EnhancedDigitalTwin] Renderer initialized")
    
    def _init_slam(self):
        """Initialize SLAM system"""
        print("[EnhancedDigitalTwin] Initializing SLAM...")
        
        self.slam = SLAMSystem(
            K=self.K,
            min_features=self.config.min_features,
            keyframe_interval=self.config.keyframe_interval
        )
        
        print("[EnhancedDigitalTwin] SLAM initialized")
    
    def _init_self_healing(self):
        """Initialize neural self-healing"""
        print("[EnhancedDigitalTwin] Initializing Neural Self-Healing...")
        
        if self.config.use_neural_healing:
            healing_config = HealingConfig(
                quality_threshold=self.config.degradation_threshold,
                use_neural_reconstruction=True
            )
            self.healing = NeuralSelfHealing(healing_config, self.device)
        else:
            # Fallback to basic healing
            from self_healing.healing_mechanism import SelfHealingMechanism
            self.healing = SelfHealingMechanism(
                gaussian_model=self.gaussian_model,
                renderer=self.renderer,
                degradation_threshold=self.config.degradation_threshold,
                device=self.device
            )
        
        print("[EnhancedDigitalTwin] Self-Healing initialized")
    
    def _init_trainer(self):
        """Initialize training pipeline"""
        print("[EnhancedDigitalTwin] Initializing Training Pipeline...")
        
        training_config = TrainingConfig(
            iterations=30000,
            lr_init=self.config.gaussian_lr,
            densify_from_iter=500,
            densify_until_iter=15000
        )
        
        self.trainer = GaussianTrainer(
            self.gaussian_model,
            self.renderer,
            training_config,
            self.device
        )
        
        print("[EnhancedDigitalTwin] Training Pipeline initialized")
    
    def _init_metrics(self):
        """Initialize metrics tracking"""
        print("[EnhancedDigitalTwin] Initializing Metrics Tracking...")
        
        self.metrics = MetricsTracker()
        
        print("[EnhancedDigitalTwin] Metrics Tracking initialized")
    
    def initialize(self, config: Dict = None):
        """Initialize system with configuration"""
        if config:
            # Update configuration
            for key, value in config.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
        
        self.is_initialized = True
        print("[EnhancedDigitalTwin] System initialized")
        
        return {'success': True, 'message': 'System initialized'}
    
    def process_frame(self, image: np.ndarray, timestamp: Optional[float] = None) -> Dict:
        """
        Process a single frame through the complete pipeline
        
        Args:
            image: Input camera image [H, W, 3]
            timestamp: Frame timestamp
            
        Returns:
            Dictionary with processing results
        """
        start_time = time.time()
        
        if timestamp is None:
            timestamp = time.time()
        
        self.current_timestamp = timestamp
        
        # Ensure correct image size
        if image.shape[:2] != (self.config.camera_height, self.config.camera_width):
            image = cv2.resize(
                image,
                (self.config.camera_width, self.config.camera_height)
            )
        
        # Step 1: SLAM - Estimate camera pose
        slam_result = self.slam.process_frame(image, timestamp)
        
        if slam_result['initialized']:
            self.current_pose = slam_result['pose']
        
        # Step 2: Self-Healing - Detect degradation and reconstruct
        healing_result = self.healing.process_frame(image, self.current_pose)
        
        # Step 3: Training data collection
        if self.training_enabled and not healing_result['degradation_detected']:
            self._collect_training_data(image, self.current_pose)
        
        # Step 4: Render digital twin view
        rendered_view = self._render_digital_twin()
        
        # Step 5: Update metrics
        processing_time = time.time() - start_time
        self.metrics.add_frame_time(processing_time)
        
        # Prepare result
        result = {
            'frame_id': self.current_frame_id,
            'timestamp': timestamp,
            'input_image': image,
            'output_image': healing_result['output_image'],
            'reconstructed_image': healing_result.get('reconstructed_image'),
            'pose': self.current_pose,
            'slam_status': slam_result,
            'healing_status': healing_result,
            'rendered_view': rendered_view,
            'processing_time': processing_time,
            'fps': 1.0 / processing_time if processing_time > 0 else 0,
            'health_status': {
                'degradation_detected': healing_result['degradation_detected'],
                'degradation_type': healing_result.get('degradation_type'),
                'confidence': healing_result.get('confidence', 1.0),
                'tracking_quality': slam_result.get('tracking_quality', 1.0)
            },
            'metrics': self.metrics.get_summary()
        }
        
        self.current_frame_id += 1
        
        # Trigger callbacks
        if self.on_frame_processed:
            self.on_frame_processed(result)
        
        return result
    
    def _collect_training_data(self, image: np.ndarray, pose: np.ndarray):
        """Collect data for Gaussian training"""
        self.training_buffer.append({
            'image': image,
            'pose': pose,
            'timestamp': time.time()
        })
    
    def train_step(self):
        """Perform one training step on collected data"""
        if len(self.training_buffer) < 2:
            return None
        
        # Get training sample
        sample = self.training_buffer[-1]
        
        # Create camera params
        camera_params = {
            'width': self.config.camera_width,
            'height': self.config.camera_height,
            'fx': self.config.camera_fx,
            'fy': self.config.camera_fy,
            'cx': self.config.camera_cx,
            'cy': self.config.camera_cy,
            'R': torch.from_numpy(sample['pose'][:3, :3]).float().to(self.device),
            't': torch.from_numpy(sample['pose'][:3, 3]).float().to(self.device)
        }
        
        # Convert image to tensor
        gt_image = torch.from_numpy(sample['image']).float().to(self.device) / 255.0
        
        # Training step
        metrics = self.trainer.train_step(camera_params, gt_image)
        
        return metrics
    
    def _render_digital_twin(self) -> Optional[np.ndarray]:
        """Render current digital twin view"""
        try:
            gaussians = self.gaussian_model.get_active_gaussians()
            
            if gaussians.means.shape[0] == 0:
                return None
            
            camera_params = {
                'width': self.config.camera_width,
                'height': self.config.camera_height,
                'fx': self.config.camera_fx,
                'fy': self.config.camera_fy,
                'cx': self.config.camera_cx,
                'cy': self.config.camera_cy,
                'R': torch.from_numpy(self.current_pose[:3, :3]).float().to(self.device),
                't': torch.from_numpy(self.current_pose[:3, 3]).float().to(self.device)
            }
            
            covariances = self.gaussian_model.get_covariance(
                gaussians.scales,
                gaussians.rotations
            )
            
            with torch.no_grad():
                rendered = self.renderer(
                    gaussians.means,
                    covariances,
                    gaussians.sh_coeffs[:, 0],
                    gaussians.opacities,
                    camera_params
                )
            
            rendered_img = rendered['render'].cpu().numpy()
            rendered_img = (rendered_img * 255).astype(np.uint8)
            
            return rendered_img
            
        except Exception as e:
            print(f"[EnhancedDigitalTwin] Render failed: {e}")
            return None
    
    def start(self):
        """Start the system"""
        self.is_running = True
        print("[EnhancedDigitalTwin] System started")
    
    def stop(self):
        """Stop the system"""
        self.is_running = False
        print("[EnhancedDigitalTwin] System stopped")
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        summary = self.metrics.get_summary()
        
        return {
            'frame_id': self.current_frame_id,
            'is_running': self.is_running,
            'is_initialized': self.is_initialized,
            'num_gaussians': self.gaussian_model.get_active_gaussians().means.shape[0],
            'num_keyframes': len(self.slam.keyframes) if hasattr(self.slam, 'keyframes') else 0,
            **summary
        }
    
    def run_benchmark(self, num_frames: int = 100) -> Dict:
        """Run system benchmark"""
        # Create synthetic dataset
        from data.datasets import SyntheticDataset
        
        dataset = SyntheticDataset(
            num_frames=num_frames,
            image_size=(self.config.camera_width, self.config.camera_height)
        )
        
        benchmark = BenchmarkSuite(self)
        results = benchmark.run_benchmark(dataset, num_frames)
        
        return results
    
    def save_state(self, filepath: str):
        """Save system state"""
        state = {
            'gaussian_model': self.gaussian_model.state_dict(),
            'current_pose': self.current_pose,
            'frame_id': self.current_frame_id,
            'config': self.config,
            'trainer_iteration': self.trainer.iteration
        }
        torch.save(state, filepath)
        print(f"[EnhancedDigitalTwin] State saved to {filepath}")
    
    def load_state(self, filepath: str):
        """Load system state"""
        state = torch.load(filepath, map_location=self.device)
        self.gaussian_model.load_state_dict(state['gaussian_model'])
        self.current_pose = state['current_pose']
        self.current_frame_id = state['frame_id']
        self.trainer.iteration = state.get('trainer_iteration', 0)
        print(f"[EnhancedDigitalTwin] State loaded from {filepath}")


class AsyncEnhancedPipeline:
    """Async pipeline for real-time processing"""
    
    def __init__(self, system: EnhancedDigitalTwinSystem, buffer_size: int = 5):
        self.system = system
        self.buffer_size = buffer_size
        
        self.input_queue: Queue = Queue(maxsize=buffer_size)
        self.output_queue: Queue = Queue(maxsize=buffer_size)
        self.training_queue: Queue = Queue(maxsize=buffer_size)
        
        self.processing_thread: Optional[threading.Thread] = None
        self.training_thread: Optional[threading.Thread] = None
    
    def start(self):
        """Start pipeline"""
        self.system.start()
        
        self.processing_thread = threading.Thread(target=self._process_loop)
        self.processing_thread.start()
        
        if self.system.training_enabled:
            self.training_thread = threading.Thread(target=self._training_loop)
            self.training_thread.start()
    
    def stop(self):
        """Stop pipeline"""
        self.system.stop()
        
        if self.processing_thread:
            self.processing_thread.join()
        
        if self.training_thread:
            self.training_thread.join()
    
    def _process_loop(self):
        """Main processing loop"""
        while self.system.is_running:
            if not self.input_queue.empty():
                frame_data = self.input_queue.get()
                result = self.system.process_frame(
                    frame_data['image'],
                    frame_data.get('timestamp')
                )
                self.output_queue.put(result)
    
    def _training_loop(self):
        """Background training loop"""
        while self.system.is_running:
            if len(self.system.training_buffer) >= 2:
                self.system.train_step()
            time.sleep(0.01)  # Small delay
    
    def push_frame(self, image: np.ndarray, timestamp: Optional[float] = None):
        """Push frame to input queue"""
        if not self.input_queue.full():
            self.input_queue.put({'image': image, 'timestamp': timestamp})
    
    def get_result(self) -> Optional[Dict]:
        """Get result from output queue"""
        if not self.output_queue.empty():
            return self.output_queue.get()
        return None
