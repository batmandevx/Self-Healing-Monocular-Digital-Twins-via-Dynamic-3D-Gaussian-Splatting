"""
Self-Healing Monocular Digital Twin System
Main integration module for autonomous edge systems
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from collections import deque
import time
import threading
from queue import Queue

# Import system components
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.gaussian_model import DynamicGaussianModel, GaussianParams
from gaussian_splatting.renderer import GaussianRasterizer, Camera
from slam.visual_odometry import MonocularVisualOdometry, SLAMSystem
from self_healing.healing_mechanism import SelfHealingMechanism, SystemHealth


@dataclass
class SystemConfig:
    """Configuration for Digital Twin System"""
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
    
    # SLAM
    min_features: int = 100
    keyframe_interval: int = 5
    
    # Self-healing
    degradation_threshold: float = 0.3
    healing_timeout: float = 5.0
    
    # Performance
    target_fps: float = 30.0
    enable_dynamic_objects: bool = True
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class DigitalTwinSystem:
    """
    Self-Healing Monocular Digital Twin System
    Integrates 3D Gaussian Splatting, SLAM, and Self-Healing
    """
    
    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self.device = self.config.device
        
        print(f"[DigitalTwin] Initializing on device: {self.device}")
        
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
        
        # System state
        self.is_running = False
        self.current_pose = np.eye(4)
        self.current_frame_id = 0
        self.current_timestamp = 0.0
        
        # Output callbacks
        self.on_frame_processed: Optional[Callable] = None
        self.on_pose_update: Optional[Callable] = None
        self.on_healing_event: Optional[Callable] = None
        
        # Performance metrics
        self.processing_times: deque = deque(maxlen=100)
        self.fps_history: deque = deque(maxlen=100)
        
        print("[DigitalTwin] Initialization complete")
    
    def _init_gaussian_model(self):
        """Initialize 3D Gaussian model"""
        print("[DigitalTwin] Initializing Gaussian Model...")
        
        self.gaussian_model = DynamicGaussianModel(
            num_gaussians=self.config.num_initial_gaussians,
            sh_degree=self.config.sh_degree,
            device=self.device
        )
        
        print(f"[DigitalTwin] Gaussian Model initialized with {self.config.num_initial_gaussians} Gaussians")
    
    def _init_renderer(self):
        """Initialize Gaussian renderer"""
        print("[DigitalTwin] Initializing Renderer...")
        
        self.renderer = GaussianRasterizer(
            tile_size=16,
            device=self.device
        )
        
        print("[DigitalTwin] Renderer initialized")
    
    def _init_slam(self):
        """Initialize SLAM system"""
        print("[DigitalTwin] Initializing SLAM...")
        
        self.slam = SLAMSystem(
            K=self.K,
            min_features=self.config.min_features,
            keyframe_interval=self.config.keyframe_interval
        )
        
        print("[DigitalTwin] SLAM initialized")
    
    def _init_self_healing(self):
        """Initialize self-healing mechanism"""
        print("[DigitalTwin] Initializing Self-Healing Mechanism...")
        
        self.healing = SelfHealingMechanism(
            gaussian_model=self.gaussian_model,
            renderer=self.renderer,
            degradation_threshold=self.config.degradation_threshold,
            healing_timeout=self.config.healing_timeout,
            device=self.device
        )
        
        # Set up healing callbacks
        self.healing.on_healing_start = self._on_healing_start
        self.healing.on_healing_end = self._on_healing_end
        
        print("[DigitalTwin] Self-Healing Mechanism initialized")
    
    def process_frame(self, image: np.ndarray, timestamp: Optional[float] = None) -> Dict:
        """
        Process a single frame through the pipeline
        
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
        
        # Step 2: Self-Healing - Detect degradation and reconstruct if needed
        healing_result = self.healing.process_frame(
            image,
            pose=self.current_pose,
            num_tracked_features=slam_result['num_tracked'],
            tracking_quality=slam_result.get('tracking_quality', 1.0)
        )
        
        # Step 3: Update Gaussian model (if tracking is good)
        if slam_result['initialized'] and not healing_result['degradation_detected']:
            self._update_gaussian_model(image, self.current_pose)
        
        # Step 4: Render digital twin view
        rendered_view = self._render_digital_twin()
        
        # Compute processing time
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        fps = 1.0 / processing_time if processing_time > 0 else 0
        self.fps_history.append(fps)
        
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
            'fps': fps,
            'health_status': healing_result['health_status']
        }
        
        # Increment frame counter
        self.current_frame_id += 1
        
        # Trigger callbacks
        if self.on_frame_processed:
            self.on_frame_processed(result)
        
        if self.on_pose_update:
            self.on_pose_update(self.current_pose)
        
        return result
    
    def _update_gaussian_model(self, image: np.ndarray, pose: np.ndarray):
        """
        Update Gaussian model with new frame
        
        Args:
            image: Camera image
            pose: Camera pose
        """
        # In a full implementation, this would:
        # 1. Convert image to training data
        # 2. Run optimization steps on Gaussian parameters
        # 3. Densify and prune Gaussians
        
        # For now, just store in scene memory
        pass
    
    def _render_digital_twin(self) -> Optional[np.ndarray]:
        """
        Render current digital twin view
        
        Returns:
            Rendered image or None
        """
        try:
            # Get active Gaussians
            gaussians = self.gaussian_model.get_active_gaussians()
            
            if gaussians.means.shape[0] == 0:
                return None
            
            # Create camera
            camera = Camera(
                width=self.config.camera_width,
                height=self.config.camera_height,
                fx=self.config.camera_fx,
                fy=self.config.camera_fy,
                cx=self.config.camera_cx,
                cy=self.config.camera_cy,
                R=torch.from_numpy(self.current_pose[:3, :3]).float().to(self.device),
                t=torch.from_numpy(self.current_pose[:3, 3]).float().to(self.device)
            )
            
            # Compute covariance
            covariances = self.gaussian_model.get_covariance(
                gaussians.scales,
                gaussians.rotations
            )
            
            # Render
            with torch.no_grad():
                rendered = self.renderer(
                    gaussians.means,
                    covariances,
                    gaussians.sh_coeffs[:, 0],  # Use DC component for color
                    gaussians.opacities,
                    camera
                )
            
            # Convert to numpy
            rendered_img = rendered['render'].cpu().numpy()
            rendered_img = (rendered_img * 255).astype(np.uint8)
            
            return rendered_img
            
        except Exception as e:
            print(f"[DigitalTwin] Render failed: {e}")
            return None
    
    def _on_healing_start(self):
        """Callback when healing starts"""
        print("[DigitalTwin] Self-healing activated")
        if self.on_healing_event:
            self.on_healing_event({'event': 'healing_start'})
    
    def _on_healing_end(self):
        """Callback when healing ends"""
        print("[DigitalTwin] Self-healing deactivated")
        if self.on_healing_event:
            self.on_healing_event({'event': 'healing_end'})
    
    def start(self):
        """Start the system"""
        self.is_running = True
        print("[DigitalTwin] System started")
    
    def stop(self):
        """Stop the system"""
        self.is_running = False
        print("[DigitalTwin] System stopped")
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        return {
            'frame_id': self.current_frame_id,
            'avg_processing_time': np.mean(self.processing_times) if self.processing_times else 0,
            'avg_fps': np.mean(self.fps_history) if self.fps_history else 0,
            'num_gaussians': self.gaussian_model.get_active_gaussians().means.shape[0],
            'num_keyframes': len(self.slam.keyframes) if hasattr(self.slam, 'keyframes') else 0,
            'healing_stats': self.healing.get_healing_stats()
        }
    
    def save_state(self, filepath: str):
        """Save system state to file"""
        state = {
            'gaussian_model': self.gaussian_model.state_dict(),
            'current_pose': self.current_pose,
            'frame_id': self.current_frame_id,
            'config': self.config
        }
        torch.save(state, filepath)
        print(f"[DigitalTwin] State saved to {filepath}")
    
    def load_state(self, filepath: str):
        """Load system state from file"""
        state = torch.load(filepath, map_location=self.device)
        self.gaussian_model.load_state_dict(state['gaussian_model'])
        self.current_pose = state['current_pose']
        self.current_frame_id = state['frame_id']
        print(f"[DigitalTwin] State loaded from {filepath}")


class DigitalTwinPipeline:
    """
    Async pipeline for processing video streams
    """
    
    def __init__(self, system: DigitalTwinSystem, buffer_size: int = 5):
        self.system = system
        self.buffer_size = buffer_size
        
        # Async processing
        self.input_queue: Queue = Queue(maxsize=buffer_size)
        self.output_queue: Queue = Queue(maxsize=buffer_size)
        self.processing_thread: Optional[threading.Thread] = None
        
    def start(self):
        """Start pipeline"""
        self.system.start()
        self.processing_thread = threading.Thread(target=self._process_loop)
        self.processing_thread.start()
        
    def stop(self):
        """Stop pipeline"""
        self.system.stop()
        if self.processing_thread:
            self.processing_thread.join()
    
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
    
    def push_frame(self, image: np.ndarray, timestamp: Optional[float] = None):
        """Push frame to input queue"""
        if not self.input_queue.full():
            self.input_queue.put({'image': image, 'timestamp': timestamp})
    
    def get_result(self) -> Optional[Dict]:
        """Get result from output queue"""
        if not self.output_queue.empty():
            return self.output_queue.get()
        return None
