"""
Self-Healing Perception Mechanism
Reconstructs missing visual data using previously learned scene information
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from collections import deque
import time
from enum import Enum


class DegradationType(Enum):
    """Types of visual degradation"""
    RAIN = "rain"
    FOG = "fog"
    OCCLUSION = "occlusion"
    SENSOR_FAILURE = "sensor_failure"
    MOTION_BLUR = "motion_blur"
    LOW_LIGHT = "low_light"
    NOISE = "noise"
    UNKNOWN = "unknown"


@dataclass
class SystemHealth:
    """System health metrics"""
    timestamp: float
    camera_status: bool = True
    tracking_quality: float = 1.0
    num_tracked_features: int = 0
    reconstruction_quality: float = 1.0
    degradation_detected: bool = False
    degradation_type: DegradationType = DegradationType.UNKNOWN
    confidence: float = 1.0
    
    # Historical metrics
    quality_history: deque = field(default_factory=lambda: deque(maxlen=100))


@dataclass
class HealingState:
    """State of the healing mechanism"""
    is_healing: bool = False
    healing_start_time: float = 0.0
    healing_duration: float = 0.0
    fallback_active: bool = False
    reconstructed_frames: int = 0
    healing_success_rate: float = 0.0


class DegradationDetector:
    """
    Detects visual degradation in camera input
    """
    
    def __init__(
        self,
        quality_threshold: float = 0.3,
        history_size: int = 30,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.quality_threshold = quality_threshold
        self.history_size = history_size
        self.device = device
        
        # Quality history
        self.quality_history: deque = deque(maxlen=history_size)
        self.feature_history: deque = deque(maxlen=history_size)
        
        # Detection models (simplified - would use trained CNN in production)
        self.degradation_classifier = self._build_classifier()
        
    def _build_classifier(self) -> nn.Module:
        """Build lightweight degradation classifier"""
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, len(DegradationType))
        ).to(self.device)
    
    def detect(
        self,
        image: np.ndarray,
        num_tracked_features: int,
        tracking_quality: float
    ) -> Tuple[bool, DegradationType, float]:
        """
        Detect degradation in input
        
        Args:
            image: Current camera image
            num_tracked_features: Number of tracked features
            tracking_quality: Tracking quality score
            
        Returns:
            (degradation_detected, degradation_type, confidence)
        """
        # Update history
        self.feature_history.append(num_tracked_features)
        
        # Check feature count drop
        if len(self.feature_history) >= 5:
            recent_avg = np.mean(list(self.feature_history)[-5:])
            historical_avg = np.mean(self.feature_history) if len(self.feature_history) > 5 else recent_avg
            
            if historical_avg > 0 and recent_avg / historical_avg < 0.5:
                return True, DegradationType.OCCLUSION, 0.8
        
        # Check tracking quality
        if tracking_quality < self.quality_threshold:
            # Try to classify degradation type
            degradation_type = self._classify_degradation(image)
            return True, degradation_type, 1.0 - tracking_quality
        
        # Analyze image statistics
        image_quality = self._analyze_image_quality(image)
        
        if image_quality < self.quality_threshold:
            degradation_type = self._classify_degradation(image)
            return True, degradation_type, 1.0 - image_quality
        
        return False, DegradationType.UNKNOWN, 0.0
    
    def _analyze_image_quality(self, image: np.ndarray) -> float:
        """
        Analyze image quality metrics
        
        Args:
            image: Input image
            
        Returns:
            quality_score: 0-1 quality score
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        # Compute metrics
        # 1. Blur detection (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var()
        blur_score = min(laplacian_var / 500, 1.0)
        
        # 2. Contrast
        contrast = gray.std() / 255.0
        
        # 3. Brightness
        brightness = gray.mean() / 255.0
        brightness_score = 1.0 - abs(brightness - 0.5) * 2
        
        # Combined score
        quality = (blur_score * 0.4 + contrast * 0.3 + brightness_score * 0.3)
        
        return quality
    
    def _classify_degradation(self, image: np.ndarray) -> DegradationType:
        """
        Classify type of degradation
        
        Args:
            image: Input image
            
        Returns:
            degradation_type
        """
        # Simplified classification based on image statistics
        # In production, would use trained CNN
        
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        # Compute metrics
        laplacian_var = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var()
        brightness = gray.mean()
        
        # Heuristic classification
        if laplacian_var < 50:
            return DegradationType.MOTION_BLUR
        elif brightness < 50:
            return DegradationType.LOW_LIGHT
        elif brightness > 200:
            return DegradationType.SENSOR_FAILURE
        else:
            return DegradationType.UNKNOWN


class SceneMemory:
    """
    Memory module for storing and retrieving scene information
    Enables reconstruction of missing visual data
    """
    
    def __init__(
        self,
        max_memory_size: int = 1000,
        spatial_resolution: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.max_memory_size = max_memory_size
        self.spatial_resolution = spatial_resolution
        self.device = device
        
        # Memory storage
        self.memory_buffer: deque = deque(maxlen=max_memory_size)
        self.spatial_index: Dict[Tuple[int, int, int], List[int]] = {}
        
        # Feature encoder for compact representation
        self.feature_encoder = self._build_encoder()
        
    def _build_encoder(self) -> nn.Module:
        """Build scene feature encoder"""
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten()
        ).to(self.device)
    
    def store(
        self,
        image: torch.Tensor,
        pose: torch.Tensor,
        gaussian_params: Dict,
        timestamp: float
    ):
        """
        Store scene information in memory
        
        Args:
            image: Camera image [H, W, 3]
            pose: Camera pose [4, 4]
            gaussian_params: Gaussian scene representation
            timestamp: Timestamp
        """
        # Encode image to compact feature
        with torch.no_grad():
            if image.dim() == 3:
                image_batch = image.permute(2, 0, 1).unsqueeze(0)
            else:
                image_batch = image.unsqueeze(0)
            
            features = self.feature_encoder(image_batch.to(self.device))
        
        # Get camera position
        camera_pos = pose[:3, 3].cpu().numpy()
        
        # Create memory entry
        entry = {
            'features': features.cpu(),
            'pose': pose.cpu(),
            'gaussians': gaussian_params,
            'timestamp': timestamp,
            'position': camera_pos
        }
        
        # Add to buffer
        idx = len(self.memory_buffer)
        self.memory_buffer.append(entry)
        
        # Update spatial index
        grid_pos = self._world_to_grid(camera_pos)
        if grid_pos not in self.spatial_index:
            self.spatial_index[grid_pos] = []
        self.spatial_index[grid_pos].append(idx)
    
    def retrieve(
        self,
        query_pose: torch.Tensor,
        k: int = 5
    ) -> List[Dict]:
        """
        Retrieve nearest scene memories
        
        Args:
            query_pose: Query camera pose [4, 4]
            k: Number of nearest memories to retrieve
            
        Returns:
            List of memory entries
        """
        query_pos = query_pose[:3, 3].cpu().numpy()
        query_grid = self._world_to_grid(query_pos)
        
        # Search nearby grid cells
        candidates = []
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    neighbor_grid = (query_grid[0] + dx, query_grid[1] + dy, query_grid[2] + dz)
                    if neighbor_grid in self.spatial_index:
                        candidates.extend(self.spatial_index[neighbor_grid])
        
        if len(candidates) == 0:
            return []
        
        # Sort by distance
        distances = []
        for idx in candidates:
            entry = self.memory_buffer[idx]
            dist = np.linalg.norm(entry['position'] - query_pos)
            distances.append((dist, idx))
        
        distances.sort()
        
        # Return k nearest
        nearest = [self.memory_buffer[idx] for _, idx in distances[:k]]
        
        return nearest
    
    def _world_to_grid(self, position: np.ndarray) -> Tuple[int, int, int]:
        """Convert world position to grid coordinates"""
        return tuple((position / self.spatial_resolution).astype(int))


class SelfHealingMechanism:
    """
    Self-healing perception mechanism
    Reconstructs missing visual data using scene memory
    """
    
    def __init__(
        self,
        gaussian_model,
        renderer,
        degradation_threshold: float = 0.3,
        healing_timeout: float = 5.0,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.gaussian_model = gaussian_model
        self.renderer = renderer
        self.degradation_threshold = degradation_threshold
        self.healing_timeout = healing_timeout
        self.device = device
        
        # Components
        self.degradation_detector = DegradationDetector(degradation_threshold)
        self.scene_memory = SceneMemory()
        
        # State
        self.health = SystemHealth(timestamp=time.time())
        self.healing_state = HealingState()
        
        # Reconstruction model
        self.reconstruction_net = self._build_reconstruction_network()
        
        # Callbacks
        self.on_healing_start: Optional[Callable] = None
        self.on_healing_end: Optional[Callable] = None
        
    def _build_reconstruction_network(self) -> nn.Module:
        """Build image reconstruction network"""
        return nn.Sequential(
            nn.Conv2d(128 + 3, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        ).to(self.device)
    
    def process_frame(
        self,
        image: np.ndarray,
        pose: Optional[np.ndarray] = None,
        num_tracked_features: int = 0,
        tracking_quality: float = 1.0
    ) -> Dict:
        """
        Process frame with self-healing capability
        
        Args:
            image: Input camera image
            pose: Estimated camera pose (optional)
            num_tracked_features: Number of tracked features
            tracking_quality: Tracking quality score
            
        Returns:
            Dictionary with processed results
        """
        current_time = time.time()
        
        # Update health metrics
        self.health.timestamp = current_time
        self.health.num_tracked_features = num_tracked_features
        self.health.tracking_quality = tracking_quality
        self.health.quality_history.append(tracking_quality)
        
        # Detect degradation
        degradation_detected, deg_type, confidence = self.degradation_detector.detect(
            image, num_tracked_features, tracking_quality
        )
        
        self.health.degradation_detected = degradation_detected
        self.health.degradation_type = deg_type
        self.health.confidence = confidence
        
        result = {
            'original_image': image,
            'degradation_detected': degradation_detected,
            'degradation_type': deg_type.value if degradation_detected else None,
            'confidence': confidence,
            'healing_active': False,
            'reconstructed_image': None,
            'health_status': self.health
        }
        
        if degradation_detected:
            # Activate healing mechanism
            if not self.healing_state.is_healing:
                self._start_healing()
            
            # Reconstruct missing data
            reconstructed = self._reconstruct_image(image, pose)
            
            result['healing_active'] = True
            result['reconstructed_image'] = reconstructed
            result['output_image'] = reconstructed if reconstructed is not None else image
            
            self.healing_state.reconstructed_frames += 1
        else:
            # Normal operation - store scene memory
            if pose is not None:
                self._store_scene_memory(image, pose)
            
            result['output_image'] = image
            
            # End healing if active
            if self.healing_state.is_healing:
                self._end_healing()
        
        return result
    
    def _start_healing(self):
        """Start healing process"""
        self.healing_state.is_healing = True
        self.healing_state.healing_start_time = time.time()
        self.healing_state.fallback_active = True
        
        if self.on_healing_start:
            self.on_healing_start()
        
        print(f"[Self-Healing] Activated at {self.healing_state.healing_start_time}")
    
    def _end_healing(self):
        """End healing process"""
        self.healing_state.is_healing = False
        self.healing_state.healing_duration = time.time() - self.healing_state.healing_start_time
        self.healing_state.fallback_active = False
        
        if self.on_healing_end:
            self.on_healing_end()
        
        print(f"[Self-Healing] Deactivated. Duration: {self.healing_state.healing_duration:.2f}s")
    
    def _reconstruct_image(
        self,
        image: np.ndarray,
        pose: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """
        Reconstruct image using scene memory
        
        Args:
            image: Degraded input image
            pose: Current camera pose
            
        Returns:
            Reconstructed image or None
        """
        if pose is None:
            return None
        
        # Convert pose to tensor
        pose_tensor = torch.from_numpy(pose).float().to(self.device)
        
        # Retrieve nearest scene memories
        memories = self.scene_memory.retrieve(pose_tensor, k=3)
        
        if len(memories) == 0:
            return None
        
        # Use Gaussian splatting to render view
        try:
            # Get Gaussian parameters from nearest memory
            nearest = memories[0]
            gaussians = nearest['gaussians']
            
            # Render from current pose
            camera_params = {
                'width': image.shape[1],
                'height': image.shape[0],
                'fx': 500.0,
                'fy': 500.0,
                'cx': image.shape[1] / 2,
                'cy': image.shape[0] / 2,
                'R': pose_tensor[:3, :3],
                't': pose_tensor[:3, 3]
            }
            
            # Render
            with torch.no_grad():
                rendered = self.renderer(
                    gaussians['means'],
                    gaussians['covariances'],
                    gaussians['colors'],
                    gaussians['opacities'],
                    camera_params
                )
            
            reconstructed = rendered['render'].cpu().numpy()
            
            return (reconstructed * 255).astype(np.uint8)
            
        except Exception as e:
            print(f"[Self-Healing] Reconstruction failed: {e}")
            return None
    
    def _store_scene_memory(self, image: np.ndarray, pose: np.ndarray):
        """Store scene information in memory"""
        # Convert to tensors
        image_tensor = torch.from_numpy(image).float() / 255.0
        pose_tensor = torch.from_numpy(pose).float()
        
        # Get Gaussian parameters
        gaussians = self.gaussian_model.get_active_gaussians()
        
        # Store in memory
        self.scene_memory.store(
            image_tensor,
            pose_tensor,
            {
                'means': gaussians.means,
                'covariances': self.gaussian_model.get_covariance(
                    gaussians.scales,
                    gaussians.rotations
                ),
                'colors': gaussians.sh_coeffs[:, 0],  # Use DC component
                'opacities': gaussians.opacities
            },
            time.time()
        )
    
    def get_health_status(self) -> SystemHealth:
        """Get current system health"""
        return self.health
    
    def get_healing_stats(self) -> Dict:
        """Get healing mechanism statistics"""
        return {
            'is_healing': self.healing_state.is_healing,
            'healing_duration': self.healing_state.healing_duration,
            'reconstructed_frames': self.healing_state.reconstructed_frames,
            'memory_size': len(self.scene_memory.memory_buffer),
            'degradation_history': list(self.health.quality_history)
        }


# Import cv2 for Laplacian
import cv2
