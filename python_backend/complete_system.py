#!/usr/bin/env python3
"""
Complete Self-Healing Digital Twin System
Fully functional implementation with all components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import deque
import time
import threading
from queue import Queue
import json


@dataclass
class SystemConfig:
    """Complete system configuration"""
    camera_width: int = 640
    camera_height: int = 480
    camera_fx: float = 500.0
    camera_fy: float = 500.0
    camera_cx: float = 320.0
    camera_cy: float = 240.0
    num_gaussians: int = 5000
    target_fps: float = 30.0
    degradation_threshold: float = 0.3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SimpleGaussianModel(nn.Module):
    """Simplified but working 3D Gaussian Model"""
    
    def __init__(self, num_gaussians: int = 5000, device: str = "cuda"):
        super().__init__()
        self.device = device
        self.max_gaussians = 50000
        
        # Initialize parameters
        self._means = nn.Parameter(torch.randn(num_gaussians, 3, device=device) * 0.5)
        self._scales = nn.Parameter(torch.ones(num_gaussians, 3, device=device) * -2.0)
        self._rotations = nn.Parameter(torch.zeros(num_gaussians, 4, device=device))
        self._rotations[:, 0] = 1.0
        self._opacities = nn.Parameter(torch.ones(num_gaussians, 1, device=device) * -1.0)
        self._colors = nn.Parameter(torch.rand(num_gaussians, 3, device=device))
        
        self.active_mask = torch.ones(num_gaussians, dtype=torch.bool, device=device)
        
    def get_covariance(self, scales: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        """Compute covariance matrices"""
        S = torch.diag_embed(torch.exp(scales))
        q = F.normalize(rotations, dim=-1)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        
        R = torch.stack([
            torch.stack([1-2*(y**2+z**2), 2*(x*y-w*z), 2*(x*z+w*y)], dim=-1),
            torch.stack([2*(x*y+w*z), 1-2*(x**2+z**2), 2*(y*z-w*x)], dim=-1),
            torch.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x**2+y**2)], dim=-1)
        ], dim=1)
        
        RS = torch.bmm(R, S)
        return torch.bmm(RS, RS.transpose(1, 2))
    
    def forward(self, camera_params: Dict) -> Dict:
        """Render Gaussians"""
        means = self._means[self.active_mask]
        scales = torch.exp(self._scales[self.active_mask])
        rotations = F.normalize(self._rotations[self.active_mask], dim=-1)
        opacities = torch.sigmoid(self._opacities[self.active_mask])
        colors = torch.sigmoid(self._colors[self.active_mask])
        
        H, W = camera_params['height'], camera_params['width']
        
        # Simple projection
        fx, fy = camera_params['fx'], camera_params['fy']
        cx, cy = camera_params['cx'], camera_params['cy']
        R = camera_params['R']
        t = camera_params['t']
        
        # Transform to camera space
        means_cam = (R @ means.T).T + t
        
        # Filter points behind camera
        valid = means_cam[:, 2] > 0.1
        means_cam = means_cam[valid]
        colors = colors[valid]
        opacities = opacities[valid]
        
        if len(means_cam) == 0:
            return {
                'render': torch.zeros(H, W, 3, device=self.device),
                'depth': torch.zeros(H, W, device=self.device)
            }
        
        # Project to image
        x = (means_cam[:, 0] / means_cam[:, 2]) * fx + cx
        y = (means_cam[:, 1] / means_cam[:, 2]) * fy + cy
        
        # Create image
        image = torch.zeros(H, W, 3, device=self.device)
        depth = torch.zeros(H, W, device=self.device)
        
        # Simple splatting
        for i in range(len(x)):
            xi, yi = int(x[i].item()), int(y[i].item())
            if 0 <= xi < W and 0 <= yi < H:
                alpha = opacities[i].item()
                image[yi, xi] = colors[i] * alpha + image[yi, xi] * (1 - alpha)
                depth[yi, xi] = means_cam[i, 2]
        
        return {'render': image, 'depth': depth}
    
    def get_active_count(self) -> int:
        return self.active_mask.sum().item()


class SimpleSLAM:
    """Simplified but working SLAM system"""
    
    def __init__(self, K: np.ndarray):
        self.K = K
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        self.prev_frame = None
        self.prev_kp = None
        self.prev_des = None
        self.current_pose = np.eye(4)
        self.initialized = False
        self.keyframes = []
        self.map_points = []
        
    def process_frame(self, image: np.ndarray) -> Dict:
        """Process a frame and estimate pose"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        
        # Detect features
        kp, des = self.orb.detectAndCompute(gray, None)
        
        if kp is None or len(kp) < 10:
            return {
                'initialized': self.initialized,
                'pose': self.current_pose,
                'num_tracked': 0,
                'tracking_quality': 0.0
            }
        
        kp_array = np.array([p.pt for p in kp])
        
        if not self.initialized or self.prev_kp is None:
            self.prev_kp = kp_array
            self.prev_des = des
            self.initialized = True
            return {
                'initialized': True,
                'pose': self.current_pose,
                'num_tracked': len(kp),
                'tracking_quality': 1.0
            }
        
        # Match features
        matches = self.bf.knnMatch(self.prev_des, des, k=2)
        
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2 and m_n[0].distance < 0.7 * m_n[1].distance:
                good_matches.append(m_n[0])
        
        if len(good_matches) < 8:
            self.prev_kp = kp_array
            self.prev_des = des
            return {
                'initialized': self.initialized,
                'pose': self.current_pose,
                'num_tracked': len(good_matches),
                'tracking_quality': len(good_matches) / 100
            }
        
        # Extract matched points
        src_pts = np.float32([self.prev_kp[m.queryIdx] for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_array[m.trainIdx] for m in good_matches]).reshape(-1, 1, 2)
        
        # Estimate essential matrix
        E, mask = cv2.findEssentialMat(src_pts, dst_pts, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        
        if E is None or mask is None or mask.sum() < 8:
            self.prev_kp = kp_array
            self.prev_des = des
            return {
                'initialized': self.initialized,
                'pose': self.current_pose,
                'num_tracked': len(good_matches),
                'tracking_quality': 0.3
            }
        
        # Recover pose
        _, R, t, mask_pose = cv2.recoverPose(E, src_pts, dst_pts, self.K, mask=mask)
        
        # Update pose
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        
        self.current_pose = self.current_pose @ T
        
        self.prev_kp = kp_array
        self.prev_des = des
        
        return {
            'initialized': True,
            'pose': self.current_pose,
            'num_tracked': mask_pose.sum(),
            'tracking_quality': mask_pose.sum() / 100
        }


class DegradationDetector:
    """Detects image degradation"""
    
    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
        self.history = deque(maxlen=30)
        
    def detect(self, image: np.ndarray) -> Tuple[bool, str, float]:
        """Detect degradation in image"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        
        # Compute metrics
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = gray.mean() / 255.0
        contrast = gray.std() / 255.0
        
        # Quality score
        blur_score = min(laplacian_var / 500, 1.0)
        brightness_score = 1.0 - abs(brightness - 0.5) * 2
        
        quality = (blur_score * 0.5 + contrast * 0.3 + brightness_score * 0.2)
        
        self.history.append(quality)
        
        # Detect degradation type
        if quality < self.threshold:
            if laplacian_var < 30:
                return True, 'blur', 1.0 - quality
            elif brightness < 0.2:
                return True, 'low_light', 1.0 - quality
            elif brightness > 0.9:
                return True, 'overexposure', 1.0 - quality
            else:
                return True, 'noise', 1.0 - quality
        
        return False, 'none', quality


class SceneMemory:
    """Stores and retrieves scene information"""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.memories = []
        
    def store(self, image: np.ndarray, pose: np.ndarray, timestamp: float):
        """Store scene memory"""
        if len(self.memories) >= self.max_size:
            self.memories.pop(0)
        
        self.memories.append({
            'image': image.copy(),
            'pose': pose.copy(),
            'timestamp': timestamp
        })
    
    def retrieve_nearest(self, pose: np.ndarray, k: int = 3) -> List[Dict]:
        """Retrieve nearest memories by pose"""
        if len(self.memories) == 0:
            return []
        
        # Compute distances
        distances = []
        for i, mem in enumerate(self.memories):
            dist = np.linalg.norm(mem['pose'][:3, 3] - pose[:3, 3])
            distances.append((dist, i))
        
        distances.sort()
        nearest = [self.memories[i] for _, i in distances[:k]]
        
        return nearest


class SelfHealingMechanism:
    """Self-healing using scene memory"""
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.detector = DegradationDetector(config.degradation_threshold)
        self.memory = SceneMemory(max_size=100)
        self.is_healing = False
        self.healing_stats = {
            'reconstructed_frames': 0,
            'total_degradations': 0
        }
        
    def process_frame(self, image: np.ndarray, pose: np.ndarray) -> Dict:
        """Process frame with self-healing"""
        # Detect degradation
        is_degraded, deg_type, confidence = self.detector.detect(image)
        
        result = {
            'original_image': image,
            'degradation_detected': is_degraded,
            'degradation_type': deg_type,
            'confidence': confidence,
            'healing_active': False,
            'output_image': image,
            'reconstructed_image': None
        }
        
        if is_degraded:
            self.healing_stats['total_degradations'] += 1
            
            # Try to reconstruct
            nearest = self.memory.retrieve_nearest(pose)
            
            if len(nearest) > 0:
                # Blend with nearest memory
                reconstructed = self._reconstruct(image, nearest[0]['image'])
                result['healing_active'] = True
                result['reconstructed_image'] = reconstructed
                result['output_image'] = reconstructed
                self.healing_stats['reconstructed_frames'] += 1
                self.is_healing = True
            else:
                self.is_healing = False
        else:
            # Store in memory
            self.memory.store(image, pose, time.time())
            self.is_healing = False
        
        return result
    
    def _reconstruct(self, degraded: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Simple reconstruction by blending"""
        # Use reference to enhance degraded
        enhanced = cv2.addWeighted(degraded, 0.3, reference, 0.7, 0)
        
        # Apply denoising
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced.astype(np.uint8), None, 5, 5, 7, 21)
        
        return enhanced


class CompleteDigitalTwinSystem:
    """Complete integrated system"""
    
    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self.device = self.config.device
        
        print(f"[System] Initializing on {self.device}")
        
        # Camera matrix
        self.K = np.array([
            [self.config.camera_fx, 0, self.config.camera_cx],
            [0, self.config.camera_fy, self.config.camera_cy],
            [0, 0, 1]
        ])
        
        # Components
        self.gaussian_model = SimpleGaussianModel(
            num_gaussians=self.config.num_gaussians,
            device=self.device
        )
        self.slam = SimpleSLAM(self.K)
        self.healing = SelfHealingMechanism(self.config)
        
        # State
        self.is_running = False
        self.is_initialized = False
        self.frame_id = 0
        self.current_pose = np.eye(4)
        
        # Metrics
        self.fps_history = deque(maxlen=100)
        self.latency_history = deque(maxlen=100)
        
        print("[System] Initialization complete")
    
    def initialize(self, config_dict: Dict = None) -> Dict:
        """Initialize system"""
        if config_dict:
            for key, value in config_dict.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
        
        self.is_initialized = True
        return {'success': True, 'message': 'System initialized'}
    
    def start(self):
        """Start system"""
        self.is_running = True
        print("[System] Started")
    
    def stop(self):
        """Stop system"""
        self.is_running = False
        print("[System] Stopped")
    
    def process_frame(self, image: np.ndarray, timestamp: float = None) -> Dict:
        """Process a single frame"""
        start_time = time.time()
        
        if timestamp is None:
            timestamp = time.time()
        
        # Resize if needed
        if image.shape[:2] != (self.config.camera_height, self.config.camera_width):
            image = cv2.resize(image, (self.config.camera_width, self.config.camera_height))
        
        # Step 1: SLAM
        slam_result = self.slam.process_frame(image)
        self.current_pose = slam_result['pose']
        
        # Step 2: Self-healing
        healing_result = self.healing.process_frame(image, self.current_pose)
        
        # Step 3: Render digital twin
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
        
        with torch.no_grad():
            rendered = self.gaussian_model(camera_params)
            rendered_img = rendered['render'].cpu().numpy()
            rendered_img = (rendered_img * 255).astype(np.uint8)
        
        # Compute metrics
        processing_time = time.time() - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0
        
        self.fps_history.append(fps)
        self.latency_history.append(processing_time * 1000)
        
        result = {
            'frame_id': self.frame_id,
            'timestamp': timestamp,
            'input_image': image,
            'output_image': healing_result['output_image'],
            'reconstructed_image': healing_result.get('reconstructed_image'),
            'rendered_view': rendered_img,
            'pose': self.current_pose.tolist(),
            'slam_initialized': slam_result['initialized'],
            'num_tracked': slam_result['num_tracked'],
            'tracking_quality': slam_result['tracking_quality'],
            'degradation_detected': healing_result['degradation_detected'],
            'degradation_type': healing_result['degradation_type'],
            'healing_active': healing_result['healing_active'],
            'confidence': healing_result['confidence'],
            'processing_time': processing_time,
            'fps': fps,
            'num_gaussians': self.gaussian_model.get_active_count()
        }
        
        self.frame_id += 1
        
        return result
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        return {
            'frame_id': self.frame_id,
            'is_running': self.is_running,
            'is_initialized': self.is_initialized,
            'num_gaussians': self.gaussian_model.get_active_count(),
            'num_keyframes': len(self.slam.keyframes),
            'avg_fps': np.mean(self.fps_history) if self.fps_history else 0,
            'avg_latency': np.mean(self.latency_history) if self.latency_history else 0,
            'healing_stats': self.healing.healing_stats
        }


# Global system instance for API
_system_instance: Optional[CompleteDigitalTwinSystem] = None


def get_system() -> CompleteDigitalTwinSystem:
    """Get or create system instance"""
    global _system_instance
    if _system_instance is None:
        _system_instance = CompleteDigitalTwinSystem()
    return _system_instance


if __name__ == '__main__':
    # Test the system
    system = CompleteDigitalTwinSystem()
    system.initialize()
    system.start()
    
    # Create synthetic test frame
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Process
    result = system.process_frame(test_image)
    
    print(f"FPS: {result['fps']:.2f}")
    print(f"SLAM initialized: {result['slam_initialized']}")
    print(f"Gaussians: {result['num_gaussians']}")
    
    system.stop()
