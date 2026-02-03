"""
Evaluation Metrics for Digital Twin System
Tracks SLAM accuracy, reconstruction quality, and system performance
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import json


@dataclass
class SLAMMetrics:
    """SLAM performance metrics"""
    ate_mean: float  # Absolute Trajectory Error (m)
    ate_rmse: float
    ate_max: float
    rpe_mean: float  # Relative Pose Error
    rpe_rmse: float
    tracking_lost_count: int
    tracking_quality: float


@dataclass
class ReconstructionMetrics:
    """3D reconstruction quality metrics"""
    psnr: float
    ssim: float
    lpips: float
    chamfer_distance: float
    num_gaussians: int
    coverage: float


@dataclass
class SystemMetrics:
    """System performance metrics"""
    fps: float
    latency_ms: float
    memory_mb: float
    gpu_utilization: float
    power_consumption: float


class MetricsTracker:
    """
    Tracks and aggregates all system metrics
    """
    
    def __init__(self):
        self.slam_metrics_history = []
        self.reconstruction_metrics_history = []
        self.system_metrics_history = []
        
        self.frame_times = []
        self.pose_errors = []
        self.reconstruction_errors = []
        
    def add_frame_time(self, processing_time: float):
        """Record frame processing time"""
        self.frame_times.append(processing_time)
    
    def add_pose_error(self, estimated_pose: np.ndarray, gt_pose: np.ndarray):
        """Record pose estimation error"""
        error = self.compute_pose_error(estimated_pose, gt_pose)
        self.pose_errors.append(error)
    
    def add_reconstruction_error(self, rendered: np.ndarray, gt_image: np.ndarray):
        """Record reconstruction error"""
        psnr = self.compute_psnr(rendered, gt_image)
        ssim = self.compute_ssim(rendered, gt_image)
        self.reconstruction_errors.append({'psnr': psnr, 'ssim': ssim})
    
    def compute_pose_error(self, est: np.ndarray, gt: np.ndarray) -> Dict:
        """Compute pose error metrics"""
        # Translation error
        t_error = np.linalg.norm(est[:3, 3] - gt[:3, 3])
        
        # Rotation error (angle between rotations)
        R_error = est[:3, :3].T @ gt[:3, :3]
        trace = np.trace(R_error)
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        
        return {
            'translation_error': t_error,
            'rotation_error': np.degrees(angle)
        }
    
    def compute_psnr(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute PSNR"""
        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        if mse == 0:
            return 100.0
        return 20 * np.log10(255.0 / np.sqrt(mse))
    
    def compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute SSIM (simplified)"""
        # Convert to grayscale
        if len(img1.shape) == 3:
            img1 = np.mean(img1, axis=2)
        if len(img2.shape) == 3:
            img2 = np.mean(img2, axis=2)
        
        # Constants
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        # Means
        mu1 = cv2.GaussianBlur(img1.astype(float), (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2.astype(float), (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(img1.astype(float) ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2.astype(float) ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1.astype(float) * img2.astype(float), (11, 11), 1.5) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return ssim_map.mean()
    
    def get_slam_metrics(self) -> SLAMMetrics:
        """Compute SLAM metrics from history"""
        if not self.pose_errors:
            return SLAMMetrics(0, 0, 0, 0, 0, 0, 0)
        
        trans_errors = [e['translation_error'] for e in self.pose_errors]
        
        return SLAMMetrics(
            ate_mean=np.mean(trans_errors),
            ate_rmse=np.sqrt(np.mean([e ** 2 for e in trans_errors])),
            ate_max=np.max(trans_errors),
            rpe_mean=0,  # Would need relative pose computation
            rpe_rmse=0,
            tracking_lost_count=sum(1 for e in trans_errors if e > 1.0),
            tracking_quality=1.0 - min(np.mean(trans_errors), 1.0)
        )
    
    def get_reconstruction_metrics(self) -> ReconstructionMetrics:
        """Compute reconstruction metrics"""
        if not self.reconstruction_errors:
            return ReconstructionMetrics(0, 0, 0, 0, 0, 0)
        
        psnrs = [e['psnr'] for e in self.reconstruction_errors]
        ssims = [e['ssim'] for e in self.reconstruction_errors]
        
        return ReconstructionMetrics(
            psnr=np.mean(psnrs),
            ssim=np.mean(ssims),
            lpips=0,  # Would need LPIPS model
            chamfer_distance=0,  # Would need point cloud comparison
            num_gaussians=0,  # Would need model info
            coverage=0  # Would need scene analysis
        )
    
    def get_system_metrics(self) -> SystemMetrics:
        """Compute system performance metrics"""
        if not self.frame_times:
            return SystemMetrics(0, 0, 0, 0, 0)
        
        fps = 1.0 / np.mean(self.frame_times)
        latency = np.mean(self.frame_times) * 1000  # ms
        
        # Memory usage
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        
        return SystemMetrics(
            fps=fps,
            latency_ms=latency,
            memory_mb=memory_mb,
            gpu_utilization=0,  # Would need nvidia-ml-py
            power_consumption=0  # Would need hardware monitoring
        )
    
    def get_summary(self) -> Dict:
        """Get complete metrics summary"""
        return {
            'slam': self.get_slam_metrics().__dict__,
            'reconstruction': self.get_reconstruction_metrics().__dict__,
            'system': self.get_system_metrics().__dict__,
            'total_frames': len(self.frame_times),
            'total_pose_errors': len(self.pose_errors)
        }
    
    def save_report(self, filepath: str):
        """Save metrics report to file"""
        summary = self.get_summary()
        
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Metrics report saved to {filepath}")


import cv2
import psutil


class BenchmarkSuite:
    """
    Comprehensive benchmarking suite
    """
    
    def __init__(self, system):
        self.system = system
        self.metrics_tracker = MetricsTracker()
    
    def run_benchmark(
        self,
        dataset,
        num_frames: int = 100,
        save_results: bool = True
    ) -> Dict:
        """
        Run comprehensive benchmark
        
        Args:
            dataset: Dataset to benchmark on
            num_frames: Number of frames to process
            save_results: Whether to save results
            
        Returns:
            results: Dictionary with all metrics
        """
        print(f"Running benchmark on {num_frames} frames...")
        
        for i in range(num_frames):
            # Get frame
            data = dataset[i]
            image = data['image'].numpy()
            gt_pose = data.get('gt_pose', None)
            
            # Process
            import time
            start = time.time()
            result = self.system.process_frame(image)
            elapsed = time.time() - start
            
            # Record metrics
            self.metrics_tracker.add_frame_time(elapsed)
            
            if gt_pose is not None:
                self.metrics_tracker.add_pose_error(result['pose'], gt_pose.numpy())
            
            # Progress
            if i % 10 == 0:
                print(f"Processed {i}/{num_frames} frames")
        
        # Get summary
        summary = self.metrics_tracker.get_summary()
        
        if save_results:
            self.metrics_tracker.save_report('benchmark_report.json')
        
        return summary
