"""
Dataset Loaders for Autonomous Driving
Supports KITTI, nuScenes, and synthetic data
"""

import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from dataclasses import dataclass


@dataclass
class CameraInfo:
    """Camera calibration information"""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    
    # Extrinsics (camera to vehicle)
    R: np.ndarray
    t: np.ndarray
    
    def get_intrinsics_matrix(self) -> np.ndarray:
        """Get 3x3 intrinsics matrix"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])


class KITTIDataset(Dataset):
    """
    KITTI Odometry Dataset Loader
    """
    
    def __init__(
        self,
        root_dir: str,
        sequence: str = '00',
        start_frame: int = 0,
        end_frame: int = None,
        image_size: Tuple[int, int] = (640, 480),
        load_gt_poses: bool = True
    ):
        self.root_dir = Path(root_dir)
        self.sequence = sequence
        self.image_size = image_size
        self.load_gt_poses = load_gt_poses
        
        # Image directory
        self.image_dir = self.root_dir / 'sequences' / sequence / 'image_2'
        
        # Calibration file
        self.calib_file = self.root_dir / 'sequences' / sequence / 'calib.txt'
        
        # Ground truth poses
        if load_gt_poses:
            self.poses_file = self.root_dir / 'poses' / f'{sequence}.txt'
            self.poses = self._load_poses()
        else:
            self.poses = None
        
        # Load calibration
        self.camera_info = self._load_calibration()
        
        # Get image list
        self.image_files = sorted(self.image_dir.glob('*.png'))
        
        if end_frame is None:
            end_frame = len(self.image_files)
        
        self.image_files = self.image_files[start_frame:end_frame]
        
        if self.poses is not None:
            self.poses = self.poses[start_frame:end_frame]
        
        print(f"KITTI Dataset loaded: {len(self.image_files)} frames")
    
    def _load_calibration(self) -> CameraInfo:
        """Load camera calibration from file"""
        with open(self.calib_file, 'r') as f:
            lines = f.readlines()
        
        # Parse P2 projection matrix (left color camera)
        p2_line = [l for l in lines if l.startswith('P2:')][0]
        p2 = np.array([float(x) for x in p2_line.split()[1:]]).reshape(3, 4)
        
        # Extract intrinsics
        fx = p2[0, 0]
        fy = p2[1, 1]
        cx = p2[0, 2]
        cy = p2[1, 2]
        
        # Load R and t from Tr (camera to velodyne)
        tr_line = [l for l in lines if l.startswith('Tr:')][0]
        tr = np.array([float(x) for x in tr_line.split()[1:]]).reshape(3, 4)
        
        R = tr[:, :3]
        t = tr[:, 3]
        
        return CameraInfo(
            width=int(cx * 2),
            height=int(cy * 2),
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            R=R,
            t=t
        )
    
    def _load_poses(self) -> List[np.ndarray]:
        """Load ground truth poses"""
        poses = []
        with open(self.poses_file, 'r') as f:
            for line in f:
                pose = np.array([float(x) for x in line.split()]).reshape(3, 4)
                # Convert to 4x4
                pose_4x4 = np.eye(4)
                pose_4x4[:3] = pose
                poses.append(pose_4x4)
        return poses
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single frame"""
        # Load image
        image_path = self.image_files[idx]
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, self.image_size)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image)
        
        result = {
            'image': image_tensor,
            'frame_id': idx,
            'camera_info': self.camera_info
        }
        
        # Add ground truth pose if available
        if self.poses is not None:
            result['gt_pose'] = torch.from_numpy(self.poses[idx]).float()
        
        return result


class SyntheticDataset(Dataset):
    """
    Synthetic dataset for testing
    Generates moving scenes with vehicles, pedestrians, etc.
    """
    
    def __init__(
        self,
        num_frames: int = 1000,
        image_size: Tuple[int, int] = (640, 480),
        num_objects: int = 5,
        camera_motion: str = 'forward'
    ):
        self.num_frames = num_frames
        self.image_size = image_size
        self.num_objects = num_objects
        self.camera_motion = camera_motion
        
        # Camera parameters
        self.camera_info = CameraInfo(
            width=image_size[0],
            height=image_size[1],
            fx=500.0,
            fy=500.0,
            cx=image_size[0] / 2,
            cy=image_size[1] / 2,
            R=np.eye(3),
            t=np.zeros(3)
        )
        
        # Initialize objects
        self.objects = self._init_objects()
        
        # Camera trajectory
        self.camera_poses = self._generate_camera_trajectory()
        
        print(f"Synthetic Dataset: {num_frames} frames, {num_objects} objects")
    
    def _init_objects(self) -> List[Dict]:
        """Initialize dynamic objects"""
        objects = []
        
        for i in range(self.num_objects):
            obj = {
                'id': i,
                'type': np.random.choice(['vehicle', 'pedestrian', 'cyclist']),
                'position': np.array([
                    np.random.uniform(-10, 10),
                    np.random.uniform(0, 2),
                    np.random.uniform(5, 30)
                ]),
                'velocity': np.array([
                    np.random.uniform(-0.5, 0.5),
                    0,
                    np.random.uniform(-2, -0.5) if np.random.rand() > 0.5 else np.random.uniform(0.5, 2)
                ]),
                'size': np.random.uniform(0.5, 2.0),
                'color': np.random.randint(50, 200, 3)
            }
            objects.append(obj)
        
        return objects
    
    def _generate_camera_trajectory(self) -> List[np.ndarray]:
        """Generate camera trajectory"""
        poses = []
        
        for i in range(self.num_frames):
            pose = np.eye(4)
            
            if self.camera_motion == 'forward':
                pose[2, 3] = i * 0.1  # Move forward in Z
            elif self.camera_motion == 'circular':
                angle = i * 0.02
                pose[0, 3] = np.sin(angle) * 5
                pose[2, 3] = np.cos(angle) * 5
                # Rotate to face center
                pose[:3, :3] = np.array([
                    [np.cos(angle + np.pi), 0, np.sin(angle + np.pi)],
                    [0, 1, 0],
                    [-np.sin(angle + np.pi), 0, np.cos(angle + np.pi)]
                ])
            elif self.camera_motion == 'sine':
                pose[0, 3] = np.sin(i * 0.05) * 2
                pose[2, 3] = i * 0.1
            
            poses.append(pose)
        
        return poses
    
    def _render_frame(self, frame_id: int) -> np.ndarray:
        """Render synthetic frame"""
        h, w = self.image_size
        image = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Sky gradient
        for y in range(h):
            image[y, :] = int(135 - 50 * (y / h))
        
        # Ground
        ground_y = int(h * 0.6)
        image[ground_y:, :] = [80, 80, 80]
        
        # Road
        road_left = int(w * 0.3)
        road_right = int(w * 0.7)
        image[ground_y:, road_left:road_right] = [60, 60, 60]
        
        # Road lines
        for i in range(road_left, road_right, 50):
            cv2.rectangle(image, (i, h - 20), (i + 25, h - 10), (200, 200, 200), -1)
        
        # Update and render objects
        camera_pose = self.camera_poses[frame_id]
        
        for obj in self.objects:
            # Update position
            obj['position'] += obj['velocity']
            
            # Transform to camera coordinates
            pos_cam = camera_pose[:3, :3] @ obj['position'] + camera_pose[:3, 3]
            
            # Project to image
            if pos_cam[2] > 0.1:  # In front of camera
                x = int(pos_cam[0] / pos_cam[2] * self.camera_info.fx + self.camera_info.cx)
                y = int(pos_cam[1] / pos_cam[2] * self.camera_info.fy + self.camera_info.cy)
                
                # Size based on distance
                size = int(obj['size'] * 100 / pos_cam[2])
                
                if 0 <= x < w and 0 <= y < h:
                    if obj['type'] == 'vehicle':
                        cv2.rectangle(image, (x - size, y - size), (x + size, y + size), obj['color'].tolist(), -1)
                    elif obj['type'] == 'pedestrian':
                        cv2.circle(image, (x, y), size, obj['color'].tolist(), -1)
                    else:
                        cv2.ellipse(image, (x, y), (size, size // 2), 0, 0, 360, obj['color'].tolist(), -1)
        
        # Add noise
        noise = np.random.normal(0, 5, image.shape).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return image
    
    def __len__(self) -> int:
        return self.num_frames
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single frame"""
        # Render frame
        image = self._render_frame(idx)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image)
        
        return {
            'image': image_tensor,
            'frame_id': idx,
            'camera_info': self.camera_info,
            'gt_pose': torch.from_numpy(self.camera_poses[idx]).float()
        }


class DataLoaderManager:
    """
    Manages data loading for training and evaluation
    """
    
    def __init__(
        self,
        dataset_type: str = 'synthetic',
        dataset_config: Dict = None,
        batch_size: int = 1,
        num_workers: int = 4
    ):
        self.dataset_type = dataset_type
        self.dataset_config = dataset_config or {}
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        self.dataset = self._create_dataset()
    
    def _create_dataset(self) -> Dataset:
        """Create dataset based on type"""
        if self.dataset_type == 'kitti':
            return KITTIDataset(**self.dataset_config)
        elif self.dataset_type == 'synthetic':
            return SyntheticDataset(**self.dataset_config)
        else:
            raise ValueError(f"Unknown dataset type: {self.dataset_type}")
    
    def get_dataloader(self, shuffle: bool = True) -> DataLoader:
        """Get PyTorch DataLoader"""
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_streaming_iterator(self):
        """Get streaming iterator for real-time processing"""
        while True:
            for item in self.dataset:
                yield item
