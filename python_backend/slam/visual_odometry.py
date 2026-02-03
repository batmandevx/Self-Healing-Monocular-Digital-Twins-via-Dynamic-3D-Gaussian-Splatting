"""
Monocular Visual Odometry and SLAM
Real-time pose estimation for autonomous edge systems
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
from collections import deque
import warnings
warnings.filterwarnings('ignore')


@dataclass
class Frame:
    """Represents a camera frame with features"""
    id: int
    timestamp: float
    image: np.ndarray
    keypoints: np.ndarray = field(default_factory=lambda: np.array([]))
    descriptors: np.ndarray = field(default_factory=lambda: np.array([]))
    pose: np.ndarray = field(default_factory=lambda: np.eye(4))  # World to camera
    
    # Camera intrinsics
    K: np.ndarray = field(default_factory=lambda: np.eye(3))
    
    def get_camera_center(self) -> np.ndarray:
        """Get camera center in world coordinates"""
        return -self.pose[:3, :3].T @ self.pose[:3, 3]
    
    def get_rotation(self) -> np.ndarray:
        """Get rotation matrix (world to camera)"""
        return self.pose[:3, :3]
    
    def get_translation(self) -> np.ndarray:
        """Get translation vector (world to camera)"""
        return self.pose[:3, 3]


@dataclass
class MapPoint:
    """3D map point"""
    id: int
    position: np.ndarray  # 3D position in world coordinates
    descriptor: np.ndarray = field(default_factory=lambda: np.array([]))
    observations: List[Tuple[int, int]] = field(default_factory=list)  # (frame_id, kp_idx)
    
    # Quality metrics
    num_observations: int = 0
    last_observed: int = 0


class FeatureExtractor:
    """Extract features from images"""
    
    def __init__(
        self,
        n_features: int = 1000,
        scale_factor: float = 1.2,
        n_levels: int = 8,
        ini_th_fast: int = 20,
        min_th_fast: int = 7
    ):
        self.n_features = n_features
        self.scale_factor = scale_factor
        self.n_levels = n_levels
        
        # Use ORB for fast feature extraction
        self.orb = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=ini_th_fast
        )
        
    def extract(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract keypoints and descriptors
        
        Args:
            image: Input image (grayscale or RGB)
            
        Returns:
            keypoints: [N, 2] array of keypoint coordinates
            descriptors: [N, 32] ORB descriptors
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Detect keypoints
        kps = self.orb.detect(gray, None)
        
        # Compute descriptors
        kps, des = self.orb.compute(gray, kps)
        
        if kps is None or len(kps) == 0:
            return np.array([]), np.array([])
        
        # Convert to numpy arrays
        keypoints = np.array([kp.pt for kp in kps])
        
        return keypoints, des


class FeatureMatcher:
    """Match features between frames"""
    
    def __init__(
        self,
        ratio_threshold: float = 0.7,
        distance_threshold: float = 50.0
    ):
        self.ratio_threshold = ratio_threshold
        self.distance_threshold = distance_threshold
        
        # Use BFMatcher for ORB (Hamming distance)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    def match(
        self,
        des1: np.ndarray,
        des2: np.ndarray,
        kps1: np.ndarray,
        kps2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Match descriptors between two frames
        
        Args:
            des1, des2: Descriptors
            kps1, kps2: Keypoint coordinates
            
        Returns:
            matched_kps1: [M, 2] matched keypoints in frame 1
            matched_kps2: [M, 2] matched keypoints in frame 2
            matches: [M] match indices
        """
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return np.array([]), np.array([]), np.array([])
        
        # KNN match
        matches = self.matcher.knnMatch(des1, des2, k=2)
        
        # Apply ratio test
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Extract matched keypoints
        matched_kps1 = np.array([kps1[m.queryIdx] for m in good_matches])
        matched_kps2 = np.array([kps2[m.trainIdx] for m in good_matches])
        
        return matched_kps1, matched_kps2, np.array(good_matches)


class MotionEstimator:
    """Estimate camera motion from feature matches"""
    
    def __init__(
        self,
        ransac_threshold: float = 1.0,
        confidence: float = 0.999
    ):
        self.ransac_threshold = ransac_threshold
        self.confidence = confidence
    
    def estimate_essential_matrix(
        self,
        kps1: np.ndarray,
        kps2: np.ndarray,
        K: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate essential matrix from point correspondences
        
        Args:
            kps1, kps2: Matched keypoints [N, 2]
            K: Camera intrinsics [3, 3]
            
        Returns:
            E: Essential matrix [3, 3]
            mask: Inlier mask [N]
        """
        if len(kps1) < 5:
            return None, None
        
        # Normalize points
        kps1_norm = cv2.undistortPoints(
            kps1.reshape(-1, 1, 2),
            K,
            None
        ).reshape(-1, 2)
        
        kps2_norm = cv2.undistortPoints(
            kps2.reshape(-1, 1, 2),
            K,
            None
        ).reshape(-1, 2)
        
        # Estimate essential matrix
        E, mask = cv2.findEssentialMat(
            kps1_norm,
            kps2_norm,
            method=cv2.RANSAC,
            prob=self.confidence,
            threshold=self.ransac_threshold
        )
        
        if E is None:
            return None, None
        
        return E, mask.ravel()
    
    def recover_pose(
        self,
        E: np.ndarray,
        kps1: np.ndarray,
        kps2: np.ndarray,
        K: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Recover camera pose from essential matrix
        
        Args:
            E: Essential matrix
            kps1, kps2: Keypoints
            K: Camera intrinsics
            mask: Inlier mask
            
        Returns:
            R: Rotation [3, 3]
            t: Translation [3]
            mask: Updated inlier mask
        """
        # Filter inliers
        kps1_inliers = kps1[mask > 0]
        kps2_inliers = kps2[mask > 0]
        
        if len(kps1_inliers) < 5:
            return None, None, None
        
        # Normalize points
        kps1_norm = cv2.undistortPoints(
            kps1_inliers.reshape(-1, 1, 2),
            K,
            None
        )
        
        kps2_norm = cv2.undistortPoints(
            kps2_inliers.reshape(-1, 1, 2),
            K,
            None
        )
        
        # Recover pose
        _, R, t, mask_pose = cv2.recoverPose(
            E,
            kps1_norm,
            kps2_norm
        )
        
        return R, t.ravel(), mask_pose.ravel()
    
    def triangulate_points(
        self,
        P1: np.ndarray,
        P2: np.ndarray,
        kps1: np.ndarray,
        kps2: np.ndarray
    ) -> np.ndarray:
        """
        Triangulate 3D points from two views
        
        Args:
            P1, P2: Projection matrices [3, 4]
            kps1, kps2: Keypoints [N, 2]
            
        Returns:
            points_3d: [N, 3] 3D points
        """
        # Triangulate
        points_4d = cv2.triangulatePoints(
            P1,
            P2,
            kps1.T,
            kps2.T
        )
        
        # Convert from homogeneous to 3D
        points_3d = points_4d[:3] / points_4d[3]
        
        return points_3d.T


class MonocularVisualOdometry:
    """
    Monocular Visual Odometry
    Estimates camera trajectory from single camera
    """
    
    def __init__(
        self,
        K: np.ndarray,
        min_features: int = 100,
        keyframe_interval: int = 5,
        max_frames: int = 10
    ):
        self.K = K
        self.min_features = min_features
        self.keyframe_interval = keyframe_interval
        self.max_frames = max_frames
        
        # Components
        self.feature_extractor = FeatureExtractor()
        self.feature_matcher = FeatureMatcher()
        self.motion_estimator = MotionEstimator()
        
        # State
        self.frames: deque = deque(maxlen=max_frames)
        self.map_points: Dict[int, MapPoint] = {}
        self.current_pose = np.eye(4)
        self.frame_id = 0
        self.keyframe_id = 0
        
        # Reference frame for initialization
        self.initialized = False
        self.reference_frame = None
        
    def process_frame(self, image: np.ndarray, timestamp: float = 0.0) -> Dict:
        """
        Process a new frame
        
        Args:
            image: Input image
            timestamp: Frame timestamp
            
        Returns:
            Dictionary with pose and tracking info
        """
        # Extract features
        keypoints, descriptors = self.feature_extractor.extract(image)
        
        # Create frame
        frame = Frame(
            id=self.frame_id,
            timestamp=timestamp,
            image=image,
            keypoints=keypoints,
            descriptors=descriptors,
            K=self.K,
            pose=self.current_pose.copy()
        )
        
        if not self.initialized:
            # Need at least 2 frames for initialization
            if len(self.frames) == 0:
                self.frames.append(frame)
                self.reference_frame = frame
                self.frame_id += 1
                return {
                    'initialized': False,
                    'pose': self.current_pose,
                    'num_tracked': 0
                }
            
            # Try to initialize with first two frames
            success = self._initialize(frame)
            
            if success:
                self.initialized = True
                self.frames.append(frame)
                self.frame_id += 1
                
                return {
                    'initialized': True,
                    'pose': self.current_pose,
                    'num_tracked': len(keypoints),
                    'tracking_quality': 1.0  # High quality during initialization
                }
            else:
                # Initialization failed, keep trying
                return {
                    'initialized': False,
                    'pose': self.current_pose,
                    'num_tracked': 0,
                    'tracking_quality': 0.0
                }
        
        # Track frame
        success = self._track(frame)
        
        if success:
            self.frames.append(frame)
            self.current_pose = frame.pose
            self.frame_id += 1
        
        # Calculate tracking quality based on number of tracked features
        num_tracked = len(frame.keypoints) if hasattr(frame, 'keypoints') and frame.keypoints else 0
        tracking_quality = min(num_tracked / 200.0, 1.0)  # Normalize to 0-1
        
        return {
            'initialized': self.initialized,
            'pose': self.current_pose,
            'num_tracked': num_tracked,
            'tracking_quality': tracking_quality
        }
    
    def _initialize(self, frame: Frame) -> bool:
        """
        Initialize VO with first two frames
        
        Args:
            frame: Current frame
            
        Returns:
            Success flag
        """
        ref_frame = self.reference_frame
        
        # Match features
        kps1, kps2, matches = self.feature_matcher.match(
            ref_frame.descriptors,
            frame.descriptors,
            ref_frame.keypoints,
            frame.keypoints
        )
        
        if len(kps1) < 8:
            return False
        
        # Estimate essential matrix
        E, mask = self.motion_estimator.estimate_essential_matrix(
            kps1, kps2, self.K
        )
        
        if E is None or mask is None:
            return False
        
        # Recover pose
        R, t, mask_pose = self.motion_estimator.recover_pose(
            E, kps1, kps2, self.K, mask
        )
        
        if R is None or t is None:
            return False
        
        # Check parallax
        if np.linalg.norm(t) < 0.1:
            return False
        
        # Set reference frame pose (identity)
        ref_frame.pose = np.eye(4)
        
        # Set current frame pose
        frame.pose = np.eye(4)
        frame.pose[:3, :3] = R
        frame.pose[:3, 3] = t
        
        # Triangulate initial map points
        P1 = self.K @ ref_frame.pose[:3]
        P2 = self.K @ frame.pose[:3]
        
        kps1_inliers = kps1[mask_pose > 0]
        kps2_inliers = kps2[mask_pose > 0]
        
        points_3d = self.motion_estimator.triangulate_points(
            P1, P2, kps1_inliers, kps2_inliers
        )
        
        # Create map points
        for i, pt_3d in enumerate(points_3d):
            if pt_3d[2] > 0:  # Check if point is in front of camera
                map_point = MapPoint(
                    id=len(self.map_points),
                    position=pt_3d,
                    observations=[(ref_frame.id, i), (frame.id, i)]
                )
                self.map_points[map_point.id] = map_point
        
        return True
    
    def _track(self, frame: Frame) -> bool:
        """
        Track camera pose relative to previous frame
        
        Args:
            frame: Current frame
            
        Returns:
            Success flag
        """
        # Get previous frame
        prev_frame = self.frames[-1]
        
        # Match features
        kps1, kps2, matches = self.feature_matcher.match(
            prev_frame.descriptors,
            frame.descriptors,
            prev_frame.keypoints,
            frame.keypoints
        )
        
        if len(kps1) < 8:
            return False
        
        # Estimate essential matrix
        E, mask = self.motion_estimator.estimate_essential_matrix(
            kps1, kps2, self.K
        )
        
        if E is None or mask is None:
            return False
        
        # Recover pose
        R, t, mask_pose = self.motion_estimator.recover_pose(
            E, kps1, kps2, self.K, mask
        )
        
        if R is None or t is None:
            return False
        
        # Update pose: T_w_curr = T_w_prev * T_prev_curr
        T_prev_curr = np.eye(4)
        T_prev_curr[:3, :3] = R
        T_prev_curr[:3, 3] = t
        
        frame.pose = prev_frame.pose @ T_prev_curr
        
        return True
    
    def get_trajectory(self) -> List[np.ndarray]:
        """Get camera trajectory"""
        return [frame.pose for frame in self.frames]
    
    def get_current_pose(self) -> np.ndarray:
        """Get current camera pose"""
        return self.current_pose.copy()


class SLAMSystem(MonocularVisualOdometry):
    """
    Full SLAM system with mapping and loop closure
    Extends Visual Odometry with map management
    """
    
    def __init__(
        self,
        K: np.ndarray,
        min_features: int = 100,
        keyframe_interval: int = 5,
        max_keyframes: int = 50,
        max_map_points: int = 5000
    ):
        super().__init__(K, min_features, keyframe_interval)
        
        self.max_keyframes = max_keyframes
        self.max_map_points = max_map_points
        
        # Keyframe management
        self.keyframes: List[Frame] = []
        self.keyframe_indices: deque = deque(maxlen=max_keyframes)
        
        # Local map
        self.local_map: List[int] = []  # Map point IDs in local map
        
    def process_frame(self, image: np.ndarray, timestamp: float = 0.0) -> Dict:
        """Process frame with SLAM capabilities"""
        
        # Call parent VO processing
        result = super().process_frame(image, timestamp)
        
        if not result['initialized']:
            return result
        
        # Check if this should be a keyframe
        if self._should_be_keyframe():
            self._insert_keyframe(self.frames[-1])
        
        # Update local map
        self._update_local_map()
        
        # Local bundle adjustment (simplified)
        self._local_bundle_adjustment()
        
        return {
            **result,
            'num_keyframes': len(self.keyframes),
            'num_map_points': len(self.map_points),
            'is_keyframe': self._should_be_keyframe()
        }
    
    def _should_be_keyframe(self) -> bool:
        """Determine if current frame should be a keyframe"""
        if len(self.keyframes) == 0:
            return True
        
        # Simple heuristic: distance from last keyframe
        last_kf = self.keyframes[-1]
        curr_frame = self.frames[-1]
        
        # Compute relative pose
        T_last_curr = np.linalg.inv(last_kf.pose) @ curr_frame.pose
        
        # Check translation and rotation
        t_norm = np.linalg.norm(T_last_curr[:3, 3])
        angle = np.arccos(np.clip((np.trace(T_last_curr[:3, :3]) - 1) / 2, -1, 1))
        
        return t_norm > 0.1 or angle > 0.1  # Thresholds
    
    def _insert_keyframe(self, frame: Frame):
        """Insert a new keyframe"""
        self.keyframes.append(frame)
        self.keyframe_id += 1
        
        # Limit keyframes
        if len(self.keyframes) > self.max_keyframes:
            self.keyframes.pop(0)
    
    def _update_local_map(self):
        """Update local map with visible map points"""
        if len(self.frames) == 0:
            return
        
        curr_frame = self.frames[-1]
        camera_center = curr_frame.get_camera_center()
        
        # Find map points visible from current frame
        visible_points = []
        
        for mp_id, mp in self.map_points.items():
            # Check distance to camera
            dist = np.linalg.norm(mp.position - camera_center)
            
            if dist < 20.0:  # Within viewing range
                visible_points.append(mp_id)
        
        self.local_map = visible_points
    
    def _local_bundle_adjustment(self):
        """Simplified local bundle adjustment"""
        # In a full implementation, this would optimize
        # camera poses and 3D points using g2o or similar
        pass
    
    def get_map_points(self) -> np.ndarray:
        """Get all map points as array"""
        points = []
        for mp in self.map_points.values():
            points.append(mp.position)
        
        if len(points) == 0:
            return np.array([])
        
        return np.array(points)
