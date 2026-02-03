"""
3D Gaussian Splatting Model Core Implementation
Based on the original 3D Gaussian Splatting paper with modifications for real-time autonomous systems
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class GaussianParams:
    """Parameters for 3D Gaussian representation"""
    means: torch.Tensor          # [N, 3] - 3D positions
    scales: torch.Tensor         # [N, 3] - scale factors
    rotations: torch.Tensor      # [N, 4] - quaternions
    opacities: torch.Tensor      # [N, 1] - opacity values
    sh_coeffs: torch.Tensor      # [N, K, 3] - spherical harmonics coefficients
    
    def __post_init__(self):
        """Validate tensor shapes"""
        n = self.means.shape[0]
        assert self.scales.shape == (n, 3)
        assert self.rotations.shape == (n, 4)
        assert self.opacities.shape == (n, 1)
        assert self.sh_coeffs.shape[0] == n


class GaussianModel(nn.Module):
    """
    3D Gaussian Splatting Model for real-time scene representation
    Optimized for edge deployment in autonomous systems
    """
    
    def __init__(
        self,
        num_gaussians: int = 10000,
        sh_degree: int = 3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        
        self.device = device
        self.sh_degree = sh_degree
        self.num_sh_coeffs = (sh_degree + 1) ** 2
        self.max_gaussians = 100000  # Limit for edge deployment
        
        # Initialize Gaussian parameters
        self._init_gaussians(num_gaussians)
        
        # Activation functions for parameter constraints
        self.opacity_activation = torch.sigmoid
        self.scale_activation = torch.exp
        self.rotation_activation = torch.nn.functional.normalize
        
    def _init_gaussians(self, num_gaussians: int):
        """Initialize Gaussian parameters with random values"""
        
        # 3D positions (means)
        self._means = nn.Parameter(
            torch.randn(num_gaussians, 3, device=self.device) * 0.1
        )
        
        # Scales (log space for stability)
        self._scales = nn.Parameter(
            torch.ones(num_gaussians, 3, device=self.device) * -3.0
        )
        
        # Rotations (quaternions)
        self._rotations = nn.Parameter(
            torch.zeros(num_gaussians, 4, device=self.device)
        )
        self._rotations[:, 0] = 1.0  # Identity quaternion
        
        # Opacities (logit space)
        self._opacities = nn.Parameter(
            torch.ones(num_gaussians, 1, device=self.device) * -2.0
        )
        
        # Spherical harmonics coefficients
        self._sh_coeffs = nn.Parameter(
            torch.randn(num_gaussians, self.num_sh_coeffs, 3, device=self.device) * 0.01
        )
        
        # Active mask for pruning
        self.register_buffer('_active_mask', torch.ones(num_gaussians, dtype=torch.bool))
        
    @property
    def means(self) -> torch.Tensor:
        return self._means
    
    @property
    def scales(self) -> torch.Tensor:
        return self.scale_activation(self._scales)
    
    @property
    def rotations(self) -> torch.Tensor:
        return self.rotation_activation(self._rotations, dim=-1)
    
    @property
    def opacities(self) -> torch.Tensor:
        return self.opacity_activation(self._opacities)
    
    @property
    def sh_coeffs(self) -> torch.Tensor:
        return self._sh_coeffs
    
    def get_covariance(self, scales: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        """
        Compute 3D covariance matrix from scales and rotations
        Σ = R * S * S^T * R^T
        
        Args:
            scales: [N, 3] scale factors
            rotations: [N, 4] quaternions (w, x, y, z)
            
        Returns:
            covariance: [N, 3, 3] covariance matrices
        """
        # Build scale matrix
        S = torch.diag_embed(scales)  # [N, 3, 3]
        
        # Convert quaternion to rotation matrix
        R = self.quat_to_rotation_matrix(rotations)  # [N, 3, 3]
        
        # Compute covariance: Σ = R * S * S^T * R^T
        RS = torch.bmm(R, S)
        covariance = torch.bmm(RS, RS.transpose(1, 2))
        
        return covariance
    
    def quat_to_rotation_matrix(self, quats: torch.Tensor) -> torch.Tensor:
        """
        Convert quaternions to rotation matrices
        
        Args:
            quats: [N, 4] quaternions (w, x, y, z)
            
        Returns:
            rotation_matrices: [N, 3, 3]
        """
        # Normalize quaternions
        quats = torch.nn.functional.normalize(quats, dim=-1)
        
        w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
        
        # Build rotation matrix
        R = torch.stack([
            torch.stack([1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)], dim=-1),
            torch.stack([2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)], dim=-1),
            torch.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)], dim=-1)
        ], dim=1)
        
        return R
    
    def densify_and_split(self, grads: torch.Tensor, grad_threshold: float = 0.0002):
        """
        Densify Gaussians by splitting high-gradient Gaussians
        Used for adaptive scene refinement
        
        Args:
            grads: [N] gradient magnitudes
            grad_threshold: threshold for splitting
        """
        # Identify Gaussians to split
        split_mask = (grads > grad_threshold) & self._active_mask
        
        if split_mask.sum() == 0:
            return
        
        # Get Gaussians to split
        means_split = self._means[split_mask].clone()
        scales_split = self._scales[split_mask].clone()
        rotations_split = self._rotations[split_mask].clone()
        opacities_split = self._opacities[split_mask].clone()
        sh_split = self._sh_coeffs[split_mask].clone()
        
        # Split: create two smaller Gaussians
        stds = self.scales[split_mask]
        means_new = torch.cat([
            means_split + stds * torch.randn_like(means_split) * 0.1,
            means_split - stds * torch.randn_like(means_split) * 0.1
        ], dim=0)
        
        scales_new = torch.cat([
            scales_split - 0.5,  # Reduce scale
            scales_split - 0.5
        ], dim=0)
        
        rotations_new = torch.cat([rotations_split, rotations_split], dim=0)
        opacities_new = torch.cat([opacities_split, opacities_split], dim=0)
        sh_new = torch.cat([sh_split, sh_split], dim=0)
        
        # Deactivate original Gaussians
        self._active_mask[split_mask] = False
        
        # Add new Gaussians
        self._add_gaussians(means_new, scales_new, rotations_new, opacities_new, sh_new)
    
    def _add_gaussians(
        self,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        sh_coeffs: torch.Tensor
    ):
        """Add new Gaussians to the model"""
        
        # Check if we need to expand tensors
        current_n = self._means.shape[0]
        new_n = means.shape[0]
        
        if current_n + new_n > self._max_gaussians:
            # Remove low-opacity Gaussians to make room
            self._prune_low_opacity(0.005)
        
        # Concatenate new parameters
        self._means = nn.Parameter(torch.cat([self._means, means], dim=0))
        self._scales = nn.Parameter(torch.cat([self._scales, scales], dim=0))
        self._rotations = nn.Parameter(torch.cat([self._rotations, rotations], dim=0))
        self._opacities = nn.Parameter(torch.cat([self._opacities, opacities], dim=0))
        self._sh_coeffs = nn.Parameter(torch.cat([self._sh_coeffs, sh_coeffs], dim=0))
        
        # Update active mask
        new_mask = torch.ones(new_n, dtype=torch.bool, device=self.device)
        self._active_mask = torch.cat([self._active_mask, new_mask])
    
    def _prune_low_opacity(self, threshold: float = 0.005):
        """Remove Gaussians with low opacity"""
        opacity_mask = self.opacities.squeeze() > threshold
        self._active_mask &= opacity_mask
    
    def prune_points(self, mask: torch.Tensor):
        """Prune Gaussians based on mask"""
        self._active_mask &= mask
    
    def get_active_gaussians(self) -> GaussianParams:
        """Get only active (non-pruned) Gaussians"""
        return GaussianParams(
            means=self.means[self._active_mask],
            scales=self.scales[self._active_mask],
            rotations=self.rotations[self._active_mask],
            opacities=self.opacities[self._active_mask],
            sh_coeffs=self.sh_coeffs[self._active_mask]
        )
    
    def forward(self, camera_params: Dict) -> Dict:
        """
        Forward pass - render Gaussians from camera viewpoint
        
        Args:
            camera_params: Dictionary containing camera intrinsics and extrinsics
            
        Returns:
            Dictionary with rendered image and other outputs
        """
        # Get active Gaussians
        gaussians = self.get_active_gaussians()
        
        # Render (simplified - full implementation would use rasterizer)
        rendered = self.render_gaussians(gaussians, camera_params)
        
        return rendered
    
    def render_gaussians(
        self,
        gaussians: GaussianParams,
        camera_params: Dict
    ) -> Dict:
        """
        Render Gaussians to 2D image
        Simplified implementation - would use custom CUDA kernel in production
        
        Args:
            gaussians: Gaussian parameters
            camera_params: Camera parameters
            
        Returns:
            Dictionary with rendered image
        """
        # This is a placeholder - actual implementation would use:
        # 1. Project 3D Gaussians to 2D
        # 2. Sort by depth
        # 3. Alpha compositing
        
        H, W = camera_params.get('height', 480), camera_params.get('width', 640)
        
        # Placeholder: return random image
        rendered_image = torch.rand(H, W, 3, device=self.device)
        
        return {
            'render': rendered_image,
            'depth': torch.rand(H, W, device=self.device),
            'alpha': torch.ones(H, W, device=self.device)
        }


class DynamicGaussianModel(GaussianModel):
    """
    Extended Gaussian Model with support for dynamic objects
    For handling vehicles, pedestrians in autonomous driving scenarios
    """
    
    def __init__(
        self,
        num_gaussians: int = 10000,
        sh_degree: int = 3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        max_dynamic_objects: int = 50
    ):
        super().__init__(num_gaussians, sh_degree, device)
        
        self.max_dynamic_objects = max_dynamic_objects
        
        # Dynamic object tracking
        self.dynamic_masks = {}  # Object ID -> mask
        self.object_velocities = {}  # Object ID -> velocity vector
        self.object_classes = {}  # Object ID -> class (vehicle, pedestrian, etc.)
        
    def add_dynamic_object(
        self,
        object_id: str,
        gaussian_mask: torch.Tensor,
        object_class: str = "unknown",
        velocity: Optional[torch.Tensor] = None
    ):
        """
        Register a dynamic object in the scene
        
        Args:
            object_id: Unique identifier for the object
            gaussian_mask: Boolean mask indicating which Gaussians belong to this object
            object_class: Type of object (vehicle, pedestrian, cyclist)
            velocity: 3D velocity vector [vx, vy, vz]
        """
        self.dynamic_masks[object_id] = gaussian_mask
        self.object_classes[object_id] = object_class
        self.object_velocities[object_id] = velocity if velocity is not None else torch.zeros(3)
    
    def update_dynamic_object(self, object_id: str, delta_t: float = 0.1):
        """
        Update position of dynamic object based on velocity
        
        Args:
            object_id: Object identifier
            delta_t: Time step
        """
        if object_id not in self.dynamic_masks:
            return
        
        velocity = self.object_velocities[object_id]
        displacement = velocity * delta_t
        
        # Update means for this object's Gaussians
        mask = self.dynamic_masks[object_id]
        self._means.data[mask] += displacement.to(self.device)
    
    def update_all_dynamic_objects(self, delta_t: float = 0.1):
        """Update all dynamic objects"""
        for object_id in self.dynamic_masks:
            self.update_dynamic_object(object_id, delta_t)
    
    def remove_dynamic_object(self, object_id: str):
        """Remove a dynamic object from tracking"""
        if object_id in self.dynamic_masks:
            del self.dynamic_masks[object_id]
        if object_id in self.object_velocities:
            del self.object_velocities[object_id]
        if object_id in self.object_classes:
            del self.object_classes[object_id]
    
    def get_scene_state(self) -> Dict:
        """Get complete scene state for self-healing mechanism"""
        return {
            'static_gaussians': self.get_active_gaussians(),
            'dynamic_objects': {
                obj_id: {
                    'mask': mask,
                    'class': self.object_classes.get(obj_id, 'unknown'),
                    'velocity': self.object_velocities.get(obj_id, torch.zeros(3))
                }
                for obj_id, mask in self.dynamic_masks.items()
            },
            'timestamp': torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        }
