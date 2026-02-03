"""
Enhanced 3D Gaussian Splatting Model with Full Training Pipeline
Production-ready implementation for autonomous edge systems
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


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


class GaussianModelV2(nn.Module):
    """
    Enhanced 3D Gaussian Splatting Model
    Full implementation with training pipeline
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
        self.max_gaussians = 200000
        
        # Initialize Gaussian parameters
        self._init_gaussians(num_gaussians)
        
        # Activation functions
        self.opacity_activation = torch.sigmoid
        self.scale_activation = torch.exp
        self.rotation_activation = torch.nn.functional.normalize
        
        # Training settings
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        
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
        self._rotations[:, 0] = 1.0
        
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
        
        # Gradient accumulation for densification
        self.register_buffer('_xyz_gradient_accum', torch.zeros((num_gaussians, 1), device=self.device))
        self.register_buffer('_denom', torch.zeros((num_gaussians, 1), device=self.device))
        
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
        """Compute 3D covariance matrix from scales and rotations"""
        # Build scale matrix
        S = torch.diag_embed(scales)
        
        # Convert quaternion to rotation matrix
        R = self.quat_to_rotation_matrix(rotations)
        
        # Compute covariance: Σ = R * S * S^T * R^T
        RS = torch.bmm(R, S)
        covariance = torch.bmm(RS, RS.transpose(1, 2))
        
        return covariance
    
    def quat_to_rotation_matrix(self, quats: torch.Tensor) -> torch.Tensor:
        """Convert quaternions to rotation matrices"""
        quats = torch.nn.functional.normalize(quats, dim=-1)
        w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
        
        R = torch.stack([
            torch.stack([1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)], dim=-1),
            torch.stack([2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)], dim=-1),
            torch.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)], dim=-1)
        ], dim=1)
        
        return R
    
    def densify_and_split(self, grads: torch.Tensor, grad_threshold: float = 0.0002):
        """Densify Gaussians by splitting high-gradient Gaussians"""
        split_mask = (grads > grad_threshold) & self._active_mask
        
        if split_mask.sum() == 0:
            return
        
        means_split = self._means[split_mask].clone()
        scales_split = self._scales[split_mask].clone()
        rotations_split = self._rotations[split_mask].clone()
        opacities_split = self._opacities[split_mask].clone()
        sh_split = self._sh_coeffs[split_mask].clone()
        
        stds = self.scales[split_mask]
        means_new = torch.cat([
            means_split + stds * torch.randn_like(means_split) * 0.1,
            means_split - stds * torch.randn_like(means_split) * 0.1
        ], dim=0)
        
        scales_new = torch.cat([scales_split - 0.5, scales_split - 0.5], dim=0)
        rotations_new = torch.cat([rotations_split, rotations_split], dim=0)
        opacities_new = torch.cat([opacities_split, opacities_split], dim=0)
        sh_new = torch.cat([sh_split, sh_split], dim=0)
        
        self._active_mask[split_mask] = False
        self._add_gaussians(means_new, scales_new, rotations_new, opacities_new, sh_new)
    
    def densify_and_clone(self, grads: torch.Tensor, grad_threshold: float = 0.0002):
        """Clone Gaussians with high gradients"""
        clone_mask = (grads > grad_threshold) & self._active_mask
        
        if clone_mask.sum() == 0:
            return
        
        means_clone = self._means[clone_mask].clone()
        scales_clone = self._scales[clone_mask].clone()
        rotations_clone = self._rotations[clone_mask].clone()
        opacities_clone = self._opacities[clone_mask].clone()
        sh_clone = self._sh_coeffs[clone_mask].clone()
        
        self._add_gaussians(means_clone, scales_clone, rotations_clone, opacities_clone, sh_clone)
    
    def _add_gaussians(
        self,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        sh_coeffs: torch.Tensor
    ):
        """Add new Gaussians to the model"""
        current_n = self._means.shape[0]
        new_n = means.shape[0]
        
        if current_n + new_n > self.max_gaussians:
            self._prune_low_opacity(0.005)
        
        self._means = nn.Parameter(torch.cat([self._means, means], dim=0))
        self._scales = nn.Parameter(torch.cat([self._scales, scales], dim=0))
        self._rotations = nn.Parameter(torch.cat([self._rotations, rotations], dim=0))
        self._opacities = nn.Parameter(torch.cat([self._opacities, opacities], dim=0))
        self._sh_coeffs = nn.Parameter(torch.cat([self._sh_coeffs, sh_coeffs], dim=0))
        
        new_mask = torch.ones(new_n, dtype=torch.bool, device=self.device)
        self._active_mask = torch.cat([self._active_mask, new_mask])
        
        # Extend gradient accumulators
        new_accum = torch.zeros((new_n, 1), device=self.device)
        new_denom = torch.zeros((new_n, 1), device=self.device)
        self._xyz_gradient_accum = torch.cat([self._xyz_gradient_accum, new_accum], dim=0)
        self._denom = torch.cat([self._denom, new_denom], dim=0)
    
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
    
    def add_densification_stats(self, viewspace_point_tensor: torch.Tensor, update_filter: torch.Tensor):
        """Accumulate gradients for densification"""
        self._xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self._denom[update_filter] += 1
    
    def densify_and_prune(self, max_grad: float = 2.0, min_opacity: float = 0.005):
        """Perform densification and pruning"""
        # Compute average gradients
        grads = self._xyz_gradient_accum / (self._denom + 1e-10)
        
        # Clone and split
        self.densify_and_clone(grads, max_grad)
        self.densify_and_split(grads, max_grad)
        
        # Prune low opacity
        prune_mask = (self.opacities < min_opacity).squeeze()
        self.prune_points(~prune_mask)
        
        # Reset accumulators
        self._xyz_gradient_accum.zero_()
        self._denom.zero_()
    
    def reset_opacity(self):
        """Reset opacities to low values"""
        opacities_new = torch.inverse_sigmoid(
            torch.min(self.opacities, torch.ones_like(self.opacities) * 0.01)
        )
        self._opacities = nn.Parameter(opacities_new)


class DynamicGaussianModelV2(GaussianModelV2):
    """Enhanced Gaussian Model with dynamic object tracking"""
    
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
        self.dynamic_masks: Dict[str, torch.Tensor] = {}
        self.object_velocities: Dict[str, torch.Tensor] = {}
        self.object_classes: Dict[str, str] = {}
        self.object_trajectories: Dict[str, List[torch.Tensor]] = {}
        
    def add_dynamic_object(
        self,
        object_id: str,
        gaussian_mask: torch.Tensor,
        object_class: str = "unknown",
        velocity: Optional[torch.Tensor] = None
    ):
        """Register a dynamic object"""
        self.dynamic_masks[object_id] = gaussian_mask
        self.object_classes[object_id] = object_class
        self.object_velocities[object_id] = velocity if velocity is not None else torch.zeros(3, device=self.device)
        self.object_trajectories[object_id] = []
    
    def update_dynamic_object(self, object_id: str, delta_t: float = 0.1):
        """Update position of dynamic object"""
        if object_id not in self.dynamic_masks:
            return
        
        velocity = self.object_velocities[object_id]
        displacement = velocity * delta_t
        
        mask = self.dynamic_masks[object_id]
        self._means.data[mask] += displacement.to(self.device)
        
        # Store trajectory
        center = self._means.data[mask].mean(dim=0)
        self.object_trajectories[object_id].append(center.cpu())
    
    def predict_object_position(self, object_id: str, delta_t: float) -> Optional[torch.Tensor]:
        """Predict future position using velocity"""
        if object_id not in self.dynamic_masks:
            return None
        
        mask = self.dynamic_masks[object_id]
        current_center = self._means.data[mask].mean(dim=0)
        velocity = self.object_velocities[object_id]
        
        return current_center + velocity * delta_t
    
    def get_scene_state(self) -> Dict:
        """Get complete scene state"""
        return {
            'static_gaussians': self.get_active_gaussians(),
            'dynamic_objects': {
                obj_id: {
                    'mask': mask,
                    'class': self.object_classes.get(obj_id, 'unknown'),
                    'velocity': self.object_velocities.get(obj_id, torch.zeros(3)),
                    'trajectory': self.object_trajectories.get(obj_id, [])
                }
                for obj_id, mask in self.dynamic_masks.items()
            },
            'timestamp': time.time()
        }


import time
