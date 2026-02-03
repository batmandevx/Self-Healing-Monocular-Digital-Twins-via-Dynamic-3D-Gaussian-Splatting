"""
3D Gaussian Splatting Renderer
Real-time differentiable rendering for autonomous edge systems
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class Camera:
    """Camera parameters for rendering"""
    width: int
    height: int
    fx: float  # focal length x
    fy: float  # focal length y
    cx: float  # principal point x
    cy: float  # principal point y
    
    # Extrinsic parameters (camera-to-world transformation)
    R: torch.Tensor  # [3, 3] rotation
    t: torch.Tensor  # [3] translation
    
    def get_intrinsics_matrix(self) -> torch.Tensor:
        """Get 3x3 intrinsics matrix"""
        K = torch.tensor([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=torch.float32, device=self.R.device)
        return K
    
    def get_extrinsics_matrix(self) -> torch.Tensor:
        """Get 4x4 extrinsics matrix (world-to-camera)"""
        T = torch.eye(4, dtype=torch.float32, device=self.R.device)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T
    
    def get_camera_center(self) -> torch.Tensor:
        """Get camera center in world coordinates"""
        return -self.R.T @ self.t


class GaussianRasterizer(nn.Module):
    """
    Differentiable Gaussian rasterizer
    Optimized for real-time rendering on edge devices
    """
    
    def __init__(
        self,
        tile_size: int = 16,
        debug: bool = False,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        
        self.tile_size = tile_size
        self.debug = debug
        self.device = device
        
        # Rendering settings
        self.bg_color = torch.tensor([0.0, 0.0, 0.0], device=device)
        self.alpha_threshold = 1.0 / 255.0
        
    def project_gaussians_2d(
        self,
        means3D: torch.Tensor,
        covariances3D: torch.Tensor,
        camera: Camera
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Project 3D Gaussians to 2D image plane
        
        Args:
            means3D: [N, 3] 3D Gaussian centers
            covariances3D: [N, 3, 3] 3D covariance matrices
            camera: Camera parameters
            
        Returns:
            means2D: [N, 2] projected 2D centers
            covariances2D: [N, 2, 2] 2D covariance matrices
            depths: [N] depth values
        """
        N = means3D.shape[0]
        
        # Transform to camera coordinates
        means_cam = (camera.R @ means3D.T).T + camera.t
        
        # Depths (z-coordinate in camera frame)
        depths = means_cam[:, 2]
        
        # Project to image plane
        means2D = torch.zeros(N, 2, device=self.device)
        means2D[:, 0] = (means_cam[:, 0] / depths) * camera.fx + camera.cx
        means2D[:, 1] = (means_cam[:, 1] / depths) * camera.fy + camera.cy
        
        # Project covariance to 2D (using Jacobian approximation)
        # J = [[fx/z, 0, -fx*x/z^2],
        #      [0, fy/z, -fy*y/z^2]]
        x, y, z = means_cam[:, 0], means_cam[:, 1], means_cam[:, 2]
        
        J = torch.zeros(N, 2, 3, device=self.device)
        J[:, 0, 0] = camera.fx / z
        J[:, 0, 2] = -camera.fx * x / (z ** 2)
        J[:, 1, 1] = camera.fy / z
        J[:, 1, 2] = -camera.fy * y / (z ** 2)
        
        # Projected 2D covariance: Σ_2D = J * Σ_3D * J^T
        covariances2D = torch.bmm(J, torch.bmm(covariances3D, J.transpose(1, 2)))
        
        return means2D, covariances2D, depths
    
    def compute_gaussian_weight(
        self,
        pixel_coord: torch.Tensor,
        mean2D: torch.Tensor,
        inverse_cov2D: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Gaussian weight for a pixel
        
        Args:
            pixel_coord: [2] or [B, 2] pixel coordinates
            mean2D: [2] or [B, 2] Gaussian center
            inverse_cov2D: [2, 2] or [B, 2, 2] inverse covariance
            
        Returns:
            weight: scalar or [B] Gaussian weight
        """
        diff = pixel_coord - mean2D
        
        if diff.dim() == 1:
            power = -0.5 * diff @ inverse_cov2D @ diff
        else:
            power = -0.5 * torch.sum(diff @ inverse_cov2D * diff, dim=-1)
        
        return torch.exp(power)
    
    def render_tile(
        self,
        tile_gaussians: Dict,
        tile_bbox: Tuple[int, int, int, int],
        camera: Camera,
        sh_degree: int = 3
    ) -> torch.Tensor:
        """
        Render a single tile of Gaussians
        
        Args:
            tile_gaussians: Dictionary with Gaussian parameters for this tile
            tile_bbox: (x_min, y_min, x_max, y_max) tile boundaries
            camera: Camera parameters
            sh_degree: Spherical harmonics degree
            
        Returns:
            rendered_tile: [H, W, 4] RGBA image
        """
        x_min, y_min, x_max, y_max = tile_bbox
        tile_h = y_max - y_min
        tile_w = x_max - x_min
        
        # Initialize tile with background color
        rendered = torch.zeros(tile_h, tile_w, 4, device=self.device)
        rendered[:, :, :3] = self.bg_color.view(1, 1, 3)
        rendered[:, :, 3] = 0.0  # Alpha
        
        means2D = tile_gaussians['means2D']
        covs2D = tile_gaussians['covs2D']
        colors = tile_gaussians['colors']
        opacities = tile_gaussians['opacities']
        depths = tile_gaussians['depths']
        
        if means2D.shape[0] == 0:
            return rendered
        
        # Sort Gaussians by depth (back to front)
        sorted_indices = torch.argsort(depths, descending=True)
        means2D = means2D[sorted_indices]
        covs2D = covs2D[sorted_indices]
        colors = colors[sorted_indices]
        opacities = opacities[sorted_indices]
        
        # Compute inverse covariances
        try:
            inv_covs2D = torch.inverse(covs2D + torch.eye(2, device=self.device) * 1e-4)
        except:
            # Handle singular matrices
            return rendered
        
        # Create pixel grid
        y_coords = torch.arange(y_min, y_max, device=self.device).float()
        x_coords = torch.arange(x_min, x_max, device=self.device).float()
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixel_coords = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
        
        # Alpha compositing
        T = torch.ones(tile_h, tile_w, device=self.device)  # Transmittance
        
        for i in range(means2D.shape[0]):
            # Compute Gaussian weight for all pixels
            diff = pixel_coords - means2D[i].view(1, 1, 2)
            
            # Mahalanobis distance
            power = -0.5 * torch.sum(
                diff @ inv_covs2D[i] * diff,
                dim=-1
            )
            
            # Gaussian weight
            G = torch.exp(power)
            
            # Alpha value
            alpha = opacities[i] * G
            alpha = torch.clamp(alpha, 0, 1)
            
            # Skip if alpha is too small
            if alpha.max() < self.alpha_threshold:
                continue
            
            # Accumulate color
            weight = alpha * T
            rendered[:, :, :3] += weight.unsqueeze(-1) * colors[i].view(1, 1, 3)
            rendered[:, :, 3] += weight
            
            # Update transmittance
            T = T * (1 - alpha)
            
            # Early exit if fully saturated
            if T.max() < self.alpha_threshold:
                break
        
        return rendered
    
    def forward(
        self,
        means3D: torch.Tensor,
        covariances3D: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        camera: Camera,
        sh_coeffs: Optional[torch.Tensor] = None,
        view_dir: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Render Gaussians to image
        
        Args:
            means3D: [N, 3] 3D Gaussian centers
            covariances3D: [N, 3, 3] 3D covariance matrices
            colors: [N, 3] base colors (or SH coefficients if provided)
            opacities: [N, 1] opacity values
            camera: Camera parameters
            sh_coeffs: [N, K, 3] spherical harmonics coefficients
            view_dir: [3] viewing direction for SH evaluation
            
        Returns:
            Dictionary with rendered image, depth, and alpha
        """
        N = means3D.shape[0]
        
        # Project to 2D
        means2D, covs2D, depths = self.project_gaussians_2d(means3D, covariances3D, camera)
        
        # Evaluate spherical harmonics if provided
        if sh_coeffs is not None and view_dir is not None:
            colors = self.eval_spherical_harmonics(sh_coeffs, view_dir)
        
        # Filter Gaussians outside view frustum
        in_view = (
            (depths > 0.1) &  # In front of camera
            (means2D[:, 0] > -50) & (means2D[:, 0] < camera.width + 50) &
            (means2D[:, 1] > -50) & (means2D[:, 1] < camera.height + 50)
        )
        
        means2D = means2D[in_view]
        covs2D = covs2D[in_view]
        colors = colors[in_view]
        opacities = opacities[in_view]
        depths = depths[in_view]
        
        if means2D.shape[0] == 0:
            # Return blank image
            return {
                'render': self.bg_color.view(1, 1, 3).expand(camera.height, camera.width, 3),
                'depth': torch.zeros(camera.height, camera.width, device=self.device),
                'alpha': torch.zeros(camera.height, camera.width, device=self.device)
            }
        
        # Divide into tiles
        num_tiles_x = (camera.width + self.tile_size - 1) // self.tile_size
        num_tiles_y = (camera.height + self.tile_size - 1) // self.tile_size
        
        # Initialize output
        rendered_image = torch.zeros(camera.height, camera.width, 3, device=self.device)
        depth_image = torch.zeros(camera.height, camera.width, device=self.device)
        alpha_image = torch.zeros(camera.height, camera.width, device=self.device)
        
        # Render each tile
        for ty in range(num_tiles_y):
            for tx in range(num_tiles_x):
                # Tile bounds
                x_min = tx * self.tile_size
                y_min = ty * self.tile_size
                x_max = min(x_min + self.tile_size, camera.width)
                y_max = min(y_min + self.tile_size, camera.height)
                
                # Find Gaussians that affect this tile
                tile_center_x = (x_min + x_max) / 2
                tile_center_y = (y_min + y_max) / 2
                
                # Simple bounding box test (could be improved with proper bounding)
                dx = torch.abs(means2D[:, 0] - tile_center_x)
                dy = torch.abs(means2D[:, 1] - tile_center_y)
                
                # Estimate radius from covariance (simplified)
                radius = torch.sqrt(covs2D[:, 0, 0] + covs2D[:, 1, 1]) * 3
                
                in_tile = (dx < (x_max - x_min) / 2 + radius) & \
                         (dy < (y_max - y_min) / 2 + radius)
                
                if in_tile.sum() == 0:
                    continue
                
                # Prepare tile Gaussians
                tile_gaussians = {
                    'means2D': means2D[in_tile],
                    'covs2D': covs2D[in_tile],
                    'colors': colors[in_tile],
                    'opacities': opacities[in_tile],
                    'depths': depths[in_tile]
                }
                
                # Render tile
                tile_rendered = self.render_tile(
                    tile_gaussians,
                    (x_min, y_min, x_max, y_max),
                    camera
                )
                
                # Copy to output
                rendered_image[y_min:y_max, x_min:x_max] = tile_rendered[:, :, :3]
                alpha_image[y_min:y_max, x_min:x_max] = tile_rendered[:, :, 3]
        
        return {
            'render': rendered_image,
            'depth': depth_image,
            'alpha': alpha_image
        }
    
    def eval_spherical_harmonics(
        self,
        sh_coeffs: torch.Tensor,
        view_dir: torch.Tensor,
        degree: int = 3
    ) -> torch.Tensor:
        """
        Evaluate spherical harmonics for view-dependent color
        
        Args:
            sh_coeffs: [N, K, 3] SH coefficients (K = (degree+1)^2)
            view_dir: [3] viewing direction (normalized)
            degree: SH degree
            
        Returns:
            colors: [N, 3] view-dependent colors
        """
        # Normalize view direction
        view_dir = F.normalize(view_dir, dim=-1)
        x, y, z = view_dir[0], view_dir[1], view_dir[2]
        
        # Compute SH basis functions up to degree 3
        # This is a simplified implementation
        basis = [torch.ones(sh_coeffs.shape[0], device=self.device)]  # l=0, m=0
        
        # l=1
        basis.extend([y, z, x])
        
        # l=2 (simplified)
        if degree >= 2:
            basis.extend([
                x * y,
                y * z,
                3 * z * z - 1,
                x * z,
                x * x - y * y
            ])
        
        # l=3 (simplified)
        if degree >= 3:
            basis.extend([
                y * (3 * x * x - y * y),
                x * y * z,
                y * (5 * z * z - 1),
                z * (5 * z * z - 3),
                x * (5 * z * z - 1),
                z * (x * x - y * y),
                x * (x * x - 3 * y * y)
            ])
        
        basis = torch.stack(basis, dim=0).T  # [N, K]
        
        # Evaluate SH
        colors = torch.sum(sh_coeffs * basis.unsqueeze(-1), dim=1)
        
        # Apply sigmoid to get RGB in [0, 1]
        colors = torch.sigmoid(colors)
        
        return colors


class FastGaussianRenderer(GaussianRasterizer):
    """
    Optimized renderer for edge deployment
    Uses simplified rendering for faster inference
    """
    
    def __init__(
        self,
        tile_size: int = 16,
        max_gaussians_per_tile: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(tile_size, device=device)
        
        self.max_gaussians_per_tile = max_gaussians_per_tile
        
    def forward(
        self,
        means3D: torch.Tensor,
        covariances3D: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        camera: Camera,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Fast rendering with optimizations for edge devices
        """
        # Limit number of Gaussians for speed
        if means3D.shape[0] > self.max_gaussians_per_tile * 100:
            # Subsample based on opacity
            indices = torch.argsort(opacities.squeeze(), descending=True)
            indices = indices[:self.max_gaussians_per_tile * 100]
            means3D = means3D[indices]
            covariances3D = covariances3D[indices]
            colors = colors[indices]
            opacities = opacities[indices]
        
        # Call parent render method
        return super().forward(means3D, covariances3D, colors, opacities, camera, **kwargs)
