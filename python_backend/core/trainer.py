"""
Training Pipeline for 3D Gaussian Splatting
Handles optimization, densification, and scene refinement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import Dict, List, Tuple, Optional
import numpy as np
from dataclasses import dataclass
from tqdm import tqdm
import time


@dataclass
class TrainingConfig:
    """Training configuration"""
    iterations: int = 30000
    lr_init: float = 0.01
    lr_final: float = 0.0001
    lr_delay_mult: float = 0.01
    lr_delay_steps: int = 1000
    
    # Densification settings
    densify_from_iter: int = 500
    densify_until_iter: int = 15000
    densification_interval: int = 100
    opacity_reset_interval: int = 3000
    
    # Loss weights
    lambda_dssim: float = 0.2
    
    # Checkpointing
    save_interval: int = 5000


class GaussianTrainer:
    """
    Trainer for 3D Gaussian Splatting
    Handles optimization loop, densification, and checkpointing
    """
    
    def __init__(
        self,
        gaussian_model,
        renderer,
        config: TrainingConfig = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = gaussian_model
        self.renderer = renderer
        self.config = config or TrainingConfig()
        self.device = device
        
        # Setup optimizers
        self.setup_optimizers()
        
        # Training state
        self.iteration = 0
        self.loss_history = []
        self.psnr_history = []
        
    def setup_optimizers(self):
        """Setup parameter groups with different learning rates"""
        
        l = [
            {'params': [self.model._means], 'lr': self.config.lr_init, 'name': 'means'},
            {'params': [self.model._sh_coeffs], 'lr': self.config.lr_init / 20.0, 'name': 'sh'},
            {'params': [self.model._opacities], 'lr': self.config.lr_init, 'name': 'opacity'},
            {'params': [self.model._scales], 'lr': self.config.lr_init, 'name': 'scaling'},
            {'params': [self.model._rotations], 'lr': self.config.lr_init, 'name': 'rotation'}
        ]
        
        self.optimizer = Adam(l, lr=0.0, eps=1e-15)
        
        # Learning rate schedulers
        self.means_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=0.995
        )
    
    def compute_loss(
        self,
        rendered_image: torch.Tensor,
        gt_image: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute training loss
        
        Args:
            rendered_image: [H, W, 3] rendered image
            gt_image: [H, W, 3] ground truth image
            
        Returns:
            loss: total loss
            metrics: dictionary of loss components
        """
        # L1 loss
        l1_loss = F.l1_loss(rendered_image, gt_image)
        
        # SSIM loss (simplified)
        ssim_loss = 1.0 - self.compute_ssim(rendered_image, gt_image)
        
        # Total loss
        loss = (1.0 - self.config.lambda_dssim) * l1_loss + self.config.lambda_dssim * ssim_loss
        
        # PSNR
        psnr = self.compute_psnr(rendered_image, gt_image)
        
        metrics = {
            'loss': loss.item(),
            'l1': l1_loss.item(),
            'ssim': ssim_loss.item(),
            'psnr': psnr
        }
        
        return loss, metrics
    
    def compute_ssim(self, img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
        """Compute SSIM between two images"""
        # Simplified SSIM computation
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        mu1 = F.avg_pool2d(img1.permute(2, 0, 1).unsqueeze(0), window_size, stride=1, padding=window_size//2)
        mu2 = F.avg_pool2d(img2.permute(2, 0, 1).unsqueeze(0), window_size, stride=1, padding=window_size//2)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.avg_pool2d((img1.permute(2, 0, 1).unsqueeze(0)) ** 2, window_size, stride=1, padding=window_size//2) - mu1_sq
        sigma2_sq = F.avg_pool2d((img2.permute(2, 0, 1).unsqueeze(0)) ** 2, window_size, stride=1, padding=window_size//2) - mu2_sq
        sigma12 = F.avg_pool2d((img1.permute(2, 0, 1).unsqueeze(0)) * (img2.permute(2, 0, 1).unsqueeze(0)), window_size, stride=1, padding=window_size//2) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        
        return ssim_map.mean()
    
    def compute_psnr(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        """Compute PSNR between two images"""
        mse = F.mse_loss(img1, img2)
        if mse == 0:
            return 100.0
        return 20 * torch.log10(1.0 / torch.sqrt(mse)).item()
    
    def train_step(
        self,
        camera_params: Dict,
        gt_image: torch.Tensor
    ) -> Dict:
        """
        Single training step
        
        Args:
            camera_params: Camera parameters
            gt_image: Ground truth image
            
        Returns:
            metrics: Training metrics
        """
        self.optimizer.zero_grad()
        
        # Render
        gaussians = self.model.get_active_gaussians()
        rendered = self.renderer(
            gaussians.means,
            self.model.get_covariance(gaussians.scales, gaussians.rotations),
            gaussians.sh_coeffs[:, 0],
            gaussians.opacities,
            camera_params
        )
        
        # Compute loss
        loss, metrics = self.compute_loss(rendered['render'], gt_image)
        
        # Backward
        loss.backward()
        
        # Add densification stats
        with torch.no_grad():
            viewspace_point_tensor = gaussians.means
            update_filter = torch.norm(viewspace_point_tensor.grad, dim=-1) > 0
            self.model.add_densification_stats(viewspace_point_tensor, update_filter)
        
        # Optimizer step
        self.optimizer.step()
        
        self.iteration += 1
        
        # Densification
        if (self.iteration > self.config.densify_from_iter and 
            self.iteration < self.config.densify_until_iter and
            self.iteration % self.config.densification_interval == 0):
            self.model.densify_and_prune()
        
        # Opacity reset
        if self.iteration % self.config.opacity_reset_interval == 0:
            self.model.reset_opacity()
        
        # Update learning rate
        if self.iteration % 1000 == 0:
            self.means_scheduler.step()
        
        return metrics
    
    def train(
        self,
        dataloader,
        num_iterations: int = None,
        callback: Optional[callable] = None
    ) -> Dict:
        """
        Full training loop
        
        Args:
            dataloader: Data loader providing (camera_params, gt_image) pairs
            num_iterations: Number of iterations (overrides config)
            callback: Optional callback function(iteration, metrics)
            
        Returns:
            training_history: Dictionary with loss and PSNR history
        """
        num_iterations = num_iterations or self.config.iterations
        
        print(f"Starting training for {num_iterations} iterations...")
        
        pbar = tqdm(range(num_iterations), desc="Training")
        
        for iteration in pbar:
            # Get batch
            try:
                camera_params, gt_image = next(dataloader)
            except StopIteration:
                break
            
            # Training step
            metrics = self.train_step(camera_params, gt_image)
            
            # Record history
            self.loss_history.append(metrics['loss'])
            self.psnr_history.append(metrics['psnr'])
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'psnr': f"{metrics['psnr']:.2f}",
                'gaussians': self.model.get_active_gaussians().means.shape[0]
            })
            
            # Callback
            if callback:
                callback(iteration, metrics)
        
        print("Training complete!")
        
        return {
            'loss_history': self.loss_history,
            'psnr_history': self.psnr_history,
            'final_gaussians': self.model.get_active_gaussians().means.shape[0]
        }
    
    def save_checkpoint(self, filepath: str):
        """Save training checkpoint"""
        checkpoint = {
            'iteration': self.iteration,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'loss_history': self.loss_history,
            'psnr_history': self.psnr_history,
            'config': self.config
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load training checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.iteration = checkpoint['iteration']
        self.loss_history = checkpoint['loss_history']
        self.psnr_history = checkpoint['psnr_history']
        
        print(f"Checkpoint loaded from {filepath}")
