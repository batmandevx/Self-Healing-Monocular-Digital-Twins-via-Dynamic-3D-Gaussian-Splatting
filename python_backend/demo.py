"""
Demo script for Self-Healing Digital Twin System
Tests the system with synthetic data or video files
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.digital_twin_system import DigitalTwinSystem, SystemConfig


def create_synthetic_frame(frame_id: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic test frame with moving objects"""
    # Create base image
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add gradient background
    for y in range(height):
        image[y, :] = int(50 + 100 * (y / height))
    
    # Add moving circle (simulating a vehicle)
    center_x = int(width * 0.3 + (frame_id * 5) % (width * 0.4))
    center_y = height // 2
    radius = 30
    color = (0, 100, 200)
    cv2.circle(image, (center_x, center_y), radius, color, -1)
    
    # Add static rectangle (simulating buildings/infrastructure)
    cv2.rectangle(image, (50, 100), (150, 300), (100, 100, 100), -1)
    cv2.rectangle(image, (width - 150, 150), (width - 50, 350), (80, 80, 80), -1)
    
    # Add road lines
    for i in range(0, width, 100):
        cv2.rectangle(image, (i, height - 100), (i + 50, height - 80), (200, 200, 200), -1)
    
    # Add noise
    noise = np.random.normal(0, 5, image.shape).astype(np.uint8)
    image = cv2.add(image, noise)
    
    return image


def add_degradation(image: np.ndarray, degradation_type: str, intensity: float = 0.5) -> np.ndarray:
    """Add synthetic degradation to image"""
    degraded = image.copy()
    
    if degradation_type == 'rain':
        # Add rain streaks
        num_streaks = int(100 * intensity)
        for _ in range(num_streaks):
            x = np.random.randint(0, image.shape[1])
            y = np.random.randint(0, image.shape[0] - 50)
            length = np.random.randint(20, 50)
            cv2.line(degraded, (x, y), (x + 5, y + length), (200, 200, 200), 1)
    
    elif degradation_type == 'fog':
        # Add fog (reduce contrast)
        fog = np.ones_like(image) * 200
        degraded = cv2.addWeighted(degraded, 1 - intensity, fog, intensity, 0)
    
    elif degradation_type == 'occlusion':
        # Add occlusion (black rectangle)
        h, w = image.shape[:2]
        x = np.random.randint(0, w - w // 4)
        y = np.random.randint(0, h - h // 4)
        cv2.rectangle(degraded, (x, y), (x + w // 4, y + h // 4), (0, 0, 0), -1)
    
    elif degradation_type == 'blur':
        # Add motion blur
        kernel_size = int(10 * intensity) | 1  # Make odd
        degraded = cv2.GaussianBlur(degraded, (kernel_size, kernel_size), 0)
    
    elif degradation_type == 'noise':
        # Add Gaussian noise
        noise = np.random.normal(0, 50 * intensity, image.shape).astype(np.uint8)
        degraded = cv2.add(degraded, noise)
    
    return degraded


def run_synthetic_demo(num_frames: int = 300, fps: int = 30, add_degradations: bool = True):
    """Run demo with synthetic data"""
    print("=" * 60)
    print("Self-Healing Digital Twin - Synthetic Demo")
    print("=" * 60)
    
    # Initialize system
    config = SystemConfig(
        camera_width=640,
        camera_height=480,
        camera_fx=500.0,
        camera_fy=500.0,
        num_initial_gaussians=5000,
        target_fps=fps,
        degradation_threshold=0.3,
    )
    
    system = DigitalTwinSystem(config)
    system.start()
    
    print(f"\nProcessing {num_frames} frames at {fps} FPS...")
    print(f"Degradation simulation: {'Enabled' if add_degradations else 'Disabled'}")
    print("-" * 60)
    
    # Create output directory
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    # Process frames
    frame_times = []
    degradation_events = []
    
    for frame_id in range(num_frames):
        start_time = time.time()
        
        # Create synthetic frame
        image = create_synthetic_frame(frame_id)
        
        # Add degradation at specific frames
        if add_degradations:
            if 100 <= frame_id < 120:
                image = add_degradation(image, 'rain', 0.5)
                if frame_id == 100:
                    degradation_events.append(('rain', frame_id))
            elif 200 <= frame_id < 220:
                image = add_degradation(image, 'occlusion', 0.7)
                if frame_id == 200:
                    degradation_events.append(('occlusion', frame_id))
        
        # Process frame
        result = system.process_frame(image, timestamp=time.time())
        
        # Save output images
        if frame_id % 30 == 0:  # Save every second
            cv2.imwrite(
                str(output_dir / f"frame_{frame_id:04d}_input.jpg"),
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            )
            if result.get('reconstructed_image') is not None:
                cv2.imwrite(
                    str(output_dir / f"frame_{frame_id:04d}_reconstructed.jpg"),
                    cv2.cvtColor(result['reconstructed_image'], cv2.COLOR_RGB2BGR)
                )
        
        # Record processing time
        processing_time = time.time() - start_time
        frame_times.append(processing_time)
        
        # Print progress
        if frame_id % 30 == 0:
            avg_time = np.mean(frame_times[-30:]) if len(frame_times) >= 30 else np.mean(frame_times)
            current_fps = 1.0 / avg_time if avg_time > 0 else 0
            print(f"Frame {frame_id}/{num_frames} | "
                  f"FPS: {current_fps:.1f} | "
                  f"Healing: {'ON' if result['healing_status']['healing_active'] else 'OFF'} | "
                  f"SLAM: {'Init' if result['slam_status']['initialized'] else 'Not Init'}")
        
        # Simulate real-time processing
        sleep_time = (1.0 / fps) - processing_time
        if sleep_time > 0:
            time.sleep(sleep_time)
    
    # Print summary
    print("-" * 60)
    print("Demo completed!")
    print(f"Average FPS: {1.0 / np.mean(frame_times):.1f}")
    print(f"Degradation events: {len(degradation_events)}")
    for deg_type, frame in degradation_events:
        print(f"  - {deg_type} at frame {frame}")
    
    # Get final stats
    stats = system.get_stats()
    print(f"\nFinal Statistics:")
    print(f"  Total frames: {stats['frame_id']}")
    print(f"  Gaussians: {stats['num_gaussians']}")
    print(f"  Keyframes: {stats['num_keyframes']}")
    print(f"  Reconstructed frames: {stats['healing_stats']['reconstructed_frames']}")
    
    system.stop()
    
    print(f"\nOutput saved to: {output_dir.absolute()}")
    print("=" * 60)


def run_video_demo(video_path: str, max_frames: int = None):
    """Run demo with video file"""
    print("=" * 60)
    print("Self-Healing Digital Twin - Video Demo")
    print("=" * 60)
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\nVideo: {video_path}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Total frames: {total_frames}")
    print("-" * 60)
    
    # Initialize system
    config = SystemConfig(
        camera_width=width,
        camera_height=height,
        camera_fx=500.0,
        camera_fy=500.0,
        num_initial_gaussians=10000,
        target_fps=fps,
        degradation_threshold=0.3,
    )
    
    system = DigitalTwinSystem(config)
    system.start()
    
    # Process frames
    frame_id = 0
    frame_times = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames and frame_id >= max_frames:
            break
        
        start_time = time.time()
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        result = system.process_frame(frame_rgb, timestamp=time.time())
        
        # Record processing time
        processing_time = time.time() - start_time
        frame_times.append(processing_time)
        
        # Print progress
        if frame_id % fps == 0:
            avg_time = np.mean(frame_times[-fps:]) if len(frame_times) >= fps else np.mean(frame_times)
            current_fps = 1.0 / avg_time if avg_time > 0 else 0
            progress = (frame_id / total_frames) * 100 if total_frames > 0 else 0
            print(f"Frame {frame_id}/{total_frames} ({progress:.1f}%) | "
                  f"FPS: {current_fps:.1f} | "
                  f"Healing: {'ON' if result['healing_status']['healing_active'] else 'OFF'}")
        
        frame_id += 1
    
    cap.release()
    
    # Print summary
    print("-" * 60)
    print("Demo completed!")
    print(f"Processed {frame_id} frames")
    print(f"Average FPS: {1.0 / np.mean(frame_times):.1f}")
    
    # Get final stats
    stats = system.get_stats()
    print(f"\nFinal Statistics:")
    print(f"  Gaussians: {stats['num_gaussians']}")
    print(f"  Keyframes: {stats['num_keyframes']}")
    print(f"  Reconstructed frames: {stats['healing_stats']['reconstructed_frames']}")
    
    system.stop()
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Self-Healing Digital Twin Demo')
    parser.add_argument('--mode', choices=['synthetic', 'video'], default='synthetic',
                        help='Demo mode')
    parser.add_argument('--video', type=str, help='Path to video file (for video mode)')
    parser.add_argument('--frames', type=int, default=300, help='Number of frames to process')
    parser.add_argument('--fps', type=int, default=30, help='Target FPS')
    parser.add_argument('--no-degradation', action='store_true', help='Disable degradation simulation')
    
    args = parser.parse_args()
    
    if args.mode == 'synthetic':
        run_synthetic_demo(
            num_frames=args.frames,
            fps=args.fps,
            add_degradations=not args.no_degradation
        )
    elif args.mode == 'video':
        if not args.video:
            print("Error: --video is required for video mode")
            return
        run_video_demo(args.video, max_frames=args.frames)


if __name__ == '__main__':
    main()
