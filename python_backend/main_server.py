#!/usr/bin/env python3
"""
Main API Server for Digital Twin System
Flask + SocketIO for real-time communication
"""

import os
import sys
import base64
import time
import json
import io
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhanced_system import EnhancedDigitalTwinSystem, SystemConfig, get_system

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global state
clients = {}
streaming_clients = set()


def encode_image(image: np.ndarray) -> str:
    """Encode numpy image to base64"""
    if image is None:
        return ""
    
    # Ensure correct format
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Encode to JPEG
    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buffer).decode('utf-8')


def decode_image(base64_string: str) -> np.ndarray:
    """Decode base64 to numpy image"""
    image_bytes = base64.b64decode(base64_string)
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# ==================== REST API ====================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '2.1.0-enhanced'
    })


@app.route('/api/system/init', methods=['POST'])
def init_system():
    """Initialize the system"""
    try:
        config_data = request.get_json() or {}
        
        config = SystemConfig(
            camera_width=config_data.get('camera_width', 640),
            camera_height=config_data.get('camera_height', 480),
            camera_fx=config_data.get('camera_fx', 500.0),
            camera_fy=config_data.get('camera_fy', 500.0),
            num_gaussians=config_data.get('num_gaussians', 5000),
            target_fps=config_data.get('target_fps', 30.0),
            degradation_threshold=config_data.get('degradation_threshold', 0.3)
        )
        
        system = EnhancedDigitalTwinSystem(config)
        result = system.initialize(config_data)
        
        # Store in global
        import enhanced_system
        enhanced_system._system_instance = system
        
        return jsonify({
            'success': True,
            'message': 'System initialized',
            'config': {
                'camera_width': config.camera_width,
                'camera_height': config.camera_height,
                'device': config.device
            }
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/system/start', methods=['POST'])
def start_system():
    """Start the system"""
    try:
        system = get_system()
        system.start()
        return jsonify({'success': True, 'message': 'System started'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/system/stop', methods=['POST'])
def stop_system():
    """Stop the system"""
    try:
        system = get_system()
        system.stop()
        return jsonify({'success': True, 'message': 'System stopped'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/system/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    try:
        system = get_system()
        stats = system.get_stats()
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/frame/process', methods=['POST'])
def process_frame():
    """Process a single frame"""
    try:
        system = get_system()
        
        # Get image from request
        if 'image' in request.files:
            file = request.files['image']
            image_bytes = file.read()
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif request.json and 'image' in request.json:
            image = decode_image(request.json['image'])
        else:
            return jsonify({'success': False, 'error': 'No image provided'}), 400
        
        # Process
        result = system.process_frame(image)
        
        # Encode output images
        response = {
            'success': True,
            'frame_id': result['frame_id'],
            'timestamp': result['timestamp'],
            'processing_time': result['processing_time'],
            'fps': result['fps'],
            'slam_initialized': result['slam_initialized'],
            'num_tracked': result['num_tracked'],
            'tracking_quality': result['tracking_quality'],
            'degradation_detected': result['degradation_detected'],
            'degradation_type': result['degradation_type'],
            'healing_active': result['healing_active'],
            'confidence': result['confidence'],
            'pose': result['pose'],
            'num_gaussians': result['num_gaussians'],
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result['reconstructed_image']) if result['reconstructed_image'] is not None else None,
            'rendered_view': encode_image(result['rendered_view'])
        }
        
        return jsonify(response)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ==================== WebSocket ====================

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    client_id = request.sid
    clients[client_id] = {'connected_at': time.time()}
    print(f'[WS] Client connected: {client_id}')
    emit('connected', {
        'client_id': client_id,
        'message': 'Connected to Digital Twin Server v2.0',
        'timestamp': datetime.now().isoformat()
    })


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    client_id = request.sid
    if client_id in clients:
        del clients[client_id]
    if client_id in streaming_clients:
        streaming_clients.remove(client_id)
    print(f'[WS] Client disconnected: {client_id}')


@socketio.on('start_stream')
def handle_start_stream():
    """Start video stream"""
    client_id = request.sid
    streaming_clients.add(client_id)
    print(f'[WS] Stream started for: {client_id}')
    emit('stream_started', {'message': 'Stream started'})


@socketio.on('stop_stream')
def handle_stop_stream():
    """Stop video stream"""
    client_id = request.sid
    if client_id in streaming_clients:
        streaming_clients.remove(client_id)
    print(f'[WS] Stream stopped for: {client_id}')
    emit('stream_stopped', {'message': 'Stream stopped'})


@socketio.on('process_frame')
def handle_process_frame(data):
    """Process frame via WebSocket"""
    try:
        system = get_system()
        
        # Decode image
        image = decode_image(data['image'])
        
        # Process
        result = system.process_frame(image)
        
        # Send result with enhanced metrics
        emit('frame_result', {
            'frame_id': result['frame_id'],
            'timestamp': result['timestamp'],
            'processing_time': result['processing_time'],
            'fps': result['fps'],
            'slam_initialized': result['slam_initialized'],
            'num_tracked': result['num_tracked'],
            'tracking_quality': result['tracking_quality'],
            'degradation_detected': result['degradation_detected'],
            'degradation_type': result['degradation_type'],
            'healing_active': result['healing_active'],
            'confidence': result['confidence'],
            'pose': result['pose'],
            'num_gaussians': result['num_gaussians'],
            # Enhanced metrics
            'psnr': result.get('psnr', 0),
            'ssim': result.get('ssim', 0),
            'ate_mean': result.get('ate_mean', 0),
            'ate_rmse': result.get('ate_rmse', 0),
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result['reconstructed_image']) if result['reconstructed_image'] is not None else None,
            'rendered_view': encode_image(result['rendered_view'])
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        emit('error', {'error': str(e)})


@socketio.on('init_system')
def handle_init_system(data):
    """Initialize system via WebSocket"""
    try:
        config = data.get('config', {})
        
        system_config = SystemConfig(
            camera_width=config.get('camera_width', 640),
            camera_height=config.get('camera_height', 480),
            num_gaussians=config.get('num_gaussians', 5000)
        )
        
        system = CompleteDigitalTwinSystem(system_config)
        result = system.initialize(config)
        
        import enhanced_system
        enhanced_system._system_instance = system
        
        emit('system_initialized', {
            'success': True,
            'message': 'System initialized'
        })
        
    except Exception as e:
        emit('error', {'error': str(e)})


@socketio.on('start_system')
def handle_start_system():
    """Start system via WebSocket"""
    try:
        system = get_system()
        system.start()
        emit('system_started', {'message': 'System started'})
    except Exception as e:
        emit('error', {'error': str(e)})


@socketio.on('stop_system')
def handle_stop_system():
    """Stop system via WebSocket"""
    try:
        system = get_system()
        system.stop()
        emit('system_stopped', {'message': 'System stopped'})
    except Exception as e:
        emit('error', {'error': str(e)})


@socketio.on('get_stats')
def handle_get_stats():
    """Get stats via WebSocket"""
    try:
        system = get_system()
        stats = system.get_stats()
        emit('stats', {'stats': stats})
    except Exception as e:
        emit('error', {'error': str(e)})


# ==================== Demo Mode ====================

@app.route('/api/demo/start', methods=['POST'])
def start_demo():
    """Start demo mode with synthetic data"""
    try:
        system = get_system()
        
        if not system.is_initialized:
            system.initialize()
        
        if not system.is_running:
            system.start()
        
        return jsonify({'success': True, 'message': 'Demo mode started'})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


def run_server(host='0.0.0.0', port=5000, debug=False):
    """Run the server"""
    print(f"=" * 60)
    print(f"Digital Twin API Server v2.0")
    print(f"Running on http://{host}:{port}")
    print(f"=" * 60)
    
    # Initialize default system
    system = get_system()
    system.initialize()
    
    socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--debug', action='store_true')
    
    args = parser.parse_args()
    
    run_server(args.host, args.port, args.debug)
