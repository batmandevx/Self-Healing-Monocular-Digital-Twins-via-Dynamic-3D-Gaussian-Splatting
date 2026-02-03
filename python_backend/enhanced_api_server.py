"""
Enhanced Flask API Server
Complete REST API and WebSocket for Digital Twin System
"""

import os
import sys
import json
import base64
import time
import threading
from typing import Dict, Optional
from datetime import datetime

import numpy as np
import cv2
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from flask_socketio import SocketIO, emit

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.enhanced_system import EnhancedDigitalTwinSystem, EnhancedSystemConfig

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global system instance
digital_twin: Optional[EnhancedDigitalTwinSystem] = None
system_thread: Optional[threading.Thread] = None
is_streaming = False


def encode_image(image: np.ndarray) -> str:
    """Encode numpy image to base64 string"""
    if image is None:
        return ""
    
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    _, buffer = cv2.imencode('.jpg', image)
    encoded = base64.b64encode(buffer).decode('utf-8')
    return encoded


# Health check
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'system_initialized': digital_twin is not None and digital_twin.is_initialized,
        'system_running': digital_twin is not None and digital_twin.is_running,
        'version': '2.0.0'
    })


# System initialization
@app.route('/api/system/init', methods=['POST'])
def init_system():
    """Initialize the Digital Twin system"""
    global digital_twin
    
    try:
        config_data = request.get_json() or {}
        
        # Create configuration
        config = EnhancedSystemConfig(
            camera_width=config_data.get('camera_width', 640),
            camera_height=config_data.get('camera_height', 480),
            camera_fx=config_data.get('camera_fx', 500.0),
            camera_fy=config_data.get('camera_fy', 500.0),
            num_initial_gaussians=config_data.get('num_gaussians', 10000),
            target_fps=config_data.get('target_fps', 30.0),
            degradation_threshold=config_data.get('degradation_threshold', 0.3),
            use_neural_healing=config_data.get('use_neural_healing', True),
            enable_training=config_data.get('enable_training', True),
            dataset_type=config_data.get('dataset_type', 'synthetic')
        )
        
        # Initialize system
        digital_twin = EnhancedDigitalTwinSystem(config)
        result = digital_twin.initialize(config_data)
        
        return jsonify({
            'success': True,
            'message': 'System initialized successfully',
            'config': {
                'camera_width': config.camera_width,
                'camera_height': config.camera_height,
                'device': config.device,
                'use_neural_healing': config.use_neural_healing,
                'enable_training': config.enable_training
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Start system
@app.route('/api/system/start', methods=['POST'])
def start_system():
    """Start the Digital Twin system"""
    global digital_twin
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        digital_twin.start()
        
        return jsonify({
            'success': True,
            'message': 'System started'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Stop system
@app.route('/api/system/stop', methods=['POST'])
def stop_system():
    """Stop the Digital Twin system"""
    global digital_twin, is_streaming
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        digital_twin.stop()
        is_streaming = False
        
        return jsonify({
            'success': True,
            'message': 'System stopped'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Get system stats
@app.route('/api/system/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    global digital_twin
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        stats = digital_twin.get_stats()
        
        return jsonify({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Run benchmark
@app.route('/api/system/benchmark', methods=['POST'])
def run_benchmark():
    """Run system benchmark"""
    global digital_twin
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        config = request.get_json() or {}
        num_frames = config.get('num_frames', 100)
        
        results = digital_twin.run_benchmark(num_frames)
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Save state
@app.route('/api/system/save', methods=['POST'])
def save_state():
    """Save system state"""
    global digital_twin
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        config = request.get_json() or {}
        filepath = config.get('filepath', 'checkpoint.pth')
        
        digital_twin.save_state(filepath)
        
        return jsonify({
            'success': True,
            'message': f'State saved to {filepath}'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Load state
@app.route('/api/system/load', methods=['POST'])
def load_state():
    """Load system state"""
    global digital_twin
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        config = request.get_json() or {}
        filepath = config.get('filepath', 'checkpoint.pth')
        
        digital_twin.load_state(filepath)
        
        return jsonify({
            'success': True,
            'message': f'State loaded from {filepath}'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Process single frame
@app.route('/api/frame/process', methods=['POST'])
def process_frame():
    """Process a single frame"""
    global digital_twin
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image provided'
            }), 400
        
        file = request.files['image']
        image_bytes = file.read()
        
        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process frame
        result = digital_twin.process_frame(image)
        
        # Prepare response
        response = {
            'success': True,
            'frame_id': result['frame_id'],
            'timestamp': result['timestamp'],
            'processing_time': result['processing_time'],
            'fps': result['fps'],
            'slam_initialized': result['slam_status']['initialized'],
            'degradation_detected': result['healing_status']['degradation_detected'],
            'healing_active': result['healing_status'].get('healing_active', False),
            'degradation_type': result['healing_status'].get('degradation_type'),
            'pose': result['pose'].tolist(),
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result.get('reconstructed_image')),
            'rendered_view': encode_image(result.get('rendered_view')),
            'metrics': result.get('metrics', {})
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# WebSocket events
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f'Client connected: {request.sid}')
    emit('connected', {
        'message': 'Connected to Enhanced Digital Twin Server',
        'version': '2.0.0'
    })


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f'Client disconnected: {request.sid}')


@socketio.on('start_stream')
def handle_start_stream():
    """Start video stream"""
    global is_streaming
    is_streaming = True
    emit('stream_started', {'message': 'Stream started'})


@socketio.on('stop_stream')
def handle_stop_stream():
    """Stop video stream"""
    global is_streaming
    is_streaming = False
    emit('stream_stopped', {'message': 'Stream stopped'})


@socketio.on('process_frame_ws')
def handle_process_frame_ws(data):
    """Process frame via WebSocket"""
    global digital_twin
    
    if digital_twin is None:
        emit('error', {'error': 'System not initialized'})
        return
    
    try:
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process frame
        result = digital_twin.process_frame(image)
        
        # Send result
        emit('frame_result', {
            'frame_id': result['frame_id'],
            'timestamp': result['timestamp'],
            'processing_time': result['processing_time'],
            'fps': result['fps'],
            'slam_initialized': result['slam_status']['initialized'],
            'degradation_detected': result['healing_status']['degradation_detected'],
            'healing_active': result['healing_status'].get('healing_active', False),
            'degradation_type': result['healing_status'].get('degradation_type'),
            'pose': result['pose'].tolist(),
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result.get('reconstructed_image')),
            'rendered_view': encode_image(result.get('rendered_view')),
            'metrics': result.get('metrics', {})
        })
        
    except Exception as e:
        emit('error', {'error': str(e)})


def run_server(host='0.0.0.0', port=5000, debug=False):
    """Run the Flask-SocketIO server"""
    print(f"Starting Enhanced Digital Twin API Server on {host}:{port}")
    print(f"Version: 2.0.0")
    socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced Digital Twin API Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    run_server(args.host, args.port, args.debug)
