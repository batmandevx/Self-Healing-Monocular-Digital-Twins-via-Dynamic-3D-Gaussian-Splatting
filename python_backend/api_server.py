"""
Flask API Server for Digital Twin System
Provides REST API and WebSocket for real-time communication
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

from core.digital_twin_system import DigitalTwinSystem, SystemConfig


app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global system instance
digital_twin: Optional[DigitalTwinSystem] = None
system_thread: Optional[threading.Thread] = None
is_streaming = False


def encode_image(image: np.ndarray) -> str:
    """Encode numpy image to base64 string"""
    if image is None:
        return ""
    
    # Ensure correct format
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    # Encode to JPEG
    _, buffer = cv2.imencode('.jpg', image)
    encoded = base64.b64encode(buffer).decode('utf-8')
    return encoded


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'system_initialized': digital_twin is not None
    })


@app.route('/api/system/init', methods=['POST'])
def init_system():
    """Initialize the Digital Twin system"""
    global digital_twin
    
    try:
        config_data = request.get_json() or {}
        
        # Create configuration
        config = SystemConfig(
            camera_width=config_data.get('camera_width', 640),
            camera_height=config_data.get('camera_height', 480),
            camera_fx=config_data.get('camera_fx', 500.0),
            camera_fy=config_data.get('camera_fy', 500.0),
            num_initial_gaussians=config_data.get('num_gaussians', 10000),
            target_fps=config_data.get('target_fps', 30.0),
            degradation_threshold=config_data.get('degradation_threshold', 0.3)
        )
        
        # Initialize system
        digital_twin = DigitalTwinSystem(config)
        
        return jsonify({
            'success': True,
            'message': 'System initialized successfully',
            'config': {
                'camera_width': config.camera_width,
                'camera_height': config.camera_height,
                'device': config.device
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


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
        # Get image from request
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
            'healing_active': result['healing_status']['healing_active'],
            'pose': result['pose'].tolist(),
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result.get('reconstructed_image')) if result.get('reconstructed_image') is not None else None,
            'rendered_view': encode_image(result.get('rendered_view')) if result.get('rendered_view') is not None else None
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/frame/stream', methods=['POST'])
def stream_frame():
    """Stream frame via WebSocket"""
    global digital_twin, is_streaming
    
    if digital_twin is None:
        return jsonify({
            'success': False,
            'error': 'System not initialized'
        }), 400
    
    try:
        # Get image from request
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
        
        # Emit via WebSocket
        socketio.emit('frame_processed', {
            'frame_id': result['frame_id'],
            'timestamp': result['timestamp'],
            'processing_time': result['processing_time'],
            'fps': result['fps'],
            'slam_initialized': result['slam_status']['initialized'],
            'degradation_detected': result['healing_status']['degradation_detected'],
            'healing_active': result['healing_status']['healing_active'],
            'pose': result['pose'].tolist(),
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result.get('reconstructed_image')) if result.get('reconstructed_image') is not None else None,
            'rendered_view': encode_image(result.get('rendered_view')) if result.get('rendered_view') is not None else None
        })
        
        return jsonify({'success': True})
        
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
    emit('connected', {'message': 'Connected to Digital Twin Server'})


@socketio.on('init_system')
def handle_init_system(data):
    """Initialize system via WebSocket"""
    global digital_twin
    
    try:
        config_data = data.get('config', {}) if data else {}
        
        # Create configuration
        config = SystemConfig(
            camera_width=config_data.get('camera_width', 640),
            camera_height=config_data.get('camera_height', 480),
            camera_fx=config_data.get('camera_fx', 500.0),
            camera_fy=config_data.get('camera_fy', 500.0),
            num_initial_gaussians=config_data.get('num_gaussians', 10000),
            target_fps=config_data.get('target_fps', 30.0),
            degradation_threshold=config_data.get('degradation_threshold', 0.3)
        )
        
        # Initialize system
        digital_twin = DigitalTwinSystem(config)
        
        emit('system_initialized', {
            'success': True,
            'message': 'System initialized successfully',
            'config': {
                'camera_width': config.camera_width,
                'camera_height': config.camera_height,
                'device': config.device
            }
        })
        
    except Exception as e:
        emit('error', {'error': f'Init failed: {str(e)}'})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f'Client disconnected: {request.sid}')


@socketio.on('start_system')
def handle_start_system_ws():
    """Start system via WebSocket"""
    global digital_twin
    
    if digital_twin is None:
        emit('error', {'error': 'System not initialized'})
        return
    
    try:
        digital_twin.start()
        emit('system_started', {'success': True, 'message': 'System started'})
    except Exception as e:
        emit('error', {'error': str(e)})


@socketio.on('stop_system')
def handle_stop_system_ws():
    """Stop system via WebSocket"""
    global digital_twin, is_streaming
    
    if digital_twin is None:
        emit('error', {'error': 'System not initialized'})
        return
    
    try:
        digital_twin.stop()
        is_streaming = False
        emit('system_stopped', {'success': True, 'message': 'System stopped'})
    except Exception as e:
        emit('error', {'error': str(e)})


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
        
        # Get slam and healing status with defaults
        slam_status = result.get('slam_status', {})
        healing_status = result.get('healing_status', {})
        
        # Send result with all fields frontend expects
        emit('frame_result', {
            'frame_id': result['frame_id'],
            'timestamp': result['timestamp'],
            'processing_time': result['processing_time'],
            'fps': result['fps'],
            'slam_initialized': slam_status.get('initialized', False),
            'num_tracked': slam_status.get('num_tracked', 0),
            'tracking_quality': slam_status.get('tracking_quality', 0.0),
            'degradation_detected': healing_status.get('degradation_detected', False),
            'degradation_type': healing_status.get('degradation_type', 'none'),
            'healing_active': healing_status.get('healing_active', False),
            'confidence': healing_status.get('confidence', 1.0),
            'pose': result['pose'].tolist() if hasattr(result['pose'], 'tolist') else result['pose'],
            'num_gaussians': digital_twin.gaussian_model.get_active_gaussians().means.shape[0] if digital_twin else 0,
            'output_image': encode_image(result['output_image']),
            'reconstructed_image': encode_image(result.get('reconstructed_image')) if result.get('reconstructed_image') is not None else None,
            'rendered_view': encode_image(result.get('rendered_view')) if result.get('rendered_view') is not None else None
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        emit('error', {'error': str(e)})


def run_server(host='0.0.0.0', port=5000, debug=False):
    """Run the Flask-SocketIO server"""
    print(f"Starting Digital Twin API Server on {host}:{port}")
    socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Digital Twin API Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    run_server(args.host, args.port, args.debug)
