import { io, Socket } from 'socket.io-client';
import type { FrameResult } from '@/types';

export class WebSocketService {
  private socket: Socket | null = null;
  private url: string;
  private reconnectAttempts: number = 0;
  private maxReconnectAttempts: number = 5;

  onFrameResult: ((result: FrameResult) => void) | null = null;
  onConnect: (() => void) | null = null;
  onDisconnect: (() => void) | null = null;
  onError: ((error: string) => void) | null = null;
  onStreamStarted: (() => void) | null = null;
  onStreamStopped: (() => void) | null = null;

  constructor(url: string = 'http://localhost:5000') {
    this.url = url;
  }

  connect(): void {
    if (this.socket) return;

    this.socket = io(this.url, {
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionAttempts: this.maxReconnectAttempts,
    });

    this.socket.on('connect', () => {
      console.log('WebSocket connected');
      this.reconnectAttempts = 0;
      if (this.onConnect) this.onConnect();
    });

    this.socket.on('disconnect', () => {
      console.log('WebSocket disconnected');
      if (this.onDisconnect) this.onDisconnect();
    });

    this.socket.on('frame_result', (data: FrameResult) => {
      if (this.onFrameResult) this.onFrameResult(data);
    });

    this.socket.on('stream_started', () => {
      if (this.onStreamStarted) this.onStreamStarted();
    });

    this.socket.on('stream_stopped', () => {
      if (this.onStreamStopped) this.onStreamStopped();
    });

    this.socket.on('error', (error: string) => {
      console.error('WebSocket error:', error);
      if (this.onError) this.onError(error);
    });

    this.socket.on('connect_error', (error: Error) => {
      console.error('WebSocket connection error:', error);
      this.reconnectAttempts++;
      if (this.reconnectAttempts >= this.maxReconnectAttempts) {
        if (this.onError) this.onError('Max reconnection attempts reached');
      }
    });
  }

  disconnect(): void {
    if (this.socket) {
      this.socket.disconnect();
      this.socket = null;
    }
  }

  startStream(): void {
    if (this.socket) {
      this.socket.emit('start_stream');
    }
  }

  stopStream(): void {
    if (this.socket) {
      this.socket.emit('stop_stream');
    }
  }

  sendFrame(base64Image: string): void {
    if (this.socket) {
      this.socket.emit('process_frame_ws', { image: base64Image });
    }
  }

  isConnected(): boolean {
    return this.socket?.connected || false;
  }
}

export const wsService = new WebSocketService();
