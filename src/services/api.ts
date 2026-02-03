import type { SystemConfig, SystemStats, FrameResult } from '@/types';

const API_BASE_URL = 'http://localhost:5000/api';

export class DigitalTwinAPI {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  async healthCheck(): Promise<{ status: string; system_initialized: boolean }> {
    const response = await fetch(`${this.baseUrl}/health`);
    return response.json();
  }

  async initSystem(config: Partial<SystemConfig>): Promise<{ success: boolean; message?: string; error?: string }> {
    const response = await fetch(`${this.baseUrl}/system/init`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    return response.json();
  }

  async startSystem(): Promise<{ success: boolean; message?: string; error?: string }> {
    const response = await fetch(`${this.baseUrl}/system/start`, {
      method: 'POST',
    });
    return response.json();
  }

  async stopSystem(): Promise<{ success: boolean; message?: string; error?: string }> {
    const response = await fetch(`${this.baseUrl}/system/stop`, {
      method: 'POST',
    });
    return response.json();
  }

  async getStats(): Promise<{ success: boolean; stats?: SystemStats; error?: string }> {
    const response = await fetch(`${this.baseUrl}/system/stats`);
    return response.json();
  }

  async processFrame(imageBlob: Blob): Promise<FrameResult & { success: boolean; error?: string }> {
    const formData = new FormData();
    formData.append('image', imageBlob, 'frame.jpg');

    const response = await fetch(`${this.baseUrl}/frame/process`, {
      method: 'POST',
      body: formData,
    });
    return response.json();
  }
}

export const api = new DigitalTwinAPI();
