import { useRef, useEffect } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface Scene3DProps {
  pose: number[][] | null;
  gaussians?: { means: number[][]; colors: number[][] } | null;
}

export const Scene3D = ({ pose, gaussians }: Scene3DProps) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!canvasRef.current) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Set canvas size
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;

    const width = canvas.width;
    const height = canvas.height;
    const centerX = width / 2;
    const centerY = height / 2;

    // Clear and set background
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, width, height);

    // Draw grid
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;

    // Ground grid
    const gridSize = 50;
    const gridCount = 10;

    for (let i = -gridCount; i <= gridCount; i++) {
      // X lines
      ctx.beginPath();
      ctx.moveTo(centerX + i * gridSize, centerY - gridCount * gridSize);
      ctx.lineTo(centerX + i * gridSize, centerY + gridCount * gridSize);
      ctx.stroke();

      // Z lines
      ctx.beginPath();
      ctx.moveTo(centerX - gridCount * gridSize, centerY + i * gridSize);
      ctx.lineTo(centerX + gridCount * gridSize, centerY + i * gridSize);
      ctx.stroke();
    }

    // Draw camera frustum if pose available
    if (pose) {
      const cameraX = centerX + pose[0][3] * 20;
      const cameraZ = centerY + pose[2][3] * 20;

      // Camera body
      ctx.fillStyle = '#3b82f6';
      ctx.beginPath();
      ctx.arc(cameraX, cameraZ, 8, 0, Math.PI * 2);
      ctx.fill();

      // Camera direction
      const rotation = pose.slice(0, 3).map(row => row.slice(0, 3));
      const forward = [
        rotation[0][2],
        rotation[2][2]
      ];

      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cameraX, cameraZ);
      ctx.lineTo(cameraX + forward[0] * 30, cameraZ + forward[1] * 30);
      ctx.stroke();

      // Frustum
      ctx.strokeStyle = '#60a5fa';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cameraX, cameraZ);
      ctx.lineTo(cameraX + forward[0] * 60 - 20, cameraZ + forward[1] * 60 + 20);
      ctx.moveTo(cameraX, cameraZ);
      ctx.lineTo(cameraX + forward[0] * 60 + 20, cameraZ + forward[1] * 60 + 20);
      ctx.stroke();
    }

    // Draw Gaussians if available
    if (gaussians && gaussians.means.length > 0) {
      gaussians.means.forEach((mean, i) => {
        const x = centerX + mean[0] * 20;
        const y = centerY + mean[2] * 20;

        const color = gaussians.colors[i] || [100, 100, 100];
        ctx.fillStyle = `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
        ctx.globalAlpha = 0.6;

        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.globalAlpha = 1.0;
    }

    // Draw axes
    const axisLength = 40;
    
    // X axis (red)
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.lineTo(centerX + axisLength, centerY);
    ctx.stroke();
    ctx.fillStyle = '#ef4444';
    ctx.fillText('X', centerX + axisLength + 5, centerY);

    // Z axis (blue)
    ctx.strokeStyle = '#3b82f6';
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.lineTo(centerX, centerY + axisLength);
    ctx.stroke();
    ctx.fillStyle = '#3b82f6';
    ctx.fillText('Z', centerX, centerY + axisLength + 15);

  }, [pose, gaussians]);

  return (
    <Card className="overflow-hidden">
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-medium">3D Scene View</CardTitle>
      </CardHeader>
      <CardContent className="p-0">
        <canvas
          ref={canvasRef}
          className="w-full h-64"
        />
      </CardContent>
    </Card>
  );
};
