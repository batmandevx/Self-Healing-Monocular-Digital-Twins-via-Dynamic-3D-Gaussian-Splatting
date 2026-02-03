import React, { useRef, useEffect } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Navigation, Move3d } from 'lucide-react';

interface PoseVisualizationProps {
  pose: number[][] | null;
}

export const PoseVisualization: React.FC<PoseVisualizationProps> = ({ pose }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!canvasRef.current || !pose) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Clear canvas
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Extract position from pose matrix
    const position = {
      x: pose[0][3],
      y: pose[1][3],
      z: pose[2][3],
    };

    // Draw grid
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;
    const gridSize = 20;
    for (let i = 0; i < canvas.width; i += gridSize) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, canvas.height);
      ctx.stroke();
    }
    for (let i = 0; i < canvas.height; i += gridSize) {
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(canvas.width, i);
      ctx.stroke();
    }

    // Draw trajectory (simplified - just show current position)
    const centerX = canvas.width / 2;
    const centerY = canvas.height / 2;

    // Scale position for display
    const scale = 50;
    const displayX = centerX + position.x * scale;
    const displayY = centerY - position.z * scale; // Use Z as depth

    // Draw camera frustum
    ctx.strokeStyle = '#3b82f6';
    ctx.fillStyle = 'rgba(59, 130, 246, 0.3)';
    ctx.lineWidth = 2;

    const frustumSize = 30;
    ctx.beginPath();
    ctx.moveTo(displayX, displayY);
    ctx.lineTo(displayX - frustumSize, displayY - frustumSize * 1.5);
    ctx.lineTo(displayX + frustumSize, displayY - frustumSize * 1.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Draw position dot
    ctx.fillStyle = '#22c55e';
    ctx.beginPath();
    ctx.arc(displayX, displayY, 5, 0, Math.PI * 2);
    ctx.fill();

    // Draw position text
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px monospace';
    ctx.fillText(`x: ${position.x.toFixed(2)}`, 10, 20);
    ctx.fillText(`y: ${position.y.toFixed(2)}`, 10, 35);
    ctx.fillText(`z: ${position.z.toFixed(2)}`, 10, 50);
  }, [pose]);

  const getRotationFromPose = (pose: number[][]): { roll: number; pitch: number; yaw: number } => {
    // Extract rotation matrix
    const R = [
      [pose[0][0], pose[0][1], pose[0][2]],
      [pose[1][0], pose[1][1], pose[1][2]],
      [pose[2][0], pose[2][1], pose[2][2]],
    ];

    // Compute Euler angles
    const sy = Math.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0]);
    const singular = sy < 1e-6;

    let roll, pitch, yaw;
    if (!singular) {
      roll = Math.atan2(R[2][1], R[2][2]);
      pitch = Math.atan2(-R[2][0], sy);
      yaw = Math.atan2(R[1][0], R[0][0]);
    } else {
      roll = Math.atan2(-R[1][2], R[1][1]);
      pitch = Math.atan2(-R[2][0], sy);
      yaw = 0;
    }

    return { roll, pitch, yaw };
  };

  const rotation = pose ? getRotationFromPose(pose) : null;

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-medium flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Navigation className="w-4 h-4" />
            Camera Pose
          </div>
          {pose && <Badge variant="outline">Tracking</Badge>}
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* 2D Visualization */}
          <div className="relative">
            <canvas
              ref={canvasRef}
              width={300}
              height={200}
              className="w-full rounded-lg"
            />
            {!pose && (
              <div className="absolute inset-0 flex items-center justify-center bg-slate-900/80 rounded-lg">
                <p className="text-sm text-muted-foreground">No pose data</p>
              </div>
            )}
          </div>

          {/* Pose Values */}
          <div className="space-y-3">
            <div className="flex items-center gap-2 text-sm">
              <Move3d className="w-4 h-4 text-muted-foreground" />
              <span className="font-medium">Position (m)</span>
            </div>
            {pose ? (
              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="bg-slate-100 dark:bg-slate-800 p-2 rounded">
                  <div className="text-muted-foreground">X</div>
                  <div className="font-mono font-semibold">{pose[0][3].toFixed(3)}</div>
                </div>
                <div className="bg-slate-100 dark:bg-slate-800 p-2 rounded">
                  <div className="text-muted-foreground">Y</div>
                  <div className="font-mono font-semibold">{pose[1][3].toFixed(3)}</div>
                </div>
                <div className="bg-slate-100 dark:bg-slate-800 p-2 rounded">
                  <div className="text-muted-foreground">Z</div>
                  <div className="font-mono font-semibold">{pose[2][3].toFixed(3)}</div>
                </div>
              </div>
            ) : (
              <div className="text-sm text-muted-foreground">No position data</div>
            )}

            <div className="flex items-center gap-2 text-sm pt-2">
              <Move3d className="w-4 h-4 text-muted-foreground" />
              <span className="font-medium">Rotation (rad)</span>
            </div>
            {rotation ? (
              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="bg-slate-100 dark:bg-slate-800 p-2 rounded">
                  <div className="text-muted-foreground">Roll</div>
                  <div className="font-mono font-semibold">{rotation.roll.toFixed(3)}</div>
                </div>
                <div className="bg-slate-100 dark:bg-slate-800 p-2 rounded">
                  <div className="text-muted-foreground">Pitch</div>
                  <div className="font-mono font-semibold">{rotation.pitch.toFixed(3)}</div>
                </div>
                <div className="bg-slate-100 dark:bg-slate-800 p-2 rounded">
                  <div className="text-muted-foreground">Yaw</div>
                  <div className="font-mono font-semibold">{rotation.yaw.toFixed(3)}</div>
                </div>
              </div>
            ) : (
              <div className="text-sm text-muted-foreground">No rotation data</div>
            )}
          </div>
        </div>
      </CardContent>
    </Card>
  );
};
