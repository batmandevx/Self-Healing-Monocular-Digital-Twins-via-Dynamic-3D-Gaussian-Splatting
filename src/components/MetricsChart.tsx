import { useEffect, useRef } from 'react';
import { Card, CardContent } from '@/components/ui/card';

interface MetricsChartProps {
  data: number[];
  label: string;
  color: string;
  maxPoints?: number;
}

export const MetricsChart = ({ data, label, color, maxPoints = 50 }: MetricsChartProps) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!canvasRef.current || data.length === 0) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Set canvas size
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;

    const width = canvas.width;
    const height = canvas.height;

    // Clear canvas
    ctx.clearRect(0, 0, width, height);

    // Draw grid
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.1)';
    ctx.lineWidth = 1;
    
    // Horizontal grid lines
    for (let i = 0; i <= 4; i++) {
      const y = (height / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Draw data
    if (data.length < 2) return;

    const displayData = data.slice(-maxPoints);
    const maxVal = Math.max(...displayData, 1);
    const minVal = Math.min(...displayData, 0);
    const range = maxVal - minVal || 1;

    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();

    displayData.forEach((val, i) => {
      const x = (i / (maxPoints - 1)) * width;
      const y = height - ((val - minVal) / range) * height;
      
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });

    ctx.stroke();

    // Draw area under curve
    ctx.fillStyle = color + '33'; // Add transparency
    ctx.lineTo(width, height);
    ctx.lineTo(0, height);
    ctx.closePath();
    ctx.fill();

    // Draw current value
    const currentVal = displayData[displayData.length - 1];
    ctx.fillStyle = color;
    ctx.font = '12px sans-serif';
    ctx.fillText(`${label}: ${currentVal.toFixed(2)}`, 10, 20);

  }, [data, label, color, maxPoints]);

  return (
    <Card>
      <CardContent className="p-4">
        <canvas
          ref={canvasRef}
          className="w-full h-32"
        />
      </CardContent>
    </Card>
  );
};
