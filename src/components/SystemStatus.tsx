import type { SystemStats, HealthStatus } from '@/types';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Activity, Cpu, Database, Zap, AlertTriangle, CheckCircle } from 'lucide-react';

interface SystemStatusProps {
  stats: SystemStats | null;
  health: HealthStatus | null;
  isRunning: boolean;
  fps: number;
}

export const SystemStatus = ({ stats, health, isRunning, fps }: SystemStatusProps) => {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
      {/* System Status */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center gap-2">
            <Activity className="w-4 h-4" />
            System Status
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-between">
            <div>
              <div className="text-2xl font-bold">
                {isRunning ? 'Running' : 'Stopped'}
              </div>
              <p className="text-xs text-muted-foreground">
                {stats ? `${stats.frame_id} frames processed` : 'No data'}
              </p>
            </div>
            <Badge variant={isRunning ? 'default' : 'secondary'}>
              {isRunning ? 'Active' : 'Inactive'}
            </Badge>
          </div>
        </CardContent>
      </Card>

      {/* Performance */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center gap-2">
            <Zap className="w-4 h-4" />
            Performance
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-between">
            <div>
              <div className="text-2xl font-bold">{fps.toFixed(1)}</div>
              <p className="text-xs text-muted-foreground">FPS</p>
            </div>
            <div className="text-right">
              <div className="text-lg font-semibold">
                {stats ? stats.avg_processing_time.toFixed(2) : '0.00'}ms
              </div>
              <p className="text-xs text-muted-foreground">Avg processing</p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Scene Representation */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center gap-2">
            <Database className="w-4 h-4" />
            3D Scene
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-between">
            <div>
              <div className="text-2xl font-bold">
                {stats ? stats.num_gaussians.toLocaleString() : '0'}
              </div>
              <p className="text-xs text-muted-foreground">Gaussians</p>
            </div>
            <div className="text-right">
              <div className="text-lg font-semibold">
                {stats ? stats.num_keyframes : '0'}
              </div>
              <p className="text-xs text-muted-foreground">Keyframes</p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Health Status */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center gap-2">
            <Cpu className="w-4 h-4" />
            Health
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-between">
            <div>
              <div className="text-2xl font-bold flex items-center gap-2">
                {health?.degradation_detected ? (
                  <>
                    <AlertTriangle className="w-5 h-5 text-yellow-500" />
                    <span className="text-yellow-500">Alert</span>
                  </>
                ) : (
                  <>
                    <CheckCircle className="w-5 h-5 text-green-500" />
                    <span className="text-green-500">Good</span>
                  </>
                )}
              </div>
              <p className="text-xs text-muted-foreground">
                {health?.degradation_type || 'No degradation'}
              </p>
            </div>
            <div className="text-right">
              <div className="text-lg font-semibold">
                {health ? (health.tracking_quality * 100).toFixed(0) : '0'}%
              </div>
              <p className="text-xs text-muted-foreground">Tracking quality</p>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};
