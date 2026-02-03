import { useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Switch } from '@/components/ui/switch';
import { Play, Pause, Settings, RotateCcw, Database } from 'lucide-react';
import type { SystemConfig } from '@/types';

interface ControlPanelProps {
  isRunning: boolean;
  isInitialized: boolean;
  onStart: () => void;
  onStop: () => void;
  onInit: (config: Partial<SystemConfig>) => void;
  onReset: () => void;
}

export const ControlPanel = ({
  isRunning,
  isInitialized,
  onStart,
  onStop,
  onInit,
  onReset,
}: ControlPanelProps) => {
  const [config, setConfig] = useState<Partial<SystemConfig>>({
    camera_width: 640,
    camera_height: 480,
    camera_fx: 500,
    camera_fy: 500,
    num_gaussians: 10000,
    target_fps: 30,
    degradation_threshold: 0.3,
  });

  const [showConfig, setShowConfig] = useState(false);

  const handleInit = () => {
    onInit(config);
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Settings className="w-5 h-5" />
          System Control
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Main Controls */}
        <div className="flex gap-2">
          {!isInitialized ? (
            <Button onClick={handleInit} className="flex-1">
              <Database className="w-4 h-4 mr-2" />
              Initialize System
            </Button>
          ) : (
            <>
              {!isRunning ? (
                <Button onClick={onStart} variant="default" className="flex-1">
                  <Play className="w-4 h-4 mr-2" />
                  Start
                </Button>
              ) : (
                <Button onClick={onStop} variant="destructive" className="flex-1">
                  <Pause className="w-4 h-4 mr-2" />
                  Stop
                </Button>
              )}
              <Button onClick={onReset} variant="outline">
                <RotateCcw className="w-4 h-4" />
              </Button>
            </>
          )}
        </div>

        {/* Configuration Toggle */}
        <div className="flex items-center justify-between">
          <Label className="text-sm text-muted-foreground">Show Configuration</Label>
          <Switch checked={showConfig} onCheckedChange={setShowConfig} />
        </div>

        {/* Configuration Panel */}
        {showConfig && (
          <div className="space-y-4 pt-4 border-t">
            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label className="text-xs">Camera Width</Label>
                <Input
                  type="number"
                  value={config.camera_width}
                  onChange={(e) => setConfig({ ...config, camera_width: parseInt(e.target.value) })}
                  disabled={isInitialized}
                />
              </div>
              <div className="space-y-2">
                <Label className="text-xs">Camera Height</Label>
                <Input
                  type="number"
                  value={config.camera_height}
                  onChange={(e) => setConfig({ ...config, camera_height: parseInt(e.target.value) })}
                  disabled={isInitialized}
                />
              </div>
            </div>

            <div className="space-y-2">
              <Label className="text-xs">Initial Gaussians: {config.num_gaussians?.toLocaleString()}</Label>
              <Slider
                value={[config.num_gaussians || 10000]}
                onValueChange={(v) => setConfig({ ...config, num_gaussians: v[0] })}
                min={1000}
                max={50000}
                step={1000}
                disabled={isInitialized}
              />
            </div>

            <div className="space-y-2">
              <Label className="text-xs">Target FPS: {config.target_fps}</Label>
              <Slider
                value={[config.target_fps || 30]}
                onValueChange={(v) => setConfig({ ...config, target_fps: v[0] })}
                min={15}
                max={60}
                step={5}
                disabled={isInitialized}
              />
            </div>

            <div className="space-y-2">
              <Label className="text-xs">Degradation Threshold: {config.degradation_threshold}</Label>
              <Slider
                value={[config.degradation_threshold || 0.3]}
                onValueChange={(v) => setConfig({ ...config, degradation_threshold: v[0] })}
                min={0.1}
                max={0.9}
                step={0.1}
                disabled={isInitialized}
              />
            </div>
          </div>
        )}

        {/* Status Indicators */}
        <div className="grid grid-cols-2 gap-2 pt-4 border-t">
          <div className="flex items-center gap-2 text-sm">
            <div className={`w-2 h-2 rounded-full ${isInitialized ? 'bg-green-500' : 'bg-gray-300'}`} />
            <span className="text-muted-foreground">Initialized</span>
          </div>
          <div className="flex items-center gap-2 text-sm">
            <div className={`w-2 h-2 rounded-full ${isRunning ? 'bg-green-500' : 'bg-gray-300'}`} />
            <span className="text-muted-foreground">Running</span>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};
