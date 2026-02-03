import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Camera, Eye, RefreshCw, Shield } from 'lucide-react';

interface VideoStreamProps {
  inputImage: string | null;
  outputImage: string | null;
  reconstructedImage: string | null;
  renderedView: string | null;
  degradationDetected: boolean;
  healingActive: boolean;
}

export const VideoStream = ({
  inputImage,
  outputImage,
  reconstructedImage,
  renderedView,
  degradationDetected,
  healingActive,
}: VideoStreamProps) => {
  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {/* Input Camera Feed */}
      <Card className="overflow-hidden">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Camera className="w-4 h-4" />
              Camera Input
            </div>
            {degradationDetected && (
              <Badge variant="destructive" className="animate-pulse">
                Degradation Detected
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <div className="relative aspect-video bg-black">
            {inputImage ? (
              <img
                src={`data:image/jpeg;base64,${inputImage}`}
                alt="Camera Input"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="flex items-center justify-center h-full text-muted-foreground">
                <Camera className="w-12 h-12 opacity-50" />
              </div>
            )}
            {degradationDetected && (
              <div className="absolute inset-0 bg-red-500/20 border-2 border-red-500 animate-pulse" />
            )}
          </div>
        </CardContent>
      </Card>

      {/* Output / Reconstructed */}
      <Card className="overflow-hidden">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Shield className="w-4 h-4" />
              {healingActive ? 'Reconstructed Output' : 'Processed Output'}
            </div>
            {healingActive && (
              <Badge variant="default" className="bg-blue-500 animate-pulse">
                Self-Healing Active
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <div className="relative aspect-video bg-black">
            {healingActive && reconstructedImage ? (
              <>
                <img
                  src={`data:image/jpeg;base64,${reconstructedImage}`}
                  alt="Reconstructed"
                  className="w-full h-full object-contain"
                />
                <div className="absolute top-2 left-2 bg-blue-500/80 text-white px-2 py-1 rounded text-xs">
                  Reconstructed from Scene Memory
                </div>
              </>
            ) : outputImage ? (
              <img
                src={`data:image/jpeg;base64,${outputImage}`}
                alt="Output"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="flex items-center justify-center h-full text-muted-foreground">
                <Eye className="w-12 h-12 opacity-50" />
              </div>
            )}
            {healingActive && (
              <div className="absolute inset-0 bg-blue-500/10 border-2 border-blue-500 animate-pulse" />
            )}
          </div>
        </CardContent>
      </Card>

      {/* Digital Twin Render */}
      <Card className="overflow-hidden lg:col-span-2">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium flex items-center justify-between">
            <div className="flex items-center gap-2">
              <RefreshCw className="w-4 h-4" />
              3D Digital Twin View
            </div>
            <Badge variant="outline">Gaussian Splatting</Badge>
          </CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <div className="relative aspect-[21/9] bg-gradient-to-b from-slate-900 to-slate-800">
            {renderedView ? (
              <img
                src={`data:image/jpeg;base64,${renderedView}`}
                alt="Digital Twin"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center justify-center h-full text-muted-foreground">
                <RefreshCw className="w-16 h-16 opacity-50 mb-4" />
                <p className="text-sm">Digital Twin rendering will appear here</p>
                <p className="text-xs opacity-50">Initialize system to start 3D reconstruction</p>
              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
};
