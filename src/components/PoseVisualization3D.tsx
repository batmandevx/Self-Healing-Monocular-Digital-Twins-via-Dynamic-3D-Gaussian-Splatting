import { useRef, useMemo, useEffect } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid, Line, PerspectiveCamera } from '@react-three/drei';
import * as THREE from 'three';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Navigation } from 'lucide-react';

interface PoseVisualization3DProps {
  pose: number[][] | null;
  history?: number[][][]; // Optional trajectory history
}

function CameraRig({ pose }: { pose: number[][] | null }) {
  const meshRef = useRef<THREE.Group>(null);

  useFrame(() => {
    if (pose && meshRef.current) {
      // Update position
      meshRef.current.position.set(pose[0][3], pose[1][3], pose[2][3]);
      
      // Update rotation
      const rotationMatrix = new THREE.Matrix4();
      rotationMatrix.set(
        pose[0][0], pose[0][1], pose[0][2], 0,
        pose[1][0], pose[1][1], pose[1][2], 0,
        pose[2][0], pose[2][1], pose[2][2], 0,
        0, 0, 0, 1
      );
      
      const quaternion = new THREE.Quaternion();
      quaternion.setFromRotationMatrix(rotationMatrix);
      meshRef.current.setRotationFromQuaternion(quaternion);
    }
  });

  if (!pose) return null;

  return (
    <group ref={meshRef}>
      {/* Camera Frustum */}
      <mesh rotation={[0, 0, 0]}>
        <coneGeometry args={[0.2, 0.5, 4]} />
        <meshStandardMaterial color="#06b6d4" transparent opacity={0.8} />
      </mesh>
      <axesHelper args={[0.5]} />
    </group>
  );
}

function Trajectory({ history }: { history: number[][][] }) {
    const points = useMemo(() => {
        return history.map(pose => new THREE.Vector3(pose[0][3], pose[1][3], pose[2][3]));
    }, [history]);

    if (points.length < 2) return null;

    return (
        <Line
            points={points}
            color="#8b5cf6"
            lineWidth={2}
            opacity={0.7}
            transparent
        />
    );
}

export function PoseVisualization3D({ pose, history = [] }: PoseVisualization3DProps) {
  return (
    <Card className="h-[400px] flex flex-col overflow-hidden border-cyan-500/30 bg-slate-900/50 backdrop-blur-sm">
      <CardHeader className="pb-2 bg-slate-900/80 border-b border-cyan-500/20">
        <CardTitle className="text-sm font-medium flex items-center justify-between text-cyan-400">
          <div className="flex items-center gap-2">
            <Navigation className="w-4 h-4" />
            3D Spatial Map
          </div>
          {pose && <Badge variant="outline" className="border-cyan-500 text-cyan-400">Tracking Active</Badge>}
        </CardTitle>
      </CardHeader>
      <CardContent className="flex-1 p-0 relative">
        <Canvas camera={{ position: [5, 5, 5], fov: 50 }}>
          <ambientLight intensity={0.5} />
          <pointLight position={[10, 10, 10]} />
          
          <Grid 
            infiniteGrid 
            fadeDistance={30} 
            sectionColor="#4f46e5" 
            cellColor="#1e293b" 
          />
          
          <CameraRig pose={pose} />
          <Trajectory history={history} />
          
          <OrbitControls makeDefault />
        </Canvas>
        
        {/* Overlay Stats */}
        {pose && (
            <div className="absolute bottom-4 left-4 bg-black/60 p-2 rounded text-xs font-mono text-cyan-300 pointer-events-none">
                <div>X: {pose[0][3].toFixed(2)}</div>
                <div>Y: {pose[1][3].toFixed(2)}</div>
                <div>Z: {pose[2][3].toFixed(2)}</div>
            </div>
        )}
      </CardContent>
    </Card>
  );
}
