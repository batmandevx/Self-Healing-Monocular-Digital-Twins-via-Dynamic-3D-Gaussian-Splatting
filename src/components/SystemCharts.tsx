import { Area, AreaChart, CartesianGrid, ResponsiveContainer, XAxis, YAxis, Tooltip } from 'recharts';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Activity, Zap } from 'lucide-react';
import type { SystemStats } from '@/types';

interface SystemChartsProps {
    stats: SystemStats | null;
    fpsHistory: number[];
    lossHistory: number[];
}

export function SystemCharts({ stats, fpsHistory, lossHistory }: SystemChartsProps) {
    const fpsData = fpsHistory.map((fps, i) => ({ time: i, fps }));
    const lossData = lossHistory.map((loss, i) => ({ time: i, loss }));

    return (
        <div className="grid grid-cols-1 gap-4">
            {/* FPS Chart */}
            <Card className="border-cyan-500/30 bg-slate-900/50 backdrop-blur-sm">
                <CardHeader className="pb-2 border-b border-cyan-500/20">
                    <CardTitle className="text-sm font-medium text-cyan-400 flex items-center gap-2">
                        <Activity className="w-4 h-4" />
                        System Performance (FPS)
                    </CardTitle>
                </CardHeader>
                <CardContent className="h-[150px] p-0">
                    <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={fpsData}>
                            <defs>
                                <linearGradient id="colorFps" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.8} />
                                    <stop offset="95%" stopColor="#06b6d4" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <CartesianGrid vertical={false} stroke="#1e293b" />
                            <XAxis dataKey="time" hide />
                            <YAxis hide domain={[0, 60]} />
                            <Tooltip
                                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#06b6d4' }}
                                itemStyle={{ color: '#06b6d4' }}
                            />
                            <Area
                                type="monotone"
                                dataKey="fps"
                                stroke="#06b6d4"
                                fillOpacity={1}
                                fill="url(#colorFps)"
                            />
                        </AreaChart>
                    </ResponsiveContainer>
                </CardContent>
            </Card>

            {/* Loss Chart */}
            <Card className="border-purple-500/30 bg-slate-900/50 backdrop-blur-sm">
                <CardHeader className="pb-2 border-b border-purple-500/20">
                    <CardTitle className="text-sm font-medium text-purple-400 flex items-center gap-2">
                        <Zap className="w-4 h-4" />
                        Learning Loss
                    </CardTitle>
                </CardHeader>
                <CardContent className="h-[150px] p-0">
                    <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={lossData}>
                            <defs>
                                <linearGradient id="colorLoss" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.8} />
                                    <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <CartesianGrid vertical={false} stroke="#1e293b" />
                            <XAxis dataKey="time" hide />
                            <YAxis hide />
                            <Tooltip
                                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#8b5cf6' }}
                                itemStyle={{ color: '#8b5cf6' }}
                            />
                            <Area
                                type="monotone"
                                dataKey="loss"
                                stroke="#8b5cf6"
                                fillOpacity={1}
                                fill="url(#colorLoss)"
                            />
                        </AreaChart>
                    </ResponsiveContainer>
                </CardContent>
            </Card>
        </div>
    );
}
