import { memo } from 'react';
import {
    LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer
} from 'recharts';
import type { MetricPoint } from '../../store/trainingStore';

export const TrainingChart = memo(function TrainingChart({ metrics, classification }: {
    metrics: MetricPoint[];
    classification: boolean;
}) {
    const quality = classification
        ? [{ key: 'accuracy', label: 'Accuracy', color: '#38e7b0' }]
        : [
            { key: 'map5095', label: 'mAP50–95', color: '#38e7b0' },
            { key: 'map50', label: 'mAP50', color: '#b8a4ff' }
        ];
    const series = [
        { key: 'loss', label: 'Training loss', color: '#31c8ff', axis: 'loss' },
        { key: 'val_loss', label: 'Validation loss', color: '#f5bc70', axis: 'loss' },
        ...quality.map(metric => ({ ...metric, axis: 'quality' }))
    ].filter(metric => metrics.some(point => typeof point[metric.key as keyof MetricPoint] === 'number'));

    if (series.length === 0) {
        return <p className="training-note">Learning curves appear when the worker records metrics.</p>;
    }
    const showQuality = series.some(metric => metric.axis === 'quality');
    return (
        <div className="training-stack">
            <div role="img" aria-label="Training curves by epoch">
                <ResponsiveContainer width="100%" height={250} minWidth={0}>
                    <LineChart data={metrics} margin={{ left: -16, right: showQuality ? -8 : 12, top: 10 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#ffffff16" />
                        <XAxis dataKey="epoch" type="number" allowDecimals={false} domain={['dataMin', 'dataMax']} stroke="#a7bbcd" tick={{ fontSize: 11 }} />
                        <YAxis yAxisId="loss" stroke="#a7bbcd" tick={{ fontSize: 11 }} hide={!series.some(metric => metric.axis === 'loss')} />
                        {showQuality && (
                            <YAxis yAxisId="quality" orientation="right" domain={[0, 1]} stroke="#a7bbcd" tick={{ fontSize: 11 }}
                                tickFormatter={(value: number) => `${Math.round(value * 100)}%`} />
                        )}
                        <Tooltip labelFormatter={epoch => `Epoch ${epoch}`}
                            contentStyle={{ backgroundColor: '#0b1925', borderColor: '#223a4c', borderRadius: 8 }}
                            formatter={(value, name) => [
                                typeof value === 'number' && quality.some(metric => metric.label === name)
                                    ? `${(value * 100).toFixed(2)}%` : value,
                                name
                            ]} />
                        {series.map(({ key, label, color, axis }) => (
                            <Line key={key} yAxisId={axis} dataKey={key} name={label} stroke={color} strokeWidth={2}
                                dot={metrics.length < 2} isAnimationActive={false} />
                        ))}
                    </LineChart>
                </ResponsiveContainer>
            </div>
            <div className="training-split-legend training-muted">
                {series.map(({ key, label, color, axis }) => (
                    <span key={key}><i style={{ backgroundColor: color }} aria-hidden="true" />
                        {label} · {axis === 'loss' ? 'left' : 'right'} axis
                    </span>
                ))}
            </div>
        </div>
    );
});
