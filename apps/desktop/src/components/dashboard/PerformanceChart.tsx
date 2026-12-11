import { memo, useState } from 'react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { clock, percent, type Accelerator, type HistorySample } from './dashboardData';

const colors = ['#23b7f4', '#13dfa5', '#b59dff', '#f5b942', '#9bc7ed', '#f889b3'];
const periods = [{ label: '5 min', seconds: 300 }, { label: '30 min', seconds: 1800 },
    { label: '1 h', seconds: 3600 }, { label: '24 h', seconds: 86400 }];

export const PerformanceChart = memo(function PerformanceChart({ samples, devices, stale }: {
    samples: HistorySample[]; devices: Accelerator[]; stale: boolean;
}) {
    const [seconds, setSeconds] = useState(300);
    const [hidden, setHidden] = useState<string[]>([]);
    const range = samples.length > 1 ? samples[samples.length - 1].time - samples[0].time : 0;
    const newest = samples[samples.length - 1]?.time;
    const plotted = newest === undefined ? [] : samples.filter(sample => sample.time >= newest - seconds);
    const axisTime = (value: number) => range < 120
        ? new Date(value * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : clock(value);
    const candidateSeries = [...devices.map(gpu => ({ key: 'gpu_' + gpu.id, label: `GPU ${gpu.index}`, detail: gpu.model })),
        { key: 'cpu', label: 'CPU', detail: 'Host CPU utilization' }, { key: 'ram', label: 'Memory', detail: 'System memory used' }];
    const series = candidateSeries.filter(item => plotted.some(sample => typeof sample[item.key] === 'number'));

    return (
        <section className="dash-performance" aria-label="System Performance">
            <header className="dash-chart-heading">
                <div><h4>System Performance</h4><span>{stale ? 'Last known samples' : 'Engine session history'}</span></div>
                <label><span className="sr-only">History period</span>
                    <select value={seconds} disabled={plotted.length < 2} onChange={event => setSeconds(Number(event.target.value))}>
                        {periods.map((period, index) =>
                            <option key={period.seconds} value={period.seconds} disabled={index > 0 && range < period.seconds - 10}>{period.label}</option>)}
                    </select>
                </label>
            </header>
            {plotted.length < 2 || !series.length ? <p className="dash-chart-empty">Waiting for utilization samples.</p> : (
                <>
                    <div className="dash-chart" role="img" aria-label="Host utilization over time in percent">
                        <ResponsiveContainer width="100%" height="100%" minWidth={1}>
                            <LineChart data={plotted} margin={{ top: 5, right: 12, bottom: 0, left: -24 }}>
                                <CartesianGrid stroke="#263d50" strokeDasharray="3 4" vertical={false} />
                                <XAxis type="number" dataKey="time" domain={['dataMin', 'dataMax']} tickFormatter={axisTime} tickCount={4}
                                    tick={{ fill: '#a3bacd', fontSize: 10 }} axisLine={false} tickLine={false} />
                                <YAxis domain={[0, 100]} interval={0} ticks={[0, 25, 50, 75, 100]} tickFormatter={value => `${value}%`}
                                    tick={{ fill: '#a3bacd', fontSize: 10 }} axisLine={false} tickLine={false} />
                                <Tooltip labelFormatter={value => axisTime(Number(value))} formatter={value => value == null ? 'Unavailable' : percent(Number(value))}
                                    contentStyle={{ background: '#0d1b28', border: '1px solid #284358', borderRadius: 8 }} />
                                {series.map(item => <Line key={item.key} dataKey={item.key} name={item.label}
                                    stroke={colors[candidateSeries.indexOf(item) % colors.length]} strokeWidth={2} type="linear"
                                    hide={hidden.includes(item.key)} connectNulls={false} dot={false} isAnimationActive={false} />)}
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                    <div className="dash-series">{series.map(item => (
                        <button key={item.key} type="button" aria-pressed={!hidden.includes(item.key)} title={item.detail}
                            onClick={() => setHidden(previous => previous.includes(item.key) ? previous.filter(key => key !== item.key) : [...previous, item.key])}>
                            <span style={{ backgroundColor: colors[candidateSeries.indexOf(item) % colors.length] }} />{item.label}
                        </button>
                    ))}</div>
                </>
            )}
        </section>
    );
});
