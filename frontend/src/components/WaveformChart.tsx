import React, { useEffect, useRef } from 'react';

interface WaveformChartProps {
  times: number[];
  values: number[];
  color: string;
  glowColor: string;
  unit: string;
  height?: number;
}

export const WaveformChart: React.FC<WaveformChartProps> = ({
  times,
  values,
  color,
  glowColor,
  unit,
  height = 150,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(rect.width, 300);
    const h = height;
    canvas.width = w * dpr;
    canvas.height = h * dpr;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle oscilloscope grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    const rows = 4;
    const cols = 8;
    for (let r = 1; r < rows; r++) {
      const y = (h / rows) * r;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    for (let c = 1; c < cols; c++) {
      const x = (w / cols) * c;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    if (values.length < 2) return;

    let minV = Math.min(...values);
    let maxV = Math.max(...values);
    const pad = Math.max((maxV - minV) * 0.16, 0.05);
    minV -= pad;
    maxV += pad;
    const span = maxV - minV || 1;

    // Zero line
    if (minV < 0 && maxV > 0) {
      const zeroY = h - ((0 - minV) / span) * h;
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, zeroY);
      ctx.lineTo(w, zeroY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Area gradient fill under trace
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, glowColor);
    grad.addColorStop(1, 'rgba(5, 8, 17, 0.0)');

    ctx.beginPath();
    values.forEach((val, idx) => {
      const x = (idx / (values.length - 1)) * w;
      const y = h - ((val - minV) / span) * h;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Glowing primary signal trace
    ctx.save();
    ctx.beginPath();
    values.forEach((val, idx) => {
      const x = (idx / (values.length - 1)) * w;
      const y = h - ((val - minV) / span) * h;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.1;
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.restore();

    // Axis scale labels
    ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
    ctx.font = '10px "Fira Code", monospace';
    ctx.fillText(`+${(maxV - pad).toFixed(2)} ${unit}`, 8, 13);
    ctx.fillText(`${(minV + pad).toFixed(2)} ${unit}`, 8, h - 6);
    if (times.length > 1) {
      const dur = times[times.length - 1] - times[0];
      ctx.fillText(`${dur.toFixed(1)}s window`, w - 76, h - 6);
    }
  }, [times, values, color, glowColor, unit, height]);

  return <canvas ref={canvasRef} className="w-full block rounded-lg" style={{ height }} />;
};

