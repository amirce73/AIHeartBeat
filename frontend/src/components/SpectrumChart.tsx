import React, { useEffect, useRef } from 'react';

interface SpectrumChartProps {
  freqsHz: number[];
  respMag: number[];
  heartMag: number[];
  hrBpmAi: number;
  rrRpmAi: number;
}

export const SpectrumChart: React.FC<SpectrumChartProps> = ({
  freqsHz,
  respMag,
  heartMag,
  hrBpmAi,
  rrRpmAi,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(rect.width, 280);
    const h = 210;
    canvas.width = w * dpr;
    canvas.height = h * dpr;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padL = 12;
    const padR = 12;
    const padT = 22;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxF = 3.2;

    const fx = (f: number) => padL + (Math.min(f, maxF) / maxF) * plotW;
    const fy = (m: number) => padT + (1 - Math.min(Math.max(m, 0), 1.05)) * plotH;

    // Band highlight zones
    ctx.fillStyle = 'rgba(6, 182, 212, 0.08)';
    ctx.fillRect(fx(0.08), padT, fx(0.6) - fx(0.08), plotH);
    ctx.fillStyle = 'rgba(244, 63, 94, 0.08)';
    ctx.fillRect(fx(0.75), padT, fx(3.0) - fx(0.75), plotH);

    // Baseline grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    for (let f = 0; f <= 3.0; f += 0.5) {
      const x = fx(f);
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
      ctx.font = '10px "Fira Code", monospace';
      ctx.fillText(`${f.toFixed(1)}Hz`, x - 12, h - 7);
    }

    if (freqsHz.length > 2) {
      // Resp spectrum (cyan)
      ctx.beginPath();
      freqsHz.forEach((f, i) => {
        const x = fx(f);
        const y = fy(respMag[i] ?? 0);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = '#06B6D4';
      ctx.lineWidth = 1.9;
      ctx.stroke();

      // Heart spectrum (rose)
      ctx.beginPath();
      freqsHz.forEach((f, i) => {
        const x = fx(f);
        const y = fy(heartMag[i] ?? 0);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = '#F43F5E';
      ctx.lineWidth = 1.9;
      ctx.stroke();
    }

    // AI Predicted frequency markers
    const fRr = rrRpmAi / 60.0;
    const fHr = hrBpmAi / 60.0;

    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = '#22D3EE';
    ctx.beginPath();
    ctx.moveTo(fx(fRr), padT);
    ctx.lineTo(fx(fRr), padT + plotH);
    ctx.stroke();

    ctx.strokeStyle = '#FB7185';
    ctx.beginPath();
    ctx.moveTo(fx(fHr), padT);
    ctx.lineTo(fx(fHr), padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '10px "Fira Code", monospace';
    ctx.fillStyle = '#22D3EE';
    ctx.fillText(`Resp AI: ${fRr.toFixed(2)}Hz`, padL + 4, 14);
    ctx.fillStyle = '#FB7185';
    ctx.fillText(`Heart AI: ${fHr.toFixed(2)}Hz`, fx(0.85), 14);
  }, [freqsHz, respMag, heartMag, hrBpmAi, rrRpmAi]);

  return <canvas ref={canvasRef} className="w-full block rounded-lg" style={{ height: 210 }} />;
};

