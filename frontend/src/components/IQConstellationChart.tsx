import React, { useEffect, useRef } from 'react';

interface IQConstellationProps {
  iRaw: number[];
  qRaw: number[];
  iCal: number[];
  qCal: number[];
  circleFit: { cx: number; cy: number; radius: number };
}

export const IQConstellationChart: React.FC<IQConstellationProps> = ({
  iRaw,
  qRaw,
  iCal,
  qCal,
  circleFit,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(rect.width, 260);
    const h = 210;
    canvas.width = w * dpr;
    canvas.height = h * dpr;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const cxPix = w / 2;
    const cyPix = h / 2;
    const scale = Math.min(w, h) * 0.28;

    // Axes & unit circle guide
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, cyPix);
    ctx.lineTo(w, cyPix);
    ctx.moveTo(cxPix, 0);
    ctx.lineTo(cxPix, h);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(16, 185, 129, 0.25)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(cxPix, cyPix, scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Determine normalization scale so raw & calibrated both fit cleanly
    const allVals = [...iRaw, ...qRaw, ...iCal, ...qCal];
    const maxAbs = Math.max(1.5, ...allVals.map((v) => Math.abs(v)));
    const mapX = (val: number) => cxPix + (val / maxAbs) * (Math.min(w, h) * 0.42);
    const mapY = (val: number) => cyPix - (val / maxAbs) * (Math.min(w, h) * 0.42);

    // Raw DC-offset I/Q arc (amber)
    ctx.fillStyle = 'rgba(245, 158, 11, 0.55)';
    for (let idx = 0; idx < iRaw.length; idx++) {
      ctx.beginPath();
      ctx.arc(mapX(iRaw[idx]), mapY(qRaw[idx]), 2.0, 0, Math.PI * 2);
      ctx.fill();
    }

    // Calibrated zero-centered unit-circle I/Q arc (emerald/cyan)
    ctx.fillStyle = 'rgba(16, 185, 129, 0.92)';
    for (let idx = 0; idx < iCal.length; idx++) {
      ctx.beginPath();
      ctx.arc(cxPix + iCal[idx] * scale, cyPix - qCal[idx] * scale, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Legend
    ctx.font = '10px "Fira Code", monospace';
    ctx.fillStyle = '#F59E0B';
    ctx.fillText(`● Raw I/Q (DC: ${circleFit.cx.toFixed(2)}, ${circleFit.cy.toFixed(2)})`, 10, 16);
    ctx.fillStyle = '#10B981';
    ctx.fillText(`● Calibrated Arc (r=${circleFit.radius.toFixed(2)})`, 10, 31);
  }, [iRaw, qRaw, iCal, qCal, circleFit]);

  return <canvas ref={canvasRef} className="w-full block rounded-lg" style={{ height: 210 }} />;
};

