import React from 'react';
import { BrainCircuit, Eye, Layers, TrendingDown } from 'lucide-react';
import type { Lang, TrainingMetrics } from '../types';

interface AiLabTabProps {
  lang: Lang;
  metrics: TrainingMetrics | null;
}

export const AiLabTab: React.FC<AiLabTabProps> = ({ lang, metrics }) => {
  const best = metrics?.best_metrics;
  const fft = metrics?.fft_baseline_val;
  const hist = metrics?.history ?? [];

  return (
    <div className="space-y-5">
      {/* Architecture Cards */}
      <div className="glass-card rounded-2xl p-6">
        <h2 className="text-lg font-bold text-white flex items-center gap-2 mb-4">
          <BrainCircuit className="w-5 h-5 text-cyan-400" />
          <span>
            {lang === 'fa'
              ? 'معماری ترکیبی VitalNet-Fusion (پردازش سیگنال + بینایی OpenCV + یادگیری عمیق)'
              : 'VitalNet-Fusion Multimodal Architecture (DSP + OpenCV + Deep Learning)'}
          </span>
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="p-4 rounded-xl bg-slate-900/80 border border-cyan-500/20">
            <div className="flex items-center gap-2 text-cyan-300 font-semibold text-sm mb-2">
              <Layers className="w-4 h-4" />
              <span>Branch A — 1D ResNet + BiGRU</span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              {lang === 'fa'
                ? 'پردازش ۴ کانال سری زمانی استخراج‌شده از DACM (جابه‌جایی کل، باند تنفس، باند قلب، سرعت فاز) با بلوک‌های Dilated Residual و Temporal Attention.'
                : 'Encodes 4 DACM-extracted temporal channels (displacement, resp band, cardiac band, phase velocity) via dilated 1D ResBlocks, BiGRU & Temporal Attention.'}
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-900/80 border border-amber-500/20">
            <div className="flex items-center gap-2 text-amber-300 font-semibold text-sm mb-2">
              <Eye className="w-4 h-4" />
              <span>Branch B — OpenCV 2D CNN</span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              {lang === 'fa'
                ? 'تولید تصویر طیف‌نگار STFT و بهسازی با OpenCV (فیلتر Bilateral، تقویت کنتراست CLAHE و بستن مرفولوژیک برای پیوستگی خط فرکانس قلب) و استخراج ویژگی ۲بعدی.'
                : 'Builds multi-band STFT images enhanced via OpenCV Bilateral denoising, CLAHE contrast equalization & morphological ridge closing into a 2D ConvNet.'}
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-900/80 border border-emerald-500/20">
            <div className="flex items-center gap-2 text-emerald-300 font-semibold text-sm mb-2">
              <TrendingDown className="w-4 h-4" />
              <span>Multi-Task Fusion Heads</span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              {lang === 'fa'
                ? 'ادغام ویژگی‌های زمانی، تصویری و لنگرهای فیزیکی FFT برای تخمین همزمان ضربان قلب (BPM)، نرخ تنفس (BrPM)، شاخص SQI و طبقه‌بندی وضعیت.'
                : 'Fuses temporal, spectrogram & physics aux embeddings to jointly predict HR (BPM), RR (BrPM), SQI (0-100%) and 4-class physiological/motion states.'}
            </p>
          </div>
        </div>
      </div>

      {/* Benchmark Comparison vs Classical FFT */}
      {metrics?.trained && best ? (
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="glass-card rounded-2xl p-5">
            <div className="text-xs text-slate-400">VitalNet-Fusion HR MAE</div>
            <div className="text-3xl font-bold font-mono text-rose-400 mt-1">
              {best.val_hr_mae_bpm.toFixed(2)} <span className="text-sm">BPM</span>
            </div>
            <div className="text-xs text-slate-400 mt-2 font-mono">
              Classical FFT: {fft?.hr_mae_bpm.toFixed(2)} BPM
            </div>
          </div>

          <div className="glass-card rounded-2xl p-5">
            <div className="text-xs text-slate-400">VitalNet-Fusion RR MAE</div>
            <div className="text-3xl font-bold font-mono text-cyan-400 mt-1">
              {best.val_rr_mae_rpm.toFixed(2)} <span className="text-sm">BrPM</span>
            </div>
            <div className="text-xs text-slate-400 mt-2 font-mono">
              Classical FFT: {fft?.rr_mae_rpm.toFixed(2)} BrPM
            </div>
          </div>

          <div className="glass-card rounded-2xl p-5">
            <div className="text-xs text-slate-400">State Classification Acc</div>
            <div className="text-3xl font-bold font-mono text-emerald-400 mt-1">
              {(best.val_state_acc * 100).toFixed(1)}%
            </div>
            <div className="text-xs text-slate-400 mt-2 font-mono">
              Val Windows: {metrics.val_samples}
            </div>
          </div>

          <div className="glass-card rounded-2xl p-5">
            <div className="text-xs text-slate-400">Model Footprint</div>
            <div className="text-3xl font-bold font-mono text-indigo-300 mt-1">
              {((metrics.param_count ?? 0) / 1000).toFixed(0)}K <span className="text-sm">params</span>
            </div>
            <div className="text-xs text-slate-400 mt-2 font-mono">
              Train Time: {metrics.training_time_sec}s ({metrics.device})
            </div>
          </div>
        </div>
      ) : (
        <div className="glass-card rounded-2xl p-5 text-sm text-amber-300">
          Training metrics not loaded yet.
        </div>
      )}

      {/* Epoch History Table */}
      {hist.length > 0 && (
        <div className="glass-card rounded-2xl p-5">
          <h3 className="text-sm font-bold text-white mb-3">
            {lang === 'fa' ? 'روند آموزش و اعتبارسنجی مدل (Training Log)' : 'Training & Validation Epoch History'}
          </h3>
          <div className="overflow-x-auto max-h-72 overflow-y-auto">
            <table className="w-full text-xs font-mono text-left">
              <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0B1120]">
                <tr>
                  <th className="py-2 px-3">Epoch</th>
                  <th className="py-2 px-3">Train Loss</th>
                  <th className="py-2 px-3">Val Loss</th>
                  <th className="py-2 px-3">Val HR MAE (BPM)</th>
                  <th className="py-2 px-3">Val RR MAE (BrPM)</th>
                  <th className="py-2 px-3">State Acc</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {hist.map((r) => (
                  <tr key={r.epoch} className="hover:bg-slate-800/30">
                    <td className="py-2 px-3 text-slate-300">{r.epoch}</td>
                    <td className="py-2 px-3 text-slate-300">{r.train_loss.toFixed(3)}</td>
                    <td className="py-2 px-3 text-slate-300">{r.val_loss.toFixed(3)}</td>
                    <td className="py-2 px-3 text-rose-300">{r.val_hr_mae_bpm.toFixed(2)}</td>
                    <td className="py-2 px-3 text-cyan-300">{r.val_rr_mae_rpm.toFixed(2)}</td>
                    <td className="py-2 px-3 text-emerald-300">{(r.val_state_acc * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

