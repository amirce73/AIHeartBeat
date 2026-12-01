import React, { useState } from 'react';
import { AlertCircle, CheckCircle2, FileUp, Sparkles } from 'lucide-react';
import type { Lang, RadarAnalysis } from '../types';
import { tFor } from '../i18n';
import { WaveformChart } from './WaveformChart';
import { IQConstellationChart } from './IQConstellationChart';
import { SpectrumChart } from './SpectrumChart';

interface FileAnalysisTabProps {
  lang: Lang;
  sampleFiles: Array<{ name: string; size_bytes: number }>;
}

export const FileAnalysisTab: React.FC<FileAnalysisTabProps> = ({ lang, sampleFiles }) => {
  const t = tFor(lang);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RadarAnalysis | null>(null);
  const [fsOverride, setFsOverride] = useState<string>('');
  const [fcOverride, setFcOverride] = useState<string>('');

  const handleUploadFile = async (file: File) => {
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append('file', file);
      if (fsOverride.trim()) form.append('fs_hz', fsOverride.trim());
      if (fcOverride.trim()) form.append('carrier_freq_hz', String(Number(fcOverride) * 1e9));

      const res = await fetch('/api/analyze/upload', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || 'Upload failed');
      }
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unknown error');
    } finally {
      setLoading(false);
    }
  };

  const handleTestSample = async (filename: string) => {
    setLoading(true);
    setError(null);
    try {
      const sampleRes = await fetch(`/api/samples/${encodeURIComponent(filename)}`);
      if (!sampleRes.ok) throw new Error('Failed to fetch sample file');
      const blob = await sampleRes.blob();
      const file = new File([blob], filename);
      await handleUploadFile(file);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to test sample');
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Upload Dropzone Card */}
      <div className="glass-card rounded-2xl p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-5">
          <div>
            <h2 className="text-lg font-bold text-white">{t.uploadTitle}</h2>
            <p className="text-xs text-slate-400 mt-1">{t.uploadDesc}</p>
          </div>
          <div className="flex items-center gap-3">
            <input
              type="number"
              placeholder="fs (Hz) auto"
              value={fsOverride}
              onChange={(e) => setFsOverride(e.target.value)}
              className="w-28 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-200 placeholder:text-slate-500"
            />
            <input
              type="number"
              placeholder="fc (GHz) auto"
              value={fcOverride}
              onChange={(e) => setFcOverride(e.target.value)}
              className="w-28 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs font-mono text-slate-200 placeholder:text-slate-500"
            />
          </div>
        </div>

        <label className="flex flex-col items-center justify-center border-2 border-dashed border-cyan-500/35 hover:border-cyan-400/70 bg-slate-950/50 rounded-2xl p-8 cursor-pointer transition">
          <FileUp className="w-10 h-10 text-cyan-400 mb-3" />
          <span className="text-sm font-semibold text-slate-100">{t.chooseFile}</span>
          <span className="text-xs text-slate-400 font-mono mt-1">.csv | .npz | .npy | .json (max 25 MB)</span>
          <input
            type="file"
            accept=".csv,.npz,.npy,.json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleUploadFile(f);
            }}
          />
        </label>

        {sampleFiles.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-400">{t.sampleQuickTest}</span>
            {sampleFiles.map((sf) => (
              <button
                key={sf.name}
                onClick={() => handleTestSample(sf.name)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 border border-cyan-500/30 text-xs font-mono text-cyan-300 transition cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>{sf.name}</span>
              </button>
            ))}
          </div>
        )}

        {loading && <div className="mt-4 text-xs text-cyan-300 animate-pulse">{t.analyzing}</div>}
        {error && (
          <div className="mt-4 p-3 rounded-xl bg-rose-500/15 border border-rose-500/40 text-xs text-rose-200 flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-4">
          {/* Contract Validation & Summary */}
          <div className="glass-card rounded-2xl p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                <span className="font-bold text-sm text-white">
                  {result.contract_validation?.filename} — EE Contract Validated
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-[11px] font-mono text-slate-300">
                  {result.meta.num_samples} samples @ {result.meta.fs_hz} Hz ({(result.meta.carrier_freq_hz / 1e9).toFixed(0)} GHz)
                </span>
              </div>
              <span className="px-3 py-1 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-xs font-semibold text-indigo-300">
                {result.predictions.state}
              </span>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="text-[11px] text-slate-400">AI Heart Rate</div>
                <div className="text-2xl font-bold font-mono text-rose-400">{result.predictions.hr_bpm} BPM</div>
              </div>
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="text-[11px] text-slate-400">AI Respiration</div>
                <div className="text-2xl font-bold font-mono text-cyan-400">{result.predictions.rr_rpm} BrPM</div>
              </div>
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="text-[11px] text-slate-400">FFT Baseline</div>
                <div className="text-sm font-mono text-slate-200 mt-1">
                  HR: {result.dsp_baseline.hr_bpm_fft} | RR: {result.dsp_baseline.rr_rpm_fft}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="text-[11px] text-slate-400">Ground Truth</div>
                <div className="text-sm font-mono text-emerald-300 mt-1">
                  {result.ground_truth
                    ? `HR: ${result.ground_truth.hr_bpm ?? '--'} | RR: ${result.ground_truth.rr_rpm ?? '--'}`
                    : 'Not provided'}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="text-[11px] text-slate-400">AI SQI Score</div>
                <div className="text-2xl font-bold font-mono text-emerald-400">{result.predictions.sqi}%</div>
              </div>
            </div>

            {result.contract_validation && result.contract_validation.warnings.length > 0 && (
              <div className="mt-3 p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200 space-y-1">
                {result.contract_validation.warnings.map((w, idx) => (
                  <div key={idx}>• {w}</div>
                ))}
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="glass-card rounded-2xl p-4">
              <h3 className="text-xs font-semibold text-rose-300 mb-2">{t.heartWaveTitle}</h3>
              <WaveformChart
                times={result.waveforms.t_s}
                values={result.waveforms.heart_wave}
                color="#F43F5E"
                glowColor="rgba(244, 63, 94, 0.25)"
                unit="mm"
              />
            </div>
            <div className="glass-card rounded-2xl p-4">
              <h3 className="text-xs font-semibold text-cyan-300 mb-2">{t.respWaveTitle}</h3>
              <WaveformChart
                times={result.waveforms.t_s}
                values={result.waveforms.resp_wave}
                color="#06B6D4"
                glowColor="rgba(6, 182, 212, 0.25)"
                unit="mm"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="glass-card rounded-2xl p-4">
              <h3 className="text-xs font-semibold text-emerald-300 mb-2">{t.iqTitle}</h3>
              <IQConstellationChart
                iRaw={result.iq_constellation.i_raw}
                qRaw={result.iq_constellation.q_raw}
                iCal={result.iq_constellation.i_cal}
                qCal={result.iq_constellation.q_cal}
                circleFit={result.dsp_baseline.circle_fit}
              />
            </div>
            <div className="glass-card rounded-2xl p-4">
              <h3 className="text-xs font-semibold text-amber-300 mb-2">{t.specTitle}</h3>
              <div className="w-full h-[210px] rounded-lg bg-slate-950 overflow-hidden border border-slate-800">
                {result.opencv_vision.spectrogram_b64 && (
                  <img
                    src={result.opencv_vision.spectrogram_b64}
                    alt="Uploaded File OpenCV Spectrogram"
                    className="w-full h-full object-fill"
                  />
                )}
              </div>
            </div>
            <div className="glass-card rounded-2xl p-4">
              <h3 className="text-xs font-semibold text-sky-300 mb-2">{t.fftTitle}</h3>
              <SpectrumChart
                freqsHz={result.spectrum.freqs_hz}
                respMag={result.spectrum.resp_mag}
                heartMag={result.spectrum.heart_mag}
                hrBpmAi={result.predictions.hr_bpm}
                rrRpmAi={result.predictions.rr_rpm}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

