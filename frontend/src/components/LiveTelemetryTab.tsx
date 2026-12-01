import React from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Heart,
  Pause,
  Play,
  Radio,
  ShieldCheck,
  Waves,
  Wind,
} from 'lucide-react';
import type { Lang, RadarAnalysis } from '../types';
import { tFor } from '../i18n';
import { WaveformChart } from './WaveformChart';
import { IQConstellationChart } from './IQConstellationChart';
import { SpectrumChart } from './SpectrumChart';

interface LiveTelemetryTabProps {
  lang: Lang;
  data: RadarAnalysis | null;
  wsConnected: boolean;
  paused: boolean;
  onTogglePause: () => void;
  simConfig: {
    scenario: string;
    hr_bpm: number;
    rr_rpm: number;
    snr_db: number;
    carrier_freq_hz: number;
  };
  onUpdateSim: (patch: Partial<LiveTelemetryTabProps['simConfig']> & { apply_preset?: boolean }) => void;
}

const STATE_BADGE_MAP: Record<string, { bg: string; text: string; border: string }> = {
  Normal: {
    bg: 'bg-emerald-500/15',
    text: 'text-emerald-300',
    border: 'border-emerald-500/40',
  },
  'Apnea / Shallow': {
    bg: 'bg-amber-500/15',
    text: 'text-amber-300',
    border: 'border-amber-500/40',
  },
  'Elevated / Tachycardia': {
    bg: 'bg-rose-500/15',
    text: 'text-rose-300',
    border: 'border-rose-500/40',
  },
  'Motion Artifact': {
    bg: 'bg-purple-500/15',
    text: 'text-purple-300',
    border: 'border-purple-500/40',
  },
};

export const LiveTelemetryTab: React.FC<LiveTelemetryTabProps> = ({
  lang,
  data,
  wsConnected,
  paused,
  onTogglePause,
  simConfig,
  onUpdateSim,
}) => {
  const t = tFor(lang);
  const pred = data?.predictions;
  const dsp = data?.dsp_baseline;
  const stateStyle = STATE_BADGE_MAP[pred?.state || 'Normal'] || STATE_BADGE_MAP.Normal;
  const sqiVal = pred?.sqi ?? 0;

  return (
    <div className="space-y-5">
      {/* Control & Status Strip */}
      <div className="glass-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/90 border border-slate-700/70 text-xs">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                wsConnected ? 'bg-emerald-400 animate-pulse shadow-[0_0_8px_#34d399]' : 'bg-amber-400 animate-ping'
              }`}
            />
            <span className="font-medium text-slate-200">
              {wsConnected ? t.wsConnected : t.wsDisconnected}
            </span>
          </div>

          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-xs text-cyan-300">
            <Cpu className="w-3.5 h-3.5" />
            <span>{pred?.model_active ? t.modelActive : t.modelFallback}</span>
          </div>

          <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/70 border border-slate-800 text-xs font-mono text-slate-300">
            <Radio className="w-3.5 h-3.5 text-cyan-400" />
            <span>{((data?.meta.carrier_freq_hz ?? simConfig.carrier_freq_hz) / 1e9).toFixed(0)} GHz</span>
            <span className="text-slate-600">|</span>
            <span>fs: {data?.meta.fs_hz ?? 50} Hz</span>
          </div>
        </div>

        <button
          onClick={onTogglePause}
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800/90 hover:bg-slate-700/90 border border-slate-700 text-xs font-semibold text-slate-100 transition cursor-pointer"
        >
          {paused ? <Play className="w-3.5 h-3.5 text-emerald-400" /> : <Pause className="w-3.5 h-3.5 text-amber-400" />}
          <span>{paused ? t.resume : t.pause}</span>
        </button>
      </div>

      {/* 4 Primary Vital Telemetry KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {/* Heart Rate */}
        <div className="glass-card rounded-2xl p-5 relative overflow-hidden">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-medium text-slate-400">{t.heartRate}</span>
            <div className="p-2 rounded-xl bg-rose-500/15 border border-rose-500/30">
              <Heart className="w-4 h-4 text-rose-400 animate-heartbeat" />
            </div>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-4xl font-bold font-mono tabular-nums text-white">
              {pred ? pred.hr_bpm.toFixed(1) : '--'}
            </span>
            <span className="text-sm font-mono text-rose-400 font-semibold">BPM</span>
          </div>
          <div className="mt-3 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-400">
            <span>{t.fftBaseline}:</span>
            <span className="font-mono text-slate-200">{dsp ? `${dsp.hr_bpm_fft.toFixed(1)} BPM` : '--'}</span>
          </div>
        </div>

        {/* Respiration Rate */}
        <div className="glass-card rounded-2xl p-5 relative overflow-hidden">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-medium text-slate-400">{t.respRate}</span>
            <div className="p-2 rounded-xl bg-cyan-500/15 border border-cyan-500/30">
              <Wind className="w-4 h-4 text-cyan-400" />
            </div>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-4xl font-bold font-mono tabular-nums text-white">
              {pred ? pred.rr_rpm.toFixed(1) : '--'}
            </span>
            <span className="text-sm font-mono text-cyan-400 font-semibold">BrPM</span>
          </div>
          <div className="mt-3 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-400">
            <span>{t.fftBaseline}:</span>
            <span className="font-mono text-slate-200">{dsp ? `${dsp.rr_rpm_fft.toFixed(1)} BrPM` : '--'}</span>
          </div>
        </div>

        {/* Signal Quality Index */}
        <div className="glass-card rounded-2xl p-5">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-medium text-slate-400">{t.sqi}</span>
            <div className="p-2 rounded-xl bg-emerald-500/15 border border-emerald-500/30">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
            </div>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-4xl font-bold font-mono tabular-nums text-white">
              {pred ? pred.sqi.toFixed(0) : '--'}
            </span>
            <span className="text-sm font-mono text-emerald-400 font-semibold">%</span>
          </div>
          <div className="mt-3 w-full h-2 rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full transition-all duration-300"
              style={{
                width: `${Math.min(100, Math.max(0, sqiVal))}%`,
                background: sqiVal > 65 ? '#10B981' : sqiVal > 40 ? '#F59E0B' : '#F43F5E',
              }}
            />
          </div>
          <div className="mt-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>Heart RMS: {dsp ? `${dsp.heart_rms_mm.toFixed(2)}mm` : '--'}</span>
            <span>Resp RMS: {dsp ? `${dsp.resp_rms_mm.toFixed(2)}mm` : '--'}</span>
          </div>
        </div>

        {/* AI Diagnostic State */}
        <div className="glass-card rounded-2xl p-5">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-medium text-slate-400">{t.aiState}</span>
            <div className="p-2 rounded-xl bg-indigo-500/15 border border-indigo-500/30">
              <Activity className="w-4 h-4 text-indigo-400" />
            </div>
          </div>
          <div className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-xl border text-sm font-bold ${stateStyle.bg} ${stateStyle.text} ${stateStyle.border}`}>
            {pred?.state === 'Motion Artifact' || pred?.state === 'Apnea / Shallow' ? (
              <AlertTriangle className="w-4 h-4" />
            ) : (
              <Waves className="w-4 h-4" />
            )}
            <span>{pred?.state ?? 'Calibrating...'}</span>
          </div>
          <div className="mt-3 space-y-1">
            {pred &&
              Object.entries(pred.state_probabilities).slice(0, 3).map(([label, prob]) => (
                <div key={label} className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-400 truncate max-w-[140px]">{label}</span>
                  <span className="font-mono text-slate-300">{(prob * 100).toFixed(0)}%</span>
                </div>
              ))}
          </div>
        </div>
      </div>

      {/* Dual Oscilloscope Waveforms */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-rose-300 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-rose-400" />
              {t.heartWaveTitle}
            </h3>
            <span className="text-[11px] font-mono text-slate-400">DACM + Zero-Phase BPF</span>
          </div>
          <WaveformChart
            times={data?.waveforms.t_s ?? []}
            values={data?.waveforms.heart_wave ?? []}
            color="#F43F5E"
            glowColor="rgba(244, 63, 94, 0.24)"
            unit="mm"
            height={155}
          />
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-cyan-300 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-cyan-400" />
              {t.respWaveTitle}
            </h3>
            <span className="text-[11px] font-mono text-slate-400">Chest Micro-Motion</span>
          </div>
          <WaveformChart
            times={data?.waveforms.t_s ?? []}
            values={data?.waveforms.resp_wave ?? []}
            color="#06B6D4"
            glowColor="rgba(6, 182, 212, 0.24)"
            unit="mm"
            height={155}
          />
        </div>
      </div>

      {/* 3-Column RF & OpenCV Diagnostics */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-emerald-300">{t.iqTitle}</h3>
          </div>
          <IQConstellationChart
            iRaw={data?.iq_constellation.i_raw ?? []}
            qRaw={data?.iq_constellation.q_raw ?? []}
            iCal={data?.iq_constellation.i_cal ?? []}
            qCal={data?.iq_constellation.q_cal ?? []}
            circleFit={dsp?.circle_fit ?? { cx: 0, cy: 0, radius: 1 }}
          />
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-amber-300">{t.specTitle}</h3>
            <span className="text-[11px] font-mono text-slate-400">
              Ridges: {data?.opencv_vision.ridge_count ?? 0}
            </span>
          </div>
          <div className="w-full h-[210px] rounded-lg bg-slate-950/80 border border-slate-800/80 overflow-hidden flex items-center justify-center">
            {data?.opencv_vision.spectrogram_b64 ? (
              <img
                src={data.opencv_vision.spectrogram_b64}
                alt="OpenCV Spectrogram"
                className="w-full h-full object-fill"
              />
            ) : (
              <span className="text-xs text-slate-500">Generating OpenCV STFT...</span>
            )}
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-sky-300">{t.fftTitle}</h3>
          </div>
          <SpectrumChart
            freqsHz={data?.spectrum.freqs_hz ?? []}
            respMag={data?.spectrum.resp_mag ?? []}
            heartMag={data?.spectrum.heart_mag ?? []}
            hrBpmAi={pred?.hr_bpm ?? 72}
            rrRpmAi={pred?.rr_rpm ?? 16}
          />
        </div>
      </div>

      {/* Interactive Physics Simulator Controls */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <h3 className="text-sm font-bold text-slate-100">{t.simControls}</h3>
          <div className="flex flex-wrap gap-2">
            {(Object.keys(t.scenarios) as Array<keyof typeof t.scenarios>).map((sc) => (
              <button
                key={sc}
                onClick={() => onUpdateSim({ scenario: sc, apply_preset: true })}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition cursor-pointer ${
                  simConfig.scenario === sc
                    ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200'
                    : 'bg-slate-900/80 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                {t.scenarios[sc]}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5 pt-2">
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="text-slate-400">{t.targetHr}</span>
              <span className="font-mono text-rose-300 font-semibold">{simConfig.hr_bpm} BPM</span>
            </div>
            <input
              type="range"
              min={45}
              max={155}
              step={1}
              value={simConfig.hr_bpm}
              onChange={(e) => onUpdateSim({ hr_bpm: Number(e.target.value), apply_preset: false })}
              className="w-full accent-rose-500 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="text-slate-400">{t.targetRr}</span>
              <span className="font-mono text-cyan-300 font-semibold">{simConfig.rr_rpm} BrPM</span>
            </div>
            <input
              type="range"
              min={6}
              max={32}
              step={0.5}
              value={simConfig.rr_rpm}
              onChange={(e) => onUpdateSim({ rr_rpm: Number(e.target.value), apply_preset: false })}
              className="w-full accent-cyan-500 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="text-slate-400">{t.snrDb}</span>
              <span className="font-mono text-emerald-300 font-semibold">{simConfig.snr_db} dB</span>
            </div>
            <input
              type="range"
              min={2}
              max={26}
              step={1}
              value={simConfig.snr_db}
              onChange={(e) => onUpdateSim({ snr_db: Number(e.target.value), apply_preset: false })}
              className="w-full accent-emerald-500 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="text-slate-400">{t.carrierFreq}</span>
              <span className="font-mono text-amber-300 font-semibold">
                {(simConfig.carrier_freq_hz / 1e9).toFixed(0)} GHz
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {[24e9, 60e9, 77e9].map((fc) => (
                <button
                  key={fc}
                  onClick={() => onUpdateSim({ carrier_freq_hz: fc, apply_preset: false })}
                  className={`py-1.5 rounded-lg text-xs font-mono border transition cursor-pointer ${
                    simConfig.carrier_freq_hz === fc
                      ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {fc / 1e9} GHz
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

