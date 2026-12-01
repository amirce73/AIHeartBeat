import React, { useState } from 'react';
import { Check, Copy, Download, Radio, Terminal } from 'lucide-react';
import type { EESpec, Lang } from '../types';
import { tFor } from '../i18n';

interface EESpecTabProps {
  lang: Lang;
  spec: EESpec | null;
}

const CSV_TEMPLATE = `timestamp_s,i_raw,q_raw,ecg_bpm_gt,resp_rpm_gt
0.000,0.5123,-0.2410,72.0,16.0
0.020,0.5189,-0.2365,72.0,16.0
0.040,0.5241,-0.2312,72.0,16.0`;

const WS_TEMPLATE = `{
  "type": "ingest_iq",
  "fs_hz": 50.0,
  "carrier_freq_hz": 60000000000.0,
  "samples": [
    {"t": 12.00, "i": 0.412, "q": -0.318},
    {"t": 12.02, "i": 0.419, "q": -0.311}
  ]
}`;

export const EESpecTab: React.FC<EESpecTabProps> = ({ lang, spec }) => {
  const t = tFor(lang);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  return (
    <div className="space-y-5">
      <div className="glass-card rounded-2xl p-6">
        <div className="flex items-start gap-3 mb-4">
          <div className="p-2.5 rounded-xl bg-cyan-500/15 border border-cyan-500/30">
            <Radio className="w-5 h-5 text-cyan-400" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white">{t.eeSpecTitle}</h2>
            <p className="text-xs text-slate-400 mt-1">{t.eeSpecDesc}</p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
          {spec?.rf_requirements.map((req) => (
            <div key={req.key} className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="text-sm font-semibold text-cyan-300">{req.label}</span>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                  {req.key}
                </span>
              </div>
              <div className="text-xs font-mono text-emerald-300 mb-1.5">{req.recommended}</div>
              <p className="text-xs text-slate-400 leading-relaxed">{req.reason}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Templates & Downloadable Samples */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="glass-card rounded-2xl p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold text-white">CSV Format Contract</h3>
            <button
              onClick={() => handleCopy('csv', CSV_TEMPLATE)}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 cursor-pointer"
            >
              {copiedId === 'csv' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedId === 'csv' ? t.copied : t.copyText}</span>
            </button>
          </div>
          <pre dir="ltr" className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-cyan-200 overflow-x-auto">
            {CSV_TEMPLATE}
          </pre>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold text-white">Live Hardware WebSocket Payload</h3>
            <button
              onClick={() => handleCopy('ws', WS_TEMPLATE)}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 cursor-pointer"
            >
              {copiedId === 'ws' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedId === 'ws' ? t.copied : t.copyText}</span>
            </button>
          </div>
          <pre dir="ltr" className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-emerald-200 overflow-x-auto">
            {WS_TEMPLATE}
          </pre>
        </div>
      </div>

      {/* Downloadable Reference Files + CLI Validator */}
      <div className="glass-card rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Terminal className="w-4 h-4 text-amber-400" />
            <span>EE Validation CLI & Reference Sample Files</span>
          </h3>
          <code dir="ltr" className="block mt-2 text-xs font-mono text-amber-300 bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800">
            python scripts/validate_ee_data.py recording.csv --fs 50 --fc 60e9
          </code>
        </div>
        <div className="flex flex-wrap gap-2">
          {spec?.sample_files.map((sf) => (
            <a
              key={sf.name}
              href={`/api/samples/${encodeURIComponent(sf.name)}`}
              download={sf.name}
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/30 text-xs font-mono text-cyan-200 transition"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{sf.name}</span>
            </a>
          ))}
        </div>
      </div>
    </div>
  );
};

