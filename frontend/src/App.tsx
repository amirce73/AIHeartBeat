import React, { useEffect, useRef, useState } from 'react';
import { Activity, Cpu, FileSpreadsheet, Globe, Radio, Radar } from 'lucide-react';
import type { EESpec, Lang, RadarAnalysis, TabKey, TrainingMetrics } from './types';
import { tFor } from './i18n';
import { LiveTelemetryTab } from './components/LiveTelemetryTab';
import { FileAnalysisTab } from './components/FileAnalysisTab';
import { AiLabTab } from './components/AiLabTab';
import { EESpecTab } from './components/EESpecTab';

export function App() {
  const [lang, setLang] = useState<Lang>('fa');
  const [tab, setTab] = useState<TabKey>('live');
  const [wsConnected, setWsConnected] = useState(false);
  const [paused, setPaused] = useState(false);
  const [liveData, setLiveData] = useState<RadarAnalysis | null>(null);
  const [metrics, setMetrics] = useState<TrainingMetrics | null>(null);
  const [eeSpec, setEeSpec] = useState<EESpec | null>(null);

  const [simConfig, setSimConfig] = useState({
    scenario: 'normal',
    hr_bpm: 72,
    rr_rpm: 16,
    snr_db: 18,
    carrier_freq_hz: 60e9,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const t = tFor(lang);

  // Sync document RTL/LTR direction with language toggle
  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'fa' ? 'rtl' : 'ltr';
  }, [lang]);

  // Fetch AI metrics & EE Spec
  useEffect(() => {
    fetch('/api/model/metrics')
      .then((r) => r.json())
      .then(setMetrics)
      .catch(() => null);

    fetch('/api/ee-spec')
      .then((r) => r.json())
      .then(setEeSpec)
      .catch(() => null);
  }, []);

  // Live WebSocket connection with automatic reconnect
  useEffect(() => {
    let closedByUser = false;
    let reconnectTimer: number | undefined;

    const connect = () => {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${window.location.host}/ws/live-radar`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => setWsConnected(true);
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'telemetry') {
            setLiveData(msg);
            if (msg.config) {
              setSimConfig((prev) => ({
                ...prev,
                scenario: msg.config.scenario ?? prev.scenario,
                hr_bpm: msg.config.target_hr_bpm ?? prev.hr_bpm,
                rr_rpm: msg.config.target_rr_rpm ?? prev.rr_rpm,
                snr_db: msg.config.snr_db ?? prev.snr_db,
                carrier_freq_hz: msg.config.carrier_freq_hz ?? prev.carrier_freq_hz,
              }));
            }
          }
        } catch {
          // ignore malformed frames
        }
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (!closedByUser) {
          reconnectTimer = window.setTimeout(connect, 1500);
        }
      };
      ws.onerror = () => ws.close();
    };

    connect();
    return () => {
      closedByUser = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, []);

  const sendWs = (payload: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
    }
  };

  const handleTogglePause = () => {
    const next = !paused;
    setPaused(next);
    sendWs({ type: 'configure', paused: next });
  };

  const handleUpdateSim = (patch: Partial<typeof simConfig> & { apply_preset?: boolean }) => {
    setSimConfig((prev) => ({ ...prev, ...patch }));
    sendWs({ type: 'configure', ...patch });
  };

  const navItems: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
    { key: 'live', label: t.tabs.live, icon: <Activity className="w-4 h-4" /> },
    { key: 'upload', label: t.tabs.upload, icon: <FileSpreadsheet className="w-4 h-4" /> },
    { key: 'ailab', label: t.tabs.ailab, icon: <Cpu className="w-4 h-4" /> },
    { key: 'eespec', label: t.tabs.eespec, icon: <Radio className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#050811]/85 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500/25 to-rose-500/20 border border-cyan-400/40 flex items-center justify-center shadow-[0_0_20px_rgba(6,182,212,0.22)]">
              <Radar className="w-5 h-5 text-cyan-300" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-extrabold tracking-tight text-white">
                {t.brandTitle}
              </h1>
              <p className="text-[11px] sm:text-xs text-slate-400">{t.brandSub}</p>
            </div>
          </div>

          <div className="flex items-center gap-2 overflow-x-auto">
            {navItems.map((item) => (
              <button
                key={item.key}
                onClick={() => setTab(item.key)}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition whitespace-nowrap cursor-pointer border ${
                  tab === item.key
                    ? 'bg-cyan-500/15 border-cyan-400/50 text-cyan-200 shadow-[0_0_15px_rgba(6,182,212,0.16)]'
                    : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}

            <button
              onClick={() => setLang(lang === 'fa' ? 'en' : 'fa')}
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 hover:border-cyan-500/40 text-xs font-mono text-slate-200 transition cursor-pointer"
              title="Toggle Persian / English"
            >
              <Globe className="w-3.5 h-3.5 text-cyan-400" />
              <span>{lang === 'fa' ? 'EN' : 'FA'}</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {tab === 'live' && (
          <LiveTelemetryTab
            lang={lang}
            data={liveData}
            wsConnected={wsConnected}
            paused={paused}
            onTogglePause={handleTogglePause}
            simConfig={simConfig}
            onUpdateSim={handleUpdateSim}
          />
        )}
        {tab === 'upload' && (
          <FileAnalysisTab lang={lang} sampleFiles={eeSpec?.sample_files ?? []} />
        )}
        {tab === 'ailab' && <AiLabTab lang={lang} metrics={metrics} />}
        {tab === 'eespec' && <EESpecTab lang={lang} spec={eeSpec} />}
      </main>
    </div>
  );
}

export default App;

