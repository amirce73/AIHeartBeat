export type Lang = 'fa' | 'en';

export type TabKey = 'live' | 'upload' | 'ailab' | 'eespec';

export interface RadarAnalysis {
  tick?: number;
  mode?: string;
  source?: string;
  config?: {
    scenario: string;
    target_hr_bpm: number;
    target_rr_rpm: number;
    snr_db: number;
    carrier_freq_hz: number;
  };
  predictions: {
    hr_bpm: number;
    rr_rpm: number;
    sqi: number;
    state: string;
    state_probabilities: Record<string, number>;
    model_active: boolean;
  };
  dsp_baseline: {
    hr_bpm_fft: number;
    rr_rpm_fft: number;
    dsp_sqi: number;
    resp_rms_mm: number;
    heart_rms_mm: number;
    crest_factor: number;
    circle_fit: {
      cx: number;
      cy: number;
      radius: number;
    };
  };
  opencv_vision: {
    ridge_count: number;
    spectrogram_b64: string | null;
  };
  waveforms: {
    t_s: number[];
    disp_mm: number[];
    resp_wave: number[];
    heart_wave: number[];
  };
  iq_constellation: {
    i_raw: number[];
    q_raw: number[];
    i_cal: number[];
    q_cal: number[];
  };
  spectrum: {
    freqs_hz: number[];
    total_mag: number[];
    heart_mag: number[];
    resp_mag: number[];
  };
  meta: {
    fs_hz: number;
    carrier_freq_hz: number;
    num_samples: number;
    duration_sec: number;
  };
  ground_truth?: {
    hr_bpm?: number | null;
    rr_rpm?: number | null;
    state?: string;
    snr_db?: number;
  };
  contract_validation?: {
    passed: boolean;
    input_mode: string;
    warnings: string[];
    filename: string;
    total_samples_in_file: number;
  };
}

export interface TrainingMetrics {
  trained: boolean;
  model_name?: string;
  param_count?: number;
  train_samples?: number;
  val_samples?: number;
  training_time_sec?: number;
  device?: string;
  best_epoch?: number;
  best_metrics?: {
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_hr_mae_bpm: number;
    val_rr_mae_rpm: number;
    val_hr_rmse_bpm: number;
    val_rr_rmse_rpm: number;
    val_state_acc: number;
  };
  fft_baseline_val?: {
    hr_mae_bpm: number;
    rr_mae_rpm: number;
  };
  history?: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_hr_mae_bpm: number;
    val_rr_mae_rpm: number;
    val_state_acc: number;
  }>;
}

export interface EESpec {
  rf_requirements: Array<{
    key: string;
    label: string;
    recommended: string;
    reason: string;
  }>;
  accepted_formats: string[];
  json_schema: Record<string, unknown>;
  sample_files: Array<{ name: string; size_bytes: number }>;
}

