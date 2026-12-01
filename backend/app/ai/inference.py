"""End-to-end VitalNet-Fusion inference service."""

from __future__ import annotations

import json
import threading
import numpy as np
import torch

from app.config import MODEL_PATH, METRICS_PATH, STATE_CLASSES
from app.ai.model import VitalNetFusion
from app.ai.features import extract_model_inputs


class VitalRadarEngine:
    """Singleton-friendly inference wrapper around DSP + OpenCV + VitalNet-Fusion."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VitalNetFusion().to(self.device)
        self.model_loaded = False
        self.checkpoint_meta: dict = {}
        self.load_checkpoint()

    def load_checkpoint(self) -> bool:
        if MODEL_PATH.exists():
            ckpt = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.model_loaded = True
            if isinstance(ckpt, dict):
                self.checkpoint_meta = {
                    k: v for k, v in ckpt.items() if k != "model_state_dict"
                }
            return True
        self.model.eval()
        self.model_loaded = False
        return False

    def get_training_metrics(self) -> dict | None:
        if METRICS_PATH.exists():
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return None

    def analyze(
        self,
        i_raw: np.ndarray,
        q_raw: np.ndarray,
        fs_hz: float,
        carrier_freq_hz: float,
        render_png: bool = True,
        downsample_points: int = 250,
    ) -> dict:
        """Run complete DSP + OpenCV + VitalNet-Fusion analysis on raw I/Q window."""
        feats = extract_model_inputs(
            i_raw=i_raw,
            q_raw=q_raw,
            fs_hz=fs_hz,
            carrier_freq_hz=carrier_freq_hz,
            render_png=render_png,
        )

        with self._lock, torch.no_grad():
            s1 = torch.from_numpy(feats["sig_1d"]).unsqueeze(0).to(self.device)
            s2 = torch.from_numpy(feats["spec_2d"]).unsqueeze(0).to(self.device)
            ax = torch.from_numpy(feats["aux_feats"]).unsqueeze(0).to(self.device)
            out = self.model(s1, s2, ax)

            probs = torch.softmax(out["state_logits"], dim=-1).squeeze(0).cpu().numpy()
            pred_idx = int(np.argmax(probs))
            ai_hr = float(out["hr_bpm"].item())
            ai_rr = float(out["rr_rpm"].item())
            ai_sqi = float(out["sqi"].item())

        dsp = feats["dsp"]
        base = dsp["baseline"]

        # If model weights haven't been trained yet, smoothly blend with DSP baseline as safe fallback
        if not self.model_loaded:
            ai_hr = base["hr_bpm_fft"]
            ai_rr = base["rr_rpm_fft"]
            ai_sqi = base["dsp_sqi"]

        n_samples = len(i_raw)
        step = max(1, n_samples // downsample_points)
        t_axis = (np.arange(n_samples) / fs_hz)[::step]

        # Downsample I/Q constellation points for fast frontend scatter plot
        iq_step = max(1, n_samples // 180)

        fft_freqs = dsp["fft"]["freqs"]
        fft_step = max(1, len(fft_freqs) // 160)

        return {
            "predictions": {
                "hr_bpm": round(ai_hr, 1),
                "rr_rpm": round(ai_rr, 1),
                "sqi": round(ai_sqi, 1),
                "state": STATE_CLASSES[pred_idx],
                "state_probabilities": {
                    label: round(float(probs[idx]), 4)
                    for idx, label in enumerate(STATE_CLASSES)
                },
                "model_active": self.model_loaded,
            },
            "dsp_baseline": {
                "hr_bpm_fft": round(base["hr_bpm_fft"], 1),
                "rr_rpm_fft": round(base["rr_rpm_fft"], 1),
                "dsp_sqi": round(base["dsp_sqi"], 1),
                "resp_rms_mm": round(base["resp_rms_mm"], 3),
                "heart_rms_mm": round(base["heart_rms_mm"], 3),
                "crest_factor": round(base["crest_factor"], 2),
                "circle_fit": {
                    "cx": round(dsp["circle_fit"]["cx"], 4),
                    "cy": round(dsp["circle_fit"]["cy"], 4),
                    "radius": round(dsp["circle_fit"]["radius"], 4),
                },
            },
            "opencv_vision": {
                "ridge_count": feats["opencv"]["ridge_count"],
                "spectrogram_b64": feats["opencv"]["spectrogram_b64"],
            },
            "waveforms": {
                "t_s": [round(float(v), 3) for v in t_axis],
                "disp_mm": [round(float(v), 4) for v in dsp["disp_mm"][::step]],
                "resp_wave": [round(float(v), 4) for v in dsp["resp_wave"][::step]],
                "heart_wave": [round(float(v), 4) for v in dsp["heart_wave"][::step]],
            },
            "iq_constellation": {
                "i_raw": [round(float(v), 4) for v in dsp["i_raw"][::iq_step]],
                "q_raw": [round(float(v), 4) for v in dsp["q_raw"][::iq_step]],
                "i_cal": [round(float(v), 4) for v in dsp["i_cal"][::iq_step]],
                "q_cal": [round(float(v), 4) for v in dsp["q_cal"][::iq_step]],
            },
            "spectrum": {
                "freqs_hz": [round(float(v), 3) for v in fft_freqs[::fft_step]],
                "total_mag": [round(float(v), 4) for v in dsp["fft"]["total_mag"][::fft_step]],
                "heart_mag": [round(float(v), 4) for v in dsp["fft"]["heart_mag"][::fft_step]],
                "resp_mag": [round(float(v), 4) for v in dsp["fft"]["resp_mag"][::fft_step]],
            },
            "meta": {
                "fs_hz": float(fs_hz),
                "carrier_freq_hz": float(carrier_freq_hz),
                "num_samples": int(n_samples),
                "duration_sec": round(n_samples / fs_hz, 2),
            },
        }


engine = VitalRadarEngine()

