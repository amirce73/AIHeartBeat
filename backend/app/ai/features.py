"""Shared feature extraction for VitalNet-Fusion training and live inference.

Ensures zero train/serve skew by using the exact same preprocessing, resampling to
500 temporal samples (10 s @ 50 Hz), OpenCV spectrogram generation, and aux scaling.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal

from app.config import DEFAULT_WINDOW_SAMPLES
from app.signal.dsp import process_radar_iq
from app.ai.opencv_vision import build_opencv_spectrogram


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-7:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - float(np.mean(arr))) / std).astype(np.float32)


def _resample_1d(arr: np.ndarray, target_len: int = DEFAULT_WINDOW_SAMPLES) -> np.ndarray:
    if arr.size == target_len:
        return arr.astype(np.float32)
    return sp_signal.resample(arr, target_len).astype(np.float32)


def extract_model_inputs(
    i_raw: np.ndarray,
    q_raw: np.ndarray,
    fs_hz: float,
    carrier_freq_hz: float,
    render_png: bool = False,
) -> dict:
    """Run DSP + OpenCV Vision and assemble VitalNet-Fusion tensors."""
    dsp_out = process_radar_iq(i_raw, q_raw, fs_hz=fs_hz, carrier_freq_hz=carrier_freq_hz)
    spec_out = build_opencv_spectrogram(
        dsp_out["disp_mm"],
        dsp_out["heart_wave"],
        fs_hz=fs_hz,
        render_png=render_png,
    )

    c0 = _zscore(_resample_1d(dsp_out["disp_mm"]))
    c1 = _zscore(_resample_1d(dsp_out["resp_wave"]))
    c2 = _zscore(_resample_1d(dsp_out["heart_wave"]))
    c3 = _zscore(_resample_1d(dsp_out["iq_velocity"]))
    sig_1d = np.stack([c0, c1, c2, c3], axis=0).astype(np.float32)  # (4, 500)

    spec_2d = spec_out["tensor_2d"][np.newaxis, :, :].astype(np.float32)  # (1, 64, 96)

    base = dsp_out["baseline"]
    aux_feats = np.array(
        [
            base["hr_bpm_fft"] / 180.0,
            base["rr_rpm_fft"] / 36.0,
            min(base["heart_prominence"] / 15.0, 2.0),
            min(base["resp_prominence"] / 15.0, 2.0),
            min(base["crest_factor"] / 10.0, 2.0),
            min(base["heart_rms_mm"] / (base["resp_rms_mm"] + 1e-4), 2.0),
        ],
        dtype=np.float32,
    )

    return {
        "sig_1d": sig_1d,
        "spec_2d": spec_2d,
        "aux_feats": aux_feats,
        "dsp": dsp_out,
        "opencv": spec_out,
    }

