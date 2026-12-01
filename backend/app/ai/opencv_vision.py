"""OpenCV Time-Frequency Vision Pipeline for Radar Vital Signs.

Transforms 1D cardiac + respiratory displacement into high-resolution 2D STFT
time-frequency matrices, enhances ridge structures using OpenCV (bilateral filter,
CLAHE, morphological closing, contour/ridge tracking), and outputs:
1. A normalized (H, W) float32 tensor for VitalNet-Fusion's 2D CNN branch.
2. A crisp, annotated RGB PNG (base64) visualization for the live dashboard.
"""

from __future__ import annotations

import base64
import cv2
import numpy as np
from scipy import signal as sp_signal

from app.config import SPEC_HEIGHT, SPEC_WIDTH, RESP_BAND_HZ, HEART_BAND_HZ


def build_opencv_spectrogram(
    disp_mm: np.ndarray,
    heart_wave: np.ndarray,
    fs_hz: float,
    render_png: bool = True,
) -> dict:
    """Compute multi-band STFT and apply OpenCV image enhancement & ridge detection."""
    n = disp_mm.size
    # Combine normalized total displacement and emphasized cardiac signal
    # so both respiration (0.08-0.6 Hz) and heartbeat (0.75-3.0 Hz) ridges are vivid.
    disp_norm = disp_mm / (np.std(disp_mm) + 1e-6)
    heart_norm = heart_wave / (np.std(heart_wave) + 1e-6)
    fused_1d = 0.55 * disp_norm + 0.85 * heart_norm

    nperseg = min(max(int(round(3.0 * fs_hz)), 64), n)
    noverlap = int(nperseg * 0.88)
    nfft = max(512, 1 << int(np.ceil(np.log2(nperseg * 4))))

    freqs, times, stft_mat = sp_signal.stft(
        fused_1d,
        fs=fs_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )

    # Crop frequency axis to physiological range [0.05 Hz .. 3.2 Hz]
    f_min, f_max = 0.05, 3.20
    freq_mask = (freqs >= f_min) & (freqs <= f_max)
    freqs_crop = freqs[freq_mask]
    power = np.abs(stft_mat[freq_mask, :]) ** 2
    log_power = 10.0 * np.log10(power + 1e-8)

    # Normalize each frequency band slightly so weak cardiac ridges are not drowned out
    resp_rows = (freqs_crop >= RESP_BAND_HZ[0]) & (freqs_crop <= RESP_BAND_HZ[1])
    heart_rows = (freqs_crop >= HEART_BAND_HZ[0]) & (freqs_crop <= HEART_BAND_HZ[1])

    spec_norm = np.zeros_like(log_power, dtype=np.float32)
    for mask in (resp_rows, heart_rows, ~(resp_rows | heart_rows)):
        if np.any(mask):
            sub = log_power[mask]
            lo = np.percentile(sub, 15)
            hi = np.percentile(sub, 99.5)
            spec_norm[mask] = np.clip((sub - lo) / max(hi - lo, 1e-5), 0.0, 1.0)

    # Flip vertically so low frequencies are at bottom (row 0 = 3.2 Hz, row -1 = 0.05 Hz)
    spec_img_raw = np.flipud(spec_norm)
    spec_u8 = (spec_img_raw * 255.0).astype(np.uint8)

    # Resize to canonical CNN input resolution (W=96, H=64) using bicubic interpolation
    resized_u8 = cv2.resize(spec_u8, (SPEC_WIDTH, SPEC_HEIGHT), interpolation=cv2.INTER_CUBIC)

    # OpenCV Stage 1: Bilateral filter preserves time-frequency ridge edges while smoothing speckle noise
    denoised = cv2.bilateralFilter(resized_u8, d=5, sigmaColor=28, sigmaSpace=28)

    # OpenCV Stage 2: CLAHE contrast enhancement brings out faint cardiac harmonic/fundamental tracks
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    enhanced = clahe.apply(denoised)

    # OpenCV Stage 3: Morphological closing bridges brief phase dropouts along horizontal ridge lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))
    ridge_enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)

    tensor_2d = ridge_enhanced.astype(np.float32) / 255.0

    # OpenCV Stage 4: Ridge tracking metrics (peak contour count & ridge sharpness)
    _, thresh = cv2.threshold(ridge_enhanced, 155, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ridge_count = len(contours)

    png_b64 = None
    if render_png:
        png_b64 = _render_annotated_spectrogram(ridge_enhanced, f_min=f_min, f_max=f_max)

    return {
        "tensor_2d": tensor_2d,
        "ridge_count": ridge_count,
        "spectrogram_b64": png_b64,
    }


def _render_annotated_spectrogram(ridge_u8: np.ndarray, f_min: float, f_max: float) -> str:
    """Render an annotated high-contrast OpenCV spectrogram PNG encoded as base64."""
    vis_w, vis_h = 480, 224
    upscaled = cv2.resize(ridge_u8, (vis_w, vis_h), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(upscaled, cv2.COLORMAP_TURBO)

    # Draw subtle band boundary guide lines for Heartbeat (0.75 - 3.0 Hz) & Respiration (0.08 - 0.6 Hz)
    def freq_to_y(f_hz: float) -> int:
        frac = (f_hz - f_min) / (f_max - f_min)
        return int(np.clip((1.0 - frac) * (vis_h - 1), 0, vis_h - 1))

    y_resp_top = freq_to_y(RESP_BAND_HZ[1])
    y_heart_bot = freq_to_y(HEART_BAND_HZ[0])

    # Dashed/subtle horizontal guide lines
    for x in range(0, vis_w, 12):
        cv2.line(colored, (x, y_resp_top), (min(x + 6, vis_w - 1), y_resp_top), (255, 230, 120), 1)
        cv2.line(colored, (x, y_heart_bot), (min(x + 6, vis_w - 1), y_heart_bot), (140, 240, 255), 1)

    # Overlay clean HUD labels
    cv2.putText(
        colored,
        "CARDIAC BAND (45-180 BPM)",
        (10, max(18, y_heart_bot - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        colored,
        "RESP BAND (5-36 BrPM)",
        (10, min(vis_h - 10, y_resp_top + 16)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 240, 180),
        1,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

