from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal

from app.config import SPEED_OF_LIGHT_MPS, RESP_BAND_HZ, HEART_BAND_HZ


def orthogonalize_iq(i_sig: np.ndarray, q_sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correct I/Q gain and phase imbalance using Gram-Schmidt orthogonalization."""
    i_ac = i_sig - np.mean(i_sig)
    q_ac = q_sig - np.mean(q_sig)
    std_i = float(np.std(i_ac))
    std_q = float(np.std(q_ac))
    if std_i < 1e-8 or std_q < 1e-8:
        return i_sig, q_sig

    ratio = std_q / std_i
    if 0.65 <= ratio <= 1.55:
        i_norm = i_ac / std_i
        q_norm = q_ac / std_q
        rho = float(np.clip(np.mean(i_norm * q_norm), -0.35, 0.35))
        denom = np.sqrt(max(1.0 - rho**2, 1e-6))
        q_orth = ((q_norm - rho * i_norm) / denom) * std_i
        return i_ac + np.mean(i_sig), q_orth + np.mean(q_sig)
    return i_sig, q_sig


def fit_circle_taubin(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic Taubin circle fit on I/Q constellation points with short-arc protection."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 6 or np.std(x) < 1e-7 or np.std(y) < 1e-7:
        return float(np.mean(x)), float(np.mean(y)), float(max(np.hypot(np.std(x), np.std(y)), 1e-4))

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    u = x - x_mean
    v = y - y_mean
    spread = float(max(np.ptp(x), np.ptp(y), 1e-4))

    z = u**2 + v**2
    z_mean = float(np.mean(z))
    z0 = (z - z_mean) / (2.0 * np.sqrt(max(z_mean, 1e-12)))

    design = np.column_stack([z0, u, v, np.ones_like(u)])
    try:
        _, _, vt = np.linalg.svd(design, full_matrices=False)
        a = vt[-1]
        if abs(a[0]) < 1e-9:
            raise ValueError("Degenerate circle fit")
        scale = 1.0 / (2.0 * np.sqrt(max(z_mean, 1e-12)))
        A = a[0] * scale
        B = a[1]
        C = a[2]
        D = a[3] - a[0] * z_mean * scale
        uc = -B / (2.0 * A)
        vc = -C / (2.0 * A)
        r_sq = uc**2 + vc**2 - D / A
        if not np.isfinite(r_sq) or r_sq <= 1e-9:
            raise ValueError("Non-positive radius")
        radius = float(np.sqrt(r_sq))
        cx = x_mean + float(uc)
        cy = y_mean + float(vc)

        if radius > 3.2 * spread:
            fallback_r = float(max(0.5 * spread, np.mean(np.hypot(u, v)), 1e-4))
            return x_mean, y_mean, fallback_r
        return cx, cy, radius
    except Exception:
        fallback_r = float(max(0.5 * spread, np.mean(np.hypot(u, v)), 1e-4))
        return x_mean, y_mean, fallback_r


def extract_phase_dacm(i_centered: np.ndarray, q_centered: np.ndarray) -> np.ndarray:
    """Differentiate and Cross-Multiply (DACM) phase demodulation without arctan jumps."""
    i_c = np.asarray(i_centered, dtype=np.float64)
    q_c = np.asarray(q_centered, dtype=np.float64)
    if i_c.size < 2:
        return np.zeros_like(i_c)

    di = np.diff(i_c, prepend=i_c[0])
    dq = np.diff(q_c, prepend=q_c[0])
    denom = i_c**2 + q_c**2 + 1e-8
    dphi = (i_c * dq - q_c * di) / denom
    dphi = np.clip(dphi, -np.pi, np.pi)
    phi = np.cumsum(dphi)
    return sp_signal.detrend(phi, type="linear")


def bandpass_zero_phase(
    sig: np.ndarray, low_hz: float, high_hz: float, fs_hz: float, order: int = 4
) -> np.ndarray:
    """Zero-phase SOS Butterworth bandpass filter."""
    nyq = 0.5 * fs_hz
    low = max(low_hz / nyq, 1e-4)
    high = min(high_hz / nyq, 0.98)
    if low >= high or sig.size < 18:
        return sig - np.mean(sig)
    sos = sp_signal.butter(order, [low, high], btype="bandpass", output="sos")
    padlen = min(3 * (2 * order + 1), sig.size - 1)
    return sp_signal.sosfiltfilt(sos, sig, padlen=padlen)


def compute_fft_spectrum(sig: np.ndarray, fs_hz: float, f_max_hz: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized one-sided Hann-windowed FFT magnitude spectrum."""
    n = sig.size
    if n < 8:
        return np.array([0.0]), np.array([0.0])
    window = np.hanning(n)
    sig_w = (sig - np.mean(sig)) * window
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_hz)
    mag = np.abs(np.fft.rfft(sig_w, n=nfft))
    mag = mag / (np.max(mag) + 1e-9)
    mask = freqs <= f_max_hz
    return freqs[mask], mag[mask]


def estimate_band_peak(freqs: np.ndarray, mag: np.ndarray, f_min: float, f_max: float) -> tuple[float, float]:
    """Find dominant frequency (Hz) and peak prominence ratio inside [f_min, f_max]."""
    mask = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(mask):
        return 0.5 * (f_min + f_max), 0.0
    sub_f = freqs[mask]
    sub_m = mag[mask]
    idx = int(np.argmax(sub_m))
    peak_val = float(sub_m[idx])
    median_val = float(np.median(sub_m) + 1e-8)
    prominence_ratio = peak_val / median_val
    return float(sub_f[idx]), prominence_ratio


def suppress_respiratory_harmonics(
    freqs: np.ndarray, mag_h: np.ndarray, f_resp_hz: float, f_min: float, f_max: float
) -> tuple[float, float]:
    """Attenuate respiratory harmonics (2nd to 6th) before picking cardiac peak."""
    mag_clean = mag_h.copy()
    if f_resp_hz > 0.08:
        for harmonic in (2, 3, 4, 5, 6):
            f_harm = harmonic * f_resp_hz
            if f_min <= f_harm <= f_max:
                notch_mask = np.abs(freqs - f_harm) <= 0.055
                weight = 0.18 if harmonic <= 3 else 0.35
                mag_clean[notch_mask] *= weight
    return estimate_band_peak(freqs, mag_clean, f_min, f_max)


def process_radar_iq(
    i_raw: np.ndarray,
    q_raw: np.ndarray,
    fs_hz: float,
    carrier_freq_hz: float,
) -> dict:
    """Full RF/DSP preprocessing pipeline from raw I/Q to physiological signals & baseline."""
    i_raw = np.asarray(i_raw, dtype=np.float64)
    q_raw = np.asarray(q_raw, dtype=np.float64)

    # 1. Orthogonalize I/Q channels & calibrate DC Clutter via protected Taubin Circle Fitting
    i_orth, q_orth = orthogonalize_iq(i_raw, q_raw)
    cx, cy, radius = fit_circle_taubin(i_orth, q_orth)
    i_cal = (i_orth - cx) / max(radius, 1e-6)
    q_cal = (q_orth - cy) / max(radius, 1e-6)

    # 2. DACM Phase Extraction -> Chest Displacement (mm)
    phase_rad = extract_phase_dacm(i_cal, q_cal)
    wavelength_m = SPEED_OF_LIGHT_MPS / carrier_freq_hz
    disp_mm = phase_rad * (wavelength_m / (4.0 * np.pi)) * 1000.0
    disp_mm = sp_signal.detrend(disp_mm, type="linear")

    # 3. Dual-band Zero-Phase Separation
    resp_wave = bandpass_zero_phase(disp_mm, RESP_BAND_HZ[0], RESP_BAND_HZ[1], fs_hz, order=4)
    heart_low = max(HEART_BAND_HZ[0], 0.88)
    heart_wave = bandpass_zero_phase(disp_mm, heart_low, HEART_BAND_HZ[1], fs_hz, order=4)

    iq_velocity = np.gradient(disp_mm) * fs_hz

    # 4. Spectral Baselines with Harmonic Comb Suppression
    freqs_r, mag_r = compute_fft_spectrum(resp_wave, fs_hz, f_max_hz=3.5)
    freqs_h, mag_h = compute_fft_spectrum(heart_wave, fs_hz, f_max_hz=3.5)
    freqs_all, mag_all = compute_fft_spectrum(disp_mm, fs_hz, f_max_hz=3.5)

    f_resp_fft, resp_prom = estimate_band_peak(freqs_r, mag_r, RESP_BAND_HZ[0], RESP_BAND_HZ[1])
    f_heart_fft, heart_prom = suppress_respiratory_harmonics(
        freqs_h, mag_h, f_resp_fft, heart_low, HEART_BAND_HZ[1]
    )

    vel_rms = float(np.sqrt(np.mean(iq_velocity**2)))
    vel_peak = float(np.max(np.abs(iq_velocity)))
    crest_factor = vel_peak / (vel_rms + 1e-6)
    resp_rms_mm = float(np.sqrt(np.mean(resp_wave**2)))
    heart_rms_mm = float(np.sqrt(np.mean(heart_wave**2)))

    sqi_resp = min(resp_prom / 6.0, 1.0) * 45.0
    sqi_heart = min(heart_prom / 5.0, 1.0) * 45.0
    motion_penalty = max(0.0, (crest_factor - 4.2) * 8.0)
    dsp_sqi = float(np.clip(10.0 + sqi_resp + sqi_heart - motion_penalty, 5.0, 99.0))

    return {
        "i_raw": i_raw,
        "q_raw": q_raw,
        "i_cal": i_cal,
        "q_cal": q_cal,
        "circle_fit": {"cx": cx, "cy": cy, "radius": radius},
        "disp_mm": disp_mm,
        "resp_wave": resp_wave,
        "heart_wave": heart_wave,
        "iq_velocity": iq_velocity,
        "fft": {
            "freqs": freqs_all,
            "total_mag": mag_all,
            "resp_mag": mag_r,
            "heart_mag": mag_h,
        },
        "baseline": {
            "rr_rpm_fft": float(f_resp_fft * 60.0),
            "hr_bpm_fft": float(f_heart_fft * 60.0),
            "resp_prominence": float(resp_prom),
            "heart_prominence": float(heart_prom),
            "resp_rms_mm": resp_rms_mm,
            "heart_rms_mm": heart_rms_mm,
            "crest_factor": float(crest_factor),
            "dsp_sqi": dsp_sqi,
        },
    }