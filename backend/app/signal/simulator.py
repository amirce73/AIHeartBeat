"""Physics-accurate CW/FMCW Slow-Time I/Q Radar Simulator for Heartbeat & Respiration.

Simulates chest wall micro-displacement, respiratory harmonics, cardiac S1/S2 pulse shape,
HRV, static clutter DC offset, I/Q gain/phase imbalance, motion artifacts, and AWGN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from app.config import SPEED_OF_LIGHT_MPS, DEFAULT_FS_HZ, DEFAULT_CARRIER_FREQ_HZ


ScenarioName = Literal[
    "normal",
    "bradycardia",
    "tachycardia",
    "apnea",
    "motion_artifact",
    "low_snr",
]


@dataclass
class SimulationParams:
    hr_bpm: float = 72.0
    rr_rpm: float = 16.0
    duration_sec: float = 10.0
    fs_hz: float = DEFAULT_FS_HZ
    carrier_freq_hz: float = DEFAULT_CARRIER_FREQ_HZ
    snr_db: float = 18.0
    resp_amp_mm: float = 4.2
    heart_amp_mm: float = 0.32
    dc_offset_i: float = 0.35
    dc_offset_q: float = -0.22
    iq_gain_imbalance: float = 1.04
    iq_phase_imbalance_deg: float = 3.0
    motion_intensity: float = 0.0
    apnea_factor: float = 0.0  # 0.0 = normal breathing, 1.0 = near-zero breath
    seed: int | None = None


def preset_params(scenario: ScenarioName, seed: int | None = None) -> SimulationParams:
    """Return realistic physiological & RF parameters for common scenarios."""
    rng = np.random.default_rng(seed)
    if scenario == "normal":
        return SimulationParams(
            hr_bpm=float(rng.uniform(62, 84)),
            rr_rpm=float(rng.uniform(12, 20)),
            snr_db=float(rng.uniform(15, 24)),
            resp_amp_mm=float(rng.uniform(3.0, 6.5)),
            heart_amp_mm=float(rng.uniform(0.24, 0.45)),
            seed=seed,
        )
    if scenario == "bradycardia":
        return SimulationParams(
            hr_bpm=float(rng.uniform(48, 59)),
            rr_rpm=float(rng.uniform(10, 15)),
            snr_db=float(rng.uniform(14, 22)),
            resp_amp_mm=float(rng.uniform(3.5, 6.0)),
            heart_amp_mm=float(rng.uniform(0.28, 0.48)),
            seed=seed,
        )
    if scenario == "tachycardia":
        return SimulationParams(
            hr_bpm=float(rng.uniform(104, 145)),
            rr_rpm=float(rng.uniform(21, 30)),
            snr_db=float(rng.uniform(13, 21)),
            resp_amp_mm=float(rng.uniform(4.0, 8.0)),
            heart_amp_mm=float(rng.uniform(0.26, 0.46)),
            seed=seed,
        )
    if scenario == "apnea":
        return SimulationParams(
            hr_bpm=float(rng.uniform(58, 92)),
            rr_rpm=float(rng.uniform(5.5, 8.5)),
            snr_db=float(rng.uniform(14, 22)),
            resp_amp_mm=float(rng.uniform(0.15, 0.45)),
            heart_amp_mm=float(rng.uniform(0.22, 0.42)),
            apnea_factor=0.92,
            seed=seed,
        )
    if scenario == "motion_artifact":
        return SimulationParams(
            hr_bpm=float(rng.uniform(68, 105)),
            rr_rpm=float(rng.uniform(14, 24)),
            snr_db=float(rng.uniform(8, 15)),
            resp_amp_mm=float(rng.uniform(3.0, 6.0)),
            heart_amp_mm=float(rng.uniform(0.22, 0.40)),
            motion_intensity=float(rng.uniform(0.65, 1.0)),
            seed=seed,
        )
    # low_snr
    return SimulationParams(
        hr_bpm=float(rng.uniform(60, 110)),
        rr_rpm=float(rng.uniform(11, 24)),
        snr_db=float(rng.uniform(2.0, 7.5)),
        resp_amp_mm=float(rng.uniform(2.0, 4.5)),
        heart_amp_mm=float(rng.uniform(0.16, 0.30)),
        seed=seed,
    )


def simulate_radar_iq(params: SimulationParams) -> dict:
    """Generate a physically realistic baseband complex I/Q radar recording."""
    rng = np.random.default_rng(params.seed)
    n_samples = int(round(params.duration_sec * params.fs_hz))
    t = np.arange(n_samples, dtype=np.float64) / params.fs_hz

    f_resp = params.rr_rpm / 60.0
    f_heart = params.hr_bpm / 60.0
    wavelength_m = SPEED_OF_LIGHT_MPS / params.carrier_freq_hz

    # Random initial phases
    phi_r = rng.uniform(0, 2 * np.pi)
    phi_h = rng.uniform(0, 2 * np.pi)
    phi_0 = rng.uniform(0, 2 * np.pi)

    # Asymmetric respiration waveform with strong 2nd & 3rd harmonics (challenging for naive FFT!)
    h2_ratio = rng.uniform(0.22, 0.42)
    h3_ratio = rng.uniform(0.08, 0.18)
    resp_shape = (
        np.sin(2 * np.pi * f_resp * t + phi_r)
        + h2_ratio * np.sin(4 * np.pi * f_resp * t + 2 * phi_r + 0.4)
        + h3_ratio * np.sin(6 * np.pi * f_resp * t + 3 * phi_r + 0.8)
    )
    resp_shape = resp_shape / (np.max(np.abs(resp_shape)) + 1e-8)
    effective_resp_amp = params.resp_amp_mm * (1.0 - 0.85 * params.apnea_factor)
    x_resp_mm = effective_resp_amp * resp_shape

    # Cardiac displacement with subtle HRV (frequency drift) and 2nd cardiac harmonic
    hrv_mod = 0.025 * np.sin(2 * np.pi * 0.12 * t + rng.uniform(0, 2 * np.pi))
    heart_phase = 2 * np.pi * f_heart * t + np.cumsum(hrv_mod) * (2 * np.pi / params.fs_hz) + phi_h
    heart_shape = np.sin(heart_phase) + 0.35 * np.sin(2 * heart_phase + 0.65)
    heart_shape = heart_shape / (np.max(np.abs(heart_shape)) + 1e-8)
    x_heart_mm = params.heart_amp_mm * heart_shape

    # Optional body motion artifact (random transient sway / burst)
    x_motion_mm = np.zeros_like(t)
    if params.motion_intensity > 0.05:
        n_bursts = rng.integers(1, 3)
        for _ in range(n_bursts):
            center = rng.uniform(0.15 * params.duration_sec, 0.85 * params.duration_sec)
            width = rng.uniform(0.4, 1.3)
            amp = params.motion_intensity * rng.uniform(4.0, 14.0) * rng.choice([-1.0, 1.0])
            x_motion_mm += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
        # Slow baseline body drift
        x_motion_mm += params.motion_intensity * rng.uniform(1.0, 3.0) * np.sin(
            2 * np.pi * 0.07 * t + rng.uniform(0, 2 * np.pi)
        )

    total_disp_mm = x_resp_mm + x_heart_mm + x_motion_mm
    total_disp_m = total_disp_mm * 1e-3

    # Radar phase modulation: phi(t) = (4 * pi / lambda) * x(t) + phi_0
    phase_rad = (4.0 * np.pi / wavelength_m) * total_disp_m + phi_0

    # Ideal unit-circle complex signal + I/Q imbalance + DC clutter offset
    signal_gain = rng.uniform(0.65, 1.15)
    phase_imb = np.deg2rad(params.iq_phase_imbalance_deg)
    i_clean = signal_gain * np.cos(phase_rad)
    q_clean = signal_gain * params.iq_gain_imbalance * np.sin(phase_rad + phase_imb)

    i_dc = i_clean + params.dc_offset_i
    q_dc = q_clean + params.dc_offset_q

    # Add complex AWGN according to target SNR (referenced to dynamic AC component)
    ac_power = np.mean(i_clean**2 + q_clean**2)
    snr_linear = 10.0 ** (params.snr_db / 10.0)
    noise_std = np.sqrt(ac_power / (2.0 * snr_linear + 1e-12))

    i_raw = i_dc + rng.normal(0.0, noise_std, size=n_samples)
    q_raw = q_dc + rng.normal(0.0, noise_std, size=n_samples)

    # Determine ground-truth state label
    if params.motion_intensity >= 0.45:
        state_label = "Motion Artifact"
    elif params.apnea_factor >= 0.7 or effective_resp_amp < 0.65:
        state_label = "Apnea / Shallow"
    elif params.hr_bpm >= 100.0 or params.rr_rpm >= 22.0:
        state_label = "Elevated / Tachycardia"
    else:
        state_label = "Normal"

    return {
        "t": t,
        "i_raw": i_raw.astype(np.float64),
        "q_raw": q_raw.astype(np.float64),
        "fs_hz": float(params.fs_hz),
        "carrier_freq_hz": float(params.carrier_freq_hz),
        "ground_truth": {
            "hr_bpm": float(params.hr_bpm),
            "rr_rpm": float(params.rr_rpm),
            "state": state_label,
            "snr_db": float(params.snr_db),
            "motion_intensity": float(params.motion_intensity),
            "resp_disp_mm": x_resp_mm,
            "heart_disp_mm": x_heart_mm,
            "total_disp_mm": total_disp_mm,
        },
    }

