from pathlib import Path
import numpy as np
from scipy import signal as sp_signal

SPEED_OF_LIGHT = 299792458.0


def generate_flicker_noise(n_samples: int, fs_hz: float, rng: np.random.Generator) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs_hz)
    shaping = np.zeros_like(freqs)
    shaping[1:] = 1.0 / np.sqrt(freqs[1:])
    white = rng.normal(0.0, 1.0, size=n_samples)
    colored = np.fft.irfft(np.fft.rfft(white) * shaping, n=n_samples)
    return colored / (np.std(colored) + 1e-12)


def simulate_forward_radar_packet(
    scenario: str,
    distance_m: float,
    duration_sec: float = 20.0,
    fs_hz: float = 50.0,
    fc_hz: float = 24.125e9,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs_hz))
    t = np.arange(n_samples, dtype=np.float64) / fs_hz
    wavelength = SPEED_OF_LIGHT / fc_hz

    if scenario == "normal":
        hr_bpm = float(rng.uniform(62.0, 85.0))
        rr_rpm = float(rng.uniform(12.0, 19.0))
        resp_amp_mm = float(rng.uniform(3.2, 6.0))
        heart_amp_mm = float(rng.uniform(0.24, 0.42))
        motion_level = 0.0
    elif scenario == "tachycardia":
        hr_bpm = float(rng.uniform(105.0, 140.0))
        rr_rpm = float(rng.uniform(21.0, 29.0))
        resp_amp_mm = float(rng.uniform(4.0, 7.5))
        heart_amp_mm = float(rng.uniform(0.25, 0.45))
        motion_level = 0.0
    elif scenario == "apnea":
        hr_bpm = float(rng.uniform(58.0, 90.0))
        rr_rpm = float(rng.uniform(6.0, 8.5))
        resp_amp_mm = float(rng.uniform(0.15, 0.35))
        heart_amp_mm = float(rng.uniform(0.22, 0.40))
        motion_level = 0.0
    else:
        hr_bpm = float(rng.uniform(68.0, 102.0))
        rr_rpm = float(rng.uniform(14.0, 23.0))
        resp_amp_mm = float(rng.uniform(3.0, 5.5))
        heart_amp_mm = float(rng.uniform(0.22, 0.38))
        motion_level = float(rng.uniform(0.6, 1.0))

    f_resp = rr_rpm / 60.0
    f_heart = hr_bpm / 60.0
    phi_r = rng.uniform(0.0, 2.0 * np.pi)
    phi_h = rng.uniform(0.0, 2.0 * np.pi)

    resp_wave = (
        np.sin(2.0 * np.pi * f_resp * t + phi_r)
        + 0.30 * np.sin(4.0 * np.pi * f_resp * t + 2.0 * phi_r + 0.4)
        + 0.12 * np.sin(6.0 * np.pi * f_resp * t + 3.0 * phi_r + 0.8)
    )
    resp_wave = resp_wave / (np.max(np.abs(resp_wave)) + 1e-9)
    x_resp_mm = resp_amp_mm * resp_wave

    hrv_drift = 0.02 * np.sin(2.0 * np.pi * 0.1 * t + rng.uniform(0.0, 2.0 * np.pi))
    heart_phase = 2.0 * np.pi * f_heart * t + np.cumsum(hrv_drift) * (2.0 * np.pi / fs_hz) + phi_h
    heart_wave = np.sin(heart_phase) + 0.35 * np.sin(2.0 * heart_phase + 0.65)
    heart_wave = heart_wave / (np.max(np.abs(heart_wave)) + 1e-9)
    x_heart_mm = heart_amp_mm * heart_wave

    x_motion_mm = np.zeros_like(t)
    if motion_level > 0.0:
        center = rng.uniform(0.2 * duration_sec, 0.8 * duration_sec)
        width = rng.uniform(0.5, 1.2)
        amp = motion_level * rng.uniform(6.0, 14.0) * rng.choice([-1.0, 1.0])
        x_motion_mm += amp * np.exp(-0.5 * ((t - center) / width) ** 2)

    x_total_m = (x_resp_mm + x_heart_mm + x_motion_mm) * 1e-3

    tx_power_w = 0.01
    antenna_gain = 10.0
    chest_rcs_m2 = 0.25
    clothing_loss = 0.78
    rx_chain_gain = 180.0

    pr_w = (tx_power_w * (antenna_gain**2) * (wavelength**2) * chest_rcs_m2 * clothing_loss) / (
        ((4.0 * np.pi) ** 3) * (distance_m**4)
    )
    v_target = np.sqrt(2.0 * pr_w * 50.0) * rx_chain_gain

    tau_0 = 2.0 * distance_m / SPEED_OF_LIGHT
    phi_propagation = (4.0 * np.pi / wavelength) * (distance_m + x_total_m)

    lo_walk = np.cumsum(rng.normal(0.0, 0.08, size=n_samples)) / np.sqrt(fs_hz)
    range_corr_factor = min(distance_m / 1.5, 1.5)
    phi_phase_noise = lo_walk * range_corr_factor * (1.0 + tau_0 * 1e8)

    total_phase = phi_propagation + phi_phase_noise

    scr_db = rng.uniform(-16.0, -8.0)
    clutter_amp = v_target * (10.0 ** (-scr_db / 20.0))
    clutter_angle = rng.uniform(0.0, 2.0 * np.pi)
    clutter_i = clutter_amp * np.cos(clutter_angle)
    clutter_q = clutter_amp * np.sin(clutter_angle)

    gain_imb = rng.uniform(0.95, 1.06)
    phase_imb = np.deg2rad(rng.uniform(-4.0, 4.0))

    i_bb = v_target * np.cos(total_phase) + clutter_i
    q_bb = v_target * gain_imb * np.sin(total_phase + phase_imb) + clutter_q

    thermal_std = 0.0018
    flicker_std = 0.0025
    i_noisy = i_bb + rng.normal(0.0, thermal_std, n_samples) + flicker_std * generate_flicker_noise(n_samples, fs_hz, rng)
    q_noisy = q_bb + rng.normal(0.0, thermal_std, n_samples) + flicker_std * generate_flicker_noise(n_samples, fs_hz, rng)

    sos_hp = sp_signal.butter(1, 0.03 / (0.5 * fs_hz), btype="highpass", output="sos")
    sos_lp = sp_signal.butter(4, 15.0 / (0.5 * fs_hz), btype="lowpass", output="sos")
    i_filt = sp_signal.sosfilt(sos_lp, sp_signal.sosfilt(sos_hp, i_noisy)) + 0.15 * clutter_i
    q_filt = sp_signal.sosfilt(sos_lp, sp_signal.sosfilt(sos_hp, q_noisy)) + 0.15 * clutter_q

    v_ref = 3.3
    v_mid = v_ref / 2.0
    adc_levels = 4096.0
    i_v = np.clip(i_filt + v_mid, 0.0, v_ref)
    q_v = np.clip(q_filt + v_mid, 0.0, v_ref)
    i_adc = (np.round((i_v / v_ref) * (adc_levels - 1.0)) / (adc_levels - 1.0)) * v_ref - v_mid
    q_adc = (np.round((q_v / v_ref) * (adc_levels - 1.0)) / (adc_levels - 1.0)) * v_ref - v_mid

    iq_signal = (i_adc + 1j * q_adc).astype(np.complex64)

    return {
        "iq_signal": iq_signal,
        "fs_hz": np.float32(fs_hz),
        "carrier_freq_hz": np.float64(fc_hz),
        "hr_gt_bpm": np.float32(hr_bpm),
        "rr_gt_rpm": np.float32(rr_rpm),
        "distance_m": np.float32(distance_m),
        "subject_id": f"sim_ee_{seed:03d}",
        "posture": scenario,
    }


def main() -> None:
    out_dir = Path("ee_simulated_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    scenarios = ["normal", "normal", "tachycardia", "apnea", "motion_artifact"]
    total_files = 200

    for idx in range(total_files):
        scenario = scenarios[idx % len(scenarios)]
        dist = float(np.round(rng.uniform(0.5, 2.2), 2))
        seed = 1000 + idx
        packet = simulate_forward_radar_packet(scenario=scenario, distance_m=dist, seed=seed)
        filename = out_dir / f"radar_24ghz_{scenario}_{dist:.2f}m_s{seed}.npz"
        np.savez(filename, **packet)

    print(f"Successfully generated {total_files} RF physical radar files in '{out_dir}/'.")


if __name__ == "__main__":
    main()