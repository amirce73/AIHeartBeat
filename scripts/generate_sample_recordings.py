"""Generate ready-to-test sample radar files (.csv, .npz, .json) in sample_data/."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import SAMPLE_DATA_DIR
from app.signal.simulator import SimulationParams, simulate_radar_iq


def main() -> None:
    SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Normal resting CSV (60 GHz, 50 Hz, 12 s)
    sim_norm = simulate_radar_iq(
        SimulationParams(hr_bpm=74.0, rr_rpm=15.5, duration_sec=12.0, fs_hz=50.0, carrier_freq_hz=60e9, snr_db=18.0, seed=101)
    )
    csv_path = SAMPLE_DATA_DIR / "sample_normal_60ghz.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_s", "i_raw", "q_raw", "ecg_bpm_gt", "resp_rpm_gt"])
        for t, iv, qv in zip(sim_norm["t"], sim_norm["i_raw"], sim_norm["q_raw"]):
            writer.writerow([f"{t:.4f}", f"{iv:.6f}", f"{qv:.6f}", "74.0", "15.5"])

    # 2. Tachycardia / Stress JSON (24 GHz, 50 Hz, 10 s)
    sim_tach = simulate_radar_iq(
        SimulationParams(hr_bpm=126.0, rr_rpm=25.0, duration_sec=10.0, fs_hz=50.0, carrier_freq_hz=24e9, snr_db=15.0, seed=202)
    )
    json_path = SAMPLE_DATA_DIR / "sample_tachycardia_24ghz.json"
    json_payload = {
        "metadata": {
            "radar_type": "CW_IQ",
            "fs_hz": 50.0,
            "carrier_freq_hz": 24e9,
            "target_distance_m": 0.9,
        },
        "hr_gt_bpm": 126.0,
        "rr_gt_rpm": 25.0,
        "i_raw": [round(float(v), 6) for v in sim_tach["i_raw"]],
        "q_raw": [round(float(v), 6) for v in sim_tach["q_raw"]],
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # 3. Apnea NPZ (77 GHz, 50 Hz, 10 s)
    sim_apnea = simulate_radar_iq(
        SimulationParams(
            hr_bpm=64.0, rr_rpm=7.0, duration_sec=10.0, fs_hz=50.0, carrier_freq_hz=77e9,
            snr_db=16.0, apnea_factor=0.92, resp_amp_mm=0.32, seed=303
        )
    )
    npz_path = SAMPLE_DATA_DIR / "sample_apnea_77ghz.npz"
    iq_complex = (sim_apnea["i_raw"] + 1j * sim_apnea["q_raw"]).astype(np.complex64)
    np.savez(
        npz_path,
        iq_signal=iq_complex,
        fs_hz=np.float32(50.0),
        carrier_freq_hz=np.float64(77e9),
        hr_gt_bpm=np.float32(64.0),
        rr_gt_rpm=np.float32(7.0),
    )

    print(f"Generated sample EE test files in: {SAMPLE_DATA_DIR}")


if __name__ == "__main__":
    main()

