"""EE Data Contract schemas, file parsers (.csv, .npz, .npy, .json), and diagnostics."""

from __future__ import annotations

import csv
import io
import json
import numpy as np
from pydantic import BaseModel, Field

from app.config import DEFAULT_FS_HZ, DEFAULT_CARRIER_FREQ_HZ, SPEED_OF_LIGHT_MPS


class SimulationRequest(BaseModel):
    scenario: str = Field(default="normal")
    hr_bpm: float | None = Field(default=None, ge=35, le=200)
    rr_rpm: float | None = Field(default=None, ge=4, le=45)
    snr_db: float | None = Field(default=None, ge=-5, le=40)
    carrier_freq_hz: float = Field(default=DEFAULT_CARRIER_FREQ_HZ, ge=1e9, le=150e9)
    motion_intensity: float | None = Field(default=None, ge=0.0, le=1.5)
    apnea_factor: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None


def parse_and_validate_ee_bytes(
    filename: str,
    raw_bytes: bytes,
    fs_override: float | None = None,
    fc_override: float | None = None,
) -> dict:
    """Parse CSV, NPZ, NPY, or JSON radar recording and validate against EE Contract."""
    lower = filename.lower()
    fs_hz = fs_override or DEFAULT_FS_HZ
    carrier_freq_hz = fc_override or DEFAULT_CARRIER_FREQ_HZ
    hr_gt = None
    rr_gt = None
    input_mode = "iq"
    warnings: list[str] = []

    if lower.endswith(".csv"):
        text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("Empty CSV file or missing header row.")
        fields = {f.strip().lower(): f for f in reader.fieldnames}
        rows = list(reader)
        if len(rows) < 60:
            raise ValueError(f"Recording too short ({len(rows)} samples). Need at least 60 samples.")

        if "timestamp_s" in fields and fs_override is None:
            ts = [float(r[fields["timestamp_s"]]) for r in rows]
            dt = np.diff(ts)
            dt_pos = dt[dt > 0]
            if dt_pos.size > 0:
                fs_hz = float(round(1.0 / np.median(dt_pos), 2))

        if "i_raw" in fields and "q_raw" in fields:
            i_raw = np.array([float(r[fields["i_raw"]]) for r in rows], dtype=np.float64)
            q_raw = np.array([float(r[fields["q_raw"]]) for r in rows], dtype=np.float64)
        elif "i" in fields and "q" in fields:
            i_raw = np.array([float(r[fields["i"]]) for r in rows], dtype=np.float64)
            q_raw = np.array([float(r[fields["q"]]) for r in rows], dtype=np.float64)
        elif "phase_rad" in fields:
            phase = np.array([float(r[fields["phase_rad"]]) for r in rows], dtype=np.float64)
            i_raw = np.cos(phase)
            q_raw = np.sin(phase)
            input_mode = "phase_rad"
            warnings.append("Converted unwrapped phase_rad to synthetic unit-circle I/Q.")
        elif "displacement_mm" in fields:
            disp_m = np.array([float(r[fields["displacement_mm"]]) for r in rows], dtype=np.float64) * 1e-3
            lam = SPEED_OF_LIGHT_MPS / carrier_freq_hz
            phase = (4.0 * np.pi / lam) * disp_m
            i_raw = np.cos(phase)
            q_raw = np.sin(phase)
            input_mode = "displacement_mm"
            warnings.append("Converted displacement_mm to unit-circle I/Q using carrier frequency.")
        else:
            raise ValueError(
                "CSV must contain either (i_raw, q_raw), (i, q), phase_rad, or displacement_mm columns."
            )

        if "ecg_bpm_gt" in fields:
            vals = [float(r[fields["ecg_bpm_gt"]]) for r in rows if r[fields["ecg_bpm_gt"]] != ""]
            if vals:
                hr_gt = float(np.median(vals))
        if "resp_rpm_gt" in fields:
            vals = [float(r[fields["resp_rpm_gt"]]) for r in rows if r[fields["resp_rpm_gt"]] != ""]
            if vals:
                rr_gt = float(np.median(vals))

    elif lower.endswith(".npz"):
        data = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        if "fs_hz" in data and fs_override is None:
            fs_hz = float(np.asarray(data["fs_hz"]).item())
        if "carrier_freq_hz" in data and fc_override is None:
            carrier_freq_hz = float(np.asarray(data["carrier_freq_hz"]).item())
        if "iq_signal" in data:
            iq = np.asarray(data["iq_signal"])
            if iq.ndim == 2:
                iq = iq[0]
            i_raw = np.real(iq).astype(np.float64)
            q_raw = np.imag(iq).astype(np.float64)
        elif "i_raw" in data and "q_raw" in data:
            i_raw = np.asarray(data["i_raw"], dtype=np.float64).ravel()
            q_raw = np.asarray(data["q_raw"], dtype=np.float64).ravel()
        else:
            raise ValueError("NPZ must contain 'iq_signal' (complex) or 'i_raw' + 'q_raw'.")
        if "hr_gt_bpm" in data:
            hr_gt = float(np.median(data["hr_gt_bpm"]))
        if "rr_gt_rpm" in data:
            rr_gt = float(np.median(data["rr_gt_rpm"]))

    elif lower.endswith(".npy"):
        arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        if np.iscomplexobj(arr):
            arr = arr.ravel()
            i_raw = np.real(arr).astype(np.float64)
            q_raw = np.imag(arr).astype(np.float64)
        elif arr.ndim == 2 and arr.shape[0] == 2:
            i_raw, q_raw = arr[0].astype(np.float64), arr[1].astype(np.float64)
        elif arr.ndim == 2 and arr.shape[1] == 2:
            i_raw, q_raw = arr[:, 0].astype(np.float64), arr[:, 1].astype(np.float64)
        else:
            raise ValueError("NPY must be complex1D or real 2D with shape (2, N) or (N, 2).")

    elif lower.endswith(".json"):
        payload = json.loads(raw_bytes.decode("utf-8"))
        meta = payload.get("metadata", {})
        if fs_override is None and "fs_hz" in meta:
            fs_hz = float(meta["fs_hz"])
        if fc_override is None and "carrier_freq_hz" in meta:
            carrier_freq_hz = float(meta["carrier_freq_hz"])
        if "i_raw" in payload and "q_raw" in payload:
            i_raw = np.asarray(payload["i_raw"], dtype=np.float64)
            q_raw = np.asarray(payload["q_raw"], dtype=np.float64)
        else:
            raise ValueError("JSON must include 'i_raw' and 'q_raw' arrays.")
        hr_gt = payload.get("hr_gt_bpm")
        rr_gt = payload.get("rr_gt_rpm")
    else:
        raise ValueError("Unsupported file extension. Accepted: .csv, .npz, .npy, .json")

    # Sanitize NaN/Inf and run EE quality checks
    if i_raw.size != q_raw.size:
        raise ValueError(f"Channel length mismatch: I={i_raw.size}, Q={q_raw.size}")
    if not (np.all(np.isfinite(i_raw)) and np.all(np.isfinite(q_raw))):
        warnings.append("Detected NaN/Inf values; replaced via linear interpolation.")
        idx = np.arange(i_raw.size)
        for arr in (i_raw, q_raw):
            bad = ~np.isfinite(arr)
            if np.any(bad) and not np.all(bad):
                arr[bad] = np.interp(idx[bad], idx[~bad], arr[~bad])

    duration_s = i_raw.size / fs_hz
    if fs_hz < 15.0:
        warnings.append(f"Low sampling rate ({fs_hz} Hz). Recommended >= 20 Hz (ideal 50 Hz) for cardiac harmonics.")
    if duration_s < 8.0:
        warnings.append(f"Short recording ({duration_s:.1f}s). Recommended >= 10s for 0.1 Hz spectral resolution.")

    # Check ADC clipping / flatline
    i_std = float(np.std(i_raw))
    q_std = float(np.std(q_raw))
    if i_std < 1e-6 or q_std < 1e-6:
        warnings.append("One radar channel has near-zero variance (possible single-channel / null-point risk).")
    else:
        iq_ratio = max(i_std, q_std) / min(i_std, q_std)
        if iq_ratio > 2.2:
            warnings.append(f"High I/Q amplitude imbalance ratio ({iq_ratio:.2f}x). Check mixer gain balance.")

    return {
        "i_raw": i_raw,
        "q_raw": q_raw,
        "fs_hz": fs_hz,
        "carrier_freq_hz": carrier_freq_hz,
        "input_mode": input_mode,
        "warnings": warnings,
        "ground_truth": {"hr_bpm": hr_gt, "rr_rpm": rr_gt},
        "validation_passed": True,
    }

