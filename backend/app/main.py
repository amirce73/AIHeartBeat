"""FastAPI Backend & WebSocket Telemetry Server for Radar Vital Signs AI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import (
    DEFAULT_CARRIER_FREQ_HZ,
    DEFAULT_FS_HZ,
    DEFAULT_WINDOW_SAMPLES,
    PROJECT_ROOT,
    SAMPLE_DATA_DIR,
    STATE_CLASSES,
)
from app.schemas.ee_contract import SimulationRequest, parse_and_validate_ee_bytes
from app.signal.simulator import SimulationParams, preset_params, simulate_radar_iq
from app.ai.inference import engine


app = FastAPI(
    title="PulseRadar AI — Vital Signs Radar & Deep Learning API",
    description="RF/DSP + OpenCV Spectrogram + VitalNet-Fusion PyTorch inference & live telemetry server.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(engine.device),
        "model_loaded": engine.model_loaded,
        "checkpoint_meta": engine.checkpoint_meta,
        "state_classes": STATE_CLASSES,
    }


@app.get("/api/model/metrics")
def get_model_metrics() -> dict[str, Any]:
    metrics = engine.get_training_metrics()
    if metrics is None:
        return {"trained": False, "message": "Model not trained yet. Run scripts/train_model.py."}
    return {"trained": True, **metrics}


@app.get("/api/ee-spec")
def get_ee_specification() -> dict[str, Any]:
    """Structured Electrical Engineer prerequisite specification & sample file list."""
    samples = []
    if SAMPLE_DATA_DIR.exists():
        for p in sorted(SAMPLE_DATA_DIR.iterdir()):
            if p.is_file():
                samples.append({"name": p.name, "size_bytes": p.stat().st_size})

    schema_path = PROJECT_ROOT / "schemas" / "radar_packet.schema.json"
    schema_obj = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}

    return {
        "rf_requirements": [
            {
                "key": "carrier_freq_hz",
                "label": "Carrier Frequency (f_c)",
                "recommended": "60 GHz or 77 GHz (24 GHz supported)",
                "reason": "Sets wavelength lambda = c / f_c to scale phase delta into chest displacement (mm).",
            },
            {
                "key": "fs_hz",
                "label": "Slow-Time Sampling Rate (f_s)",
                "recommended": "50 Hz (min 20 Hz, max 200 Hz)",
                "reason": "Captures cardiac harmonics up to 3 Hz cleanly with 0.1 Hz resolution over 10s.",
            },
            {
                "key": "channels",
                "label": "Baseband Channels",
                "recommended": "Complex I(t) & Q(t) (Dual-channel)",
                "reason": "Eliminates null-point phase fading and enables Taubin DC clutter circle fitting + DACM.",
            },
            {
                "key": "window_sec",
                "label": "Minimum Continuous Window",
                "recommended": "10 - 20 seconds per recording",
                "reason": "Ensures >= 0.1 Hz spectral separation between respiration harmonics and heartbeat.",
            },
            {
                "key": "ground_truth",
                "label": "Reference Ground Truth (For Training)",
                "recommended": "Synchronized ECG/PPG BPM + Resp Belt BrPM (±0.5s sync)",
                "reason": "Required only when collecting real data to fine-tune VitalNet-Fusion.",
            },
        ],
        "accepted_formats": [".csv", ".npz", ".npy", ".json", "WebSocket JSON (ingest_iq)"],
        "json_schema": schema_obj,
        "sample_files": samples,
    }


@app.get("/api/samples/{filename}")
def download_sample_file(filename: str):
    safe_name = Path(filename).name
    target = SAMPLE_DATA_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found")
    return FileResponse(path=target, filename=safe_name)


@app.post("/api/analyze/simulate")
def analyze_simulation(req: SimulationRequest) -> dict[str, Any]:
    """Generate a physics-simulated radar recording and run full DSP + OpenCV + AI inference."""
    valid_scenarios = {"normal", "bradycardia", "tachycardia", "apnea", "motion_artifact", "low_snr"}
    scenario = req.scenario if req.scenario in valid_scenarios else "normal"
    params: SimulationParams = preset_params(scenario, seed=req.seed)  # type: ignore[arg-type]

    if req.hr_bpm is not None:
        params.hr_bpm = req.hr_bpm
    if req.rr_rpm is not None:
        params.rr_rpm = req.rr_rpm
    if req.snr_db is not None:
        params.snr_db = req.snr_db
    if req.motion_intensity is not None:
        params.motion_intensity = req.motion_intensity
    if req.apnea_factor is not None:
        params.apnea_factor = req.apnea_factor
    params.carrier_freq_hz = req.carrier_freq_hz

    sim = simulate_radar_iq(params)
    result = engine.analyze(
        i_raw=sim["i_raw"],
        q_raw=sim["q_raw"],
        fs_hz=sim["fs_hz"],
        carrier_freq_hz=sim["carrier_freq_hz"],
        render_png=True,
    )
    gt = sim["ground_truth"]
    result["ground_truth"] = {
        "hr_bpm": round(gt["hr_bpm"], 1),
        "rr_rpm": round(gt["rr_rpm"], 1),
        "state": gt["state"],
        "snr_db": round(gt["snr_db"], 1),
    }
    result["source"] = f"physics_simulator:{scenario}"
    return result


@app.post("/api/analyze/upload")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
    fs_hz: float | None = Form(default=None),
    carrier_freq_hz: float | None = Form(default=None),
) -> dict[str, Any]:
    """Upload an EE radar file (.csv, .npz, .npy, .json), validate contract, and run AI analysis."""
    raw_bytes = await file.read()
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")

    try:
        parsed = parse_and_validate_ee_bytes(
            filename=file.filename or "upload.csv",
            raw_bytes=raw_bytes,
            fs_override=fs_hz,
            fc_override=carrier_freq_hz,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Analyze last 10-15s window (or full recording if <= 15s) for crisp inference
    max_samples = int(round(15.0 * parsed["fs_hz"]))
    i_sig = parsed["i_raw"][-max_samples:]
    q_sig = parsed["q_raw"][-max_samples:]

    result = engine.analyze(
        i_raw=i_sig,
        q_raw=q_sig,
        fs_hz=parsed["fs_hz"],
        carrier_freq_hz=parsed["carrier_freq_hz"],
        render_png=True,
    )
    result["contract_validation"] = {
        "passed": parsed["validation_passed"],
        "input_mode": parsed["input_mode"],
        "warnings": parsed["warnings"],
        "filename": file.filename,
        "total_samples_in_file": int(len(parsed["i_raw"])),
    }
    if parsed["ground_truth"]["hr_bpm"] is not None or parsed["ground_truth"]["rr_rpm"] is not None:
        result["ground_truth"] = parsed["ground_truth"]
    result["source"] = f"uploaded_file:{file.filename}"
    return result


@app.post("/api/reload-model")
def reload_model() -> dict[str, Any]:
    loaded = engine.load_checkpoint()
    return {"model_loaded": loaded, "checkpoint_meta": engine.checkpoint_meta}


@app.websocket("/ws/live-radar")
async def live_radar_websocket(websocket: WebSocket) -> None:
    """Real-time sliding-window radar vital signs WebSocket.

    Supports two modes:
    1. 'simulator' (default): Continuously streams physics-accurate I/Q chunks and runs sliding-window AI.
    2. 'external_iq': Accepts live {'type': 'ingest_iq', 'samples': [{'i':..., 'q':...}], ...} from EE hardware.
    """
    await websocket.accept()

    state: dict[str, Any] = {
        "mode": "simulator",
        "paused": False,
        "scenario": "normal",
        "hr_bpm": 72.0,
        "rr_rpm": 16.0,
        "snr_db": 18.0,
        "motion_intensity": 0.0,
        "apnea_factor": 0.0,
        "carrier_freq_hz": DEFAULT_CARRIER_FREQ_HZ,
        "fs_hz": DEFAULT_FS_HZ,
        "tick": 0,
    }

    # Ring buffer holding 10s of live I/Q samples (500 samples @ 50Hz)
    buf_len = DEFAULT_WINDOW_SAMPLES
    i_buf = np.zeros(buf_len, dtype=np.float64)
    q_buf = np.zeros(buf_len, dtype=np.float64)
    filled = 0

    # Prime initial buffer with 10s of clean physics signal so dashboard is alive immediately
    init_sim = simulate_radar_iq(
        SimulationParams(
            hr_bpm=state["hr_bpm"],
            rr_rpm=state["rr_rpm"],
            snr_db=state["snr_db"],
            carrier_freq_hz=state["carrier_freq_hz"],
            duration_sec=10.0,
            fs_hz=state["fs_hz"],
            seed=7,
        )
    )
    i_buf[:] = init_sim["i_raw"][:buf_len]
    q_buf[:] = init_sim["q_raw"][:buf_len]
    filled = buf_len

    phase_acc_r = 0.0
    phase_acc_h = 0.0

    async def receiver_loop() -> None:
        nonlocal i_buf, q_buf, filled
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "configure":
                for key in ("scenario", "hr_bpm", "rr_rpm", "snr_db", "motion_intensity", "apnea_factor", "carrier_freq_hz", "paused", "mode"):
                    if key in msg and msg[key] is not None:
                        state[key] = msg[key]
                if "scenario" in msg and msg.get("apply_preset", True):
                    p = preset_params(state["scenario"])
                    state["hr_bpm"] = round(p.hr_bpm, 1)
                    state["rr_rpm"] = round(p.rr_rpm, 1)
                    state["snr_db"] = round(p.snr_db, 1)
                    state["motion_intensity"] = round(p.motion_intensity, 2)
                    state["apnea_factor"] = round(p.apnea_factor, 2)
            elif mtype == "ingest_iq":
                state["mode"] = "external_iq"
                if "fs_hz" in msg:
                    state["fs_hz"] = float(msg["fs_hz"])
                if "carrier_freq_hz" in msg:
                    state["carrier_freq_hz"] = float(msg["carrier_freq_hz"])
                samples = msg.get("samples", [])
                if samples:
                    new_i = np.array([float(s["i"]) for s in samples], dtype=np.float64)
                    new_q = np.array([float(s["q"]) for s in samples], dtype=np.float64)
                    k = len(new_i)
                    if k >= buf_len:
                        i_buf[:] = new_i[-buf_len:]
                        q_buf[:] = new_q[-buf_len:]
                    else:
                        i_buf = np.roll(i_buf, -k)
                        q_buf = np.roll(q_buf, -k)
                        i_buf[-k:] = new_i
                        q_buf[-k:] = new_q
                    filled = min(buf_len, filled + k)

    recv_task = asyncio.create_task(receiver_loop())
    rng = np.random.default_rng(1234)

    try:
        while True:
            if not state["paused"]:
                state["tick"] += 1
                if state["mode"] == "simulator":
                    # Advance continuous 0.2s chunk (10 samples @ 50 Hz) with smooth phase continuity
                    chunk_n = 10
                    fs = state["fs_hz"]
                    dt = 1.0 / fs
                    t_chunk = np.arange(chunk_n) * dt
                    f_r = state["rr_rpm"] / 60.0
                    f_h = state["hr_bpm"] / 60.0

                    resp_amp = 4.2 * (1.0 - 0.85 * float(state["apnea_factor"]))
                    x_r = resp_amp * (
                        np.sin(2 * np.pi * f_r * t_chunk + phase_acc_r)
                        + 0.28 * np.sin(4 * np.pi * f_r * t_chunk + 2 * phase_acc_r + 0.4)
                    )
                    x_h = 0.34 * (
                        np.sin(2 * np.pi * f_h * t_chunk + phase_acc_h)
                        + 0.32 * np.sin(4 * np.pi * f_h * t_chunk + 2 * phase_acc_h + 0.6)
                    )
                    phase_acc_r = (phase_acc_r + 2 * np.pi * f_r * chunk_n * dt) % (2 * np.pi)
                    phase_acc_h = (phase_acc_h + 2 * np.pi * f_h * chunk_n * dt) % (2 * np.pi)

                    x_m = 0.0
                    if float(state["motion_intensity"]) > 0.08 and rng.random() < 0.25:
                        x_m = float(state["motion_intensity"]) * rng.normal(0.0, 2.8, size=chunk_n)

                    disp_m = (x_r + x_h + x_m) * 1e-3
                    lam = 299_792_458.0 / float(state["carrier_freq_hz"])
                    phi = (4.0 * np.pi / lam) * disp_m + 0.7
                    snr_lin = 10.0 ** (float(state["snr_db"]) / 10.0)
                    noise_std = np.sqrt(1.0 / (2.0 * snr_lin + 1e-9))

                    new_i = 0.85 * np.cos(phi) + 0.35 + rng.normal(0.0, noise_std, size=chunk_n)
                    new_q = 0.89 * np.sin(phi + 0.05) - 0.22 + rng.normal(0.0, noise_std, size=chunk_n)

                    i_buf = np.roll(i_buf, -chunk_n)
                    q_buf = np.roll(q_buf, -chunk_n)
                    i_buf[-chunk_n:] = new_i
                    q_buf[-chunk_n:] = new_q

                if filled >= 100:
                    # Render OpenCV PNG every 3 ticks (~0.6s) to keep WebSocket ultra snappy
                    render_png = (state["tick"] % 3 == 1)
                    analysis = engine.analyze(
                        i_raw=i_buf,
                        q_raw=q_buf,
                        fs_hz=float(state["fs_hz"]),
                        carrier_freq_hz=float(state["carrier_freq_hz"]),
                        render_png=render_png,
                        downsample_points=180,
                    )
                    payload = {
                        "type": "telemetry",
                        "tick": state["tick"],
                        "mode": state["mode"],
                        "config": {
                            "scenario": state["scenario"],
                            "target_hr_bpm": state["hr_bpm"],
                            "target_rr_rpm": state["rr_rpm"],
                            "snr_db": state["snr_db"],
                            "carrier_freq_hz": state["carrier_freq_hz"],
                        },
                        **analysis,
                    }
                    await websocket.send_text(json.dumps(payload))

            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()

