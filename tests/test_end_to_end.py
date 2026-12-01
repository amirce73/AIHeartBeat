"""End-to-end verification tests for DSP, OpenCV, VitalNet-Fusion, REST API, and WebSocket."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.config import SAMPLE_DATA_DIR


def run_all_tests() -> None:
    client = TestClient(app)

    # 1. Health check
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    health = r.json()
    assert health["status"] == "ok"
    assert health["model_loaded"] is True, "Expected trained vitalnet_fusion.pt to be loaded"
    print(f"[PASS] /api/health -> model_loaded={health['model_loaded']}, device={health['device']}")

    # 2. Training metrics
    r = client.get("/api/model/metrics")
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["trained"] is True
    print(
        f"[PASS] /api/model/metrics -> best_epoch={m['best_epoch']}, "
        f"HR MAE={m['best_metrics']['val_hr_mae_bpm']} BPM, "
        f"RR MAE={m['best_metrics']['val_rr_mae_rpm']} BrPM, "
        f"Acc={m['best_metrics']['val_state_acc']*100:.1f}%"
    )

    # 3. EE Spec
    r = client.get("/api/ee-spec")
    assert r.status_code == 200, r.text
    spec = r.json()
    assert len(spec["rf_requirements"]) >= 5
    print(f"[PASS] /api/ee-spec -> {len(spec['sample_files'])} sample files available")

    # 4. Physics Simulator inference across scenarios
    for scenario in ("normal", "tachycardia", "apnea", "motion_artifact"):
        r = client.post("/api/analyze/simulate", json={"scenario": scenario, "seed": 42})
        assert r.status_code == 200, r.text
        res = r.json()
        assert res["opencv_vision"]["spectrogram_b64"].startswith("data:image/png;base64,")
        gt = res["ground_truth"]
        pred = res["predictions"]
        print(
            f"[PASS] /api/analyze/simulate ({scenario}) -> "
            f"AI(HR={pred['hr_bpm']}, RR={pred['rr_rpm']}, State={pred['state']}) vs "
            f"GT(HR={gt['hr_bpm']}, RR={gt['rr_rpm']}, State={gt['state']})"
        )

    # 5. Upload EE files (.csv, .json, .npz)
    for fname in ("sample_normal_60ghz.csv", "sample_tachycardia_24ghz.json", "sample_apnea_77ghz.npz"):
        fpath = SAMPLE_DATA_DIR / fname
        with fpath.open("rb") as f:
            r = client.post("/api/analyze/upload", files={"file": (fname, f)})
        assert r.status_code == 200, f"{fname} failed: {r.text}"
        res = r.json()
        assert res["contract_validation"]["passed"] is True
        print(
            f"[PASS] /api/analyze/upload ({fname}) -> "
            f"AI HR={res['predictions']['hr_bpm']} BPM, RR={res['predictions']['rr_rpm']} BrPM, "
            f"SQI={res['predictions']['sqi']}%"
        )

    # 6. WebSocket Live Stream (simulator + external EE ingest_iq)
    with client.websocket_connect("/ws/live-radar") as ws:
        msg1 = ws.receive_json()
        assert msg1["type"] == "telemetry"
        assert "predictions" in msg1
        ws.send_json({"type": "configure", "scenario": "tachycardia", "apply_preset": True})
        msg2 = ws.receive_json()
        assert msg2["type"] == "telemetry"
        print(
            f"[PASS] WS /ws/live-radar -> tick={msg2['tick']}, "
            f"HR={msg2['predictions']['hr_bpm']} BPM, RR={msg2['predictions']['rr_rpm']} BrPM"
        )

    print("\nALL END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()

