"""Train or fine-tune VitalNet-Fusion (1D ResNet-BiGRU + 2D OpenCV Spectrogram CNN).

Usage:
  # Train on physics-simulated radar dataset:
  backend\\.venv\\Scripts\\python.exe scripts/train_model.py --samples 2400 --epochs 28

  # Fine-tune on real EE dataset (.npz with iq_signal, fs_hz, carrier_freq_hz, hr_gt_bpm, rr_gt_rpm):
  backend\\.venv\\Scripts\\python.exe scripts/train_model.py --real-npz path/to/ee_dataset.npz --epochs 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import MODEL_PATH, METRICS_PATH, MODELS_DIR, STATE_CLASSES
from app.signal.simulator import SimulationParams, simulate_radar_iq
from app.ai.features import extract_model_inputs
from app.ai.model import VitalNetFusion


STATE_TO_IDX = {name: i for i, name in enumerate(STATE_CLASSES)}


class RadarVitalDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        return (
            torch.from_numpy(r["sig_1d"]),
            torch.from_numpy(r["spec_2d"]),
            torch.from_numpy(r["aux_feats"]),
            torch.tensor(r["hr_bpm"], dtype=torch.float32),
            torch.tensor(r["rr_rpm"], dtype=torch.float32),
            torch.tensor(r["sqi"], dtype=torch.float32),
            torch.tensor(r["state_idx"], dtype=torch.long),
        )


def generate_physics_dataset(n_samples: int, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    carriers = [24e9, 60e9, 77e9]
    records = []

    for idx in range(n_samples):
        mode_roll = rng.random()
        carrier = float(rng.choice(carriers))
        dc_i = float(rng.uniform(-0.8, 0.8))
        dc_q = float(rng.uniform(-0.8, 0.8))
        gain_imb = float(rng.uniform(0.95, 1.12))
        phase_imb = float(rng.uniform(-5.0, 5.0))

        if mode_roll < 0.42:
            # Normal resting
            params = SimulationParams(
                hr_bpm=float(rng.uniform(55, 98)),
                rr_rpm=float(rng.uniform(10, 21)),
                snr_db=float(rng.uniform(11, 26)),
                resp_amp_mm=float(rng.uniform(2.5, 7.5)),
                heart_amp_mm=float(rng.uniform(0.20, 0.50)),
                carrier_freq_hz=carrier,
                dc_offset_i=dc_i,
                dc_offset_q=dc_q,
                iq_gain_imbalance=gain_imb,
                iq_phase_imbalance_deg=phase_imb,
                seed=int(seed * 10000 + idx),
            )
        elif mode_roll < 0.62:
            # Elevated / Tachycardia or Bradycardia spectrum
            is_high = rng.random() > 0.3
            params = SimulationParams(
                hr_bpm=float(rng.uniform(100, 155) if is_high else rng.uniform(45, 58)),
                rr_rpm=float(rng.uniform(20, 32) if is_high else rng.uniform(9, 15)),
                snr_db=float(rng.uniform(10, 24)),
                resp_amp_mm=float(rng.uniform(3.0, 8.5)),
                heart_amp_mm=float(rng.uniform(0.22, 0.48)),
                carrier_freq_hz=carrier,
                dc_offset_i=dc_i,
                dc_offset_q=dc_q,
                iq_gain_imbalance=gain_imb,
                iq_phase_imbalance_deg=phase_imb,
                seed=int(seed * 10000 + idx),
            )
        elif mode_roll < 0.78:
            # Apnea / Shallow breathing
            params = SimulationParams(
                hr_bpm=float(rng.uniform(52, 105)),
                rr_rpm=float(rng.uniform(5.0, 9.5)),
                snr_db=float(rng.uniform(10, 24)),
                resp_amp_mm=float(rng.uniform(0.15, 0.55)),
                heart_amp_mm=float(rng.uniform(0.20, 0.45)),
                apnea_factor=float(rng.uniform(0.75, 0.96)),
                carrier_freq_hz=carrier,
                dc_offset_i=dc_i,
                dc_offset_q=dc_q,
                iq_gain_imbalance=gain_imb,
                iq_phase_imbalance_deg=phase_imb,
                seed=int(seed * 10000 + idx),
            )
        elif mode_roll < 0.91:
            # Motion artifact
            params = SimulationParams(
                hr_bpm=float(rng.uniform(60, 118)),
                rr_rpm=float(rng.uniform(11, 25)),
                snr_db=float(rng.uniform(7, 18)),
                resp_amp_mm=float(rng.uniform(2.5, 6.5)),
                heart_amp_mm=float(rng.uniform(0.20, 0.42)),
                motion_intensity=float(rng.uniform(0.50, 1.05)),
                carrier_freq_hz=carrier,
                dc_offset_i=dc_i,
                dc_offset_q=dc_q,
                iq_gain_imbalance=gain_imb,
                iq_phase_imbalance_deg=phase_imb,
                seed=int(seed * 10000 + idx),
            )
        else:
            # Low SNR noisy edge cases
            params = SimulationParams(
                hr_bpm=float(rng.uniform(52, 130)),
                rr_rpm=float(rng.uniform(9, 26)),
                snr_db=float(rng.uniform(2.0, 9.0)),
                resp_amp_mm=float(rng.uniform(1.8, 5.0)),
                heart_amp_mm=float(rng.uniform(0.15, 0.35)),
                carrier_freq_hz=carrier,
                dc_offset_i=dc_i,
                dc_offset_q=dc_q,
                iq_gain_imbalance=gain_imb,
                iq_phase_imbalance_deg=phase_imb,
                seed=int(seed * 10000 + idx),
            )

        sim = simulate_radar_iq(params)
        gt = sim["ground_truth"]
        feats = extract_model_inputs(
            sim["i_raw"],
            sim["q_raw"],
            fs_hz=sim["fs_hz"],
            carrier_freq_hz=sim["carrier_freq_hz"],
            render_png=False,
        )

        # Target SQI derived from physical SNR and absence of motion burst
        snr_norm = np.clip((gt["snr_db"] - 0.0) / 24.0, 0.0, 1.0)
        motion_pen = 38.0 * min(gt["motion_intensity"], 1.0)
        target_sqi = float(np.clip(22.0 + 75.0 * snr_norm - motion_pen, 8.0, 98.0))

        records.append(
            {
                "sig_1d": feats["sig_1d"],
                "spec_2d": feats["spec_2d"],
                "aux_feats": feats["aux_feats"],
                "hr_bpm": gt["hr_bpm"],
                "rr_rpm": gt["rr_rpm"],
                "sqi": target_sqi,
                "state_idx": STATE_TO_IDX[gt["state"]],
                "hr_fft": feats["dsp"]["baseline"]["hr_bpm_fft"],
                "rr_fft": feats["dsp"]["baseline"]["rr_rpm_fft"],
            }
        )
    return records


def load_real_npz_dataset(npz_path: Path) -> list[dict]:
    data = np.load(npz_path, allow_pickle=False)
    iq_arr = np.asarray(data["iq_signal"])
    if iq_arr.ndim == 1:
        iq_arr = iq_arr[np.newaxis, :]
    fs_hz = float(np.asarray(data["fs_hz"]).item()) if "fs_hz" in data else 50.0
    fc_hz = float(np.asarray(data["carrier_freq_hz"]).item()) if "carrier_freq_hz" in data else 60e9
    hr_arr = np.asarray(data["hr_gt_bpm"], dtype=np.float32).ravel()
    rr_arr = np.asarray(data["rr_gt_rpm"], dtype=np.float32).ravel()

    records = []
    for idx in range(len(iq_arr)):
        iq = iq_arr[idx]
        feats = extract_model_inputs(
            np.real(iq), np.imag(iq), fs_hz=fs_hz, carrier_freq_hz=fc_hz, render_png=False
        )
        hr_val = float(hr_arr[idx])
        rr_val = float(rr_arr[idx])
        state_idx = STATE_TO_IDX["Elevated / Tachycardia"] if hr_val >= 100 or rr_val >= 22 else STATE_TO_IDX["Normal"]
        records.append(
            {
                "sig_1d": feats["sig_1d"],
                "spec_2d": feats["spec_2d"],
                "aux_feats": feats["aux_feats"],
                "hr_bpm": hr_val,
                "rr_rpm": rr_val,
                "sqi": float(feats["dsp"]["baseline"]["dsp_sqi"]),
                "state_idx": state_idx,
                "hr_fft": feats["dsp"]["baseline"]["hr_bpm_fft"],
                "rr_fft": feats["dsp"]["baseline"]["rr_rpm_fft"],
            }
        )
    return records


def train(args: argparse.Namespace) -> None:
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[VitalNet-Fusion] Device: {device}")

    if args.real_npz:
        print(f"[VitalNet-Fusion] Loading real EE dataset from {args.real_npz} ...")
        all_records = load_real_npz_dataset(Path(args.real_npz))
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(all_records))
        split = int(0.8 * len(all_records))
        train_records = [all_records[i] for i in perm[:split]]
        val_records = [all_records[i] for i in perm[split:]]
    else:
        n_val = max(240, int(round(args.samples * 0.2)))
        print(f"[VitalNet-Fusion] Generating {args.samples} train + {n_val} val physics radar windows...")
        train_records = generate_physics_dataset(args.samples, seed=args.seed)
        val_records = generate_physics_dataset(n_val, seed=args.seed + 777)

    train_loader = DataLoader(RadarVitalDataset(train_records), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(RadarVitalDataset(val_records), batch_size=args.batch_size, shuffle=False)

    model = VitalNetFusion().to(device)
    if args.real_npz and MODEL_PATH.exists():
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print("[VitalNet-Fusion] Loaded pretrained weights for real-data fine-tuning.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-5)

    reg_loss_fn = nn.SmoothL1Loss(beta=1.5)
    cls_loss_fn = nn.CrossEntropyLoss()

    fft_hr_mae = float(np.mean([abs(r["hr_fft"] - r["hr_bpm"]) for r in val_records]))
    fft_rr_mae = float(np.mean([abs(r["rr_fft"] - r["rr_rpm"]) for r in val_records]))
    print(f"[Baseline FFT on Val] HR MAE: {fft_hr_mae:.2f} BPM | RR MAE: {fft_rr_mae:.2f} BrPM")

    best_score = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for s1, s2, ax, hr_gt, rr_gt, sqi_gt, st_gt in train_loader:
            s1, s2, ax = s1.to(device), s2.to(device), ax.to(device)
            hr_gt, rr_gt, sqi_gt, st_gt = hr_gt.to(device), rr_gt.to(device), sqi_gt.to(device), st_gt.to(device)

            optimizer.zero_grad()
            out = model(s1, s2, ax)
            loss_hr = reg_loss_fn(out["hr_bpm"], hr_gt)
            loss_rr = reg_loss_fn(out["rr_rpm"], rr_gt)
            loss_sqi = reg_loss_fn(out["sqi"], sqi_gt) * 0.25
            loss_cls = cls_loss_fn(out["state_logits"], st_gt) * 4.0
            loss = loss_hr + 1.4 * loss_rr + loss_sqi + loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()

        # Validation
        model.eval()
        hr_errs, rr_errs, sqi_errs = [], [], []
        correct, total = 0, 0
        val_losses = []
        with torch.no_grad():
            for s1, s2, ax, hr_gt, rr_gt, sqi_gt, st_gt in val_loader:
                s1, s2, ax = s1.to(device), s2.to(device), ax.to(device)
                hr_gt, rr_gt, sqi_gt, st_gt = hr_gt.to(device), rr_gt.to(device), sqi_gt.to(device), st_gt.to(device)
                out = model(s1, s2, ax)
                vloss = (
                    reg_loss_fn(out["hr_bpm"], hr_gt)
                    + 1.4 * reg_loss_fn(out["rr_rpm"], rr_gt)
                    + 0.25 * reg_loss_fn(out["sqi"], sqi_gt)
                    + 4.0 * cls_loss_fn(out["state_logits"], st_gt)
                )
                val_losses.append(float(vloss.item()))
                hr_errs.extend(torch.abs(out["hr_bpm"] - hr_gt).cpu().numpy().tolist())
                rr_errs.extend(torch.abs(out["rr_rpm"] - rr_gt).cpu().numpy().tolist())
                sqi_errs.extend(torch.abs(out["sqi"] - sqi_gt).cpu().numpy().tolist())
                preds = torch.argmax(out["state_logits"], dim=-1)
                correct += int((preds == st_gt).sum().item())
                total += int(st_gt.numel())

        val_hr_mae = float(np.mean(hr_errs))
        val_rr_mae = float(np.mean(rr_errs))
        val_hr_rmse = float(np.sqrt(np.mean(np.square(hr_errs))))
        val_rr_rmse = float(np.sqrt(np.mean(np.square(rr_errs))))
        val_acc = float(correct / max(total, 1))
        score = val_hr_mae + 2.0 * val_rr_mae

        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_losses)), 4),
            "val_loss": round(float(np.mean(val_losses)), 4),
            "val_hr_mae_bpm": round(val_hr_mae, 3),
            "val_rr_mae_rpm": round(val_rr_mae, 3),
            "val_hr_rmse_bpm": round(val_hr_rmse, 3),
            "val_rr_rmse_rpm": round(val_rr_rmse, 3),
            "val_state_acc": round(val_acc, 4),
        }
        history.append(row)

        if score < best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_hr_mae_bpm": round(val_hr_mae, 3),
                    "val_rr_mae_rpm": round(val_rr_mae, 3),
                    "val_state_acc": round(val_acc, 4),
                    "state_classes": STATE_CLASSES,
                    "source": "real_npz" if args.real_npz else "physics_sim",
                },
                MODEL_PATH,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"TrainLoss {row['train_loss']:.3f} | ValLoss {row['val_loss']:.3f} | "
                f"HR MAE {val_hr_mae:.2f} BPM | RR MAE {val_rr_mae:.2f} BrPM | "
                f"State Acc {val_acc*100:.1f}%"
            )

    best_row = min(history, key=lambda r: r["val_hr_mae_bpm"] + 2.0 * r["val_rr_mae_rpm"])
    metrics_payload = {
        "model_name": "VitalNet-Fusion (1D ResNet-BiGRU + 2D OpenCV Spectrogram CNN)",
        "param_count": sum(p.numel() for p in model.parameters()),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "training_time_sec": round(time.time() - t_start, 2),
        "device": str(device),
        "best_epoch": best_row["epoch"],
        "best_metrics": best_row,
        "fft_baseline_val": {
            "hr_mae_bpm": round(fft_hr_mae, 3),
            "rr_mae_rpm": round(fft_rr_mae, 3),
        },
        "history": history,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved best checkpoint to {MODEL_PATH}")
    print(f"Saved training metrics to {METRICS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VitalNet-Fusion Radar Vital Signs Model")
    parser.add_argument("--samples", type=int, default=2000, help="Number of training windows")
    parser.add_argument("--epochs", type=int, default=24, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--real-npz", type=str, default=None, help="Optional real EE .npz dataset for fine-tuning")
    train(parser.parse_args())
