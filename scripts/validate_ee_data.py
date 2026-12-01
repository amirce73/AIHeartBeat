"""CLI validator for Electrical Engineer radar recordings (.csv, .npz, .npy, .json)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.ee_contract import parse_and_validate_ee_bytes
from app.signal.dsp import process_radar_iq


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an EE radar recording against the AI Data Contract.")
    parser.add_argument("file", type=Path, help="Path to .csv, .npz, .npy, or .json radar recording")
    parser.add_argument("--fs", type=float, default=None, help="Override sampling rate (Hz)")
    parser.add_argument("--fc", type=float, default=None, help="Override carrier frequency (Hz), e.g. 60e9")
    args = parser.parse_args()

    if not args.file.exists():
        print(f"[ERROR] File not found: {args.file}")
        return 1

    try:
        parsed = parse_and_validate_ee_bytes(
            filename=args.file.name,
            raw_bytes=args.file.read_bytes(),
            fs_override=args.fs,
            fc_override=args.fc,
        )
        dsp = process_radar_iq(
            parsed["i_raw"],
            parsed["q_raw"],
            fs_hz=parsed["fs_hz"],
            carrier_freq_hz=parsed["carrier_freq_hz"],
        )
    except Exception as exc:
        print(f"[FAILED] Contract validation failed: {exc}")
        return 1

    print("=" * 60)
    print(f"EE DATA CONTRACT VALIDATION: PASSED ({args.file.name})")
    print("=" * 60)
    print(f"Samples          : {len(parsed['i_raw'])}")
    print(f"Sampling Rate    : {parsed['fs_hz']} Hz")
    print(f"Carrier Freq     : {parsed['carrier_freq_hz'] / 1e9:.2f} GHz")
    print(f"Duration         : {len(parsed['i_raw']) / parsed['fs_hz']:.2f} s")
    print(f"Input Mode       : {parsed['input_mode']}")
    print(f"Circle Fit       : cx={dsp['circle_fit']['cx']:.4f}, cy={dsp['circle_fit']['cy']:.4f}, r={dsp['circle_fit']['radius']:.4f}")
    print(f"DSP Baseline     : HR={dsp['baseline']['hr_bpm_fft']:.1f} BPM | RR={dsp['baseline']['rr_rpm_fft']:.1f} BrPM | SQI={dsp['baseline']['dsp_sqi']:.1f}%")
    if parsed["ground_truth"]["hr_bpm"] or parsed["ground_truth"]["rr_rpm"]:
        print(f"Ground Truth     : HR={parsed['ground_truth']['hr_bpm']} BPM | RR={parsed['ground_truth']['rr_rpm']} BrPM")
    if parsed["warnings"]:
        print("\nWarnings:")
        for w in parsed["warnings"]:
            print(f"  - {w}")
    else:
        print("\nWarnings         : None (Clean EE signal!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

