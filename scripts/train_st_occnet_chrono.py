#!/usr/bin/env python3
"""Chrono Hyperaccelerated Multi-Modal KinectST-OccNet v8 (16-Ch) Training & Benchmark CLI.

Runnable directly from repository root OR standalone on Linux/Colab CUDA/ROCm:
  # 1. Quick head-to-head benchmark (Baseline Eager v8 vs Chrono Full-Step CUDA/HIP Graph)
  python scripts/train_st_occnet_chrono.py --bench

  # 2. Full super-convergence training (seconds on Blackwell G4 / H100 / A100!)
  python scripts/train_st_occnet_chrono.py --out-dir exported_models

  # 3. Ultra-fast v7 (12-ch) -> v8 (16-ch) warm-start training (~4-10s on G4/H100!)
  python scripts/train_st_occnet_chrono.py --warm-start models/kinect_st_occnet_v7.onnx --real-bank /content/kinect_3d_train_bank_v8.npz

  # 4. Fast local CPU/GPU end-to-end smoke test (train + ONNX export + ORT parity check)
  python scripts/train_st_occnet_chrono.py --smoke --out-dir /tmp/chrono_smoke
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

# Support running from repo checkout (even without cv2/libusb/kononect deps!) OR standalone on Colab
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _import_chrono_trainer() -> Any:
    try:
        from kononect import chrono_trainer as mod
        return mod
    except ImportError:
        for cand in (_REPO_ROOT / "kononect" / "chrono_trainer.py", _SCRIPT_DIR / "chrono_trainer.py"):
            if cand.exists():
                spec = importlib.util.spec_from_file_location("kononect_chrono_trainer_standalone", str(cand))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[spec.name] = mod
                    spec.loader.exec_module(mod)
                    return mod
        raise


_ct = _import_chrono_trainer()
ChronoSTOccNetTrainer = _ct.ChronoSTOccNetTrainer
ChronoTrainConfig = _ct.ChronoTrainConfig
benchmark_chrono_vs_baseline = _ct.benchmark_chrono_vs_baseline
estimate_training_speedup = _ct.estimate_training_speedup
gradcheck_chrono_hip = _ct.gradcheck_chrono_hip
probe_training_device = _ct.probe_training_device


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Chrono Hyperaccelerated Training & Benchmark CLI for Multi-Modal KinectST-OccNet v8 (16-Ch)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--bench", action="store_true", help="Run Baseline Eager vs Chrono Full-Step Graph micro-benchmark")
    mode.add_argument("--smoke", action="store_true", help="Run fast end-to-end smoke train + ONNX export + ORT parity check")
    mode.add_argument("--gradcheck", action="store_true", help="Run exact finite-difference analytical gradcheck on native Chrono HIP GPU")
    mode.add_argument("--probe", action="store_true", help="Print detected GPU/CPU profile and projected Chrono speedups only")

    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "rocm", "chrono_hip", "mps", "cpu"), help="Compute device preference")
    ap.add_argument("--device-id", type=int, default=0, help="GPU index for multi-GPU hosts")
    ap.add_argument(
        "--engine",
        default="auto",
        choices=("auto", "cudagraph", "compile_graph", "compile", "chrono_hip", "eager"),
        help="Chrono execution engine (auto selects Full-Step CUDA/HIP Graph on GPU)",
    )
    ap.add_argument("--amp", default="auto", choices=("auto", "bf16", "fp16", "fp32"), help="Mixed precision dtype")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile fusion (with --bench or --engine compile_graph)")
    ap.add_argument("--no-native-packer", action="store_true", help="Disable optional NVRTC/HIPRTC fused 16-ch feature packer")
    ap.add_argument("--bank-fp16", action="store_true", help="Store synthetic bank in FP16 to halve VRAM and gather bandwidth")

    ap.add_argument("--n-syn", type=int, default=None, help="Synthetic 28-regime 48-frame sequences (auto-tuned from VRAM)")
    ap.add_argument("--n-val", type=int, default=8192, help="Synthetic held-out validation windows")
    ap.add_argument("--batch-size", type=int, default=None, help="Minibatch size (auto-tuned from VRAM)")
    ap.add_argument("--epochs", type=int, default=None, help="Training epochs (auto: 22 scratch / 12 warm-start)")
    ap.add_argument("--schedule", default="onecycle", choices=("onecycle", "cosine"), help="Learning rate schedule")
    ap.add_argument("--max-lr", type=float, default=None, help="Peak learning rate (auto: 2.8e-3 scratch / 1.2e-3 warm-start)")
    ap.add_argument("--min-lr", type=float, default=1.5e-5, help="Minimum final learning rate")
    ap.add_argument("--warmup-frac", type=float, default=0.12, help="Warmup fraction of total steps")
    ap.add_argument("--weight-decay", type=float, default=2e-4, help="AdamW weight decay")
    ap.add_argument("--grad-clip", type=float, default=2.0, help="Global L2 gradient norm clip")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="GPU EMA weight decay")
    ap.add_argument("--no-ema", action="store_true", help="Disable GPU EMA weight averaging")

    ap.add_argument("--real-bank", type=str, default=None, help="Optional real 3-cam NPZ bank (e.g. kinect_3d_train_bank_v8.npz)")
    ap.add_argument("--real-ratio", type=float, default=0.22, help="Real-window fraction per batch when --real-bank is provided")
    ap.add_argument("--warm-start", type=str, default=None, help="Optional 12-ch v7 or 16-ch v8 .pt/.onnx warm-start path")

    ap.add_argument("--out-dir", type=str, default="exported_models", help="Output directory for .pt, .onnx, and JSON report")
    ap.add_argument("--model-name", type=str, default="kinect_st_occnet_v8", help="Base filename for exported artifacts")
    ap.add_argument("--eval-every", type=int, default=4, help="Run zero-sync validation every N epochs")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    ap.add_argument("--no-onnx", action="store_true", help="Skip ONNX opset-17 export")
    ap.add_argument("--no-ort-verify", action="store_true", help="Skip ONNX Runtime parity check")
    ap.add_argument("--verify-chrono-hip", action="store_true", help="Verify exported ONNX live on ChronoSTOccNetV5HIP (AMD ROCm)")

    ap.add_argument("--bench-steps", type=int, default=40, help="Timed steps per mode in --bench")
    ap.add_argument("--bench-warmup", type=int, default=8, help="Warmup steps per mode in --bench")
    ap.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON benchmark/train summary")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress prints")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.probe:
        prof = probe_training_device(args.device, args.device_id)
        proj = estimate_training_speedup()
        payload = {"device_profile": prof.__dict__, "speedup_projections": proj}
        if not args.quiet:
            print(f"[Chrono Probe] {prof.summary()}", flush=True)
            print("\nProjected Full-Training Times (260K 28-Regime 16-Ch v8):", flush=True)
            for gpu_name, sp in proj["projected_gpus"].items():
                print(
                    f"  {gpu_name:28s} | step: {sp['baseline_step_ms']:4.1f}ms -> {sp['chrono_step_ms']:4.1f}ms "
                    f"({sp['step_speedup_x']:4.1f}x) | train: {sp['baseline_total_s']:6.1f}s -> "
                    f"{sp['chrono_scratch_s']:5.1f}s scratch / {sp['chrono_warmstart_s']:4.1f}s warm-start "
                    f"({sp['end_to_end_speedup_x']:4.1f}x E2E)",
                    flush=True,
                )
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    if args.gradcheck:
        res = gradcheck_chrono_hip(device_id=args.device_id, batch_size=args.batch_size or 4, quiet=args.quiet)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0 if res.get("passed") else 1

    if args.bench:
        res = benchmark_chrono_vs_baseline(
            device_pref=args.device,
            device_id=args.device_id,
            batch_size=args.batch_size,
            steps=args.bench_steps,
            warmup=args.bench_warmup,
            amp=args.amp,
            use_compile=args.compile,
            use_native_packer=not args.no_native_packer,
            quiet=args.quiet,
        )
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    engine = args.engine
    if args.compile and engine == "auto":
        engine = "compile_graph"

    if args.smoke:
        prof = probe_training_device(args.device, args.device_id)
        is_gpu = prof.backend in ("cuda", "rocm", "chrono_hip")
        cfg = ChronoTrainConfig(
            device=args.device,
            device_id=args.device_id,
            engine=engine,
            amp=args.amp,
            use_native_packer=not args.no_native_packer,
            bank_fp16=True if args.bank_fp16 else None,
            n_syn=args.n_syn if args.n_syn is not None else (2048 if is_gpu else 192),
            n_val_syn=min(args.n_val, 512 if is_gpu else 64),
            batch_size=args.batch_size if args.batch_size is not None else (128 if prof.backend == "chrono_hip" else (256 if is_gpu else 32)),
            epochs=args.epochs if args.epochs is not None else 2,
            schedule=args.schedule,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            warmup_frac=args.warmup_frac,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            ema_decay=args.ema_decay,
            use_ema=not args.no_ema,
            real_bank_path=args.real_bank,
            real_ratio=args.real_ratio,
            warm_start_path=args.warm_start,
            out_dir=args.out_dir,
            model_name=args.model_name,
            eval_every=1,
            seed=args.seed,
            export_onnx=not args.no_onnx,
            verify_ort=not args.no_ort_verify,
            verify_chrono_hip=args.verify_chrono_hip,
            quiet=args.quiet,
        )
    else:
        cfg = ChronoTrainConfig(
            device=args.device,
            device_id=args.device_id,
            engine=engine,
            amp=args.amp,
            use_native_packer=not args.no_native_packer,
            bank_fp16=True if args.bank_fp16 else None,
            n_syn=args.n_syn,
            n_val_syn=args.n_val,
            batch_size=args.batch_size,
            epochs=args.epochs,
            schedule=args.schedule,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            warmup_frac=args.warmup_frac,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            ema_decay=args.ema_decay,
            use_ema=not args.no_ema,
            real_bank_path=args.real_bank,
            real_ratio=args.real_ratio,
            warm_start_path=args.warm_start,
            out_dir=args.out_dir,
            model_name=args.model_name,
            eval_every=args.eval_every,
            seed=args.seed,
            export_onnx=not args.no_onnx,
            verify_ort=not args.no_ort_verify,
            verify_chrono_hip=args.verify_chrono_hip,
            quiet=args.quiet,
        )

    trainer = ChronoSTOccNetTrainer(cfg)
    report = trainer.train()
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
