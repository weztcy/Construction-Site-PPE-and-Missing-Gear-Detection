from __future__ import annotations

import argparse
import json
import sys

from src.audit import run_audit
from src.config import get_runtime_info, load_config
from src.evaluate import run_evaluate
from src.predict import run_predict
from src.prepare import run_prepare
from src.train import run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Construction Site PPE and Missing Gear Detection CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("inventory", help="Print Python/hardware/framework inventory")
    p_env.add_argument("--config", default="configs/project.yaml")

    p_audit = sub.add_parser("audit", help="Audit raw dataset and manifests")
    p_audit.add_argument("--config", required=True)

    p_prep = sub.add_parser("prepare", help="Create deterministic grouped splits and prepared dataset")
    p_prep.add_argument("--config", required=True)

    p_train = sub.add_parser("train", help="Train smoke test, baseline, or variant model")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--experiment", required=True)
    p_train.add_argument("--run-id", required=True)
    p_train.add_argument("--smoke-test", action="store_true")
    p_train.add_argument("--resume", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate on validation or holdout")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--phase", required=True, choices=["validation", "holdout"])
    p_eval.add_argument("--runs", nargs="*", default=None)
    p_eval.add_argument("--protocol", default=None)

    p_pred = sub.add_parser("predict", help="Run inference using frozen protocol.json")
    p_pred.add_argument("--protocol", required=True)
    p_pred.add_argument("--input", required=True)
    p_pred.add_argument("--output", required=True)
    p_pred.add_argument("--conf", type=float, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inventory":
        print(json.dumps(get_runtime_info(), indent=2))
        return 0

    if args.command == "audit":
        cfg = load_config(args.config)
        res = run_audit(cfg)
        print(json.dumps({k: res[k] for k in ("total_images_valid", "total_boxes_valid", "repaired_box_count", "issue_summary")}, indent=2))
        return 0

    if args.command == "prepare":
        cfg = load_config(args.config)
        res = run_prepare(cfg)
        print(json.dumps({k: res[k] for k in ("splits_csv_sha256", "split_image_counts", "split_box_counts", "leak_exclusions", "cross_split_group_leaks")}, indent=2))
        return 0

    if args.command == "train":
        cfg = load_config(args.config)
        res = run_train(
            cfg,
            experiment=args.experiment,
            run_id=args.run_id,
            smoke_test=args.smoke_test,
            resume=args.resume,
        )
        print(json.dumps({k: res[k] for k in ("run_id", "experiment", "smoke_test", "imgsz_actual", "batch_actual", "epochs_completed", "best_checkpoint")}, indent=2))
        return 0

    if args.command == "evaluate":
        cfg = load_config(args.config)
        res = run_evaluate(cfg, phase=args.phase, runs=args.runs, protocol_path=args.protocol)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "predict":
        res = run_predict(
            protocol_path=args.protocol,
            input_path=args.input,
            output_dir=args.output,
            conf_override=args.conf,
        )
        print(json.dumps({k: res[k] for k in ("status", "total_files", "success_count", "error_count")}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
