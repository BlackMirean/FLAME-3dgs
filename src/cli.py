from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Head mesh pipeline CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess = subparsers.add_parser("preprocess", help="Build observation manifests.")
    preprocess.add_argument("--input-dir", required=True)
    preprocess.add_argument("--output-dir", required=True)
    preprocess.add_argument("--config", required=False)

    enrich = subparsers.add_parser("enrich", help="Enrich a processed subject manifest with masks, contours, and quality scores.")
    enrich.add_argument("--subject-dir", required=True)
    enrich.add_argument("--deca-dir", required=True)
    enrich.add_argument("--mica-dir", required=False)
    enrich.add_argument("--device", default="cpu")
    enrich.add_argument("--force", action="store_true")

    baseline = subparsers.add_parser("baseline", help="Run or prepare a baseline.")
    baseline.add_argument("--baseline", required=True, choices=["mica", "deca"])
    baseline.add_argument("--subject-dir", required=True)
    baseline.add_argument("--output-dir", required=True)

    pixel3dmm = subparsers.add_parser("pixel3dmm", help="Export a subject for Pixel3DMM and run lightweight predictions.")
    pixel3dmm.add_argument("--subject-dir", required=True)
    pixel3dmm.add_argument("--pixel3dmm-root", required=True)
    pixel3dmm.add_argument("--output-dir", required=True)
    pixel3dmm.add_argument("--deca-dir", required=False)
    pixel3dmm.add_argument("--mica-dir", required=False)
    pixel3dmm.add_argument("--device", default="cpu")
    pixel3dmm.add_argument("--crop-scale", type=float, default=1.72)
    pixel3dmm.add_argument("--output-size", type=int, default=512)
    pixel3dmm.add_argument("--prediction-types", default="uv_map,normals")
    pixel3dmm.add_argument("--uv-distance-threshold", type=float, default=0.0075)
    pixel3dmm.add_argument("--max-uv-vertices", type=int, default=1200)

    fuse = subparsers.add_parser("fuse", help="Fuse MICA and DECA outputs into a canonical mesh.")
    fuse.add_argument("--subject-dir", required=True)
    fuse.add_argument("--mica-dir", required=True)
    fuse.add_argument("--deca-dir", required=True)
    fuse.add_argument("--output-dir", required=True)

    refine = subparsers.add_parser("refine", help="Run joint refinement over fused and per-view baseline outputs.")
    refine.add_argument("--subject-dir", required=True)
    refine.add_argument("--mica-dir", required=True)
    refine.add_argument("--deca-dir", required=True)
    refine.add_argument("--fusion-dir", required=True)
    refine.add_argument("--output-dir", required=True)
    refine.add_argument("--deca-root", required=True)
    refine.add_argument("--pixel3dmm-dir", required=False)
    refine.add_argument("--device", default="cpu")
    refine.add_argument("--warmup-steps", type=int, default=60)
    refine.add_argument("--joint-steps", type=int, default=140)
    refine.add_argument("--silhouette-weight-scale", type=float, default=0.0)

    enhance = subparsers.add_parser("enhance", help="Build a conservative geometry enhancement layer on top of refined mesh.")
    enhance.add_argument("--subject-dir", required=True)
    enhance.add_argument("--mica-dir", required=True)
    enhance.add_argument("--deca-dir", required=True)
    enhance.add_argument("--refined-dir", required=True)
    enhance.add_argument("--output-dir", required=True)
    enhance.add_argument("--clip-mm", type=float, default=None)
    enhance.add_argument("--smoothing-iterations", type=int, default=None)
    enhance.add_argument("--smoothing-alpha", type=float, default=0.38)
    enhance.add_argument("--enhancement-strength", type=float, default=0.82)

    evaluate = subparsers.add_parser("eval", help="Build a report over experiments.")
    evaluate.add_argument("--experiments-dir", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--config", required=False)

    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.command == "preprocess":
        from src.preprocess.pipeline import run_preprocess

        run_preprocess(
            input_dir=Path(args.input_dir),
            output_dir=Path(args.output_dir),
            config_path=Path(args.config) if args.config else None,
        )
        return 0

    if args.command == "baseline":
        from src.baselines.runner import run_baseline_entrypoint

        run_baseline_entrypoint(
            baseline_name=args.baseline,
            subject_dir=Path(args.subject_dir),
            output_dir=Path(args.output_dir),
        )
        return 0

    if args.command == "pixel3dmm":
        from src.baselines.pixel3dmm_custom import _parse_prediction_types, run_pixel3dmm_pipeline

        run_pixel3dmm_pipeline(
            subject_dir=Path(args.subject_dir),
            pixel3dmm_root=Path(args.pixel3dmm_root),
            output_dir=Path(args.output_dir),
            deca_dir=Path(args.deca_dir) if args.deca_dir else None,
            mica_dir=Path(args.mica_dir) if args.mica_dir else None,
            device=args.device,
            crop_scale=args.crop_scale,
            output_size=args.output_size,
            prediction_types=_parse_prediction_types(args.prediction_types),
            uv_distance_threshold=args.uv_distance_threshold,
            max_uv_vertices=args.max_uv_vertices,
        )
        return 0

    if args.command == "enrich":
        from src.preprocess.enrich import enrich_subject_manifest

        enrich_subject_manifest(
            subject_dir=Path(args.subject_dir),
            deca_dir=Path(args.deca_dir),
            mica_dir=Path(args.mica_dir) if args.mica_dir else None,
            force=bool(args.force),
            landmark_device=args.device,
        )
        return 0

    if args.command == "eval":
        from src.evaluation.report import build_experiment_report

        build_experiment_report(
            experiments_dir=Path(args.experiments_dir),
            output_dir=Path(args.output_dir),
            config_path=Path(args.config) if args.config else None,
        )
        return 0

    if args.command == "fuse":
        from src.fitting.fusion import run_fusion

        run_fusion(
            subject_dir=Path(args.subject_dir),
            mica_dir=Path(args.mica_dir),
            deca_dir=Path(args.deca_dir),
            output_dir=Path(args.output_dir),
        )
        return 0

    if args.command == "refine":
        from src.fitting.refinement import run_refinement

        run_refinement(
            subject_dir=Path(args.subject_dir),
            mica_dir=Path(args.mica_dir),
            deca_dir=Path(args.deca_dir),
            fusion_dir=Path(args.fusion_dir),
            output_dir=Path(args.output_dir),
            deca_root=Path(args.deca_root),
            pixel3dmm_dir=Path(args.pixel3dmm_dir) if args.pixel3dmm_dir else None,
            device=args.device,
            warmup_steps=args.warmup_steps,
            joint_steps=args.joint_steps,
            silhouette_weight_scale=args.silhouette_weight_scale,
        )
        return 0

    if args.command == "enhance":
        from src.fitting.enhancement import run_enhancement

        run_enhancement(
            subject_dir=Path(args.subject_dir),
            mica_dir=Path(args.mica_dir),
            deca_dir=Path(args.deca_dir),
            refined_dir=Path(args.refined_dir),
            output_dir=Path(args.output_dir),
            clip_mm=args.clip_mm,
            smoothing_iterations=args.smoothing_iterations,
            smoothing_alpha=args.smoothing_alpha,
            enhancement_strength=args.enhancement_strength,
        )
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
