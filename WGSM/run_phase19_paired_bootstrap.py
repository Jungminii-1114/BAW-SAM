#!/usr/bin/env python3
"""Run the pre-registered Phase 19 paired image bootstrap.

The script resamples the same LVIS image occurrences for every proposal
variant. Duplicate image occurrences are assigned synthetic image and
annotation IDs, then evaluated from scratch with the official LVIS
segmentation evaluator. No SAM, VLM, or CLIP inference is repeated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SEED_DEFAULT = 20260803
PREREGISTRATION_COMMIT = "5978bcef37c23415d9f2e95a8a5de1d0077a3850"
EXPECTED_IMAGE_COUNT = 389
METRIC_KEYS = (
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "AR@300",
    "ARs@300",
    "ARm@300",
    "ARl@300",
)
DIAGNOSTIC_METRICS = (
    "AP50",
    "AP75",
    "APm",
    "APl",
    "AR@300",
    "ARs@300",
    "ARm@300",
    "ARl@300",
)
VARIANTS = (
    "DenseGrid-128",
    "UniformOnly-128",
    "Hybrid-M32-raw-u0.75",
    "Hybrid-M32-rank_percentile-u0.75",
)
RAW_VARIANT = "Hybrid-M32-raw-u0.75"
INPUTS = {
    "gt": (
        "gt/lvis_v1_val_phase14_subset.json",
        "ba7a948ae6c27350b36c66b9a311e5237e3c5900388e7a3b7660b609a2655973",
    ),
    "DenseGrid-128": (
        "eval_lvis_mask/topall_product_topn1/DenseGrid-128/"
        "DenseGrid-128_topall_qwen_redbox_lvis_mask_predictions.json",
        "e1aac5820b8dbf1a090874b3659c215553f0a1eadf1a65735055dcd3ad502773",
    ),
    "UniformOnly-128": (
        "eval_lvis_mask/topall_product_topn1/UniformOnly-128/"
        "UniformOnly-128_topall_qwen_redbox_lvis_mask_predictions.json",
        "b991de2777b303935e53c46d75d17edf4421eba5668b449847d867abf09804eb",
    ),
    "Hybrid-M32-raw-u0.75": (
        "eval_lvis_mask/topall_product_topn1/Hybrid-M32-raw-u0.75/"
        "Hybrid-M32-raw-u0.75_topall_qwen_redbox_lvis_mask_predictions.json",
        "ef761c9e05c56806c6245e088ca6fd16db42f4e499c98d7e76bfade7cb85bf87",
    ),
    "Hybrid-M32-rank_percentile-u0.75": (
        "eval_lvis_mask/topall_product_topn1/"
        "Hybrid-M32-rank_percentile-u0.75/"
        "Hybrid-M32-rank_percentile-u0.75_topall_qwen_redbox_"
        "lvis_mask_predictions.json",
        "8e0adfb7709d2a38b8d558f7935bba3117a83ab2ea0324bc3a3dc2ab4bc0c052",
    ),
}


_WORKER_DATA: dict[str, Any] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Official paired LVIS image bootstrap for Phase 19."
    )
    parser.add_argument(
        "--phase17-root",
        type=Path,
        default=None,
        help="Phase 17 controlled evaluation root; auto-detected by default.",
    )
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel evaluator processes. Start with 1 for the pilot.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to phase19_paired_bootstrap/run_b{B}_seed{seed}.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run with the same output configuration.",
    )
    parser.add_argument(
        "--skip-identity-check",
        action="store_true",
        help="For debugging only; normal runs must retain the identity check.",
    )
    parser.add_argument(
        "--identity-tolerance",
        type=float,
        default=1e-9,
        help="Maximum absolute metric difference from saved Phase 18 values.",
    )
    return parser.parse_args()


def detect_phase17_root() -> Path:
    candidates = (
        Path(
            "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/"
            "phase17_controlled_sam_oed"
        ),
        Path(__file__).resolve().parent
        / "SAM evaluation"
        / "phase17_controlled_sam_oed",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the Phase 17 controlled result root.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_and_resolve_inputs(phase17_root: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for name, (relative_path, expected_hash) in INPUTS.items():
        path = phase17_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen input {name}: {path}")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Frozen input hash mismatch for {name}:\n"
                f"  expected={expected_hash}\n  actual={actual_hash}\n"
                f"  path={path}"
            )
        resolved[name] = path
    return resolved


def load_source_data(input_paths: dict[str, Path]) -> dict[str, Any]:
    gt = load_json(input_paths["gt"])
    images = {int(record["id"]): record for record in gt["images"]}
    image_ids = sorted(images)
    if len(image_ids) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGE_COUNT} GT images, found {len(image_ids)}"
        )

    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in gt["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    predictions: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for variant in VARIANTS:
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        records = load_json(input_paths[variant])
        for prediction in records:
            image_id = int(prediction["image_id"])
            if image_id not in images:
                raise RuntimeError(
                    f"Prediction image {image_id} from {variant} is absent from GT."
                )
            grouped[image_id].append(prediction)
        if set(grouped) != set(image_ids):
            missing = sorted(set(image_ids) - set(grouped))
            extra = sorted(set(grouped) - set(image_ids))
            raise RuntimeError(
                f"Image coverage mismatch for {variant}: missing={missing}, extra={extra}"
            )
        predictions[variant] = dict(grouped)

    return {
        "gt_template": {
            key: gt[key]
            for key in gt
            if key not in {"images", "annotations"}
        },
        "images": images,
        "image_ids": image_ids,
        "annotations_by_image": dict(annotations_by_image),
        "predictions": predictions,
    }


def build_bootstrap_payload(
    source: dict[str, Any], sampled_image_ids: list[int]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[dict[str, int]]]:
    if len(sampled_image_ids) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            f"Each replicate must have {EXPECTED_IMAGE_COUNT} occurrences."
        )

    dataset = dict(source["gt_template"])
    dataset["images"] = []
    dataset["annotations"] = []
    boot_predictions = {variant: [] for variant in VARIANTS}
    manifest: list[dict[str, int]] = []
    next_annotation_id = 1

    for occurrence, source_image_id in enumerate(sampled_image_ids, start=1):
        synthetic_image_id = occurrence
        source_image = source["images"][source_image_id]
        copied_image = dict(source_image)
        copied_image["id"] = synthetic_image_id
        dataset["images"].append(copied_image)
        manifest.append(
            {
                "occurrence": occurrence,
                "source_image_id": int(source_image_id),
                "synthetic_image_id": synthetic_image_id,
            }
        )

        for annotation in source["annotations_by_image"].get(source_image_id, []):
            copied_annotation = dict(annotation)
            copied_annotation["id"] = next_annotation_id
            copied_annotation["image_id"] = synthetic_image_id
            dataset["annotations"].append(copied_annotation)
            next_annotation_id += 1

        for variant in VARIANTS:
            for prediction in source["predictions"][variant][source_image_id]:
                copied_prediction = dict(prediction)
                copied_prediction["image_id"] = synthetic_image_id
                boot_predictions[variant].append(copied_prediction)

    image_ids = [int(record["id"]) for record in dataset["images"]]
    annotation_ids = [int(record["id"]) for record in dataset["annotations"]]
    if len(image_ids) != len(set(image_ids)):
        raise RuntimeError("Synthetic image ID collision detected.")
    if len(annotation_ids) != len(set(annotation_ids)):
        raise RuntimeError("Synthetic annotation ID collision detected.")
    if any(
        int(prediction["image_id"]) not in set(image_ids)
        for records in boot_predictions.values()
        for prediction in records
    ):
        raise RuntimeError("A bootstrap prediction references an unknown synthetic image.")

    return dataset, boot_predictions, manifest


def import_lvis() -> tuple[Any, Any, Any]:
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    try:
        from lvis import LVIS, LVISEval, LVISResults
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "The 'lvis' package is required. Run this script in the cvml06 "
            "environment where Phase 18 was evaluated."
        ) from error
    return LVIS, LVISResults, LVISEval


def evaluate_payload(
    dataset: dict[str, Any],
    boot_predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    LVIS, LVISResults, LVISEval = import_lvis()
    logging.getLogger("lvis").setLevel(logging.ERROR)

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        ) as handle:
            json.dump(dataset, handle, separators=(",", ":"))
            temp_path = Path(handle.name)
        lvis_gt = LVIS(str(temp_path))
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    metrics: dict[str, dict[str, float]] = {}
    for variant in VARIANTS:
        lvis_results = LVISResults(lvis_gt, boot_predictions[variant], max_dets=300)
        evaluator = LVISEval(lvis_gt, lvis_results, iou_type="segm")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        variant_metrics = {
            key: float(evaluator.results[key]) for key in METRIC_KEYS
        }
        if not all(math.isfinite(value) for value in variant_metrics.values()):
            nonfinite = {
                key: value
                for key, value in variant_metrics.items()
                if not math.isfinite(value)
            }
            raise RuntimeError(
                f"Non-finite LVIS metrics for {variant}: {nonfinite}"
            )
        metrics[variant] = variant_metrics
    return metrics


def _worker_init(input_path_strings: dict[str, str]) -> None:
    global _WORKER_DATA
    paths = {name: Path(path) for name, path in input_path_strings.items()}
    _WORKER_DATA = load_source_data(paths)


def _worker_run(task: tuple[int, list[int]]) -> dict[str, Any]:
    replicate, sampled_image_ids = task
    dataset, predictions, manifest = build_bootstrap_payload(
        _WORKER_DATA, sampled_image_ids
    )
    metrics = evaluate_payload(dataset, predictions)
    sample_digest = hashlib.sha256(
        ",".join(str(value) for value in sampled_image_ids).encode("ascii")
    ).hexdigest()
    return {
        "replicate": replicate,
        "sample_sha256": sample_digest,
        "sample_source_image_ids": sampled_image_ids,
        "manifest": manifest,
        "gt_annotation_count": len(dataset["annotations"]),
        "prediction_counts": {
            variant: len(predictions[variant]) for variant in VARIANTS
        },
        "metrics": metrics,
    }


def sample_image_ids(image_ids: list[int], seed: int, replicate: int) -> list[int]:
    seed_sequence = np.random.SeedSequence([seed, replicate])
    generator = np.random.Generator(np.random.PCG64(seed_sequence))
    indices = generator.integers(0, len(image_ids), size=len(image_ids))
    return [int(image_ids[index]) for index in indices]


def load_expected_metrics(phase17_root: Path) -> dict[str, dict[str, float]]:
    expected = {}
    for variant in VARIANTS:
        folder = (
            phase17_root
            / "eval_lvis_mask"
            / "topall_product_topn1"
            / variant
        )
        paths = list(folder.glob("*_mask_metrics.json"))
        if len(paths) != 1:
            raise RuntimeError(
                f"Expected one Phase 18 metric JSON in {folder}, found {len(paths)}"
            )
        expected[variant] = {
            key: float(value) for key, value in load_json(paths[0]).items()
        }
    return expected


def run_identity_check(
    source: dict[str, Any],
    expected: dict[str, dict[str, float]],
    tolerance: float,
) -> dict[str, dict[str, float]]:
    dataset, predictions, _ = build_bootstrap_payload(
        source, list(source["image_ids"])
    )
    actual = evaluate_payload(dataset, predictions)
    failures = []
    for variant in VARIANTS:
        for metric in METRIC_KEYS:
            difference = abs(actual[variant][metric] - expected[variant][metric])
            if difference > tolerance:
                failures.append((variant, metric, expected[variant][metric], difference))
    if failures:
        preview = "\n".join(
            f"  {variant} {metric}: expected={value}, abs_diff={difference}"
            for variant, metric, value, difference in failures[:20]
        )
        raise RuntimeError(f"Identity evaluation contract failed:\n{preview}")
    return actual


def read_completed(jsonl_path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            replicate = int(record["replicate"])
            if replicate in completed:
                raise RuntimeError(
                    f"Duplicate replicate {replicate} in {jsonl_path}:{line_number}"
                )
            completed[replicate] = record
    return completed


def bootstrap_pvalue(values: np.ndarray) -> float:
    count_nonpositive = int(np.count_nonzero(values <= 0.0))
    count_nonnegative = int(np.count_nonzero(values >= 0.0))
    size = int(values.size)
    value = 2.0 * min(
        (1 + count_nonpositive) / (size + 1),
        (1 + count_nonnegative) / (size + 1),
    )
    return min(1.0, float(value))


def holm_adjust(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(range(len(rows)), key=lambda index: rows[index]["p_raw"])
    running = 0.0
    family_size = len(rows)
    for rank, index in enumerate(ordered):
        adjusted = (family_size - rank) * float(rows[index]["p_raw"])
        running = max(running, min(1.0, adjusted))
        rows[index]["p_holm"] = running


def summarize_effect(
    records: list[dict[str, Any]],
    expected: dict[str, dict[str, float]],
    left: str,
    right: str,
    metric: str,
    family: str,
    hypothesis: str,
) -> dict[str, Any]:
    values = np.asarray(
        [
            100.0
            * (
                record["metrics"][left][metric]
                - record["metrics"][right][metric]
            )
            for record in records
        ],
        dtype=np.float64,
    )
    if not np.isfinite(values).all():
        raise RuntimeError(f"Non-finite bootstrap difference: {left}, {right}, {metric}")
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {
        "family": family,
        "hypothesis": hypothesis,
        "left_variant": left,
        "right_variant": right,
        "metric": metric,
        "replicates": int(values.size),
        "observed_delta_pp": 100.0
        * (expected[left][metric] - expected[right][metric]),
        "bootstrap_mean_delta_pp": float(np.mean(values)),
        "bootstrap_std_delta_pp": float(np.std(values, ddof=1)),
        "ci95_low_pp": float(lower),
        "ci95_high_pp": float(upper),
        "probability_delta_gt_zero": float(np.mean(values > 0.0)),
        "p_raw": bootstrap_pvalue(values),
        "p_holm": None,
    }


def build_summary(
    records: list[dict[str, Any]], expected: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    rows = [
        summarize_effect(
            records,
            expected,
            RAW_VARIANT,
            "UniformOnly-128",
            "AP",
            "confirmatory_fixed_sequence",
            "H1_primary",
        ),
        summarize_effect(
            records,
            expected,
            RAW_VARIANT,
            "UniformOnly-128",
            "APs",
            "confirmatory_fixed_sequence",
            "H2_key_secondary",
        ),
    ]

    method_rows = []
    for comparator in ("DenseGrid-128", "Hybrid-M32-rank_percentile-u0.75"):
        for metric in ("AP", "APs"):
            method_rows.append(
                summarize_effect(
                    records,
                    expected,
                    RAW_VARIANT,
                    comparator,
                    metric,
                    "method_selection_secondary",
                    f"raw_vs_{comparator}_{metric}",
                )
            )
    holm_adjust(method_rows)
    rows.extend(method_rows)

    diagnostic_rows = []
    for comparator in (
        "DenseGrid-128",
        "UniformOnly-128",
        "Hybrid-M32-rank_percentile-u0.75",
    ):
        for metric in DIAGNOSTIC_METRICS:
            diagnostic_rows.append(
                summarize_effect(
                    records,
                    expected,
                    RAW_VARIANT,
                    comparator,
                    metric,
                    "diagnostic_exploratory",
                    f"raw_vs_{comparator}_{metric}",
                )
            )
    holm_adjust(diagnostic_rows)
    rows.extend(diagnostic_rows)

    h1_supported = rows[0]["ci95_low_pp"] > 0.0
    h2_supported = h1_supported and rows[1]["ci95_low_pp"] > 0.0
    rows[0]["decision"] = "supported" if h1_supported else "not_supported"
    if not h1_supported:
        rows[1]["decision"] = "exploratory_gate_not_opened"
    else:
        rows[1]["decision"] = "supported" if h2_supported else "not_supported"
    for row in rows[2:]:
        row["decision"] = (
            "holm_significant"
            if row["p_holm"] is not None and row["p_holm"] < 0.05
            else "not_holm_significant"
        )
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise RuntimeError(f"Refusing to write an empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    output_dir: Path,
    records: list[dict[str, Any]],
    expected: dict[str, dict[str, float]],
    seed: int,
) -> None:
    metric_rows = []
    difference_rows = []
    for record in records:
        replicate = int(record["replicate"])
        for variant in VARIANTS:
            metric_rows.append(
                {
                    "replicate": replicate,
                    "variant": variant,
                    **record["metrics"][variant],
                }
            )
        for comparator in (
            "DenseGrid-128",
            "UniformOnly-128",
            "Hybrid-M32-rank_percentile-u0.75",
        ):
            difference_rows.append(
                {
                    "replicate": replicate,
                    "left_variant": RAW_VARIANT,
                    "right_variant": comparator,
                    **{
                        metric: 100.0
                        * (
                            record["metrics"][RAW_VARIANT][metric]
                            - record["metrics"][comparator][metric]
                        )
                        for metric in METRIC_KEYS
                    },
                }
            )

    summary_rows = build_summary(records, expected)
    write_csv(output_dir / "bootstrap_metrics_by_replicate.csv", metric_rows)
    write_csv(output_dir / "paired_differences_by_replicate.csv", difference_rows)
    write_csv(output_dir / "phase19_paired_bootstrap_summary.csv", summary_rows)

    descriptive_rows = []
    for variant in VARIANTS:
        descriptive_rows.append(
            {
                "variant": variant,
                "APr_percent": expected[variant]["APr"] * 100.0,
                "APc_percent": expected[variant]["APc"] * 100.0,
                "APf_percent": expected[variant]["APf"] * 100.0,
                "inference_status": "descriptive_only_not_tested",
            }
        )
    write_csv(output_dir / "frequency_metrics_descriptive_only.csv", descriptive_rows)

    summary_json = {
        "replicates": len(records),
        "seed": seed,
        "confirmatory": summary_rows[:2],
        "method_selection_secondary": [
            row
            for row in summary_rows
            if row["family"] == "method_selection_secondary"
        ],
        "diagnostic_exploratory": [
            row
            for row in summary_rows
            if row["family"] == "diagnostic_exploratory"
        ],
        "APr_policy": "descriptive_only_excluded_from_inference",
    }
    with (output_dir / "phase19_paired_bootstrap_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary_json, handle, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    if args.replicates < 1:
        raise SystemExit("--replicates must be at least 1")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    phase17_root = (
        args.phase17_root.resolve()
        if args.phase17_root is not None
        else detect_phase17_root().resolve()
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else Path(__file__).resolve().parent
        / "SAM evaluation"
        / "phase19_paired_bootstrap"
        / f"run_b{args.replicates}_seed{args.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "bootstrap_replicates.jsonl"
    config_path = output_dir / "run_config.json"

    input_paths = validate_and_resolve_inputs(phase17_root)
    source = load_source_data(input_paths)
    expected = load_expected_metrics(phase17_root)
    config = {
        "phase17_root": str(phase17_root),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "replicates_target": args.replicates,
        "replicate_targets_history": [args.replicates],
        "seed": args.seed,
        "workers": args.workers,
        "identity_check": not args.skip_identity_check,
        "identity_tolerance": args.identity_tolerance,
        "input_paths": {name: str(path) for name, path in input_paths.items()},
        "input_sha256": {name: INPUTS[name][1] for name in INPUTS},
        "variants": list(VARIANTS),
        "metrics": list(METRIC_KEYS),
        "sampling_unit": "image",
        "paired": True,
        "synthetic_id_policy": "one unique image ID per sampled occurrence",
    }

    if config_path.is_file():
        old_config = load_json(config_path)
        immutable_keys = (
            "phase17_root",
            "seed",
            "input_sha256",
            "variants",
            "metrics",
        )
        mismatched = [key for key in immutable_keys if old_config.get(key) != config[key]]
        if mismatched:
            raise RuntimeError(
                f"Existing output configuration mismatch for keys: {mismatched}"
            )
        if not args.resume and jsonl_path.is_file():
            raise RuntimeError(
                f"Output already contains replicates. Use --resume or a new directory: "
                f"{output_dir}"
            )
        completed_before_resume = read_completed(jsonl_path)
        if completed_before_resume and not args.resume:
            raise RuntimeError("Existing replicates require --resume.")
        if completed_before_resume and max(completed_before_resume) >= args.replicates:
            if len(completed_before_resume) > args.replicates:
                raise RuntimeError(
                    "The requested target is smaller than the existing completed run."
                )
        history = list(old_config.get("replicate_targets_history", []))
        if not history and "replicates_target" in old_config:
            history = [int(old_config["replicates_target"])]
        if args.replicates not in history:
            history.append(args.replicates)
        config["replicate_targets_history"] = history
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)
    else:
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)

    if not args.skip_identity_check:
        print("[identity] Re-evaluating each variant once on all 389 images...")
        identity = run_identity_check(source, expected, args.identity_tolerance)
        with (output_dir / "identity_check_metrics.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(identity, handle, indent=2)
        print("[identity] PASS: synthetic-ID evaluation matches Phase 18 metrics.")

    completed = read_completed(jsonl_path) if args.resume else {}
    pending = [
        replicate
        for replicate in range(args.replicates)
        if replicate not in completed
    ]
    print(
        f"[bootstrap] target={args.replicates}, completed={len(completed)}, "
        f"pending={len(pending)}, workers={args.workers}"
    )
    tasks = [
        (
            replicate,
            sample_image_ids(source["image_ids"], args.seed, replicate),
        )
        for replicate in pending
    ]
    input_path_strings = {name: str(path) for name, path in input_paths.items()}

    mode = "a" if completed else "w"
    with jsonl_path.open(mode, encoding="utf-8") as output_handle:
        if args.workers == 1:
            _worker_init(input_path_strings)
            iterator = (_worker_run(task) for task in tasks)
            for finished_count, record in enumerate(iterator, start=1):
                output_handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                output_handle.flush()
                completed[int(record["replicate"])] = record
                if finished_count % 5 == 0 or finished_count == len(tasks):
                    print(
                        f"[bootstrap] finished {len(completed)}/{args.replicates} "
                        f"(replicate={record['replicate']})"
                    )
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_worker_init,
                initargs=(input_path_strings,),
            ) as executor:
                futures = {
                    executor.submit(_worker_run, task): task[0] for task in tasks
                }
                for finished_count, future in enumerate(as_completed(futures), start=1):
                    replicate = futures[future]
                    try:
                        record = future.result()
                    except Exception as error:
                        raise RuntimeError(f"Bootstrap replicate {replicate} failed") from error
                    output_handle.write(
                        json.dumps(record, separators=(",", ":")) + "\n"
                    )
                    output_handle.flush()
                    completed[int(record["replicate"])] = record
                    if finished_count % 5 == 0 or finished_count == len(tasks):
                        print(
                            f"[bootstrap] finished {len(completed)}/{args.replicates} "
                            f"(last_replicate={replicate})"
                        )

    if set(completed) != set(range(args.replicates)):
        missing = sorted(set(range(args.replicates)) - set(completed))
        raise RuntimeError(f"Bootstrap run ended with missing replicates: {missing}")
    ordered_records = [completed[index] for index in range(args.replicates)]
    write_outputs(output_dir, ordered_records, expected, args.seed)
    checkpoint_dir = output_dir / "checkpoints" / f"b{args.replicates}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    write_outputs(checkpoint_dir, ordered_records, expected, args.seed)
    print(f"[done] {output_dir}")
    print(f"[done] {output_dir / 'phase19_paired_bootstrap_summary.csv'}")
    print(f"[checkpoint] {checkpoint_dir}")


if __name__ == "__main__":
    main()
