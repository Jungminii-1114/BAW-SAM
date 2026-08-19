#!/usr/bin/env python3
"""Idempotently install the Production nested-grid experiment hook."""

from pathlib import Path
import shutil


path = Path("WGSM/generate_minival_guided_amg_proposals.py")
if not path.is_file():
    raise SystemExit(f"Run from the BAW-SAM root; missing {path}")
text = path.read_text(encoding="utf-8")
marker = "--production-nested-replacement"
if marker in text:
    print("Patch already installed:", path)
    raise SystemExit(0)

backup = path.with_suffix(path.suffix + ".bak_before_production_nested")
if not backup.exists():
    shutil.copy2(path, backup)


def replace_once(old: str, new: str, label: str) -> None:
    global text
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label}: expected one anchor, found {count}")
    text = text.replace(old, new, 1)


replace_once(
    "from evaluate_budget_controller_with_sam import (  # noqa: E402\n",
    "from production_nested_grid import build_production_nested_grid  # noqa: E402\n"
    "from evaluate_budget_controller_with_sam import (  # noqa: E402\n",
    "import",
)

replace_once(
    '    parser.add_argument("--points-stride", type=int, default=64)\n',
    '    parser.add_argument("--points-stride", type=int, default=64)\n'
    '    parser.add_argument(\n'
    '        "--production-nested-replacement", action="store_true",\n'
    '        help="Keep the Production 64x64 master grid and replace fixed slots with guided queries.",\n'
    '    )\n'
    '    parser.add_argument("--replacement-count", type=int, default=256)\n',
    "arguments",
)

replace_once(
    "    args: argparse.Namespace,\n) -> tuple[np.ndarray, np.ndarray, float]:\n"
    "    height, width = image_shape\n"
    "    normalized = points.astype(np.float32).copy()\n"
    "    normalized[:, 0] /= max(float(width), 1.0)\n"
    "    normalized[:, 1] /= max(float(height), 1.0)\n"
    "    normalized = np.clip(normalized, 0.0, 1.0)\n",
    "    args: argparse.Namespace,\n"
    "    normalized_grid: np.ndarray | None = None,\n"
    ") -> tuple[np.ndarray, np.ndarray, float]:\n"
    "    height, width = image_shape\n"
    "    if normalized_grid is None:\n"
    "        normalized = points.astype(np.float32).copy()\n"
    "        normalized[:, 0] /= max(float(width), 1.0)\n"
    "        normalized[:, 1] /= max(float(height), 1.0)\n"
    "        normalized = np.clip(normalized, 0.0, 1.0)\n"
    "    else:\n"
    "        normalized = np.asarray(normalized_grid, dtype=np.float64)\n"
    "        if normalized.shape != (args.points_stride**2, 2):\n"
    "            raise RuntimeError(f'Explicit Production grid has invalid shape: {normalized.shape}')\n"
    "        if not np.isfinite(normalized).all() or np.any(normalized < 0.0) or np.any(normalized > 1.0):\n"
    "            raise RuntimeError('Explicit Production grid contains invalid coordinates')\n",
    "custom AMG normalized-grid hook",
)

replace_once(
    "    response_operator = ResponseOperator(args.response_operator)\n",
    "    response_operator = ResponseOperator(args.response_operator)\n"
    "    if args.production_nested_replacement:\n"
    "        if args.mode != 'custom_amg':\n"
    "            raise ValueError('--production-nested-replacement requires --mode custom_amg')\n"
    "        if args.crop_n_layers != 0:\n"
    "            raise ValueError('--production-nested-replacement requires --crop-n-layers 0')\n"
    "        if args.total_budget != args.points_stride**2:\n"
    "            raise ValueError('Nested protocol requires total_budget == points_stride**2')\n",
    "main validation",
)

replace_once(
    "            points = final_queries_to_points(final_queries, prebudget.img_shape)\n"
    "            interiorization_diagnostic = summarize_selected_interiorization(final_queries)\n",
    "            points = final_queries_to_points(final_queries, prebudget.img_shape)\n"
    "            production_nested_diagnostic = None\n"
    "            normalized_grid = None\n"
    "            if args.production_nested_replacement:\n"
    "                normalized_grid, production_nested_diagnostic = build_production_nested_grid(\n"
    "                    final_queries, prebudget.img_shape,\n"
    "                    points_stride=args.points_stride,\n"
    "                    replacement_count=args.replacement_count,\n"
    "                    crop_n_layers=args.crop_n_layers,\n"
    "                )\n"
    "            interiorization_diagnostic = summarize_selected_interiorization(final_queries)\n",
    "nested-grid construction",
)

replace_once(
    "                    prebudget.img_shape,\n"
    "                    args,\n"
    "                )\n"
    "            else:\n"
    "                boxes, scores, sam_sec = run_point_prompt(\n",
    "                    prebudget.img_shape,\n"
    "                    args,\n"
    "                    normalized_grid=normalized_grid,\n"
    "                )\n"
    "            else:\n"
    "                boxes, scores, sam_sec = run_point_prompt(\n",
    "custom AMG call",
)

replace_once(
    '                "redundancy_diagnostic": redundancy_diagnostic,\n'
    '                "final_queries": (\n',
    '                "redundancy_diagnostic": redundancy_diagnostic,\n'
    '                "production_nested_diagnostic": production_nested_diagnostic,\n'
    '                "final_queries": (\n',
    "payload diagnostic",
)

path.write_text(text, encoding="utf-8")
print("Patched:", path)
print("Backup:", backup)
