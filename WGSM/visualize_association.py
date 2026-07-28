"""
Cross-scale Association 결과 확인용 debug visualization 스크립트.

레벨별 B_l^clean 위에, association이 만든 primary edge(레벨 간 매칭)와
group-to-group relation(parent-child/ambiguous)을 선으로 그려서 눈으로 확인한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_association.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨
import numpy as np

_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

from SWT import SWT_generator  # noqa: E402
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods  # noqa: E402
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods  # noqa: E402
from CC import ConnectedComponentBuilder, ConnectedComponentConfig, CCLevelResult  # noqa: E402
from conservative_crossScale_association import (  # noqa: E402
    CrossScaleAssociationBuilder, AssociationConfig, RelationType,
)

LEVEL_COLORS = {1: "red", 2: "lime", 3: "cyan"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--threshold-mode", default="quantile", choices=[m.value for m in ThresholdMethods])
    p.add_argument("--morphology-mode", default="isolated_only", choices=[m.value for m in MorphologyMethods])
    p.add_argument("--outdir", default="Association Visualization")
    p.add_argument("--response-gate", type=float, default=0.0,
                   help="AssociationConfig.min_response_similarity (0.0 = score only, no hard gate)")
    return p.parse_args()


def run_pipeline(image_path: str, threshold_mode: str, morphology_mode: str) -> dict[int, CCLevelResult]:
    swt = SWT_generator(img_path=image_path)
    level_data = swt.generate()

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods(threshold_mode)))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods(morphology_mode)))
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())

    level_results: dict[int, CCLevelResult] = {}
    for level in sorted(level_data.keys()):
        m_tilde = level_data[level].normalized_response
        binary_map, _ = threshold_builder.build(m_tilde, level)
        cleaned_map, _ = morphology_builder.build(binary_map, level)
        level_results[level] = cc_builder.build(cleaned_map, m_tilde, level)
    return level_results


def render_primary_edges(level_results, result, image_name: str, outdir: Path) -> Path:
    """레벨별 centroid를 흩뿌리고, primary edge로 이어진 것만 선으로 연결."""
    H = W = None
    # support가 ROI-local이라 전체 크기를 bbox로 역산 (모든 컴포넌트의 bbox 최대값 사용)
    for lr in level_results.values():
        for c in lr.components:
            x1, y1, x2, y2 = c.bbox
            H = max(H or 0, y2)
            W = max(W or 0, x2)

    fig, ax = plt.subplots(figsize=(11, 11 * H / W if W else 11))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_facecolor("black")

    id_to_centroid: dict[str, tuple[float, float]] = {}
    for level, lr in level_results.items():
        for c in lr.components:
            id_to_centroid[c.component_id] = c.geometric_centroid
        xs = [c.geometric_centroid[0] for c in lr.components]
        ys = [c.geometric_centroid[1] for c in lr.components]
        ax.scatter(xs, ys, s=3, color=LEVEL_COLORS.get(level, "white"), alpha=0.35,
                   label=f"level {level} centroid ({len(lr.components)})")

    primary_edges = [e for e in result.candidate_edges if e.is_parimary]
    for e in primary_edges:
        xa, ya = id_to_centroid[e.component_id_a]
        xb, yb = id_to_centroid[e.component_id_b]
        ax.plot([xa, xb], [ya, yb], color="yellow", linewidth=0.6, alpha=0.8)

    ax.set_title(
        f"{image_name}  |  primary edges={len(primary_edges)}  "
        f"candidate_edges={len(result.candidate_edges)}  groups={len(result.groups)}\n"
        f"(노란 선=primary edge, 점 색=레벨)"
    )
    ax.legend(loc="upper right", markerscale=4, fontsize=8)
    fig.tight_layout()

    out = outdir / f"{Path(image_name).stem}_primary_edges.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_group_relations(level_results, result, image_name: str, outdir: Path) -> Path:
    """G_k 중심(그룹 멤버 centroid 평균)끼리 parent-child/ambiguous 관계를 선으로 표시."""
    H = W = None
    for lr in level_results.values():
        for c in lr.components:
            x1, y1, x2, y2 = c.bbox
            H = max(H or 0, y2)
            W = max(W or 0, x2)

    id_to_centroid: dict[str, tuple[float, float]] = {}
    for lr in level_results.values():
        for c in lr.components:
            id_to_centroid[c.component_id] = c.geometric_centroid

    group_centroid: dict[str, tuple[float, float]] = {}
    for g in result.groups:
        xs = [id_to_centroid[cid][0] for cid in g.member_component_ids]
        ys = [id_to_centroid[cid][1] for cid in g.member_component_ids]
        group_centroid[g.group_id] = (sum(xs) / len(xs), sum(ys) / len(ys))

    multilevel_groups = [g for g in result.groups if len(g.member_component_ids) > 1]

    fig, ax = plt.subplots(figsize=(11, 11 * H / W if W else 11))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_facecolor("black")

    gx = [group_centroid[g.group_id][0] for g in multilevel_groups]
    gy = [group_centroid[g.group_id][1] for g in multilevel_groups]
    sizes = [8 + 4 * len(g.member_component_ids) for g in multilevel_groups]
    ax.scatter(gx, gy, s=sizes, color="white", alpha=0.7, label=f"multilevel group ({len(multilevel_groups)})")

    n_pc = n_amb = 0
    for r in result.group_relations:
        xa, ya = group_centroid[r.source_group_id]
        xb, yb = group_centroid[r.target_group_id]
        if r.relatoin_type == RelationType.PARENT_CHILD:
            ax.plot([xa, xb], [ya, yb], color="orange", linewidth=1.2, alpha=0.9)
            n_pc += 1
        else:
            ax.plot([xa, xb], [ya, yb], color="magenta", linewidth=0.8, alpha=0.6, linestyle="--")
            n_amb += 1

    ax.set_title(
        f"{image_name}  |  multilevel groups={len(multilevel_groups)}  "
        f"parent-child={n_pc}  ambiguous={n_amb}\n"
        f"(주황 실선=parent-child, 자홍 점선=ambiguous, 흰 점=multilevel group 중심)"
    )
    ax.legend(loc="upper right", markerscale=1, fontsize=8)
    fig.tight_layout()

    out = outdir / f"{Path(image_name).stem}_group_relations.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    level_results = run_pipeline(args.image, args.threshold_mode, args.morphology_mode)
    for level, lr in level_results.items():
        print(f"[level {level}] components={lr.num_components}")

    assoc_cfg = AssociationConfig(
        maximum_level_gap=1, identity_iou_threshold=0.15, centroids_distance_threshold=40.0,
        area_ratio_min=0.2, area_ratio_max=5.0,
        score_weights=(0.4, 0.25, 0.15, 0.2),  # (iou, symmetric_coverage, centroid, response) 순서, 합=1.0
        use_mutual_best=True, parent_containment_threshold=0.8,
        maximum_parents=1, maximum_children=5, epsilon=1e-6, strict_validation=False,
        min_response_similarity=args.response_gate,
    )
    builder = CrossScaleAssociationBuilder(assoc_cfg)
    result = builder.build(level_results)

    d = result.diagnostic
    print(
        f"\ncandidate_pair_count={d.candidate_pair_count}  compatible_edge_count={d.compatible_edge_count}  "
        f"primary_edge_count={d.primary_edge_count}  secondary_edge_count={d.secondary_edge_count}\n"
        f"groups={len(result.groups)}  singleton={d.singleton_group_count}  multilevel={d.multilevel_group_count}\n"
        f"group_relations={len(result.group_relations)}  parent_child={d.parent_child_relation_count}  "
        f"ambiguous={d.ambiguous_relation_count}"
    )

    p1 = render_primary_edges(level_results, result, Path(args.image).name, outdir)
    p2 = render_group_relations(level_results, result, Path(args.image).name, outdir)
    print(f"\nSaved:\n  {p1.resolve()}\n  {p2.resolve()}")


if __name__ == "__main__":
    main()