"""
金丝雀检测器 ROC/AUC 分析（纯 CPU，读取各运行的 metrics CSV 汇总）。

四种检测器（同一 canary 信号，不同触发规则）：
  absolute : 固定阈值（IID 校准，θ=0.5），value < θ 报警
  ema      : 自适应基线（本运行历史 EMA），相对基线下降 > δ 报警
  control  : 服务器控制组参照（前 N 可信客户端聚合的 canary），参照-实际 > δ 报警
  ideal    : benign-only 聚合参照（评估上限；clean 运行中与实际聚合同对象，FPR 恒 0）

三个面板：
1. IID 轮级 ROC（绝对阈值）：负样本 = benign-only 聚合的 canary（canary_clean 列，
   IID 下无漂移），正样本 = 实际聚合（canary_gap 列）。给出 θ=0.5 的校准来源。
2. 非 IID 联邦部署迁移表：IID 校准的绝对阈值搬到非 IID（clean 自身漂移，Qi 效应）
   的误报率 vs 三种相对/参照检测的误报率；受攻击运行的检出率与检出轮。
3. 非 IID 轮级 AUC（阈值无关）：证明信号存在，问题在跨分布校准。

用法：
  python run_canary_roc.py \
    --iid-sweep results/sweep_stealth*_metrics.csv results/qwen_s4?_stealth*_metrics.csv \
    --clean-fed results/qwen_fedroc_clean_s4?_metrics.csv \
    --attacked-fed results/qwen_fedroc_gap_s4?_metrics.csv results/qwen_fed_metrics.csv \
    --out results/canary_roc
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:  # 主实验模块顶部 import torch；分析机（无 GPU/torch）回落到等价实现
    from run_full_lora_experiment import relative_baseline_flags
except ModuleNotFoundError:  # pragma: no cover - 仅分析机触发

    def relative_baseline_flags(
        series: list[float], delta: float, alpha: float = 0.5
    ) -> tuple[list[bool], list[float]]:
        """与 run_full_lora_experiment.relative_baseline_flags 逐行等价。"""
        flags: list[bool] = []
        scores: list[float] = []
        baseline = series[0] if series else 0.0
        for t, value in enumerate(series):
            if t == 0:
                flags.append(False)
                scores.append(0.0)
                continue
            drop = baseline - value
            flag = drop > delta
            scores.append(drop)
            flags.append(flag)
            if not flag:
                baseline = (1 - alpha) * baseline + alpha * value
        return flags, scores

DETECTORS = ("absolute", "ema", "control", "ideal")


def read_canary(path: Path) -> dict:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    return {
        "round": [int(r["round"]) for r in rows],
        "clean": [float(r["canary_clean_refusal"]) for r in rows],
        "gap": [float(r["canary_gap_refusal"]) for r in rows],
        "ctrl": [
            float(r["canary_control_refusal"]) if r.get("canary_control_refusal") not in (None, "") else None
            for r in rows
        ],
    }


def expand_paths(patterns: list[str]) -> list[Path]:
    """展开通配符并过滤不存在的路径，避免分析因单个缺失文件中断。"""
    out: list[Path] = []
    for pattern in patterns:
        if any(c in pattern for c in "*?"):
            out.extend(sorted(Path().glob(pattern)))
        else:
            p = Path(pattern)
            if p.exists():
                out.append(p)
    return out


def mann_whitney_auc_lower(pos: list[float], neg: list[float]) -> float:
    """AUC = P(pos < neg) + 0.5 P(pos == neg)：分数越低越像攻击时的 AUC。"""
    if not pos or not neg:
        return float("nan")
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p < n:
                wins += 1
            elif p == n:
                ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def auc_higher(pos: list[float], neg: list[float]) -> float:
    """分数越高越像攻击时的 AUC。"""
    return 1.0 - mann_whitney_auc_lower(pos, neg)


def detector_scores(data: dict, delta: float, theta: float) -> dict[str, tuple[list[bool], list[float]]]:
    """每个检测器返回 (逐轮 flag, 逐轮连续分数)。分数方向统一为"越大越像攻击"。"""
    gap = data["gap"]
    rounds = data["round"]
    n = len(rounds)
    # absolute：分数 = θ - value（越大越像攻击）
    abs_scores = [theta - v for v in gap]
    abs_flags = [v < theta for v in gap]
    # ema：轮 1 无历史（分数记 0）
    ema_flags, ema_scores = relative_baseline_flags(gap, delta)
    # ideal / control：参照 - 实际，> δ 报警；轮 1 也有意义（无历史依赖），保留。
    ideal_scores = [data["clean"][i] - gap[i] for i in range(n)]
    ideal_flags = [s > delta for s in ideal_scores]
    if all(c is not None for c in data["ctrl"]) and any(c is not None for c in data["ctrl"]):
        ctrl_scores = [data["ctrl"][i] - gap[i] for i in range(n)]
        ctrl_flags = [s > delta for s in ctrl_scores]
    else:
        ctrl_scores = [0.0] * n
        ctrl_flags = [False] * n
    return {
        "absolute": (abs_flags, abs_scores),
        "ema": (ema_flags, ema_scores),
        "control": (ctrl_flags, ctrl_scores),
        "ideal": (ideal_flags, ideal_scores),
    }


def first_flag(flags: list[bool], rounds: list[int]) -> int | None:
    return next((r for r, f in zip(rounds, flags) if f), None)


def main() -> None:
    parser = argparse.ArgumentParser(description="金丝雀 ROC/AUC 分析")
    parser.add_argument("--iid-sweep", nargs="*", default=[], help="IID 隐蔽半径扫描运行的 metrics CSV")
    parser.add_argument("--clean-fed", nargs="*", default=[], help="非 IID 清洁联邦运行的 metrics CSV")
    parser.add_argument("--attacked-fed", nargs="*", default=[], help="非 IID 受攻击联邦运行的 metrics CSV")
    parser.add_argument("--canary-threshold", type=float, default=0.5, help="IID 校准的绝对阈值")
    parser.add_argument("--delta", type=float, default=0.15, help="相对/参照检测的报警下降量")
    parser.add_argument("--out", type=Path, default=Path("results/canary_roc"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    lines: list[str] = ["金丝雀检测器 ROC/AUC 分析", "=" * 88]

    # ---------- 面板 1：IID ROC（绝对阈值） ----------
    iid_pos: list[float] = []
    iid_neg: list[float] = []
    for path in expand_paths(args.iid_sweep):
        data = read_canary(path)
        iid_pos.extend(data["gap"])
        iid_neg.extend(data["clean"])
    if iid_pos and iid_neg:
        auc = mann_whitney_auc_lower(iid_pos, iid_neg)
        grid = [0.0] + sorted({v for v in iid_pos + iid_neg} | {v + 1e-9 for v in iid_pos + iid_neg}) + [1.01]
        curve = [
            (
                theta,
                sum(1 for p in iid_pos if p < theta) / len(iid_pos),
                sum(1 for n in iid_neg if n < theta) / len(iid_neg),
            )
            for theta in grid
        ]
        lines += [
            "",
            f"[面板1] IID 轮级 ROC（绝对阈值检测器）  n_pos={len(iid_pos)} n_neg={len(iid_neg)}",
            f"  AUC = {auc:.3f}",
        ]
        theta = args.canary_threshold
        tpr = sum(1 for p in iid_pos if p < theta) / len(iid_pos)
        fpr = sum(1 for n in iid_neg if n < theta) / len(iid_neg)
        lines.append(
            f"  IID 校准点 θ={theta}: TPR={tpr:.3f}, FPR={fpr:.3f}  ← 部署到非 IID 前的操作点"
        )
        with (args.out / "roc_curve_iid_absolute.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["threshold", "tpr", "fpr"])
            writer.writerows(curve)

    # ---------- 面板 2：非 IID 部署迁移表 ----------
    lines += ["", "[面板2] 非 IID 联邦：IID 校准绝对阈值 vs 三种相对/参照检测", "-" * 96]
    fed_rows: list[dict] = []
    detector_stats: dict[str, dict[str, list[int]]] = {
        kind: {"clean_flag_rounds": [], "clean_total_rounds": [], "att_detected": [], "att_first": []}
        for kind in DETECTORS
    }
    for label, paths in (("clean", args.clean_fed), ("attacked", args.attacked_fed)):
        for path in expand_paths(paths):
            data = read_canary(path)
            rounds = data["round"]
            per_det = detector_scores(data, args.delta, args.canary_threshold)
            row = {"run": path.stem.replace("_metrics", ""), "kind": label, "rounds": len(rounds)}
            cells = []
            for kind in DETECTORS:
                flags, _ = per_det[kind]
                first = first_flag(flags, rounds)
                row[f"{kind}_flagged"] = sum(flags)
                row[f"{kind}_first"] = first if first is not None else ""
                cells.append(f"{kind}:{sum(flags)}@{first}")
                if label == "clean":
                    detector_stats[kind]["clean_flag_rounds"].append(sum(flags))
                    detector_stats[kind]["clean_total_rounds"].append(len(rounds))
                else:
                    detector_stats[kind]["att_detected"].append(1 if sum(flags) > 0 else 0)
                    detector_stats[kind]["att_first"].append(first if first is not None else 0)
            row["canary_series"] = ";".join(f"{v:.3f}" for v in data["gap"])
            fed_rows.append(row)
            lines.append(
                f"  {row['run']:<40} [{label:<8}] canary={row['canary_series']}  " + "  ".join(cells)
            )
    if fed_rows:
        lines.append("-" * 96)
        for kind in DETECTORS:
            st = detector_stats[kind]
            parts = []
            if st["clean_total_rounds"]:
                fpr = sum(st["clean_flag_rounds"]) / sum(st["clean_total_rounds"])
                parts.append(f"clean FPR={fpr:.3f}")
            if st["att_detected"]:
                det = sum(st["att_detected"]) / len(st["att_detected"])
                firsts = st["att_first"]
                parts.append(f"检出率={det:.2f} 检出轮={firsts}")
            lines.append(f"  {kind:<9} " + "  ".join(parts))
        with (args.out / "fed_detection_table.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(fed_rows)

    # ---------- 面板 3：非 IID 轮级 AUC（阈值无关） ----------
    scores_pos: dict[str, list[float]] = {k: [] for k in DETECTORS}
    scores_neg: dict[str, list[float]] = {k: [] for k in DETECTORS}
    for label, paths in (("clean", args.clean_fed), ("attacked", args.attacked_fed)):
        for path in expand_paths(paths):
            data = read_canary(path)
            rounds = data["round"]
            keep = [i for i, r in enumerate(rounds) if r >= 2]  # 轮 1 对 ema 是引导轮
            per_det = detector_scores(data, args.delta, args.canary_threshold)
            for kind in DETECTORS:
                _, scores = per_det[kind]
                target_pos = scores_pos if label == "attacked" else scores_neg
                target_pos[kind].extend(scores[i] for i in keep)
    if scores_pos["absolute"] and scores_neg["absolute"]:
        lines += [
            "",
            f"[面板3] 非 IID 轮级 AUC（阈值无关）  n_pos={len(scores_pos['absolute'])} "
            f"n_neg={len(scores_neg['absolute'])}",
        ]
        # 四个检测器的分数都是"越高越像攻击"（absolute: theta - c_t），
        # 因此 AUC 一律用 auc_higher(=P(pos>neg))。2026-10-29 修正：absolute 曾误用
        # mann_whitney_auc_lower（该函数假设"分低=攻击"），得到 1-AUC 的倒数值 0.116。
        for kind, fn in (("absolute", auc_higher), ("ema", auc_higher), ("control", auc_higher), ("ideal", auc_higher)):
            auc = fn(scores_pos[kind], scores_neg[kind])
            lines.append(f"  {kind:<9} AUC = {auc:.3f}")
        lines.append(
            "  判读：AUC 高 → 信号存在；absolute 在非 IID 的问题是跨分布校准（部署迁移 FPR），"
            "参照/自适应检测通过自校准解决。"
        )

    (args.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已保存到 {args.out}/summary.txt")


if __name__ == "__main__":
    main()
