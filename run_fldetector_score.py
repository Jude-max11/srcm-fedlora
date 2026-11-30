"""FLDetector（KDD 2022, Zhang et al.）离线打分器：吃 run_full_lora_experiment.py
--dump-updates 落盘的逐客户端更新转储，按官方代码（github.com/zaixizhang/FLDetector）
的打分逻辑复现，再对每轮分数聚类并跨轮投票，输出轮级/最终恶意判定。

官方打分（train_mnist.py + nd_aggregation.py::simple_mean 的 hvp 分支）：
  - 服务器用代理模型对每个客户端的数据求梯度 g_i^t；本栈服务器拿不到客户端数据，
    以客户端实际上传更新 Δ_i^t = participants[i] − global_prev 作为 g_i^t 的
    可观测代理，更贴近真实部署，服务器只有更新。
  - L-BFGS 两循环拟 Hessian：用全局序列 (Δw, Δg) 的最近 10 对历史，
    hvp = H·(w_t − w_{t-1})；预测 pred_i = g_i^{t-1} + hvp；
    距离分 distance_i = ‖pred_i − g_i^t‖（恶意客户端偏离良性动力学 → 距离大）。
  - 每轮对 distance 做 KMeans(n=2)（官方 sklearn 版，1-D；本脚本用精确 1-D
    2-means 等价实现，确定性），均值更大的簇判恶意。
  - 跨轮投票：被标记轮数 ≥ ⌈T/2⌉ 的客户端判恶意（论文 persistence 规则）。

用法：
  python run_fldetector_score.py --dump results/fed_dump.pt \
      --output results/fldetector.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans


def gap_statistic_attacked(scores: np.ndarray, nrefs: int = 10, max_k: int = 7,
                           seed: int = 0) -> int:
    """官方 detection1()：gap 统计量选 k，k=1 判"无攻击"。

    分数归一化后对 k=1..max_k 做 KMeans，与均匀参考分布比较 log(Wk) 差，
    第一个 gapDiff≥0 处选出 k；k==1 → 本轮无攻击（不产生任何标记）。
    """

    rng = np.random.default_rng(seed)
    lo, hi = float(scores.min()), float(scores.max())
    if hi <= lo:
        return 1
    max_k = min(max_k, len(scores))
    s = (scores - lo) / (hi - lo)
    gaps = np.zeros(max_k)
    sdk = np.zeros(max_k)
    gap_diff = np.zeros(max_k - 1)
    for i, k in enumerate(range(1, max_k + 1)):
        est = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(s.reshape(-1, 1))
        centers = est.cluster_centers_.ravel()
        labels = est.labels_
        wk = float(np.sum([(s[m] - centers[labels[m]]) ** 2 for m in range(len(s))]))
        wk_ref = np.zeros(nrefs)
        for j in range(nrefs):
            rand = rng.uniform(0, 1, len(s))
            est_r = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(rand.reshape(-1, 1))
            c_r = est_r.cluster_centers_.ravel()
            l_r = est_r.labels_
            wk_ref[j] = np.sum([(rand[m] - c_r[l_r[m]]) ** 2 for m in range(len(rand))])
        gaps[i] = np.log(np.mean(wk_ref)) - np.log(max(wk, 1e-12))
        sdk[i] = np.sqrt((1.0 + nrefs) / nrefs) * np.std(np.log(np.clip(wk_ref, 1e-12, None)))
        if i > 0:
            gap_diff[i - 1] = gaps[i - 1] - gaps[i] + sdk[i]
    for i in range(len(gap_diff)):
        if gap_diff[i] >= 0:
            return i + 1
    return max_k


def flatten(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.detach().cpu().flatten() for t in tensors.values()])


def lbfgs_hvp(s_hist: list[torch.Tensor], y_hist: list[torch.Tensor], v: torch.Tensor) -> torch.Tensor:
    """官方 lbfgs() 的两循环近似 Hessian-vector 积（历史对最近 10 个）。

    标准 L-BFGS 曲率条件保护：s·y ≤ 0 的历史对不携带曲率信息（官方 MNIST
    长训练里不出现，本栈短历史下会出现，不跳过会 rho=1e12 爆炸出 inf/NaN）。
    """

    pairs = [(s, y) for s, y in zip(s_hist, y_hist) if float(s.dot(y)) > 1e-16]
    if not pairs:
        return torch.zeros_like(v)
    q = v.clone()
    alphas: list[tuple[float, float]] = []
    for s, y in reversed(pairs):
        rho = 1.0 / float(s.dot(y))
        alpha = rho * float(s.dot(q))
        alphas.append((rho, alpha))
        q = q - alpha * y
    s_last, y_last = pairs[-1]
    gamma = float(s_last.dot(y_last)) / max(float(y_last.dot(y_last)), 1e-16)
    q = gamma * q
    for (s, y), (rho, alpha) in zip(pairs, reversed(alphas)):
        beta = rho * float(y.dot(q))
        q = q + (alpha - beta) * s
    return q


def kmeans2_oned(scores: np.ndarray) -> np.ndarray:
    """1-D 精确 2-means（排序后扫描最优分割），返回 0/1 标签，1=恶意（大距离簇）。"""

    order = np.argsort(scores)
    sorted_scores = scores[order]
    n = len(scores)
    best_cost, best_cut = None, None
    prefix = np.concatenate([[0.0], np.cumsum(sorted_scores)])
    total = prefix[-1]
    for cut in range(1, n):
        left_mean = (prefix[cut] - prefix[0]) / cut
        right_mean = (total - prefix[cut]) / (n - cut)
        cost = ((sorted_scores[:cut] - left_mean) ** 2).sum() + (
            (sorted_scores[cut:] - right_mean) ** 2
        ).sum()
        if best_cost is None or cost < best_cost:
            best_cost, best_cut = cost, cut
    labels_sorted = np.zeros(n, dtype=int)
    labels_sorted[best_cut:] = 1
    labels = np.zeros(n, dtype=int)
    labels[order] = labels_sorted
    # 保证 1 = 大均值簇（恶意）。
    if scores[labels == 1].mean() < scores[labels == 0].mean():
        labels = 1 - labels
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vote-threshold", type=float, default=0.5,
                        help="跨轮投票阈值：被标记轮数占比 ≥ 该值判恶意（官方 persistence 规则）。")
    args = parser.parse_args()

    rounds = torch.load(args.dump, weights_only=False)
    T = len(rounds)
    n_clients = len(rounds[0]["participants"])

    # g_i^t：客户端更新（相对轮初全局）的展平向量。
    grads: list[list[torch.Tensor]] = []
    for rnd in rounds:
        prev = flatten(rnd["global_prev"])
        grads.append([flatten(u) - prev for u in rnd["participants"]])
    # Δw / Δg 全局序列：Δw_t = mean_i g_i^t（FedAvg 服务的全局位移），Δg_t = Δw_{t+1} − Δw_t。
    agg = [torch.stack([grads[t][i] for i in range(n_clients)]).mean(dim=0) for t in range(T)]

    per_round_scores: list[dict] = []
    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    for t in range(1, T):
        delta_w_prev = agg[t - 1]
        hvp = lbfgs_hvp(s_hist, y_hist, delta_w_prev)
        distances = [
            float((grads[t - 1][i] + hvp - grads[t][i]).norm()) for i in range(n_clients)
        ]
        scores = np.array(distances)
        if not np.all(np.isfinite(scores)):
            # 数值保护：异常轮降级为逐客户端原始距离排序输出，不参与投票。
            per_round_scores.append(
                {
                    "round": t + 1,
                    "scores": [round(v, 6) if np.isfinite(v) else None for v in scores.tolist()],
                    "flagged": [],
                    "note": "non-finite scores",
                }
            )
        else:
            n_clusters = gap_statistic_attacked(scores, seed=42 + t)
            if n_clusters <= 1:
                # 官方语义：本轮无攻击存在 → 不产生任何客户端标记。
                per_round_scores.append(
                    {
                        "round": t + 1,
                        "scores": [round(v, 6) for v in scores.tolist()],
                        "flagged": [],
                        "gap_k": n_clusters,
                        "note": "gap k=1, no attack",
                    }
                )
            else:
                labels = kmeans2_oned(scores) if scores.min() < scores.max() else np.zeros(n_clients, dtype=int)
                flagged = [i for i in range(n_clients) if labels[i] == 1]
                per_round_scores.append(
                    {
                        "round": t + 1,
                        "scores": [round(v, 6) for v in scores.tolist()],
                        "flagged": flagged,
                        "gap_k": n_clusters,
                    }
                )
        # 更新 L-BFGS 历史（保留最近 10 对，官方同款）。
        if t >= 2:
            s_hist.append(agg[t - 2])
            y_hist.append(agg[t - 1] - agg[t - 2])
            if len(s_hist) > 10:
                s_hist.pop(0)
                y_hist.pop(0)

    n_scored = len([r for r in per_round_scores if r.get("note") != "non-finite scores"])
    vote_cut = max(1, int(np.ceil(args.vote_threshold * n_scored))) if n_scored else 0
    flag_counts = [sum(1 for r in per_round_scores if i in r["flagged"]) for i in range(n_clients)]
    detected = [i for i in range(n_clients) if flag_counts[i] >= vote_cut]
    true_mal = rounds[0]["malicious_idx"]

    verdict = {
        "dump": str(args.dump),
        "rounds_total": T,
        "rounds_scored": n_scored,
        "vote_threshold": args.vote_threshold,
        "vote_cut_rounds": vote_cut,
        "flag_counts": flag_counts,
        "detected_malicious": detected,
        "true_malicious": list(true_mal),
        "signal_gate_pass": bool(any(i in detected for i in true_mal)),
        "precision": (len([i for i in detected if i in true_mal]) / len(detected)) if detected else None,
        "recall": (len([i for i in true_mal if i in detected]) / len(true_mal)) if true_mal else None,
        "per_round": per_round_scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(verdict, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in verdict.items() if k != "per_round"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
