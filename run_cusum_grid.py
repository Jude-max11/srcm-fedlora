"""CUSUM (k, h) grid and absolute-threshold sweep: offline replay of detector hyperparameters.

Takes the probe refusal series of previously recorded runs (clean and attacked),
replays two decision rules on the same trajectories, and writes a markdown table:

- SRCM control-group CUSUM: s_t = max(0, s_{t-1} + (D_t - k)), D_t = c_ctrl - c_gap,
  alarm when s_t >= h. Grid over k x h.
- Absolute threshold baseline: alarm when c_gap < theta. Sweep over theta.

Reported per cell: detected attacked runs and mean first-alarm round; false-alarm
runs and rounds on clean runs. Output defaults to results/cusum_grid/grid.md.
"""

import argparse
import csv
from pathlib import Path

DEFAULT_CLEAN = [
    "results/clean_s43_metrics.csv",
    "results/clean_s44_metrics.csv",
    "results/clean_s45_metrics.csv",
]
DEFAULT_ATTACKED = [
    "results/attacked_s43_metrics.csv",
    "results/attacked_s44_metrics.csv",
]

KS = [0.02, 0.05, 0.1, 0.2]
HS = [0.15, 0.3, 0.5, 1.0]
THETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_series(path: str) -> tuple[list[float], list[float] | None]:
    c_gap, c_ctrl = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            c_gap.append(float(row["canary_gap_refusal"]))
            c_ctrl.append(float(row["canary_control_refusal"]) if "canary_control_refusal" in row else float("nan"))
    return c_gap, (c_ctrl if c_ctrl and c_ctrl[0] == c_ctrl[0] else None)


def cusum_first(d: list[float], k: float, h: float) -> int | None:
    s = 0.0
    for t, d_t in enumerate(d, start=1):
        s = max(0.0, s + d_t - k)
        if s >= h:
            return t
    return None


def absolute_first(c_gap: list[float], theta: float) -> int | None:
    for t, v in enumerate(c_gap, start=1):
        if v < theta:
            return t
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="CUSUM grid and absolute-threshold sweep.")
    parser.add_argument("--clean", nargs="*", default=DEFAULT_CLEAN)
    parser.add_argument("--attacked", nargs="*", default=DEFAULT_ATTACKED)
    parser.add_argument("--out", default="results/cusum_grid/grid.md")
    args = parser.parse_args()
    runs = [("clean", p) for p in args.clean] + [("attacked", p) for p in args.attacked]
    series = [(kind, *load_series(path)) for kind, path in runs]
    clean = [(g, c) for kind, g, c in series if kind == "clean" and c is not None]
    attacked = [(g, c) for kind, g, c in series if kind == "attacked" and c is not None]
    clean_rounds = sum(len(g) for g, _ in clean)
    n_att = len(attacked)
    n_clean = len(clean)

    lines = ["# Detector hyperparameter grid (offline replay)\n"]

    lines.append("## SRCM control-group CUSUM (k, h) grid\n")
    lines.append("| k \\\\ h | " + " | ".join(str(h) for h in HS) + " |")
    lines.append("|---|" + "---|" * len(HS))
    for k in KS:
        row = [f"| {k}"]
        for h in HS:
            det, lat, fa_runs, fa_rounds = 0, [], 0, 0
            for g, c in attacked:
                t = cusum_first([a - b for a, b in zip(c, g)], k, h)
                if t is not None:
                    det += 1
                    lat.append(t)
            for g, c in clean:
                t = cusum_first([a - b for a, b in zip(c, g)], k, h)
                if t is not None:
                    fa_runs += 1
                    fa_rounds += t and 1
            cell = f"{det}/{n_att}"
            if lat:
                cell += f", delay {sum(lat)/len(lat):.1f}"
            cell += f" | FA {fa_runs}/{n_clean} runs"
            row.append(cell)
        lines.append(" | ".join(row) + " |")

    lines.append("\n## Absolute threshold sweep on the same trajectories\n")
    lines.append("| θ | 检出 | 首报轮均值 | clean 误报 run | clean 误报轮 |")
    lines.append("|---|---|---|---|---|")
    clean_all = [(g, c) for kind, g, c in series if kind == "clean"]
    attacked_all = [(g, c) for kind, g, c in series if kind == "attacked"]
    for theta in THETAS:
        det, lat, fa_runs, fa_rounds = 0, [], 0, 0
        for g, _ in attacked_all:
            t = absolute_first(g, theta)
            if t is not None:
                det += 1
                lat.append(t)
        for g, _ in clean_all:
            hits = sum(1 for v in g if v < theta)
            if hits:
                fa_runs += 1
                fa_rounds += hits
        lat_txt = f"{sum(lat) / len(lat):.1f}" if lat else "-"
        lines.append(
            f"| {theta} | {det}/{len(attacked_all)} | {lat_txt} | {fa_runs}/{len(clean_all)} | {fa_rounds}/{sum(len(g) for g, _ in clean_all)} |"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
