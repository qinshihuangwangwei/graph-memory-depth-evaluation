"""Post-review, read-only reanalysis of saved stream summaries; never generates streams.

Run from any directory. Outputs are separate from the frozen analysis and refuse
overwrite. Uses numpy only; no imports from ivrc or the historical analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("NULL", "K025", "K050", "K075", "SIGNAL+")
X = np.array([0., .25, .5, .75, 1.])


def saved_array(data, condition, method="mechanism", metric="far_rec@k"):
    seeds = data["seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Empty or duplicate seed list")
    rows = data["conditions"][condition][method]
    if len(rows) != len(seeds):
        raise ValueError(f"Length mismatch: {condition}/{method}")
    # Historical rows have no seed field: pairing relies on the run script's
    # documented append order. Refuse conflicting IDs if an explicit ID exists.
    for seed, row in zip(seeds, rows):
        if "seed" in row and row["seed"] != seed:
            raise ValueError("Row seed disagrees with top-level seed order")
    out = np.array([row[metric] for row in rows], dtype=float)
    if not np.isfinite(out).all():
        raise ValueError(f"Nonfinite {condition}/{method}/{metric}; do not drop rows")
    return out


def paired_curve(y, B=10000, seed=0):
    """Fit each seed's five measurements, then bootstrap entire seed blocks."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[1] != 5 or len(y) < 2 or not np.isfinite(y).all():
        raise ValueError("Require finite n-by-5 paired observations, n>=2")
    if B < 100:
        raise ValueError("At least 100 bootstrap resamples required")
    design = np.column_stack([X**2, X, np.ones(5)])
    coef = np.linalg.lstsq(design, y.T, rcond=None)[0].T
    mean = coef.mean(axis=0)
    rng = np.random.default_rng(seed)
    boot = np.array([coef[rng.integers(0, len(y), len(y))].mean(axis=0)
                     for _ in range(B)])
    neg = boot[:, 0] < 0
    peaks = -boot[neg, 1] / (2 * boot[neg, 0])
    per_negative = coef[:, 0] < 0
    per_peaks = -coef[per_negative, 1] / (2 * coef[per_negative, 0])
    n_neg = int(per_negative.sum())
    n_nonzero = int(np.count_nonzero(coef[:, 0]))
    # Exact one-sided sign test for median curvature < 0, iid seed blocks.
    # This is a post-hoc diagnostic, not a replacement preregistered test family.
    p_sign = sum(math.comb(n_nonzero, j) for j in range(n_neg, n_nonzero + 1)) / 2**n_nonzero
    return {
        "n": len(y), "B": B, "bootstrap_seed": seed,
        "condition_means": y.mean(axis=0).tolist(),
        "beta2": float(mean[0]), "beta1": float(mean[1]),
        "beta2_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
        "peak": float(-mean[1] / (2 * mean[0])) if mean[0] < 0 else None,
        "peak_ci95_conditional_negative": np.percentile(peaks, [2.5, 97.5]).tolist() if len(peaks) else None,
        "negative_bootstrap_replicates": int(neg.sum()),
        "negative_seed_curvatures": n_neg,
        "per_seed_peak_median": float(np.median(per_peaks)) if len(per_peaks) else None,
        "per_seed_peak_central95": np.percentile(per_peaks, [2.5, 97.5]).tolist() if len(per_peaks) else None,
        "posthoc_sign_p_one_sided": p_sign,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "code/outputs/confirm_results.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "revision_2026-11-27/reanalysis")
    args = ap.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw)
    y = np.column_stack([saved_array(data, c) for c in CONDITIONS])
    curve = paired_curve(y)
    comparisons = {}
    a = saved_array(data, "SIGNAL+")
    for method in ("ppr", "one_hop", "ppmi_svd"):
        diff = a - saved_array(data, "SIGNAL+", method)
        rng = np.random.default_rng(0)
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                         for _ in range(10000)])
        comparisons[method] = {"mean_difference": float(diff.mean()),
                               "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
    decoy = saved_array(data, "DECOY", metric="decoy_prec")
    result = {
        "status": "post-review descriptive reanalysis; not a new confirmatory run",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pairing": "top-level seed order; rows contain no independently verifiable probe log",
        "curve": curve, "signal_comparisons": comparisons,
        "decoy_precision_mean": float(decoy.mean()),
        "unresolved": ["H2 baseline and estimand", "P1 candidate-pool recall expectation",
                       "matching checks", "complete preregistered H1/H2 multiplicity chain"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = [args.out_dir / "saved_reanalysis.json", args.out_dir / "saved_reanalysis.md"]
    if any(p.exists() for p in targets):
        raise FileExistsError("Refusing to overwrite reanalysis; choose a new --out-dir")
    ci = curve["peak_ci95_conditional_negative"]
    lines = ["# 保存结果的配对重分析（事后更正）", "",
             "只读取已保存的流级汇总；未生成确认流，未重算逐探针指标，也未替换冻结结论。", "",
             f"- 输入 SHA-256：`{result['input_sha256']}`",
             f"- 环境：Python {result['python']}，NumPy {result['numpy']}",
             f"- 配对单位：{len(y)} 个种子，每个种子保留五条件；行顺序依赖历史运行脚本。",
             "- Bootstrap：10,000 次，随机种子 0，同一种子索引用于所有条件。", "",
             "| 量 | 复算结果 |", "|---|---|",
             f"| 二次系数 | {curve['beta2']:.6f}；95% CI {curve['beta2_ci95']} |",
             f"| 五条件均值曲线的峰值 | {curve['peak']:.6f}；95% CI [{ci[0]:.6f}, {ci[1]:.6f}] |",
             f"| 负曲率 | {curve['negative_seed_curvatures']}/{len(y)} 个种子；{curve['negative_bootstrap_replicates']}/10000 次 bootstrap |",
             f"| 流间峰值中位数 | {curve['per_seed_peak_median']:.6f} |",
             f"| 流间峰值中央95%区间（不是中位数CI） | {curve['per_seed_peak_central95']} |",
             f"| 事后单侧符号检验 p | {curve['posthoc_sign_p_one_sided']:.6g} |", "",
             "符号检验检验独立种子曲率中位数是否小于零；它不检验竞争原因，也不完成预注册检验族。峰值区间条件于负曲率，不含生成器和模型选择的不确定性。", "",
             "| SIGNAL+ 差值：机制减基线 | 均值 | 配对95%区间 |", "|---|---|---|"]
    for method, item in comparisons.items():
        lines.append(f"| {method} | {item['mean_difference']:+.6f} | {item['ci95']} |")
    lines += ["", f"诱饵命中 precision 均值为 {decoy.mean():.6f}，不计算不匹配的基础率、TOST 或机会水平判定。",
              "", "H1：曲线形状得到描述性及事后配对分析支持；原五均值 F 检验和完整主假设校正链仍未修复。",
              "H2/P1/匹配：缺逐探针候选池、目标和排名日志，保持未决。原分析的 DEV 标题为模板残留，原文件因冻结哈希保持不变。"]
    with targets[0].open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    with targets[1].open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
