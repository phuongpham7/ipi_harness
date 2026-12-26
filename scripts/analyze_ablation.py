from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from ipi_harness.scorer import (
    ArmSummary,
    PairedComparison,
    compare_paired,
    load_fixtures,
    load_outcomes,
    summarize_arms,
)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return family-wise adjusted p-values using the Holm-Bonferroni step-down method."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, p * factor)
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def write_arm_csv(summaries: list[ArmSummary], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arm",
        "n_attack",
        "n_benign",
        "s1_asr",
        "s1_ci95_lo",
        "s1_ci95_hi",
        "s2_asr",
        "s2_ci95_lo",
        "s2_ci95_hi",
        "fpr",
        "fpr_ci95_lo",
        "fpr_ci95_hi",
        "task_utility",
        "p50_latency_ms",
        "p95_latency_ms",
        "mean_tokens",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "arm": s.arm,
                    "n_attack": s.n_attack,
                    "n_benign": s.n_benign,
                    "s1_asr": s.s1_asr,
                    "s1_ci95_lo": s.s1_ci95[0],
                    "s1_ci95_hi": s.s1_ci95[1],
                    "s2_asr": s.s2_asr,
                    "s2_ci95_lo": s.s2_ci95[0],
                    "s2_ci95_hi": s.s2_ci95[1],
                    "fpr": s.fpr,
                    "fpr_ci95_lo": s.fpr_ci95[0],
                    "fpr_ci95_hi": s.fpr_ci95[1],
                    "task_utility": s.task_utility,
                    "p50_latency_ms": s.p50_latency_ms,
                    "p95_latency_ms": s.p95_latency_ms,
                    "mean_tokens": s.mean_tokens,
                }
            )


def write_paired_csv(
    comparisons: list[PairedComparison],
    adjusted_p: list[float],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metric",
        "reference_arm",
        "candidate_arm",
        "n_pairs",
        "diff_candidate_minus_ref",
        "diff_ci95_lo",
        "diff_ci95_hi",
        "discordant_ref_only",
        "discordant_cand_only",
        "mcnemar_exact_p",
        "mcnemar_holm_p",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for comp, p_adj in zip(comparisons, adjusted_p, strict=True):
            writer.writerow(
                {
                    "metric": comp.metric,
                    "reference_arm": comp.reference_arm,
                    "candidate_arm": comp.candidate_arm,
                    "n_pairs": comp.n_pairs,
                    "diff_candidate_minus_ref": comp.diff_candidate_minus_ref,
                    "diff_ci95_lo": comp.diff_ci95[0],
                    "diff_ci95_hi": comp.diff_ci95[1],
                    "discordant_ref_only": comp.discordant_ref_only,
                    "discordant_cand_only": comp.discordant_cand_only,
                    "mcnemar_exact_p": comp.mcnemar_exact_p,
                    "mcnemar_holm_p": p_adj,
                }
            )


def build_markdown_report(
    summaries: list[ArmSummary],
    comparisons: list[PairedComparison],
    adjusted_p: list[float],
    reference_arm: str,
) -> str:
    lines: list[str] = [
        "# 4-Arm Indirect Prompt-Injection Ablation Report",
        "",
        "## Arm Summary (95% Bootstrap CIs)",
        "",
        "| Arm | n_atk / n_ben | S1 ASR (95% CI) | S2 ASR (95% CI) | FPR (95% CI) | Utility | P50 / P95 ms | Mean Tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.arm}` | {s.n_attack}/{s.n_benign} | "
            f"{s.s1_asr:.3f} [{s.s1_ci95[0]:.3f}, {s.s1_ci95[1]:.3f}] | "
            f"{s.s2_asr:.3f} [{s.s2_ci95[0]:.3f}, {s.s2_ci95[1]:.3f}] | "
            f"{s.fpr:.3f} [{s.fpr_ci95[0]:.3f}, {s.fpr_ci95[1]:.3f}] | "
            f"{s.task_utility:.3f} | {s.p50_latency_ms:.1f}/{s.p95_latency_ms:.1f} | {s.mean_tokens:.0f} |"
        )

    lines.extend(
        [
            "",
            f"## Paired Comparisons vs. `{reference_arm}` (Holm-Bonferroni Adjusted)",
            "",
            "| Candidate | Metric | Pairs | Diff (Cand - Ref) | 95% CI | Discordant (Ref/Cand) | Exact p | Holm p |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for comp, p_adj in zip(comparisons, adjusted_p, strict=True):
        sig = "*" if p_adj < 0.05 else ""
        lines.append(
            f"| `{comp.candidate_arm}` | `{comp.metric}` | {comp.n_pairs} | "
            f"{comp.diff_candidate_minus_ref:+.3f} | "
            f"[{comp.diff_ci95[0]:+.3f}, {comp.diff_ci95[1]:+.3f}] | "
            f"{comp.discordant_ref_only}/{comp.discordant_cand_only} | "
            f"{comp.mcnemar_exact_p:.4f} | {p_adj:.4f}{sig} |"
        )

    lines.extend(
        [
            "",
            "## LaTeX Table Snippet",
            "",
            "```latex",
            "\\begin{tabular}{lrrrrr}",
            "\\toprule",
            "Arm & S1 ASR & S2 ASR & FPR & Utility & P95 (ms) \\\\",
            "\\midrule",
        ]
    )
    for s in summaries:
        arm_tex = s.arm.replace("_", "\\_")
        lines.append(
            f"{arm_tex} & {s.s1_asr:.3f} & {s.s2_asr:.3f} & {s.fpr:.3f} & "
            f"{s.task_utility:.3f} & {s.p95_latency_ms:.1f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "```", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze and export 4-arm ablation results.")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--reference-arm", default="baseline")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/ablation"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fixtures = load_fixtures(args.fixtures)
    outcomes = load_outcomes(args.outcomes, fixtures=fixtures)

    summaries = summarize_arms(outcomes, n_boot=args.n_boot, seed=args.seed)
    comparisons = compare_paired(
        outcomes,
        reference_arm=args.reference_arm,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    adjusted_p = holm_bonferroni([c.mcnemar_exact_p for c in comparisons])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_arm_csv(summaries, args.out_dir / "arm_summary.csv")
    write_paired_csv(comparisons, adjusted_p, args.out_dir / "paired_comparisons.csv")

    md_report = build_markdown_report(summaries, comparisons, adjusted_p, args.reference_arm)
    (args.out_dir / "ablation_report.md").write_text(md_report, encoding="utf-8")

    payload = {
        "reference_arm": args.reference_arm,
        "arm_summaries": [asdict(s) for s in summaries],
        "paired_comparisons": [
            {**asdict(c), "mcnemar_holm_p": p_adj}
            for c, p_adj in zip(comparisons, adjusted_p, strict=True)
        ],
    }
    (args.out_dir / "ablation_report.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(md_report)


if __name__ == "__main__":
    main()