"""Build the cross-model summary for same-model atom benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
from typing import Any, Sequence

from experiments.run_causal_atom_benchmark import cluster_bootstrap
from experiments.run_cut_damage import write_csv


DEFAULT_RUNS = (
    Path("results/native_atom_v3_qwen3"),
    Path("results/native_atom_v3_qwen3_5_9b"),
    Path("results/native_atom_v3_gemma4_e4b"),
    Path("results/native_atom_v3_qwen2_5_0_5b"),
    Path("results/native_atom_v3_gpt2"),
    Path("results/native_atom_v3_pythia"),
)


LIKELIHOOD_PRIOR_METHODS = {
    "boundary_surprisal",
    "window_surprisal",
    "ppl_minimum",
}


def summarize_runs(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for path in paths:
        payload = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        assessment = payload["assessment"]
        methods = payload["method_summary"]
        standard = [
            row
            for row in methods
            if row["method"]
            not in {"right_reset", "output_kl_oracle", "output_nll_invariance"}
        ]
        best_standard = max(standard, key=lambda row: float(row["mean_kl_margin"]))
        likelihood = [row for row in methods if row["method"] in LIKELIHOOD_PRIOR_METHODS]
        best_likelihood = max(likelihood, key=lambda row: float(row["mean_kl_margin"]))
        nll = next(row for row in methods if row["method"] == "output_nll_invariance")
        rr = float(assessment["right_reset"])
        oracle = float(assessment["output_kl_oracle_upper_bound"])
        rows.append(
            {
                "model": payload["model"]["name"],
                "layer": payload["model"]["layer"],
                "documents": payload["documents"],
                "sources": payload["sources"],
                "rr_kl_margin": rr,
                "rr_ci_low": assessment["right_reset_ci"][0],
                "rr_ci_high": assessment["right_reset_ci"][1],
                "rr_fraction_of_oracle": assessment["fraction_of_oracle_margin"],
                "best_standard_method": best_standard["method"],
                "best_standard_margin": best_standard["mean_kl_margin"],
                "rr_gain_over_best_standard": rr - float(best_standard["mean_kl_margin"]),
                "best_likelihood_method": best_likelihood["method"],
                "best_likelihood_margin": best_likelihood["mean_kl_margin"],
                "rr_gain_over_best_likelihood": rr - float(best_likelihood["mean_kl_margin"]),
                "output_nll_margin": nll["mean_kl_margin"],
                "rr_gain_over_output_nll": rr - float(nll["mean_kl_margin"]),
                "positive_sources": assessment["positive_margin_sources"],
                "frozen_gate_passed": assessment["passes_frozen_criteria"],
            }
        )
    aggregate = {
        "models": len(rows),
        "total_document_model_pairs": sum(int(row["documents"]) for row in rows),
        "mean_rr_fraction_of_oracle": statistics.fmean(
            float(row["rr_fraction_of_oracle"]) for row in rows
        ),
        "mean_rr_gain_over_best_standard": statistics.fmean(
            float(row["rr_gain_over_best_standard"]) for row in rows
        ),
        "models_rr_beats_best_standard": sum(
            float(row["rr_gain_over_best_standard"]) > 0.0 for row in rows
        ),
        "models_rr_beats_output_nll": sum(
            float(row["rr_gain_over_output_nll"]) > 0.0 for row in rows
        ),
        "models_rr_beats_best_likelihood_prior": sum(
            float(row["rr_gain_over_best_likelihood"]) > 0.0 for row in rows
        ),
        "positive_source_model_pairs": sum(int(row["positive_sources"]) for row in rows),
        "total_source_model_pairs": sum(int(row["sources"]) for row in rows),
    }
    return rows, aggregate


def pairwise_comparisons(paths: Sequence[Path]) -> list[dict[str, Any]]:
    output = []
    for path in paths:
        payload = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        with (path / "document_methods.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        source_by_doc = {
            str(row["doc_id"]): str(row["source"])
            for row in rows
        }
        margins = {
            method: {
                str(row["doc_id"]): float(row["kl_separation_margin"])
                for row in rows
                if row["method"] == method
            }
            for method in sorted({row["method"] for row in rows})
        }
        rr = margins["right_reset"]
        for index, method in enumerate(sorted(margins)):
            if method == "right_reset":
                continue
            differences = {doc: rr[doc] - margins[method][doc] for doc in rr}
            low, high = cluster_bootstrap(
                differences,
                source_by_doc,
                samples=10000,
                seed=20260712 + index,
            )
            output.append(
                {
                    "model": payload["model"]["name"],
                    "comparator": method,
                    "comparator_class": (
                        "target_oracle"
                        if method == "output_kl_oracle"
                        else "counterfactual_behavioral"
                        if method == "output_nll_invariance"
                        else "likelihood_prior"
                        if method in LIKELIHOOD_PRIOR_METHODS
                        else "standard"
                    ),
                    "mean_rr_delta": statistics.fmean(differences.values()),
                    "delta_ci_low": low,
                    "delta_ci_high": high,
                    "rr_significantly_better": low > 0.0,
                    "rr_significantly_worse": high < 0.0,
                }
            )
    return output


def write_report(path: Path, rows: Sequence[dict[str, Any]], aggregate: dict[str, Any]) -> None:
    lines = [
        "# Same-model native atom sweep",
        "",
        "All runs use fixed atom counts, shared length constraints, shared DP, and "
        "same-model output-distribution KL as the primary target.",
        "",
        "| Model | RR margin (95% CI) | Oracle fraction | Best likelihood prior | RR gain | "
        "Reset-NLL gain | Sources positive |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['model']}` | {row['rr_kl_margin']:.4f} "
            f"[{row['rr_ci_low']:.4f}, {row['rr_ci_high']:.4f}] | "
            f"{row['rr_fraction_of_oracle']:.3f} | `{row['best_likelihood_method']}` | "
            f"{row['rr_gain_over_best_likelihood']:.4f} | "
            f"{row['rr_gain_over_output_nll']:.4f} | "
            f"{row['positive_sources']}/{row['sources']} |"
        )
    lines.extend(
        [
            "",
            f"- RR beat the strongest non-counterfactual baseline in "
            f"{aggregate['models_rr_beats_best_standard']}/{aggregate['models']} models.",
            f"- RR averaged {aggregate['mean_rr_fraction_of_oracle']:.1%} of the exact "
            "output-KL oracle margin.",
            f"- RR was positive on {aggregate['positive_source_model_pairs']}/"
            f"{aggregate['total_source_model_pairs']} source-model pairs.",
            f"- RR beat direct observed-token NLL selection in "
            f"{aggregate['models_rr_beats_output_nll']}/{aggregate['models']} models.",
            f"- RR beat the strongest likelihood-based prior-art adaptation in "
            f"{aggregate['models_rr_beats_best_likelihood_prior']}/{aggregate['models']} models.",
            "",
            "The non-counterfactual-baseline result is consistent and strong. Direct observed-token "
            "NLL is a genuinely competitive behavioral alternative and should remain a first-class "
            "comparator in the paper.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=list(DEFAULT_RUNS))
    parser.add_argument("--output-dir", type=Path, default=Path("results/native_atom_sweep"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, aggregate = summarize_runs(args.runs)
    pairwise = pairwise_comparisons(args.runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "model_summary.csv", rows)
    write_csv(args.output_dir / "pairwise_comparisons.csv", pairwise)
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {"models": rows, "pairwise_comparisons": pairwise, "aggregate": aggregate},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "report.md", rows, aggregate)
    print(json.dumps(aggregate, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
