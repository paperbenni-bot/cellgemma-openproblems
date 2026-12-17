"""Command-line entry point for the CellGemma x OpenProblems pilot."""

from __future__ import annotations

import argparse
import json
import shutil

from cellgemma_openproblems import config
from cellgemma_openproblems.bootstrap import run_bootstrap
from cellgemma_openproblems.bridge import (
    build_bridge_prompts,
    build_controls,
    controls_summary,
    load_bridge_cache,
    load_controls,
    read_bridge_rows,
    run_bridge_generation,
    select_bridge_rows,
    write_bridge_rows,
)
from cellgemma_openproblems.bridge_decoder import run_bridge_decoder
from cellgemma_openproblems.bridge_signal import score_bridge
from cellgemma_openproblems.constrained import (
    build_constraints,
    finalize_constrained,
    load_constrained_cache,
    load_constrained_prompts,
    run_constrained_decoder,
    run_constrained_generation,
    score_constrained,
)
from cellgemma_openproblems.data import PreparedData, load_prepared, prepare_all
from cellgemma_openproblems.decoder import run_decoder
from cellgemma_openproblems.pilot import (
    build_pilot_prompts,
    read_pilot_rows,
    select_pilot_rows,
    write_pilot_rows,
)
from cellgemma_openproblems.signal import score_pilot
from cellgemma_openproblems.sparse_benchmark import build_prompts as build_sparse_prompts
from cellgemma_openproblems.sparse_benchmark import read_rows as read_sparse_rows
from cellgemma_openproblems.sparse_benchmark import (
    run_sparse_generation,
    select_public_rows_with_dose,
)
from cellgemma_openproblems.sparse_benchmark import write_rows as write_sparse_rows
from cellgemma_openproblems.sparse_eval import (
    load_existing_preliminary,
    run_ablation_512_scoring,
    run_full_scoring,
)
from cellgemma_openproblems.stage1 import load_cache, run_stage1


def _prepare(args: argparse.Namespace) -> PreparedData:
    prepared = prepare_all()
    rows = select_pilot_rows(prepared.obs, prepared.dose_map)
    write_pilot_rows(rows)
    build_pilot_prompts(prepared, rows)
    print(
        f"prepared {len(prepared.target_genes)} target genes, {len(prepared.vocab_genes)} vocab genes"
    )
    print(f"selected {len(rows)} pilot rows -> {config.PILOT_DIR / 'pilot_rows.csv'}")
    return prepared


def _load_rows() -> list:
    path = config.PILOT_DIR / "pilot_rows.csv"
    if not path.exists():
        raise SystemExit("pilot rows missing; run `uv run cellgemma-pilot prepare` first")
    return read_pilot_rows(path)


def _generate(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    rows = _load_rows()
    results = run_stage1(
        prepared,
        rows,
        max_tokens=args.max_tokens,
        limit=args.limit,
    )
    print(f"cached responses: {len(results)}/{len(rows)}")
    if results:
        mean_latency = sum(r.latency_s for r in results) / len(results)
        mean_tokens = sum(r.completion_tokens for r in results) / len(results)
        print(f"mean latency {mean_latency:.1f}s, mean completion tokens {mean_tokens:.1f}")


def _score(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    rows = _load_rows()
    results = list(load_cache(config.PILOT_DIR / "stage1_responses.jsonl").values())
    if len(results) < len(rows):
        raise SystemExit(f"only {len(results)}/{len(rows)} responses cached; run generate first")
    summary = score_pilot(prepared, rows, results)
    overall = summary["overall"]
    keep = (
        "n_rows",
        "n_sign_observations",
        "weighted_sign_concordance",
        "weighted_constant_up_concordance",
        "weighted_model_minus_constant_up",
        "mean_abs_enrichment",
        "mean_auroc_abs_threshold",
        "mean_topk_enrichment",
    )
    print(
        json.dumps(
            {
                "n_rows": overall["n_rows"],
                "mean_genes_emitted": overall["mean_genes_emitted"],
                **{view: {k: overall[view][k] for k in keep} for view in ("raw", "residual")},
            },
            indent=2,
        )
    )


def _decoder(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    rows = _load_rows()
    results = list(load_cache(config.PILOT_DIR / "stage1_responses.jsonl").values())
    summary = run_decoder(prepared, rows, results)
    for name, metrics in summary["models"].items():
        print(
            f"{name:20s} MRRMSE={metrics['MRRMSE']:.3f} MAE={metrics['mae']:.3f} "
            f"Pearson={metrics['pearson']:.3f} Spearman={metrics['spearman']:.3f}"
        )
    print(
        "reference full public test:", json.dumps(summary["reference_global_mean_all_public_test"])
    )


def _cost(_: argparse.Namespace) -> None:
    results = list(load_cache(config.PILOT_DIR / "stage1_responses.jsonl").values())
    if not results:
        raise SystemExit("no cached responses; run generate first")
    total_tokens = sum(r.completion_tokens for r in results)
    total_latency = sum(r.latency_s for r in results)
    tok_per_s = total_tokens / total_latency
    total_rows = 298 + 96 + 151
    estimates = {}
    for n_tokens in (128, 256, 512):
        seconds_per_row = n_tokens / tok_per_s
        estimates[str(n_tokens)] = {
            "seconds_per_row": seconds_per_row,
            "hours_545_rows": seconds_per_row * total_rows / 3600.0,
        }
    payload = {
        "measured_completion_tokens": total_tokens,
        "measured_latency_s": total_latency,
        "measured_tokens_per_s": tok_per_s,
        "total_rows": total_rows,
        "estimates": estimates,
        "note": "linear token scaling; prompt prefill assumed cached/reused",
    }
    out = config.PILOT_DIR / "cost_estimate.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def _bridge_prepare(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = build_controls(prepared)
    rows = select_bridge_rows(prepared.obs, prepared.dose_map)
    write_bridge_rows(rows)
    build_bridge_prompts(prepared, controls, rows)
    print(f"built controls for variants {list(config.BRIDGE_VARIANTS)}")
    print(json.dumps(controls_summary(controls), indent=2))
    print(f"selected {len(rows)} bridge rows -> {config.BRIDGE_DIR / 'bridge_rows.csv'}")


def _bridge_generate(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = load_controls()
    rows = read_bridge_rows()
    results = run_bridge_generation(
        prepared,
        rows,
        controls,
        reps=args.reps,
        variants=tuple(args.variants),
        max_tokens=args.max_tokens,
        limit=args.limit,
    )
    print(f"bridge responses: {len(results)}")
    if results:
        print(
            f"mean latency {sum(r.latency_s for r in results) / len(results):.1f}s, "
            f"mean completion {sum(r.completion_tokens for r in results) / len(results):.1f}"
        )


def _bridge_score(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    rows = read_bridge_rows()
    results = list(load_bridge_cache().values())
    if not results:
        raise SystemExit("no bridge responses; run bridge-generate first")
    summary = score_bridge(prepared, rows, results)
    print(f"best variant: {summary['best_variant']}")
    print(json.dumps(summary["criteria_signal"], indent=2))


def _bridge_decoder(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    rows = read_bridge_rows()
    results = list(load_bridge_cache().values())
    signal = json.loads(
        (config.BRIDGE_DIR / "signal_metrics_compact.json").read_text(encoding="utf-8")
    )
    controls = load_controls()
    summary = run_bridge_decoder(
        prepared,
        rows,
        results,
        str(signal["best_variant"]),
        controls,
    )
    for name, metrics in summary["models"].items():
        print(
            f"{name:28s} MRRMSE={metrics['MRRMSE']:.3f} MAE={metrics['mae']:.3f} "
            f"Pearson={metrics['pearson']:.3f} Spearman={metrics['spearman']:.3f}"
        )
    print(json.dumps(summary["criteria_decoder"], indent=2))


def _bridge_finalize(_: argparse.Namespace) -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    signal = json.loads(
        (config.BRIDGE_DIR / "signal_metrics_compact.json").read_text(encoding="utf-8")
    )
    decoder = json.loads((config.BRIDGE_DIR / "decoder_metrics.json").read_text(encoding="utf-8"))
    best = str(signal["best_variant"])
    criteria = {
        "is_de_residual_sign": signal["criteria_signal"][best]["is_de_residual_sign"],
        "topk_enrichment": signal["criteria_signal"][best]["topk_enrichment"],
        "decoder_MRRMSE_improvement": decoder["criteria_decoder"],
    }
    verdict = "GO" if all(c["pass"] for c in criteria.values()) else "NO-GO"
    payload = {
        "verdict": verdict,
        "best_variant": best,
        "criteria": criteria,
        "signal": signal,
        "decoder": decoder,
    }
    (config.REPORT_DIR / "bridge_pilot_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(config.BRIDGE_DIR / "bridge_rows.csv", config.REPORT_DIR / "bridge_rows.csv")
    shutil.copyfile(
        config.BRIDGE_DIR / "signal_metrics_compact.json",
        config.REPORT_DIR / "bridge_signal_metrics.json",
    )
    shutil.copyfile(
        config.BRIDGE_DIR / "decoder_metrics.json",
        config.REPORT_DIR / "bridge_decoder_metrics.json",
    )
    shutil.copyfile(
        config.BRIDGE_DIR / "controls_metadata.json",
        config.REPORT_DIR / "bridge_controls_metadata.json",
    )
    cache = load_bridge_cache()
    compact = [
        {
            "variant": r.variant,
            "replicate": r.replicate,
            "row_id": r.row_id,
            "split": r.split,
            "cell_type": r.cell_type,
            "sm_name": r.sm_name,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "latency_s": r.latency_s,
            "finish_reason": r.finish_reason,
            "response_text": r.response_text,
        }
        for r in sorted(cache.values(), key=lambda x: (x.variant, x.row_id, x.replicate))
    ]
    (config.REPORT_DIR / "bridge_stage1_responses.json").write_text(
        json.dumps(compact, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"verdict": verdict, "best_variant": best, "criteria": criteria}, indent=2))


def _constrained_prepare(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = load_controls()
    rows = read_bridge_rows()
    load_constrained_prompts(prepared, controls, rows)
    _, metadata = build_constraints(prepared, args.method)
    print(json.dumps(metadata, indent=2))
    print(f"wrote constrained prompts and constraints for method={args.method}")


def _constrained_generate(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = load_controls()
    rows = read_bridge_rows()
    results = run_constrained_generation(
        prepared,
        rows,
        controls,
        method=args.method,
        reps=args.reps,
        max_tokens=args.max_tokens,
        limit=args.limit,
    )
    print(f"constrained responses: {len(results)}")
    if results:
        print(
            f"mean latency {sum(r.latency_s for r in results) / len(results):.1f}s, "
            f"mean completion {sum(r.completion_tokens for r in results) / len(results):.1f}"
        )


def _constrained_score(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    rows = read_bridge_rows()
    results = list(load_constrained_cache(args.method).values())
    if not results:
        raise SystemExit("no constrained responses; run constrained-generate first")
    summary = score_constrained(prepared, rows, results, method=args.method)
    print(json.dumps(summary["fixed_criteria"], indent=2))


def _constrained_decoder(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = load_controls()
    rows = read_bridge_rows()
    results = list(load_constrained_cache(args.method).values())
    summary = run_constrained_decoder(prepared, rows, results, controls, method=args.method)
    for name, metrics in summary["models"].items():
        print(
            f"{name:28s} MRRMSE={metrics['MRRMSE']:.3f} MAE={metrics['mae']:.3f} "
            f"Pearson={metrics['pearson']:.3f} Spearman={metrics['spearman']:.3f}"
        )
    print(json.dumps(summary["fixed_criteria"], indent=2))


def _constrained_finalize(args: argparse.Namespace) -> None:
    payload = finalize_constrained(args.method)
    print(json.dumps({"verdict": payload["verdict"], "criteria": payload["criteria"]}, indent=2))


def _sparse_prepare(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = load_controls()
    rows = select_public_rows_with_dose(prepared.obs, prepared.dose_map)
    write_sparse_rows(rows)
    build_sparse_prompts(prepared, controls, rows)
    print(f"selected {len(rows)} public_test rows -> {config.SPARSE_DIR / 'rows.csv'}")
    print(f"prompts -> {config.SPARSE_DIR / 'prompts.jsonl'}")


def _sparse_generate(args: argparse.Namespace) -> None:
    prepared = load_prepared()
    controls = load_controls()
    rows = read_sparse_rows()
    counts = run_sparse_generation(
        prepared,
        controls,
        rows,
        methods=tuple(args.methods),
        reps=args.reps,
        max_tokens=args.max_tokens,
        limit=args.limit,
    )
    print(f"cached counts: {counts}")


def _sparse_preliminary(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    preliminary = load_existing_preliminary(prepared)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "sparse_benchmark_preliminary.json").write_text(
        json.dumps(preliminary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(preliminary, indent=2))


def _sparse_score_512(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    compact = run_ablation_512_scoring(prepared)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        config.SPARSE_DIR / "metrics_512_compact.json",
        config.REPORT_DIR / "sparse_benchmark_512_metrics.json",
    )
    summary = compact["models"]["constrained_C_512"]
    print(
        f"512 ablation: P@64={summary['precision_64']['mean']:.4f} "
        f"F1@64={summary['f1_64']['mean']:.4f} "
        f"is_de_sign={summary['sign_concordance_is_de_residual']['mean']:.4f}"
    )


def _sparse_score(_: argparse.Namespace) -> None:
    prepared = load_prepared()
    compact = run_full_scoring(prepared)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        config.SPARSE_DIR / "metrics_compact.json",
        config.REPORT_DIR / "sparse_benchmark_metrics.json",
    )
    shutil.copyfile(
        config.SPARSE_DIR / "by_compound.csv",
        config.REPORT_DIR / "sparse_benchmark_by_compound.csv",
    )
    shutil.copyfile(config.SPARSE_DIR / "rows.csv", config.REPORT_DIR / "sparse_benchmark_rows.csv")
    for family in ("models", "baselines"):
        print(f"=== {family}")
        for name, summary in compact[family].items():
            p = summary.get("precision_64", {}).get("mean")
            r = summary.get("recall_64", {}).get("mean")
            f = summary.get("f1_64", {}).get("mean")
            s = summary.get("sign_concordance_is_de_residual", {}).get("mean")

            def fmt(x: float | None) -> str:
                return "n/a" if x is None else f"{x:.4f}"

            print(f"{name:28s} P@64={fmt(p)} R@64={fmt(r)} F1@64={fmt(f)} is_de_sign={fmt(s)}")


def _bootstrap(_: argparse.Namespace) -> None:
    payload = run_bootstrap()
    print(json.dumps(payload, indent=2))


def _publish(_: argparse.Namespace) -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = config.PILOT_DIR / "pilot_rows.csv"
    shutil.copyfile(rows_path, config.REPORT_DIR / "pilot_rows.csv")

    results = load_cache(config.PILOT_DIR / "stage1_responses.jsonl")
    compact = []
    for row_id in sorted(results):
        r = results[row_id]
        compact.append(
            {
                "row_id": r.row_id,
                "row_index": r.row_index,
                "split": r.split,
                "cell_type": r.cell_type,
                "sm_name": r.sm_name,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_s": r.latency_s,
                "finish_reason": r.finish_reason,
                "response_text": r.response_text,
            }
        )
    (config.REPORT_DIR / "stage1_responses.json").write_text(
        json.dumps(compact, indent=2) + "\n", encoding="utf-8"
    )
    for name in (
        "signal_metrics.json",
        "decoder_metrics.json",
        "cost_estimate.json",
        "bootstrap.json",
    ):
        src = config.PILOT_DIR / name
        if src.exists():
            shutil.copyfile(src, config.REPORT_DIR / name)
    print(f"published small reports to {config.REPORT_DIR}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cellgemma-pilot")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prepare = sub.add_parser("prepare", help="build controls/baseline and select pilot rows")
    p_prepare.set_defaults(func=_prepare)
    p_generate = sub.add_parser("generate", help="run sequential Stage-1 generation")
    p_generate.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p_generate.add_argument("--limit", type=int, default=None)
    p_generate.set_defaults(func=_generate)
    p_score = sub.add_parser("score", help="score Stage-1 signal")
    p_score.set_defaults(func=_score)
    p_decoder = sub.add_parser("decoder", help="fit/evaluate the tiny ridge decoder")
    p_decoder.set_defaults(func=_decoder)
    p_cost = sub.add_parser("cost", help="estimate full-data generation cost")
    p_cost.set_defaults(func=_cost)
    p_bridge_prepare = sub.add_parser(
        "bridge-prepare", help="build control variants and bridge rows"
    )
    p_bridge_prepare.set_defaults(func=_bridge_prepare)
    p_bridge_generate = sub.add_parser("bridge-generate", help="run bridge Stage-1 replicates")
    p_bridge_generate.add_argument("--reps", type=int, default=config.BRIDGE_REPS)
    p_bridge_generate.add_argument("--variants", nargs="+", default=list(config.BRIDGE_VARIANTS))
    p_bridge_generate.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p_bridge_generate.add_argument("--limit", type=int, default=None)
    p_bridge_generate.set_defaults(func=_bridge_generate)
    p_bridge_score = sub.add_parser("bridge-score", help="score bridge signal")
    p_bridge_score.set_defaults(func=_bridge_score)
    p_bridge_decoder = sub.add_parser("bridge-decoder", help="tiny decoder on best variant")
    p_bridge_decoder.set_defaults(func=_bridge_decoder)
    p_bridge_finalize = sub.add_parser("bridge-finalize", help="apply go/no-go criteria")
    p_bridge_finalize.set_defaults(func=_bridge_finalize)

    p_constrained_prepare = sub.add_parser(
        "constrained-prepare", help="build target-gene token bias and constrained prompts"
    )
    p_constrained_prepare.add_argument(
        "--method", choices=["logit_bias", "grammar"], default="logit_bias"
    )
    p_constrained_prepare.set_defaults(func=_constrained_prepare)
    p_constrained_generate = sub.add_parser(
        "constrained-generate", help="run target-gene-constrained generation"
    )
    p_constrained_generate.add_argument(
        "--method", choices=["logit_bias", "grammar"], default="logit_bias"
    )
    p_constrained_generate.add_argument("--reps", type=int, default=config.BRIDGE_REPS)
    p_constrained_generate.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p_constrained_generate.add_argument("--limit", type=int, default=None)
    p_constrained_generate.set_defaults(func=_constrained_generate)
    p_constrained_score = sub.add_parser(
        "constrained-score", help="score constrained signal against fixed-k criteria"
    )
    p_constrained_score.add_argument(
        "--method", choices=["logit_bias", "grammar"], default="logit_bias"
    )
    p_constrained_score.set_defaults(func=_constrained_score)
    p_constrained_decoder = sub.add_parser(
        "constrained-decoder", help="tiny decoder on constrained responses"
    )
    p_constrained_decoder.add_argument(
        "--method", choices=["logit_bias", "grammar"], default="logit_bias"
    )
    p_constrained_decoder.set_defaults(func=_constrained_decoder)
    p_constrained_finalize = sub.add_parser(
        "constrained-finalize", help="apply constrained go/no-go criteria"
    )
    p_constrained_finalize.add_argument(
        "--method", choices=["logit_bias", "grammar"], default="logit_bias"
    )
    p_constrained_finalize.set_defaults(func=_constrained_finalize)

    p_sparse_prepare = sub.add_parser(
        "sparse-prepare", help="select 96 public_test rows and build sparse benchmark prompts"
    )
    p_sparse_prepare.set_defaults(func=_sparse_prepare)
    p_sparse_generate = sub.add_parser(
        "sparse-generate", help="run resumable sequential sparse benchmark generation"
    )
    p_sparse_generate.add_argument(
        "--methods",
        nargs="+",
        choices=["unconstrained_C", "constrained_C"],
        default=list(config.SPARSE_METHODS),
    )
    p_sparse_generate.add_argument("--reps", type=int, default=config.SPARSE_REPS)
    p_sparse_generate.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p_sparse_generate.add_argument("--limit", type=int, default=None)
    p_sparse_generate.set_defaults(func=_sparse_generate)

    p_sparse_preliminary = sub.add_parser(
        "sparse-preliminary", help="rescore existing pilots with sparse benchmark metrics"
    )
    p_sparse_preliminary.set_defaults(func=_sparse_preliminary)
    p_sparse_score = sub.add_parser(
        "sparse-score", help="score full sparse benchmark and baselines"
    )
    p_sparse_score.set_defaults(func=_sparse_score)
    p_sparse_score_512 = sub.add_parser(
        "sparse-score-512", help="score optional 512-token single-replicate ablation"
    )
    p_sparse_score_512.set_defaults(func=_sparse_score_512)

    p_bootstrap = sub.add_parser("bootstrap", help="row-level confidence intervals")
    p_bootstrap.set_defaults(func=_bootstrap)
    p_publish = sub.add_parser("publish", help="copy small reports into reports/")
    p_publish.set_defaults(func=_publish)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
