from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def task_scores(
    records: dict[str, dict[str, Any]], tasks: list[str]
) -> dict[str, float]:
    frame = pd.DataFrame(list(records.values()))
    if frame.empty:
        raise ValueError("Cannot score an empty prediction set")
    scores: dict[str, float] = {}
    for task in tasks:
        subset = frame[frame["task"] == task]
        if subset.empty:
            scores[task] = float("nan")
        else:
            scores[task] = float(subset["correct"].astype(bool).mean())
    return scores


def overall_score(records: dict[str, dict[str, Any]]) -> float:
    if not records:
        raise ValueError("Cannot score an empty prediction set")
    return float(
        np.mean([bool(record["correct"]) for record in records.values()])
    )


def compute_layer_statistics(
    baseline_scores: pd.Series,
    bypass_scores: pd.DataFrame,
    epsilon: float = 1e-8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rows of bypass_scores are zero-based layers; columns are proxy tasks.
    d_i^(l) = P_i(base) - P_i(bypass).
    """
    performance_drop = bypass_scores.copy()
    for task in performance_drop.columns:
        performance_drop[task] = baseline_scores[task] - bypass_scores[task]

    values = performance_drop.to_numpy(dtype=float)
    mu = np.nanmean(values, axis=1)
    sigma = np.nanstd(values, axis=1, ddof=0)
    response_breadth = np.nanmean(values > 0.0, axis=1)
    positive_mu = np.maximum(mu, 0.0)
    gra_score = response_breadth * (positive_mu**2) / (
        positive_mu + sigma + epsilon
    )

    statistics = pd.DataFrame(
        {
            "layer_index_0based": performance_drop.index.astype(int),
            "layer_number_1based": performance_drop.index.astype(int) + 1,
            "mu": mu,
            "sigma": sigma,
            "r": response_breadth,
            "S_GRA": gra_score,
        }
    )
    statistics["GRA_rank"] = (
        statistics["S_GRA"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    statistics = statistics.sort_values("layer_index_0based").reset_index(drop=True)
    return performance_drop, statistics


def write_analysis(
    output_dir: str | Path,
    tasks: list[str],
    baseline_records: dict[str, dict[str, Any]],
    layer_records: dict[int, dict[str, dict[str, Any]]],
    epsilon: float,
    top_k: int,
    intervention: str = "full_block",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir)
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    baseline = pd.Series(task_scores(baseline_records, tasks), name="baseline")
    bypass = pd.DataFrame(
        {
            layer: task_scores(records, tasks)
            for layer, records in layer_records.items()
        }
    ).T
    bypass.index.name = "layer_index_0based"
    bypass = bypass.sort_index()

    performance_drop, statistics = compute_layer_statistics(
        baseline, bypass, epsilon=epsilon
    )
    baseline_overall = overall_score(baseline_records)
    layer_overall = {
        layer: overall_score(records)
        for layer, records in layer_records.items()
    }
    statistics["baseline_overall_score"] = baseline_overall
    statistics["bypass_overall_score"] = statistics[
        "layer_index_0based"
    ].map(layer_overall)
    statistics["overall_performance_drop"] = (
        statistics["baseline_overall_score"]
        - statistics["bypass_overall_score"]
    )

    overall_rows = [
        {
            "condition": "baseline",
            "layer_index_0based": "",
            "layer_number_1based": "",
            "overall_score": baseline_overall,
        }
    ]
    overall_rows.extend(
        {
            "condition": {
                "full_block": "complete_block_bypass",
                "self_attn": "self_attention_bypass",
                "attention": "hybrid_attention_token_mixer_bypass",
            }[intervention],
            "layer_index_0based": layer,
            "layer_number_1based": layer + 1,
            "overall_score": layer_overall[layer],
        }
        for layer in sorted(layer_overall)
    )
    pd.DataFrame(overall_rows).to_csv(
        analysis_dir / "overall_scores_by_layer.csv", index=False
    )
    baseline.rename("score").to_csv(
        analysis_dir / "baseline_task_scores.csv",
        header=True,
        index_label="task",
    )
    bypass.to_csv(analysis_dir / "bypass_task_scores.csv")
    performance_drop.to_csv(
        analysis_dir / "task_performance_drop_matrix.csv"
    )
    # Backward-compatible alias used by earlier experiment scripts.
    performance_drop.to_csv(analysis_dir / "task_degradation_matrix.csv")
    (bypass - baseline).to_csv(
        analysis_dir / "bypass_performance_change_matrix.csv"
    )
    statistics.to_csv(
        analysis_dir / "gra_layer_statistics.csv", index=False
    )
    legacy_statistics = statistics.rename(
        columns={
            "r": "positive_task_ratio",
            "S_GRA": "delta_share",
            "GRA_rank": "rank",
            "overall_performance_drop": "overall_degradation",
        }
    )
    legacy_statistics.to_csv(
        analysis_dir / "layer_statistics.csv", index=False
    )

    ranked = statistics.sort_values(
        ["S_GRA", "layer_index_0based"],
        ascending=[False, True],
    )
    selected = ranked.head(min(top_k, len(ranked)))
    payload = {
        "intervention": intervention,
        "N_task": len(tasks),
        "proxy_tasks": tasks,
        "selection_metric": "S_GRA",
        "performance_drop_definition": (
            "d_i^(l) = P_i(f_theta) - P_i(f_theta^(-l))"
        ),
        "response_breadth_definition": "r^(l) = mean_i I[d_i^(l) > 0]",
        "top_k_requested": top_k,
        "S_layer_0based": selected["layer_index_0based"].tolist(),
        "S_layer_1based": selected["layer_number_1based"].tolist(),
        "selected_layers_0based": selected["layer_index_0based"].tolist(),
        "selected_layers_1based": selected["layer_number_1based"].tolist(),
        "ranking_by_S_GRA": ranked.to_dict(orient="records"),
        "ranking": ranked.to_dict(orient="records"),
    }
    with (analysis_dir / "topk_gra_layers.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    legacy_payload = dict(payload)
    legacy_ranked = ranked.rename(
        columns={
            "r": "positive_task_ratio",
            "S_GRA": "delta_share",
            "GRA_rank": "rank",
            "overall_performance_drop": "overall_degradation",
        }
    )
    legacy_payload["ranking"] = legacy_ranked.to_dict(orient="records")
    with (analysis_dir / "topk_layers.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(legacy_payload, handle, ensure_ascii=False, indent=2)
    return bypass, performance_drop, statistics
