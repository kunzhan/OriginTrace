from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _heatmap(
    values: pd.DataFrame,
    output_paths: tuple[Path, ...],
    title: str,
    colorbar_label: str,
    row_label: str,
) -> None:
    row_labels = [f"L{int(layer) + 1}" for layer in values.index]
    display = values.copy() * 100.0
    display.index = row_labels
    width = max(14.0, 0.48 * len(display.columns))
    height = max(8.0, 0.38 * len(display.index))
    fig, axis = plt.subplots(figsize=(width, height))
    sns.heatmap(
        display,
        cmap="RdBu_r",
        center=0.0,
        ax=axis,
        cbar_kws={"label": colorbar_label},
        linewidths=0.15,
        linecolor="white",
    )
    axis.set_title(title)
    axis.set_xlabel(r"Proxy task $T_i$ (MMMU subject)")
    axis.set_ylabel(row_label)
    axis.tick_params(axis="x", labelrotation=55, labelsize=8)
    axis.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.tight_layout()
    for output_path in output_paths:
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_visualizations(
    output_dir: str | Path,
    bypass_scores: pd.DataFrame,
    performance_drop: pd.DataFrame,
    statistics: pd.DataFrame,
    intervention: str = "full_block",
) -> None:
    analysis_dir = Path(output_dir) / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    bypass_minus_baseline = -performance_drop
    short_label, long_label = {
        "full_block": ("complete-block", "complete Transformer block"),
        "self_attn": ("self-attention", "self-attention sublayer"),
        "attention": (
            "hybrid-attention/token-mixer",
            "attention or linear-attention token mixer",
        ),
    }[intervention]
    _heatmap(
        bypass_minus_baseline,
        (analysis_dir / "bypass_performance_change_heatmap.png",),
        f"MMMU Proxy Tasks: Performance Change after {short_label} Bypass",
        r"$P_i(f_\theta^{(-l)})-P_i(f_\theta)$ (percentage points)",
        rf"Bypassed {long_label}, layer $l$ (1-based)",
    )
    _heatmap(
        performance_drop,
        (
            analysis_dir / "task_performance_drop_heatmap.png",
            analysis_dir / "task_degradation_heatmap.png",
        ),
        f"Task-wise Bypass-Induced Performance Drop ({short_label})",
        r"$d_i^{(l)}=P_i(f_\theta)-P_i(f_\theta^{(-l)})$ (percentage points)",
        rf"Bypassed {long_label}, layer $l$ (1-based)",
    )

    ordered = statistics.sort_values("layer_index_0based")
    x_values = ordered["layer_number_1based"].to_numpy()
    mu_values = ordered["mu"].to_numpy()
    sigma_values = ordered["sigma"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(
        x_values,
        mu_values * 100.0,
        marker="o",
        label=r"Mean drop $\mu^{(l)}$",
    )
    axes[0].fill_between(
        x_values,
        (mu_values - sigma_values) * 100.0,
        (mu_values + sigma_values) * 100.0,
        alpha=0.2,
        label=r"$\mu^{(l)} \pm \sigma^{(l)}$",
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Performance drop (pp)")
    axes[0].legend()

    axes[1].plot(
        x_values,
        ordered["r"].to_numpy(),
        marker="o",
        color="#2166ac",
        label=r"Positive-contribution breadth $r^{(l)}$",
    )
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel(r"$r^{(l)}$")
    axes[1].legend()

    axes[2].plot(
        x_values,
        ordered["S_GRA"].to_numpy(),
        marker="o",
        color="#b2182b",
        label=r"GRA score $S_{\rm GRA}^{(l)}$",
    )
    axes[2].set_xlabel(r"Layer $l$ (1-based)")
    axes[2].set_ylabel(r"$S_{\rm GRA}^{(l)}$")
    axes[2].legend()
    fig.suptitle(
        f"General Response-Aware (GRA) Layer Scores on MMMU Proxy Tasks\n"
        f"Intervention: {short_label} bypass"
    )
    fig.tight_layout()
    for filename in ("gra_layer_score_summary.png", "layer_contribution_summary.png"):
        fig.savefig(
            analysis_dir / filename,
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(fig)
