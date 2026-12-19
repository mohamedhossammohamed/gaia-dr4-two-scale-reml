#!/usr/bin/env python3
"""Generate publication-grade figures (SVG + 300-DPI PNG) directly from data/*.json."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe editorial palette
TEAL = "#0F6E6E"
TEAL_LIGHT = "#D5ECEC"
SLATE = "#4A5568"
SLATE_LIGHT = "#CBD5E0"
RUST = "#C05621"
RUST_LIGHT = "#FBD3B6"
INK = "#1A202C"
MUTED = "#718096"
GRID = "#E2E8F0"
GOLD = "#B7791F"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#A0AEC0",
    "axes.linewidth": 0.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "svg.fonttype": "none",
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {FIG_DIR / stem}.svg and .png")


def make_fig1(rn: dict):
    floors_data = rn["sensitivity"]["floors"]
    floors = [0.0, 0.5, 1.0, 2.0]
    keys = ["0.0", "0.5", "1.0", "2.0"]

    k_reml = [floors_data[k]["two_scale"]["REML"]["kappa_hat"] for k in keys]
    k_reml_lo = [k_reml[i] - floors_data[k]["two_scale"]["REML"]["profile_ci_95_kappa"][0] for i, k in enumerate(keys)]
    k_reml_hi = [floors_data[k]["two_scale"]["REML"]["profile_ci_95_kappa"][1] - k_reml[i] for i, k in enumerate(keys)]

    k_ml = [floors_data[k]["two_scale"]["ML"]["kappa_hat"] for k in keys]
    k_ml_lo = [k_ml[i] - floors_data[k]["two_scale"]["ML"]["profile_ci_95_kappa"][0] for i, k in enumerate(keys)]
    k_ml_hi = [floors_data[k]["two_scale"]["ML"]["profile_ci_95_kappa"][1] - k_ml[i] for i, k in enumerate(keys)]

    sb_single = [floors_data[k]["single"]["s_b"] for k in keys]
    sb_reml = [floors_data[k]["two_scale"]["REML"]["s_b"] for k in keys]
    sb_ml = [floors_data[k]["two_scale"]["ML"]["s_b"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=150)
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): kappa vs floor
    style_ax(ax1)
    ax1.axhline(1.0, color="#A0AEC0", linestyle="--", linewidth=0.9, zorder=1)
    ax1.errorbar(floors, k_ml, yerr=[k_ml_lo, k_ml_hi], fmt="s--", color=RUST,
                 markersize=5.5, linewidth=1.6, capsize=3, label="Profile ML (biased)", zorder=3)
    ax1.errorbar(floors, k_reml, yerr=[k_reml_lo, k_reml_hi], fmt="o-", color=TEAL,
                 markersize=6.0, linewidth=2.0, capsize=3, label="Harville REML (exact)", zorder=4)

    # Annotate constant ~1.103x ratio at floor 1.0 mas
    ax1.annotate(
        "ML / REML = 1.103x\n(Neyman-Scott bias)",
        xy=(1.0, 0.5 * (k_ml[2] + k_reml[2])),
        xytext=(1.12, 1.12),
        fontsize=8.2,
        color=RUST,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.9, connectionstyle="arc3,rad=-0.15"),
    )
    ax1.annotate("0.5 mas\nnominal", xy=(0.5, k_reml[1]), xytext=(0.5, 0.42),
                 fontsize=7.8, color=MUTED, ha="center",
                 arrowprops=dict(arrowstyle="->", color="#A0AEC0", lw=0.8))

    ax1.set_title("(a) Principal-axis scale ratio vs. error floor", loc="left", pad=8)
    ax1.set_xlabel("Isotropic astrometric error floor (mas)")
    ax1.set_ylabel(r"Estimated scale ratio $\hat{\kappa} = \hat{s}_+ / \hat{s}_-$")
    ax1.set_xticks(floors)
    ax1.set_xlim(-0.12, 2.22)
    ax1.set_ylim(0.3, 3.1)
    ax1.legend(loc="upper left")

    # Panel (b): Gaussian s_b vs floor
    style_ax(ax2)
    ax2.plot(floors, sb_single, "D-", color=SLATE, markersize=5.5, linewidth=2.0, label="Single-scale", zorder=3)
    ax2.plot(floors, sb_reml, "o-", color=TEAL, markersize=6.0, linewidth=2.0, label="Two-scale REML", zorder=4)
    ax2.plot(floors, sb_ml, "s:", color=RUST, markersize=4.8, linewidth=1.3, label="Two-scale ML", zorder=2)

    g_single = 100.0 * (sb_single[-1] - sb_single[0]) / sb_single[0]
    g_reml = 100.0 * (sb_reml[-1] - sb_reml[0]) / sb_reml[0]
    ax2.text(2.04, sb_single[-1], f"+{g_single:.0f}%", color=SLATE, fontsize=8.8, fontweight="bold", va="center")
    ax2.text(2.04, sb_reml[-1] + 0.14, f"+{g_reml:.0f}%", color=TEAL, fontsize=8.8, fontweight="bold", va="center")

    ax2.set_title(r"(b) Gaussian precision $s_b$ stabilization", loc="left", pad=8)
    ax2.set_xlabel("Isotropic astrometric error floor (mas)")
    ax2.set_ylabel(r"Gaussian standard error $s_b$ ($\rho_*$)")
    ax2.set_xticks(floors)
    ax2.set_xlim(-0.12, 2.38)
    ax2.set_ylim(1.0, 5.6)
    ax2.legend(loc="upper left")

    save_fig(fig, "fig1_floor_sweep")


def make_fig2(rn: dict):
    cov = rn["coverage"]
    k_true_A = cov["truth_A_kappa_true"]
    k_true_B = cov["truth_B_kappa_true"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=150)
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Relative bias in kappa_hat (%) + 95% CI coverage
    style_ax(ax1, grid_axis="x")
    labels_a = [
        "Truth A (k=1.00)\nHarville REML",
        "Truth A (k=1.00)\nProfile ML",
        "Truth B (k=1.34)\nHarville REML",
        "Truth B (k=1.34)\nProfile ML",
    ]
    means_rel = [
        100.0 * (cov["A"]["REML"]["kappa_hat_mean"] - k_true_A) / k_true_A,
        100.0 * (cov["A"]["ML"]["kappa_hat_mean"] - k_true_A) / k_true_A,
        100.0 * (cov["Btruth"]["REML"]["kappa_hat_mean"] - k_true_B) / k_true_B,
        100.0 * (cov["Btruth"]["ML"]["kappa_hat_mean"] - k_true_B) / k_true_B,
    ]
    sds_rel = [
        100.0 * cov["A"]["REML"]["kappa_hat_sd"] / k_true_A,
        100.0 * cov["A"]["ML"]["kappa_hat_sd"] / k_true_A,
        100.0 * cov["Btruth"]["REML"]["kappa_hat_sd"] / k_true_B,
        100.0 * cov["Btruth"]["ML"]["kappa_hat_sd"] / k_true_B,
    ]
    ci_covs = [
        100.0 * cov["A"]["REML"]["kappa_profile_ci_coverage"],
        100.0 * cov["A"]["ML"]["kappa_profile_ci_coverage"],
        100.0 * cov["Btruth"]["REML"]["kappa_profile_ci_coverage"],
        100.0 * cov["Btruth"]["ML"]["kappa_profile_ci_coverage"],
    ]
    colors_a = [TEAL, RUST, TEAL, RUST]
    y_pos = np.arange(len(labels_a))[::-1]

    ax1.axvline(0.0, color=INK, linestyle="--", linewidth=0.9, zorder=1)
    for y, m, sd, c, cv in zip(y_pos, means_rel, sds_rel, colors_a, ci_covs):
        ax1.errorbar(m, y, xerr=sd, fmt="o", color=c, markersize=7, capsize=3.5, elinewidth=1.6, zorder=3)
        offset = 0.8 if m < 5 else 0.7
        ax1.text(m + offset, y, f"{m:+.2f}%  (CI cov: {cv:.2f}%)", va="center", ha="left",
                 fontsize=8.2, color=c, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a, fontsize=8.4)
    ax1.set_xlabel(r"Relative bias in $\hat{\kappa}$ (%)  [mean $\pm$ 1 SD, $B=2,048$]")
    ax1.set_title(r"(a) $\hat{\kappa}$ bias & 95% profile-CI coverage", loc="left", pad=8)
    ax1.set_xlim(-1.8, 22.0)
    ax1.set_ylim(-0.6, 3.6)

    # Panel (b): One-sided 95% upper-bound coverage at b_true = 5 rho*
    style_ax(ax2, grid_axis="x")
    labels_b = [
        "Truth B (k=1.34)\nSingle-scale",
        "Truth B (k=1.34)\nTwo-scale REML",
        "Truth B (k=1.34)\nTwo-scale ML",
        "Truth A (k=1.00)\nSingle-scale",
        "Truth A (k=1.00)\nTwo-scale REML",
        "Truth A (k=1.00)\nTwo-scale ML",
    ]
    vals_b = [
        100.0 * cov["Btruth"]["REML"]["b5_summary"]["ul_coverage_single_scale_untruncated"],
        100.0 * cov["Btruth"]["REML"]["b5_summary"]["ul_coverage_two_scale_untruncated"],
        100.0 * cov["Btruth"]["ML"]["b5_summary"]["ul_coverage_two_scale_untruncated"],
        100.0 * cov["A"]["REML"]["b5_summary"]["ul_coverage_single_scale_untruncated"],
        100.0 * cov["A"]["REML"]["b5_summary"]["ul_coverage_two_scale_untruncated"],
        100.0 * cov["A"]["ML"]["b5_summary"]["ul_coverage_two_scale_untruncated"],
    ]
    ses_b = [
        100.0 * math.sqrt(0.974609375 * (1 - 0.974609375) / 2048),
        100.0 * cov["Btruth"]["REML"]["b5_summary"]["two_scale_untruncated_mc_se"],
        100.0 * cov["Btruth"]["ML"]["b5_summary"]["two_scale_untruncated_mc_se"],
        100.0 * math.sqrt(0.9404296875 * (1 - 0.9404296875) / 2048),
        100.0 * cov["A"]["REML"]["b5_summary"]["two_scale_untruncated_mc_se"],
        100.0 * cov["A"]["ML"]["b5_summary"]["two_scale_untruncated_mc_se"],
    ]
    colors_b = [SLATE, TEAL, RUST, SLATE, TEAL, RUST]
    y_pos_b = np.arange(len(labels_b))[::-1]

    # Nominal 95% +/- 1.96 MC-SE band (~0.95%)
    mc_band = 1.96 * 100.0 * math.sqrt(0.95 * 0.05 / 2048)
    ax2.axvspan(95.0 - mc_band, 95.0 + mc_band, color="#EDF2F7", zorder=0, label="Nominal 95% +/- 1.96 MC-SE")
    ax2.axvline(95.0, color=INK, linestyle="--", linewidth=0.9, zorder=1)

    for y, v, se, c in zip(y_pos_b, vals_b, ses_b, colors_b):
        ax2.errorbar(v, y, xerr=1.96 * se, fmt="o", color=c, markersize=6.5, capsize=3, elinewidth=1.5, zorder=3)
        ax2.text(v + 1.96 * se + 0.18, y, f"{v:.2f}%", va="center", ha="left", fontsize=8.1, color=c, fontweight="bold")

    ax2.set_yticks(y_pos_b)
    ax2.set_yticklabels(labels_b, fontsize=8.0)
    ax2.set_xlabel(r"95% upper-bound coverage at $b_{\mathrm{true}} = 5\,\rho_*$ (%)")
    ax2.set_title("(b) Upper-bound calibration (with 95% MC CIs)", loc="left", pad=8)
    ax2.set_xlim(91.2, 99.6)
    ax2.set_ylim(-0.6, 5.6)

    save_fig(fig, "fig2_mc_calibration")


def make_fig3(sc: dict):
    models = sc["models"]
    names = ["Single-scale\n(k = 1.000)", "Two-scale REML\n(k = 1.214)", "Two-scale ML\n(k = 1.340)"]
    keys = ["single_scale", "two_scale_REML", "two_scale_ML"]

    sb_gauss = [models[k]["s_b_gaussian"] for k in keys]
    sb_cr = [models[k]["s_b_CR_corr_Gmin"] for k in keys]

    # Asteroid-only variance inflation ratio: (sum_asteroid_sq / d2^2) / s_b_gaussian^2
    var_ratio_single = (models["single_scale"]["sum_asteroid_sq"] / models["single_scale"]["d2"]**2) / (models["single_scale"]["s_b_gaussian"]**2)
    var_ratio_reml = (models["two_scale_REML"]["sum_asteroid_sq"] / models["two_scale_REML"]["d2"]**2) / (models["two_scale_REML"]["s_b_gaussian"]**2)
    var_ratio_tsai = 1.240  # Tsai (2026) Section S6.5

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=150)
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Gaussian vs Two-Way Cluster-Robust s_b
    style_ax(ax1)
    x = np.arange(len(names))
    w = 0.34
    bars1 = ax1.bar(x - w / 2, sb_gauss, width=w, color=[SLATE_LIGHT, TEAL_LIGHT, RUST_LIGHT],
                    edgecolor=[SLATE, TEAL, RUST], linewidth=1.2, label=r"Gaussian $s_b$", zorder=3)
    bars2 = ax1.bar(x + w / 2, sb_cr, width=w, color=[SLATE, TEAL, RUST],
                    edgecolor=INK, linewidth=0.7, label=r"Two-way CR $s_{b,\mathrm{CR}}$", zorder=3)

    ax1.axhline(2.103, color=INK, linestyle=":", linewidth=1.0, alpha=0.7, zorder=2)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}",
                 ha="center", va="bottom", fontsize=8.0, color=MUTED)
    for b in bars2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylabel(r"Standard error of $\hat{b}$ ($\rho_*$)")
    ax1.set_title(r"(a) Gaussian $s_b$ vs. two-way CR $s_{b,\mathrm{CR}}$", loc="left", pad=8)
    ax1.set_ylim(0, 2.82)
    # Custom legend patches for clarity
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor="#E2E8F0", edgecolor=SLATE, linewidth=1.1, label=r"Gaussian $s_b$ (light)"),
        Patch(facecolor=TEAL, edgecolor=INK, linewidth=0.7, label=r"Two-way CR $s_{b,\mathrm{CR}}$ (solid)"),
    ], loc="upper center", ncol=2, frameon=False, fontsize=8.0)

    # Panel (b): Asteroid-clustered variance ratio
    style_ax(ax2)
    labels_r = ["Proxy\nSingle-scale", "Proxy\nTwo-scale REML", "Tsai (2026)\nSection S6.5"]
    ratios = [var_ratio_single, var_ratio_reml, var_ratio_tsai]
    cols_r = [SLATE, TEAL, GOLD]
    xr = np.arange(len(labels_r))

    ax2.axhline(1.0, color=INK, linestyle="--", linewidth=0.9, zorder=1)
    bars_r = ax2.bar(xr, ratios, width=0.52, color=cols_r, edgecolor=INK, linewidth=0.7, zorder=3)
    se_notes = [f"({(math.sqrt(r)-1)*100:+.1f}% SE)" for r in ratios]
    for b, r, note in zip(bars_r, ratios, se_notes):
        ax2.text(b.get_x() + b.get_width() / 2, r + 0.025, f"{r:.3f}\n{note}",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)

    ax2.set_xticks(xr)
    ax2.set_xticklabels(labels_r, fontsize=8.6)
    ax2.set_ylabel(r"Asteroid-cluster / Gaussian variance ratio")
    ax2.set_title("(b) Within-asteroid correlation recovery", loc="left", pad=8)
    ax2.set_ylim(0, 1.50)

    save_fig(fig, "fig3_cluster_neutrality")


def main():
    rn = json.load(open(DATA / "report_numbers.json"))
    sc = json.load(open(DATA / "sensitivity_cluster.json"))
    make_fig1(rn)
    make_fig2(rn)
    make_fig3(sc)


if __name__ == "__main__":
    main()
