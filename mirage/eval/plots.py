"""Benchmark figures (static PNG for the docs).

Style follows the project's data-viz rules: fixed categorical slots (baselines =
slot 1 blue, MSFS = slot 2 orange, extra line series take the next slots in
order), a legend for >= 2 series, thin bars, hairline recessive grid, ink-coloured
text (never series-coloured), value labels on bar tips, one y-axis per chart.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
PRETTY = {
    "A_1shot": "A · 1-shot", "B_concat": "B · concat", "C_mean": "C · mean", "D_msfs3": "D · MSFS-3",
    "D_msfs3_cyc": "D · MSFS-3 cyc", "D_msfs5_cyc": "D · MSFS-5 cyc", "abl_quality_nosteer": "weights only",
    "abl_frame_orthogonal": "frame ⊥ (poster)", "abl_frame_ellipsoid": "frame ellipsoid",
}
MAIN = ["A_1shot", "B_concat", "C_mean", "D_msfs3", "D_msfs3_cyc", "D_msfs5_cyc"]
ABL = ["abl_quality_nosteer", "abl_frame_orthogonal", "abl_frame_ellipsoid", "D_msfs3"]
SWEEP = ["sw_lambda0", "sw_default", "sw_lambda1", "sw_lambda1_rad0.5", "sw_lambda1_rad0.25", "sw_rank8", "sw_rank16"]
PRETTY.update({"sw_lambda0": "λ = 0 (no steering)", "sw_default": "λ = 0.5, ρ×1, r auto (default)",
               "sw_lambda1": "λ = 1", "sw_lambda1_rad0.5": "λ = 1, ρ×0.5", "sw_lambda1_rad0.25": "λ = 1, ρ×0.25",
               "sw_rank8": "r = 8", "sw_rank16": "r = 16"})


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
        "legend.fontsize": 8.5, "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    return plt


def _legend_handles():
    from matplotlib.lines import Line2D

    return [Line2D([], [], marker="o", ls="", ms=7, color=SLOT[0], mec=SURFACE, mew=1.5, label="baseline / variant"),
            Line2D([], [], marker="o", ls="", ms=7, color=SLOT[1], mec=SURFACE, mew=1.5, label="MSFS (proposed)")]


def _dots(ax, names, stats, metric, title, fmt="{:.3f}", scale=1.0, proposed=lambda n: n.startswith("D_"),
          min_span=None):
    """Horizontal dot plot of means with 95% CI whiskers (no zero baseline needed, unlike bars)."""
    ys = np.arange(len(names))[::-1]
    means = np.array([stats[n][metric]["mean"] * scale for n in names])
    lo = np.array([stats[n][metric]["lo"] * scale for n in names])
    hi = np.array([stats[n][metric]["hi"] * scale for n in names])
    for y, m, a, b, n in zip(ys, means, lo, hi, names):
        col = SLOT[1] if proposed(n) else SLOT[0]
        ax.plot([a, b], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([m], [y], "o", ms=8, color=col, mec=SURFACE, mew=2, zorder=3)
        ax.annotate(fmt.format(m), (b, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK)
    finite = np.concatenate([lo[np.isfinite(lo)], hi[np.isfinite(hi)]])
    if finite.size:
        a, b = float(finite.min()), float(finite.max())
        nonneg = a >= 0
        span = max(b - a, min_span if min_span is not None else 0.01 * max(abs(b), 1e-3))
        if b - a < span:  # degenerate range (e.g. every WER is 0): widen to a readable window
            mid = 0.5 * (a + b)
            a, b = mid - 0.5 * span, mid + 0.5 * span
            if nonneg and a < 0:
                a, b = 0.0, span
        left = a - 0.08 * span
        if nonneg:
            left = max(left, 0.0)
        ax.set_xlim(left, b + 0.30 * span)
    ax.set_yticks(ys, [PRETTY.get(n, n) for n in names])
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left")
    return _legend_handles()


def _bars(ax, names, values, title, fmt="{:.2f}", proposed=lambda n: n.startswith("D_")):
    """Zero-based bars for magnitudes (RTF)."""
    xs = np.arange(len(names))
    ax.bar(xs, values, width=0.42, color=[SLOT[1] if proposed(n) else SLOT[0] for n in names], zorder=2)
    top = max([v for v in values if np.isfinite(v)] + [1e-6])
    ax.set_ylim(0, top * 1.18)
    for x, v in zip(xs, values):
        ax.text(x, v + 0.02 * top, fmt.format(v), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(xs, [PRETTY.get(n, n) for n in names], rotation=20, ha="right")
    ax.tick_params(axis="x", length=0)
    ax.set_title(title, loc="left")
    return _legend_handles()


def make_plots(out: str | Path) -> list[Path]:
    out = Path(out)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").exists() else None
    if s is None:
        from mirage.eval.benchmark import summarize

        s = summarize(out)
    plt = _style()
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    written = []
    stats = s["configs"]

    main = [n for n in MAIN if n in stats]
    if main:
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
        panels = [("sim_ecapa_ref", "Speaker similarity · ECAPA vs references", "{:.3f}", 1, 0.02),
                  ("sim_wavlm_gt", "Speaker similarity · WavLM vs held-out recording", "{:.3f}", 1, 0.01),
                  ("wer", "Word error rate (%) · Whisper large-v3-turbo", "{:.1f}", 100, 2.0),
                  ("squim_mos", "Naturalness · SQUIM-MOS", "{:.2f}", 1, 0.1)]
        handles = None
        for ax, (m, title, fmt, scale, span) in zip(axes.ravel(), panels):
            if all(np.isfinite(stats[n][m]["mean"]) for n in main):
                handles = _dots(ax, main, stats, m, title, fmt, scale, min_span=span)
            else:
                ax.set_visible(False)
        if handles:
            fig.legend(handles=handles, loc="upper right", ncols=2, bbox_to_anchor=(0.99, 1.02))
        fig.suptitle(f"Configs A–D on LibriTTS-R test-clean ({s['n_speakers']} unseen speakers, "
                     f"{s['n_targets']} targets; mean ± 95% CI)", x=0.01, ha="left", fontsize=10.5, color=INK)
        fig.tight_layout()
        p = figs / "main_metrics.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        handles = _bars(ax, main, [stats[n]["rtf"]["mean"] for n in main],
                        "Real-time factor on RTX 3050 Ti Laptop (lower is faster)")
        ax.legend(handles=handles, loc="upper left")
        p = figs / "rtf.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    abl = [n for n in ABL if n in stats]
    if len(abl) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
        h = _dots(axes[0], abl, stats, "sim_ecapa_ref", "Steering ablation · ECAPA SIM", "{:.3f}",
                  proposed=lambda n: n == "D_msfs3", min_span=0.02)
        _dots(axes[1], abl, stats, "wer", "Steering ablation · WER (%)", "{:.1f}", 100,
              proposed=lambda n: n == "D_msfs3", min_span=2.0)
        fig.legend(handles=h, loc="upper right", ncols=2, bbox_to_anchor=(0.99, 1.06))
        fig.tight_layout()
        p = figs / "ablation.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    sweep = [n for n in SWEEP if n in stats]
    if len(sweep) >= 3:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        h = _dots(axes[0], sweep, stats, "sim_ecapa_ref", "Sweep · ECAPA SIM", "{:.3f}",
                  proposed=lambda n: n == "sw_default", min_span=0.02)
        _dots(axes[1], sweep, stats, "wer", "Sweep · WER (%)", "{:.1f}", 100, proposed=lambda n: n == "sw_default",
              min_span=2.0)
        _dots(axes[2], sweep, stats, "squim_mos", "Sweep · SQUIM-MOS", "{:.2f}", proposed=lambda n: n == "sw_default",
              min_span=0.1)
        for ax in axes[1:]:
            ax.set_yticklabels([])
        fig.legend(handles=h, loc="upper right", ncols=2, bbox_to_anchor=(0.99, 1.06))
        fig.suptitle("Steering strength λ, plausibility radius ρ and subspace rank r (cyclic, K = 3; disjoint speakers)",
                     x=0.01, ha="left", fontsize=10.5, color=INK, y=1.04)
        fig.tight_layout()
        p = figs / "sweep.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    lf = out / "longform.json"
    if lf.exists():
        rows = json.loads(lf.read_text(encoding="utf-8"))
        configs = list(dict.fromkeys(r["config"] for r in rows))
        color = {"A_1shot": SLOT[0], "D_msfs3_cyc": SLOT[1], "C_mean": SLOT[2], "D_msfs3": SLOT[3]}
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        grid = np.linspace(0, 1, 41)
        ends = []
        for c in configs:
            curves = []
            for r in (r for r in rows if r["config"] == c):
                t = np.asarray(r["times"])
                if len(t) >= 2:
                    curves.append(np.interp(grid, (t - t.min()) / (t.max() - t.min() + 1e-9), r["sims"]))
            if not curves:
                continue
            C = np.stack(curves)
            m, se = C.mean(0), C.std(0) / np.sqrt(len(C))
            col = color.get(c, SLOT[4])
            ax.fill_between(grid * 100, m - se, m + se, color=col, alpha=0.10, linewidth=0)
            ax.plot(grid * 100, m, color=col, linewidth=2, solid_capstyle="round", label=PRETTY.get(c, c))
            ax.plot([100], [m[-1]], "o", ms=8, color=col, mec=SURFACE, mew=2)
            ends.append((m[-1], c))
        span = np.diff(ax.get_ylim())[0]
        ends.sort()
        if all(b[0] - a[0] > 0.06 * span for a, b in zip(ends[:-1], ends[1:])):  # label only when ends separate
            for v, c in ends:
                ax.annotate(f"{PRETTY.get(c, c)}  {v:.3f}", (100, v), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        ax.set_xlim(0, 100)
        ax.set_xlabel("position in passage (% of duration)")
        ax.set_ylabel("ECAPA similarity to references")
        ax.set_title("Long-paragraph identity stability (3 s windows, mean ± s.e. over speakers)", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=len(configs))  # outside: never covers data
        fig.tight_layout()
        p = figs / "longform.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    if "watermark" in s:
        w = s["watermark"]["attacks"]
        names = list(w)
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        xs = np.arange(len(names))
        vals = [w[n]["tpr_at_1pct_fpr"] for n in names]
        ax.bar(xs, vals, width=0.42, color=SLOT[0], zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(xs, [n.replace("_", " ") for n in names], rotation=15, ha="right")
        ax.set_title(f"Watermark detection under attack · TPR at 1% FPR ({s['watermark']['backend']})", loc="left")
        ax.tick_params(axis="x", length=0)
        fig.tight_layout()
        p = figs / "watermark.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    return written
