"""Sample coverage and retrieval cost for every measured placement in the article."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

from sharded_index.config import Config, Strategy
from sharded_index.paths import Paths
from sharded_index.pipeline.common import setup
from sharded_index.reporting.labels import Labels
from sharded_index.reporting.style import COMPARISON_COLORS, METHOD_NAMES, themed

MARKERS = {
    "base": "o",
    "base_r2": "^",
    "base_r3": "D",
    "hash_base": "v",
    "aff": "s",
    "aff_r2": "P",
    "aff_r3": "X",
    "hash_aff": "p",
    "bal": ">",
    "hash_bal": "*",
}


def matrix(
    frame: pd.DataFrame,
    methods: list[str],
    strategies: list[str],
    category: str,
    categories: list[str],
    metric: str,
) -> Any:
    """Align the measurements by method, strategy and category before drawing."""
    keys = ["method", "strategy", category]
    index = pd.MultiIndex.from_product([methods, strategies, categories], names=keys)
    values = frame.set_index(keys)[metric].reindex(index).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        message = f"Missing or non-finite measurements for {metric}"
        raise ValueError(message)
    return values.reshape(len(methods) * len(strategies), len(categories))


def _marker(name: str, monochrome: bool) -> dict[str, Any]:
    strategy = Strategy.parse(name)
    color = "#202020" if monochrome else COMPARISON_COLORS[strategy.family]
    # Replication counts beyond the article's r2 and r3 remain identifiable in print.
    marker = MARKERS.get(name, f"${strategy.family[0]}{strategy.replicas}$")
    return {
        "marker": marker,
        "color": color,
        "markerfacecolor": "white" if strategy.is_hash else color,
        "markeredgecolor": color,
        "markeredgewidth": 0.8,
        "markersize": 4.8,
        "linestyle": "none",
    }


def _export(figure: Figure, path: Path, markers: dict[str, dict[str, Any]]) -> None:
    handles = [Line2D([], [], label=name, **style) for name, style in markers.items()]
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncol=5,
        fontsize=8,
        handlelength=1,
        frameon=False,
    )
    _save(figure, path)


def _save(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    figure.savefig(path.with_suffix(".png"), dpi=360)
    figure.savefig(path.with_suffix(".jpg"), dpi=360, pil_kwargs={"quality": 96})


@themed
def _by_sample(
    coverage: dict[str, Any],
    methods: list[str],
    samples: list[str],
    markers: dict[str, dict[str, Any]],
    text: Labels,
    path: Path,
) -> None:
    cols = min(2, len(methods))
    rows = (len(methods) + cols - 1) // cols
    fig = Figure(figsize=(6.3, 2.25 * rows + 0.75), layout="constrained")
    blocks = fig.add_gridspec(2, 1)
    ticks = [text.sample_tick(sample) for sample in samples]
    step = 0.83 / len(markers)
    for k, (metric, values) in enumerate(coverage.items()):
        block = fig.add_subfigure(blocks[k])
        block.suptitle(f"{text.panel(k)} {text(metric)}", fontsize=10)
        axes = block.subplots(rows, cols, sharex=True, sharey=True, squeeze=False)
        for i, method in enumerate(methods):
            axis = axes.flat[i]
            axis.set_title(METHOD_NAMES.get(method, method), fontsize=8, pad=2)
            for j, style in enumerate(markers.values()):
                offset = (j - (len(markers) - 1) / 2) * step
                axis.plot(np.arange(len(samples)) + offset, values[i * len(markers) + j], **style)
            axis.set_xticks(range(len(samples)), ticks, fontsize=7)
            axis.set_xlim(-0.55, len(samples) - 0.45)
            axis.set_ylim(
                (-4, 104) if metric == "single_shard_pct" else (0, max(1, 1.05 * values.max()))
            )
            axis.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            axis.grid(axis="x", visible=False)
        for axis in list(axes.flat)[len(methods) :]:
            axis.remove()
    _export(fig, path, markers)


@themed
def _quality_vs_cost(
    quality: Any,
    costs: dict[str, Any],
    methods: list[str],
    budgets: list[int],
    markers: dict[str, dict[str, Any]],
    text: Labels,
    path: Path,
) -> None:
    """Pair measurements within each placement and share the four axes across methods."""
    n = len(markers)
    columns = [
        ("quality", quality),
        ("probed_pct", costs["probed_pct"]),
        ("copies", costs["copies"][:, :1]),
        ("cover_shards", costs["cover_shards"][:, :1]),
    ]
    mono = path.parent.name == "bw"
    colors = ("#84283C", "#21637A", "#617B44")
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker="oD^sP"[k % 5],
            ms=4.2,
            mew=0.85,
            color="0.12" if mono else colors[k % len(colors)],
            mfc="white" if k == 0 else "auto",
            label=text.budget_title(budget),
        )
        for k, budget in enumerate(budgets)
    ]
    static = Line2D(
        [],
        [],
        ls="none",
        marker="s",
        ms=3.3,
        color="0.2" if mono else "#435E4E",
        label=text("independent"),
    )
    fig = Figure(figsize=(7.25, 0.9 + len(methods) * (0.25 + 0.16 * n)))
    axes = fig.subplots(
        len(methods),
        len(columns),
        sharex="col",
        squeeze=False,
        gridspec_kw={"width_ratios": [1.52, 1.14, 0.94, 0.96]},
    )
    fig.subplots_adjust(
        left=0.165,
        right=0.982,
        top=1 - 0.42 / fig.get_figheight(),
        bottom=0.51 / fig.get_figheight(),
        hspace=0.14,
        wspace=0.14,
    )
    rows = np.arange(n)
    for j, (metric, values) in enumerate(columns):
        first = axes[0, j]
        first.set_title(f"{text.panel(j)} {text(metric)}", loc="center", fontsize=8.5, pad=5)
        if metric == "probed_pct" and values.min() > 0:
            first.set_xscale("log")
            first.xaxis.set_minor_locator(NullLocator())
            lo, hi = values.min() / 1.25, values.max() * 1.25
            ticks = [a * 10.0**p for p in range(-5, 6) for a in (1, 3) if lo < a * 10.0**p < hi]
            first.set_xticks(ticks if len(ticks) >= 3 else np.geomspace(lo, hi, 3))
            first.set_xlim(lo, hi)
        elif metric == "quality":
            lo = min(0.9, np.floor(10 * values.min()) / 10)
            first.set_xlim(lo - 0.01, 1.015)
            first.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        else:
            pad = max(0.08 * float(np.ptp(values)), 0.05)
            first.set_xlim(max(0, values.min() - pad), values.max() + pad)
            first.xaxis.set_major_locator(MaxNLocator(nbins=4))
        first.xaxis.set_major_formatter(FuncFormatter(lambda x, _: text.decimal(x, ".3g")))
        for i, method in enumerate(methods):
            ax = axes[i, j]
            data = values[i * n : (i + 1) * n]
            ax.set_ylim(n - 0.4, -0.6)
            ax.set_yticks(rows, list(markers) if j == 0 else [])
            ax.tick_params(axis="y", length=0, labelsize=7.6, pad=3)
            ax.tick_params(axis="x", length=2, labelsize=7.6, pad=3)
            ax.grid(axis="y", lw=0.35, ls=":", color="0.77")
            if j == 0:
                ax.set_ylabel(METHOD_NAMES.get(method, method), fontsize=9, labelpad=6)
            if metric in ("quality", "probed_pct"):
                ax.hlines(
                    rows,
                    data.min(axis=1),
                    data.max(axis=1),
                    lw=1,
                    color="0.51" if mono else "#727B83",
                )
                for k, handle in enumerate(handles):
                    ax.plot(
                        data[:, k],
                        rows,
                        ls="none",
                        marker=handle.get_marker(),
                        mec=handle.get_color(),
                        mfc=handle.get_markerfacecolor(),
                        ms=3.8,
                        mew=0.85,
                    )
            else:
                ax.hlines(
                    rows, ax.get_xlim()[0], data[:, 0], lw=0.9, color="0.55" if mono else "#819996"
                )
                ax.plot(data[:, 0], rows, ls="none", marker="s", ms=3.1, color=static.get_color())
    fig.legend(
        handles=[*handles, static],
        ncol=min(4, len(handles) + 1),
        loc="lower center",
        fontsize=8,
        frameon=False,
        handlelength=1,
        bbox_to_anchor=(0.54, 0.002),
    )
    _save(fig, path)


def run(config: Config, paths: Paths) -> None:
    methods = list(config.clustering.methods)
    configured = config.partition.strategies
    strategies = [name for name in MARKERS if name in configured]
    strategies.extend(name for name in configured if name not in MARKERS)
    samples = config.queries.sample_names()
    budgets = list(config.figures.budgets)
    routing = pd.read_csv(paths.metrics / "routing.csv")
    partitions = pd.read_csv(paths.metrics / "partitions.csv")
    retrieval = pd.read_csv(paths.metrics / "retrieval.csv", dtype={"budget": str})
    sample = config.figures.sample
    keys = ["method", "strategy"]
    points = (
        retrieval.loc[retrieval["sample"] == sample]
        .merge(partitions[[*keys, "duplication"]], on=keys, validate="many_to_one")
        .merge(
            routing.loc[routing["sample"] == sample, [*keys, "fanout_mean"]],
            on=keys,
            validate="many_to_one",
        )
    )
    coverage = {
        "single_shard_pct": 100
        * matrix(routing, methods, strategies, "sample", samples, "single_shard_share"),
        "cover_size": matrix(routing, methods, strategies, "sample", samples, "fanout_mean"),
    }

    def by_budget(metric: str) -> Any:
        return matrix(points, methods, strategies, "budget", [str(b) for b in budgets], metric)

    costs = {
        "copies": by_budget("duplication"),
        "cover_shards": by_budget("fanout_mean"),
        "probed_pct": 100 * by_budget("volume"),
    }
    quality = by_budget("overlap")
    for language in config.figures.languages:
        text = Labels(language)
        root = paths.figures / language
        for monochrome, directory in [(False, root), (True, root / "bw")]:
            markers = {s: _marker(s, monochrome) for s in strategies}
            _by_sample(coverage, methods, samples, markers, text, directory / "overview_by_sample")
            _quality_vs_cost(
                quality,
                costs,
                methods,
                budgets,
                markers,
                text,
                directory / "overview_quality_vs_cost",
            )


if __name__ == "__main__":
    run(*setup())
