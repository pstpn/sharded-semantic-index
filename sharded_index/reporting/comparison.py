"""Sample coverage and retrieval cost for every measured placement in the article."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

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
        block.suptitle(text(metric), fontsize=10)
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
    fig = Figure(
        figsize=(6.3, (0.75 + 0.65 * len(methods)) * len(budgets) + 0.55), layout="constrained"
    )
    blocks = fig.add_gridspec(len(budgets), 1)
    y_format = FuncFormatter(lambda value, _: text.decimal(value, ".2f"))
    x_format = FuncFormatter(lambda value, _: text.decimal(value, "g"))
    for k, budget in enumerate(budgets):
        block = fig.add_subfigure(blocks[k])
        block.suptitle(text.budget_title(budget), fontsize=10)
        axes = block.subplots(len(methods), len(costs), sharex="col", sharey=True, squeeze=False)
        for i, method in enumerate(methods):
            axes[i, 0].set_ylabel(METHOD_NAMES.get(method, method), fontsize=7)
            for j, (metric, values) in enumerate(costs.items()):
                axis = axes[i, j]
                for s, style in enumerate(markers.values()):
                    placement = i * len(markers) + s
                    axis.plot(values[placement, k], quality[placement, k], **style)
                if i == 0:
                    axis.set_title(text(metric), fontsize=8, pad=2)
                    axis.set_xlim(0, max(1e-6, values[:, k].max() * 1.05))
                if budget in (1, 2):
                    axis.set_yticks([0.65, 0.80, 0.95] if budget == 1 else [0.94, 0.97, 1.00])
                axis.yaxis.set_major_formatter(y_format)
                axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
                axis.xaxis.set_major_formatter(x_format)
                axis.tick_params(labelsize=7)
        block.supylabel(text("quality"), fontsize=8)
    _export(fig, path, markers)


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
