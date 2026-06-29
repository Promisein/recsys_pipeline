"""Single-channel recall debug runner.

This module intentionally does not participate in frozen validation/test state.
It is a debugging tool for inspecting one recall channel without running all
four channels and fusion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from v2.experiments.recall_state import load_recall_config
from v2.experiments.run_recall_experiment import (
    _content_vectors,
    _eligibility_audit,
    _evaluate,
    _json_default,
    _load_catalog,
    _objective,
    _paths,
    _prepare_behaviors,
    _runtime_device,
    _save_candidate,
    _train_tower_seeds,
    _write_json,
    _write_two_tower_test_plot,
    _write_two_tower_validation_plot,
)
from v2.recall.content import ContentRecall
from v2.recall.contracts import CandidateBatch
from v2.recall.itemcf import ItemCF
from v2.recall.popular import TimeDecayPopular


VALID_CHANNELS = {"popular", "itemcf", "content", "two_tower"}
VALID_STAGES = {"validation", "test"}


def _stage_context(
    paths: Mapping[str, Path], stage: str
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load stage queries/targets and return the matching training prefix."""

    if stage == "validation":
        return (
            pd.read_parquet(paths["validation_queries"]),
            pd.read_parquet(paths["validation_targets"]),
            "train_fit",
        )
    if stage == "test":
        return (
            pd.read_parquet(paths["test_queries"]),
            pd.read_parquet(paths["test_targets"]),
            "final_train",
        )
    raise ValueError(f"unknown debug stage: {stage}")


def _fit_popular_debug(
    *,
    config: Mapping[str, Any],
    paths: Mapping[str, Path],
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    catalog,
    cutoffs: tuple[int, ...],
    k: int,
    training_prefix: str,
) -> tuple[CandidateBatch, dict[str, Any], list[dict[str, Any]]]:
    """Run only the time-decay popular channel grid."""

    asset_prefix = "train" if training_prefix == "train_fit" else training_prefix
    clicks = pd.read_parquet(paths[f"{asset_prefix}_clicks"])
    cutoff = pd.to_datetime(queries["request_time"]).min()
    cfg = config["channels"]["popular"]
    values = cfg.get("half_lives_hours", [cfg.get("half_life_hours", 24)])
    trials = []
    for half_life in values:
        candidate = TimeDecayPopular(float(half_life)).fit(
            clicks, catalog, cutoff=cutoff
        ).retrieve(queries, k=k)
        metrics = _evaluate(candidate, targets, catalog, cutoffs)
        trials.append((float(half_life), candidate, metrics))
    best = max(trials, key=lambda value: _objective(value[2], max(cutoffs)))
    return (
        best[1],
        {"half_life_hours": best[0]},
        [
            {"half_life_hours": half_life, "metrics": metrics}
            for half_life, _, metrics in trials
        ],
    )


def _fit_itemcf_debug(
    *,
    config: Mapping[str, Any],
    paths: Mapping[str, Path],
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    catalog,
    cutoffs: tuple[int, ...],
    k: int,
    training_prefix: str,
) -> tuple[CandidateBatch, dict[str, Any], list[dict[str, Any]]]:
    """Run only the ItemCF channel grid."""

    asset_prefix = "train" if training_prefix == "train_fit" else training_prefix
    sequences = pd.read_parquet(paths[f"{asset_prefix}_sequences"])
    cfg = config["channels"]["itemcf"]
    windows = cfg.get("cooccurrence_windows", [cfg.get("cooccurrence_window", 10)])
    decays = cfg.get("distance_decays", [cfg.get("distance_decay", 0.85)])
    trials = []
    for window in windows:
        for decay in decays:
            model = ItemCF(
                cooc_window=int(window),
                distance_decay=float(decay),
                max_sequence_length=int(cfg.get("recent_history_length", 50)),
                max_neighbors=int(cfg.get("max_neighbors", 300)),
            ).fit(sequences, catalog)
            candidate = model.retrieve(queries, k=k)
            metrics = _evaluate(candidate, targets, catalog, cutoffs)
            trials.append((int(window), float(decay), candidate, metrics))
    best = max(trials, key=lambda value: _objective(value[3], max(cutoffs)))
    return (
        best[2],
        {"cooccurrence_window": best[0], "distance_decay": best[1]},
        [
            {
                "cooccurrence_window": window,
                "distance_decay": decay,
                "metrics": metrics,
            }
            for window, decay, _, metrics in trials
        ],
    )


def _fit_content_debug(
    *,
    config: Mapping[str, Any],
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    catalog,
    cutoffs: tuple[int, ...],
    k: int,
    device: str,
    run_dir: Path,
) -> tuple[CandidateBatch, dict[str, Any], list[dict[str, Any]]]:
    """Run only the content vector channel grid."""

    runtime = config["runtime"]
    vectors = _content_vectors(config, catalog, run_dir / "shared_models")
    cfg = config["channels"]["content"]
    trials = []
    for decay in cfg.get("recency_decays", [cfg.get("recency_decay", 0.9)]):
        candidate = ContentRecall(
            catalog, vectors, recency_decay=float(decay)
        ).retrieve(
            queries,
            k=k,
            device=device,
            query_batch_size=int(runtime.get("retrieval_query_batch_size", 256)),
            catalog_chunk_size=int(runtime.get("retrieval_catalog_chunk_size", 8192)),
        )
        metrics = _evaluate(candidate, targets, catalog, cutoffs)
        trials.append((float(decay), candidate, metrics))
    best = max(trials, key=lambda value: _objective(value[2], max(cutoffs)))
    return (
        best[1],
        {"recency_decay": best[0]},
        [{"recency_decay": decay, "metrics": metrics} for decay, _, metrics in trials],
    )


def _epoch_values(channel_config: Mapping[str, Any]) -> list[int]:
    """Normalize two-tower epoch grid config."""

    raw_values = channel_config.get("epoch_values", [channel_config.get("epochs", 5)])
    if isinstance(raw_values, (int, float, str)):
        raw_values = [raw_values]
    values = list(dict.fromkeys(int(value) for value in raw_values))
    if not values or any(value <= 0 for value in values):
        raise ValueError("two_tower epoch_values must contain positive integers")
    return values


def _fit_two_tower_debug(
    *,
    config: Mapping[str, Any],
    paths: Mapping[str, Path],
    queries: pd.DataFrame,
    targets: pd.DataFrame,
    catalog,
    cutoffs: tuple[int, ...],
    k: int,
    device: str,
    training_prefix: str,
    output_dir: Path,
    run_dir: Path,
    stage: str,
) -> tuple[CandidateBatch, dict[str, Any], dict[str, Any], dict[str, str]]:
    """Run only the two-tower channel, including its epoch grid."""

    training_queries = pd.read_parquet(paths[f"{training_prefix}_queries"])
    asset_prefix = "train" if training_prefix == "train_fit" else training_prefix
    behaviors = _prepare_behaviors(
        paths[f"{asset_prefix}_behaviors"], training_queries
    )
    vectors = _content_vectors(config, catalog, run_dir / "shared_models")
    tower_cfg = config["channels"]["two_tower"]
    runs = []
    for epochs in _epoch_values(tower_cfg):
        trial_cfg = dict(tower_cfg)
        trial_cfg["epochs"] = epochs
        trial_dir = output_dir / "models" / f"two_tower_epochs_{epochs}"
        candidate, logs = _train_tower_seeds(
            behaviors=behaviors,
            queries=queries,
            catalog=catalog,
            content_vectors=vectors,
            channel_config=trial_cfg,
            runtime=config["runtime"],
            model_dir=trial_dir,
            k=k,
            device=device,
        )
        metrics = _evaluate(candidate, targets, catalog, cutoffs)
        runs.append((epochs, candidate, logs, metrics))
    best = max(runs, key=lambda value: _objective(value[3], max(cutoffs)))
    trials = {
        "training": best[2],
        "metrics": best[3],
        "epoch_trials": [
            {"epochs": epochs, "training": logs, "metrics": metrics}
            for epochs, _, logs, metrics in runs
        ],
    }
    plot_dir = output_dir / "plots"
    if stage == "validation":
        plot_path = plot_dir / "two_tower_epoch_selection.svg"
        _write_two_tower_validation_plot(
            trials, selected_epochs=best[0], k=max(cutoffs), path=plot_path
        )
    else:
        plot_path = plot_dir / "two_tower_training.svg"
        _write_two_tower_test_plot(best[2], best[3], k=max(cutoffs), path=plot_path)
    return (
        best[1],
        {
            "seeds": list(map(int, tower_cfg.get("seeds", [42]))),
            "epochs": best[0],
            "seed_ensemble_rrf_k": 60,
        },
        trials,
        {"two_tower": str(plot_path)},
    )


def run_channel_debug(
    config_path: Path | str, *, stage: str, channel: str
) -> dict[str, Any]:
    """Run one recall channel and write debug candidates/metrics artifacts."""

    if channel not in VALID_CHANNELS:
        raise ValueError(f"unknown debug channel: {channel}")
    if stage not in VALID_STAGES:
        raise ValueError(f"unknown debug stage: {stage}")

    config_path = Path(config_path).resolve()
    config = load_recall_config(config_path)
    paths = _paths(config)
    run_dir = paths["output_root"] / str(config["experiment"]["id"])
    output_dir = run_dir / stage / "debug_channels" / channel
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = _load_catalog(paths)
    queries, targets, training_prefix = _stage_context(paths, stage)
    cutoffs = tuple(map(int, config["evaluation"]["cutoffs"]))
    k = int(config["evaluation"].get("candidate_k", max(cutoffs)))
    device = _runtime_device(config["runtime"])
    plots: dict[str, str] = {}

    if channel == "popular":
        candidate, selected, trials = _fit_popular_debug(
            config=config,
            paths=paths,
            queries=queries,
            targets=targets,
            catalog=catalog,
            cutoffs=cutoffs,
            k=k,
            training_prefix=training_prefix,
        )
    elif channel == "itemcf":
        candidate, selected, trials = _fit_itemcf_debug(
            config=config,
            paths=paths,
            queries=queries,
            targets=targets,
            catalog=catalog,
            cutoffs=cutoffs,
            k=k,
            training_prefix=training_prefix,
        )
    elif channel == "content":
        candidate, selected, trials = _fit_content_debug(
            config=config,
            queries=queries,
            targets=targets,
            catalog=catalog,
            cutoffs=cutoffs,
            k=k,
            device=device,
            run_dir=run_dir,
        )
    else:
        candidate, selected, trials, plots = _fit_two_tower_debug(
            config=config,
            paths=paths,
            queries=queries,
            targets=targets,
            catalog=catalog,
            cutoffs=cutoffs,
            k=k,
            device=device,
            training_prefix=training_prefix,
            output_dir=output_dir,
            run_dir=run_dir,
            stage=stage,
        )

    metrics = _evaluate(candidate, targets, catalog, cutoffs)
    candidate_path = output_dir / "candidates.parquet"
    metrics_path = output_dir / "metrics.json"
    trials_path = output_dir / "trials.json"
    _save_candidate(candidate, catalog, candidate_path)
    _write_json(trials_path, trials)
    payload = {
        "stage": stage,
        "channel": channel,
        "selected_parameters": selected,
        "metrics": metrics,
        "eligibility_audit": _eligibility_audit(candidate, queries, catalog),
        "candidate_path": str(candidate_path),
        "trials_path": str(trials_path),
        "plots": plots,
    }
    _write_json(metrics_path, payload)
    return {
        "run_directory": str(run_dir),
        "output_directory": str(output_dir),
        "candidate_path": str(candidate_path),
        "metrics_path": str(metrics_path),
        "trials_path": str(trials_path),
        "selected_parameters": selected,
        "metrics": metrics,
        "plots": plots,
    }


__all__ = ["_json_default", "run_channel_debug"]
