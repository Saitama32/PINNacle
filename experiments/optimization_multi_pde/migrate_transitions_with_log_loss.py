"""Copy Comet transition experiments, adding current_loss from a log table.

The CSV is a log-derived table (not the recalculated state-map loss). Its rows
may be sorted by reward. This program validates every transition before it
creates anything in the destination project. Uploads are sequential per source
experiment, with the original asset name and step preserved.

Example:
    python experiments/optimization_multi_pde/migrate_transitions_with_log_loss.py \
        --table test/RL_experiments/top_rewards_calc/data/heat_2d_cg/logs_tol_28_04_2026/heat_2d_cg.csv \
        --source-project rlpinn-heat-2d-cg-tolerance \
        --target-project rlpinn-heat-2d-cg-tolerance-with-current-loss --dry-run
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from comet_ml.exceptions import NotFound

from comet_config import get_comet_api, start_comet_experiment


DEFAULT_OPTIMIZERS = {
    "Adam": {"lr": [1e-2, 1e-3, 1e-4], "epochs": [100, 1000, 2500]},
    "LBFGS": {"lr": [1, 5e-1, 1e-1], "epochs": [100, 500, 1000]},
    "PSO": {"lr": [0, 1e-3, 1e-4], "epochs": [100, 200, 300]},
}
ACTION_RE = re.compile(r"([A-Za-z][A-Za-z0-9_-]*)\(epochs=(\d+),\s*lr=([\d.eE+-]+)\)")
ASSET_RE = re.compile(r"^entry_step_(\d+)\.pt$")


@dataclass
class Item:
    asset: dict[str, Any]
    cache_path: Path
    loss: float | None
    source_row: int | None


class UnmatchedExperimentError(ValueError):
    """A source experiment cannot be matched to the log table safely."""


def args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="Log CSV (; separated) or XLSX")
    parser.add_argument("--source-project", required=True)
    parser.add_argument("--target-project", required=True)
    parser.add_argument("--workspace", default="saitama32")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "comet_loss_migration")
    parser.add_argument("--num-download-workers", type=int, default=5,
                        help="Concurrent source asset downloads (default: 5)")
    parser.add_argument("--optimizer-config", type=Path, help="JSON optimizer grid, in action-index order")
    parser.add_argument("--dry-run", action="store_true", help="Download and validate, but do not upload")
    parser.add_argument("--experiment-key", action="append", default=[], help="Limit to a key; repeatable")
    parser.add_argument("--skip-unmatched-experiments", action="store_true",
                        help="Skip an entire experiment if a transition cannot be matched to the table")
    parser.add_argument("--allow-unsafe-pickle", action="store_true", help="Trusted legacy .pt files only")
    return parser


def project_name(value: str) -> str:
    return value.strip().rstrip("/").rsplit("/", 1)[-1]


def rows_from_table(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
    elif path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        sheet = book.active
        values = sheet.values
        header = [str(value) for value in next(values)]
        rows = [dict(zip(header, ("" if value is None else str(value) for value in row))) for row in values]
        book.close()
    else:
        raise ValueError("--table must be .csv or .xlsx")
    required = {"file", "last_optimizer", "current_reward", "chain", "loss"}
    if rows and not required.issubset(rows[0]):
        raise ValueError(f"Missing table columns: {sorted(required - set(rows[0]))}")
    if not rows:
        raise ValueError("The log table is empty")
    return rows


def action_key(text: str) -> tuple[str, int, Decimal]:
    match = ACTION_RE.fullmatch(text.strip())
    if not match:
        raise ValueError(f"Cannot parse action: {text!r}")
    name, epochs, lr = match.groups()
    return name.upper(), int(epochs), Decimal(lr)


def chain_key(text: str) -> tuple[tuple[str, int, Decimal], ...]:
    matches = list(ACTION_RE.finditer(text))
    remainder = ACTION_RE.sub("", text).strip(" ,")
    if not matches or remainder:
        raise ValueError(f"Cannot parse chain: {text!r}")
    return tuple((match.group(1).upper(), int(match.group(2)), Decimal(match.group(3)))
                 for match in matches)


def transition_action(transition: dict[str, Any], config: dict[str, Any]) -> tuple[str, int, Decimal]:
    raw = transition["action"]
    names = list(config)
    name = names[int(raw[0])]
    values = config[name]
    params = raw[1]
    epochs = values["epochs"][int(params["epochs"])]
    lr = values["lr"][int(params["lr"])]
    return name.upper(), int(epochs), Decimal(str(lr))


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Expected finite number, got {value!r}")
    return number


def load_transition(payload: bytes, allow_unsafe_pickle: bool) -> dict[str, Any]:
    try:
        transition = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except Exception:
        if not allow_unsafe_pickle:
            raise RuntimeError("Safe torch.load failed; use --allow-unsafe-pickle only for trusted assets")
        transition = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if not isinstance(transition, dict) or "action" not in transition or "reward" not in transition:
        raise ValueError("Asset is not a single transition dict")
    return transition


def asset_step(asset: dict[str, Any]) -> int:
    match = ASSET_RE.fullmatch(str(asset.get("fileName", "")))
    if not match:
        raise ValueError(f"Unexpected transition asset name: {asset.get('fileName')!r}")
    return int(match.group(1))


def cache_asset(exp: Any, asset: dict[str, Any], cache_dir: Path) -> Path:
    path = cache_dir / str(exp.id) / str(asset["fileName"])
    if not path.is_file():
        payload = exp.get_asset(asset["assetId"], return_type="binary")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def iter_cached_assets(exp: Any, assets: list[dict[str, Any]], cache_dir: Path, num_workers: int):
    """Prefetch at most num_workers assets, yielding in the sorted asset order."""
    if num_workers == 1 or len(assets) <= 1:
        for asset in assets:
            yield asset, cache_asset(exp, asset, cache_dir)
        return

    worker_count = min(num_workers, len(assets))
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="comet-asset") as pool:
        futures = {}
        next_submit = 0
        for _ in range(worker_count):
            futures[next_submit] = pool.submit(cache_asset, exp, assets[next_submit], cache_dir)
            next_submit += 1
        for index, asset in enumerate(assets):
            path = futures.pop(index).result()
            if next_submit < len(assets):
                futures[next_submit] = pool.submit(cache_asset, exp, assets[next_submit], cache_dir)
                next_submit += 1
            yield asset, path


def match_row(
    rows: list[dict[str, str]], available: list[int], action: tuple[str, int, Decimal],
    chain: tuple[tuple[str, int, Decimal], ...], reward: float,
) -> int:
    candidates = [index for index in available
                  if action_key(rows[index]["last_optimizer"]) == action
                  and abs(finite_float(rows[index]["current_reward"]) - reward) <= 1e-6]
    exact = [index for index in candidates if chain_key(rows[index]["chain"]) == chain]
    if exact:
        candidates = exact
    if not candidates:
        raise UnmatchedExperimentError(f"No CSV row for action={action}, reward={reward}, chain={chain}")
    losses = {finite_float(rows[index]["loss"]) for index in candidates}
    if len(losses) != 1:
        raise UnmatchedExperimentError(
            f"Ambiguous CSV rows {[index + 2 for index in candidates]} with different losses: {losses}"
        )
    return min(candidates)


def prepare_experiment(
    exp: Any, rows: list[dict[str, str]], cache_dir: Path,
    config: dict[str, Any], allow_unsafe_pickle: bool, num_download_workers: int,
) -> list[Item]:
    prefix = str(exp.id)[:8] + "_output.txt"
    available = [i for i, row in enumerate(rows) if row["file"] == prefix]
    assets = [asset for asset in (exp.get_asset_list() or [])
              if ASSET_RE.fullmatch(str(asset.get("fileName", "")))]
    assets.sort(key=lambda asset: (asset_step(asset), str(asset["fileName"])))
    steps = [asset_step(asset) for asset in assets]
    if len(steps) != len(set(steps)):
        raise ValueError(f"Duplicate transition steps in experiment {exp.id}")
    if assets and not available:
        raise UnmatchedExperimentError(f"No CSV rows for experiment {exp.id} ({prefix})")
    chain: list[tuple[str, int, Decimal]] = []
    result: list[Item] = []
    for asset, cache_path in iter_cached_assets(exp, assets, cache_dir, num_download_workers):
        transition = load_transition(cache_path.read_bytes(), allow_unsafe_pickle)
        action = transition_action(transition, config)
        chain.append(action)
        current = transition.get("current_loss")
        if current is None:
            try:
                index = match_row(rows, available, action, tuple(chain), finite_float(transition["reward"]))
            except UnmatchedExperimentError as exc:
                raise UnmatchedExperimentError(
                    f"{asset['fileName']}: {exc}"
                ) from exc
            available.remove(index)
            loss, row_number = finite_float(rows[index]["loss"]), index + 2
        else:
            loss, row_number = None, None
        result.append(Item(asset, cache_path, loss, row_number))
        if int(transition.get("done", 0)) != 0:
            chain.clear()
    return result


def main() -> None:
    args = args_parser().parse_args()
    if args.num_download_workers < 1:
        raise ValueError("--num-download-workers must be positive")
    source_project, target_project = project_name(args.source_project), project_name(args.target_project)
    if source_project == target_project:
        raise ValueError("Source and target projects must differ")
    rows = rows_from_table(args.table)
    config = DEFAULT_OPTIMIZERS
    if args.optimizer_config:
        config = json.loads(args.optimizer_config.read_text(encoding="utf-8"))
    api = get_comet_api()
    if not args.dry_run:
        try:
            existing_target = api.get_experiments(args.workspace, target_project)
        except NotFound:
            existing_target = []
        if existing_target:
            raise ValueError("Target project already contains experiments; use an empty new project")
    experiments = sorted(api.get_experiments(args.workspace, source_project), key=lambda exp: str(exp.id))
    if args.experiment_key:
        wanted = set(args.experiment_key)
        experiments = [exp for exp in experiments if str(exp.id) in wanted]
        if len(experiments) != len(wanted):
            raise ValueError("Some --experiment-key values were not found")
    if not experiments:
        raise ValueError("No source experiments found")
    print(f"Preflight: {len(experiments)} experiments, {len(rows)} table rows")
    plan: list[tuple[Any, list[Item]]] = []
    skipped: list[tuple[str, str]] = []
    for exp in experiments:
        try:
            items = prepare_experiment(
                exp, rows, args.cache_dir, config, args.allow_unsafe_pickle,
                args.num_download_workers,
            )
        except UnmatchedExperimentError as exc:
            if not args.skip_unmatched_experiments:
                raise
            skipped.append((str(exp.id), str(exc)))
            print(f"  SKIPPED {exp.id}: {exc}", flush=True)
            continue
        print(f"  {exp.id}: {len(items)} transitions, {sum(item.loss is not None for item in items)} patched")
        plan.append((exp, items))
    print(f"Preflight passed: {len(plan)} complete experiments, {len(skipped)} skipped.")
    if not plan:
        raise ValueError("No complete experiments to migrate; nothing was uploaded")
    if args.dry_run:
        return

    for index, (source, items) in enumerate(plan, 1):
        target = start_comet_experiment(project_name=target_project, workspace=args.workspace)
        try:
            target.set_name(source.get_name() or str(source.id))
            target.log_parameters({"source_project": source_project, "source_experiment_key": str(source.id)})
            parameters = {item["name"]: item["valueCurrent"]
                          for item in (source.get_parameters_summary() or [])
                          if item.get("name") and item.get("valueCurrent") is not None}
            if parameters:
                target.log_parameters(parameters)
            for position, item in enumerate(items, 1):
                payload = item.cache_path.read_bytes()
                if item.loss is not None:
                    transition = load_transition(payload, args.allow_unsafe_pickle)
                    transition["current_loss"] = item.loss
                    buffer = io.BytesIO()
                    torch.save(transition, buffer)
                    payload = buffer.getvalue()
                target.log_asset_data(payload, file_name=item.asset["fileName"],
                                      step=asset_step(item.asset), overwrite=False)
                print(f"[{index}/{len(plan)}] {source.id} [{position}/{len(items)}] "
                      f"{item.asset['fileName']} current_loss={item.loss} CSV_row={item.source_row}", flush=True)
        finally:
            target.end()
    print(f"Done: {len(plan)} experiments copied to {args.workspace}/{target_project}")


if __name__ == "__main__":
    main()
