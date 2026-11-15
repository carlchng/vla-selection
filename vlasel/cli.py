"""Tiny shared argparse + summary helpers so each script stays short."""

from __future__ import annotations

import argparse

from .common import load_config, out_dir, quiet_logs, write_json
from .stats import format_table, success_table


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=None)
    p.add_argument("--tasks", type=str, default=None, help="comma list of task ids (default: all 10)")
    p.add_argument("--states-per-task", type=int, default=None, help="override number of states per task")
    p.add_argument("--shard", type=str, default=None, help="i/n: run every n-th episode starting at i")
    p.add_argument("--tag", type=str, default="", help="suffix for run dir names (e.g. _mac for tiny tests)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    return p


def setup(args) -> dict:
    quiet_logs()
    cfg = load_config(args.config)
    args.task_list = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(10))
    return cfg


def summarize(cfg: dict, run_name: str, episodes: list[dict], title: str | None = None) -> dict:
    b = cfg["bootstrap"]
    tab = success_table(episodes, b["n_resamples"], b["ci"], cfg["seed"])
    print(format_table(tab, title or run_name))
    write_json(out_dir(cfg, run_name) / "summary.json", tab)
    return tab
