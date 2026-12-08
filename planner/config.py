"""讀取 config.yaml。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    # Windows 繁中系統預設編碼是 cp950，一定要指定 utf-8
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """把 paths 底下的相對路徑轉成以專案根目錄為準的絕對路徑。"""
    return PROJECT_ROOT / cfg["paths"][key]


def school_credit_limits(cfg: dict[str, Any], degree: str, year: int | None = None) -> tuple[float, float]:
    """學校規定的每學期學分上下限。year 是學生在目標學期是第幾學年（延畢的人會大於 4）。"""
    limits = cfg["checker"]["credit_limits"].get(degree)
    if limits is None:
        raise KeyError(f"config.yaml 的 checker.credit_limits 沒有設定「{degree}」")
    if isinstance(limits, dict):
        return float(limits["min"]), float(limits["max"])
    rules = sorted(limits, key=lambda r: r["from_year"])
    chosen = rules[0] if year is None else ([r for r in rules if r["from_year"] <= year] or rules[:1])[-1]
    return float(chosen["min"]), float(chosen["max"])
