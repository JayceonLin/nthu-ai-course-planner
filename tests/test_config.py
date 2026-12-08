import pytest

from planner.config import load_config, resolve_path, school_credit_limits


def test_load_default_config():
    cfg = load_config()
    assert cfg["target_semester"] == "11520"
    assert cfg["graph"]["max_rounds"] == 3
    assert set(cfg["agents"]) == {"coordinator", "rules_analyst", "scheduler", "reviewer"}


def test_credit_limits():
    cfg = load_config()
    assert school_credit_limits(cfg, "學士班", 2) == (16, 25)
    assert school_credit_limits(cfg, "學士班", 4) == (9, 25)
    assert school_credit_limits(cfg, "學士班", 6) == (9, 25)     # 延畢
    assert school_credit_limits(cfg, "學士班") == (16, 25)
    with pytest.raises(KeyError, match="博士班"):
        school_credit_limits(cfg, "博士班")


def test_resolve_path_is_under_project():
    cfg = load_config()
    assert resolve_path(cfg, "db").name == "courses.db"
    assert resolve_path(cfg, "db").parent.name == "data"
