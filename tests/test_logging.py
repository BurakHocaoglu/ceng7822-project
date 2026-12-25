import csv

from skillcomp.utils.logging import Logger


def test_new_columns_are_not_dropped(tmp_path):
    log = Logger(tmp_path, {})
    log.log(10, {"a": 1.0})
    log.log(20, {"a": 2.0, "eval_success": 0.5})
    log.log(30, {"a": 3.0})
    log.close()
    rows = list(csv.DictReader(open(tmp_path / "progress.csv")))
    assert [r["global_env_steps"] for r in rows] == ["10", "20", "30"]
    assert rows[1]["eval_success"] == "0.5" and rows[0]["eval_success"] == ""
