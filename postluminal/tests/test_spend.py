import json
import subprocess
import threading
import time

import pytest

from postluminal.spend import BILLING_LAG_H, CAP_USD, end_stage, reserve, stage_usd


def _report(*costs):
    rows = [{"object_id": f"ap-{i}", "cost": f"{c:.8f}"} for i, c in enumerate(costs)]

    def run(argv, **kwargs):
        assert argv[1:] == ["billing", "report", "--for", "this month", "--json"]
        return subprocess.CompletedProcess(argv, 0, json.dumps(rows), "")

    return run


def _ledger(tmp_path, stages=()):
    path = tmp_path / "plan3_spend.json"
    path.write_text(json.dumps({"modal_baseline_usd": 10.0, "stages": list(stages)}))
    return path


def test_a_stage_is_priced_at_its_timeout():
    assert stage_usd(4, h100s=1, cores=8, memory_gib=32) == round(4 * (4.29 + 8 * 0.0473 + 32 * 0.008), 2)


def test_a_stage_within_the_cap_is_recorded(tmp_path):
    path = _ledger(tmp_path)
    totals = reserve("sft-b", 4, 20.0, ledger_path=path, run=_report(40.0, 30.0), now=1000.0)
    stage_id = totals.pop("stage_id")
    assert totals == {"spent": 60.0, "reserved": 0.0, "stage": 20.0, "cap": CAP_USD}
    stage = {"id": stage_id, "name": "sft-b", "hours": 4, "usd": 20.0, "started": 1000.0}
    assert json.loads(path.read_text())["stages"] == [stage]


def test_running_stages_count_until_their_timeout_passes(tmp_path):
    running = {"id": "a", "name": "serve", "hours": 2, "usd": 9.0, "started": 0.0}
    path = _ledger(tmp_path, [running])
    # Spent is the report less the ledger's 10.0 baseline: CAP - 25, so 20 fits alone and not beside the 9.
    billed = CAP_USD - 15
    with pytest.raises(SystemExit, match="would cross the Modal cap"):
        reserve("train", 4, 20.0, ledger_path=path, run=_report(billed), now=3600.0)
    assert len(json.loads(path.read_text())["stages"]) == 1
    after_lag = (2 + BILLING_LAG_H) * 3600 + 1
    assert reserve("train", 4, 20.0, ledger_path=path, run=_report(billed), now=after_lag)["reserved"] == 0.0


def test_a_stage_marked_ended_frees_its_reservation_one_lag_after_it_ended_not_at_its_timeout(tmp_path):
    path = _ledger(tmp_path)
    stage_id = reserve("smoke", 4, 20.0, ledger_path=path, run=_report(0.0), now=0.0)["stage_id"]
    end_stage(stage_id, ledger_path=path, now=600.0)
    during_lag = 600.0 + BILLING_LAG_H * 3600 - 1
    assert reserve("a", 1, 1.0, ledger_path=path, run=_report(10.0), now=during_lag)["reserved"] == 20.0
    after_lag = 600.0 + BILLING_LAG_H * 3600 + 1
    assert reserve("b", 1, 1.0, ledger_path=path, run=_report(10.0), now=after_lag)["reserved"] == 1.0  # only a's


def test_a_ledger_holding_a_stage_from_before_stage_ids_still_ends_new_stages(tmp_path):
    path = _ledger(tmp_path, [{"name": "cpu setup-smoke", "hours": 1, "usd": 2.03, "started": 0.0}])
    stage_id = reserve("check", 1, 1.0, ledger_path=path, run=_report(0.0), now=10.0)["stage_id"]
    end_stage(stage_id, ledger_path=path, now=20.0)
    assert [stage.get("ended") for stage in json.loads(path.read_text())["stages"]] == [None, 20.0]


def test_a_stage_nobody_ended_holds_until_its_timeout_plus_the_lag(tmp_path):
    path = _ledger(tmp_path)
    reserve("serve", 2, 9.0, ledger_path=path, run=_report(10.0), now=0.0)
    last_held = (2 + BILLING_LAG_H) * 3600 - 1
    assert reserve("a", 1, 1.0, ledger_path=path, run=_report(10.0), now=last_held)["reserved"] == 9.0


def test_two_reservations_at_once_cannot_both_slip_under_the_cap(tmp_path):
    path = _ledger(tmp_path)

    def slow_report(argv, **kwargs):
        time.sleep(0.2)
        return _report(10.0)(argv, **kwargs)

    outcomes = []

    def attempt(name):
        try:
            reserve(name, 4, CAP_USD / 2 + 5, ledger_path=path, run=slow_report, now=0.0)
            outcomes.append("landed")
        except SystemExit:
            outcomes.append("refused")

    threads = [threading.Thread(target=attempt, args=(f"stage-{i}",)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["landed", "refused"] and len(json.loads(path.read_text())["stages"]) == 1


def test_concurrent_reservations_that_fit_both_land(tmp_path):
    path = _ledger(tmp_path)
    threads = [
        threading.Thread(target=reserve, args=(f"s{i}", 1, 5.0), kwargs={"ledger_path": path, "run": _report(10.0)})
        for i in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(json.loads(path.read_text())["stages"]) == 6


def test_no_stage_starts_without_a_baseline(tmp_path):
    with pytest.raises(SystemExit, match="record the baseline first"):
        reserve("serve", 2, 9.0, ledger_path=tmp_path / "missing.json", run=_report(0.0))
