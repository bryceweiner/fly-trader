"""Training pipeline: schedule, waiting for data, the deploy decision and the build-completeness check."""
from datetime import date, datetime, timedelta, timezone

import pyarrow as pa
import pytest

from fly_trader.train import mature, pipeline
from fly_trader.train.selector import DATA_VERSION, deploy_decision, is_deployable


def test_schedule_is_fourteen_days_even_after_handover_or_on_request():
    now = datetime(2026, 9, 14, 12, tzinfo=timezone.utc)
    assert pipeline.INTERVAL_DAYS == 14
    assert pipeline.due({}, now)                                                                  # never ran
    assert not pipeline.due({"last_run_at": (now - timedelta(days=13)).isoformat()}, now)
    assert pipeline.due({"last_run_at": (now - timedelta(days=14)).isoformat()}, now)
    assert pipeline.due({"last_run_at": now.isoformat(), "run_requested": True}, now)             # Retrain now
    assert not pipeline.due({"run_requested": True, "retry_after": (now + timedelta(minutes=5)).isoformat()}, now)
    # Slow loop keeps rolling the selector even after handover so the 14-day seat review races a fresh selector
    assert not pipeline.due({"last_run_at": (now - timedelta(days=10)).isoformat()}, now, handed_over=True)
    assert pipeline.due({"last_run_at": (now - timedelta(days=14)).isoformat()}, now, handed_over=True)
    assert pipeline.due({}, now, handed_over=True)
    assert pipeline.due({"run_requested": True}, now, handed_over=True)


def test_run_waits_for_the_feature_build(monkeypatch):
    monkeypatch.setattr(mature, "build_complete", lambda: (False, "3 day(s) of features still to build"))
    with pytest.raises(pipeline.NotReady, match="features still to build"):
        pipeline.run()


def _patched_run(monkeypatch, saved, current_fly, *, sel_meta=None, teacher_meta=None, review=None):
    from fly_trader import config
    monkeypatch.setattr(config, "RH_ENABLED", False); monkeypatch.setattr(config, "ELY_ENABLED", False)
    calls = []
    monkeypatch.setattr(mature, "build_complete", lambda: (True, "ok"))
    monkeypatch.setattr(pipeline, "state", lambda: dict(saved))
    monkeypatch.setattr(pipeline, "_save", lambda **kv: saved.update(kv) or dict(saved))
    monkeypatch.setattr(pipeline, "record_event", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_current_fly", lambda chain=None: current_fly)
    monkeypatch.setattr(pipeline, "_snapshot_meta", lambda sid: teacher_meta)
    monkeypatch.setattr(pipeline, "_seat_review", lambda chain: review)
    monkeypatch.setattr(pipeline, "_external_training_pids", lambda chain: [])
    monkeypatch.setattr(pipeline, "_exec_selector", lambda c, stop_event=None, isolated=True: calls.append(("selector", c, isolated)) or {
        "snapshot_id": 7, "deployable": True, "meta": sel_meta,
    })
    monkeypatch.setattr(pipeline, "_exec_fly", lambda c, stop_event=None, isolated=True: calls.append(("fly", c, isolated)) or {"snapshot_id": 8})
    return calls


def test_run_trains_selector_in_subprocess_and_bootstraps_fly_only_on_event_triggers(monkeypatch):
    # 1. Missing fly -> runs selector + fly in isolated subprocess mode, schedules +14 days
    saved = {}; calls = _patched_run(monkeypatch, saved, current_fly=None)
    out = pipeline.run()
    assert calls == [("selector", "sol", True), ("fly", "sol", True)]
    assert out["selector_snapshot"] == 7 and out["fly_snapshot"] == 8 and out["stage"] == "done"
    assert datetime.fromisoformat(out["next_run_at"]) - datetime.fromisoformat(out["last_run_at"]) == timedelta(days=14)

    # 2. Routine refresh with unchanged strategy/features -> keeps plastic fly intact
    same_meta = {"strategies": {"ev_tb": {"hold_min": 240}}, "groups": ["smart_money"], "dump_veto": True}
    saved = {"fly_snapshot": 5}
    calls = _patched_run(monkeypatch, saved, current_fly={"id": 5, "ts": datetime(2026, 12, 1, tzinfo=timezone.utc), "meta": {"teacher_snapshot": 4}},
                         sel_meta=same_meta, teacher_meta=same_meta)
    out = pipeline.run()
    assert calls == [("selector", "sol", True)] and out["fly_snapshot"] == 5

    # 3. Strategy/feature change -> triggers event-driven fly re-bootstrap
    old_meta = {"strategies": {"ev": {"hold_min": 90}}, "groups": [], "dump_veto": False}
    saved = {"fly_snapshot": 5}
    calls = _patched_run(monkeypatch, saved, current_fly={"id": 5, "ts": datetime(2026, 12, 1, tzinfo=timezone.utc), "meta": {"teacher_snapshot": 4}},
                         sel_meta=same_meta, teacher_meta=old_meta)
    out = pipeline.run()
    assert calls == [("selector", "sol", True), ("fly", "sol", True)] and out["fly_rebootstrap_reasons"]["sol"] == "selector strategy/features changed"

    # 4. Seat review flipped back to selector after fly bootstrap -> triggers fly re-bootstrap
    saved = {"fly_snapshot": 5}
    calls = _patched_run(monkeypatch, saved, current_fly={"id": 5, "ts": datetime(2026, 12, 1, tzinfo=timezone.utc), "meta": {"teacher_snapshot": 4}},
                         sel_meta=same_meta, teacher_meta=same_meta,
                         review={"changed": True, "lead": "selector", "at": datetime(2026, 12, 5, tzinfo=timezone.utc).timestamp()})
    out = pipeline.run()
    assert calls == [("selector", "sol", True), ("fly", "sol", True)] and out["fly_rebootstrap_reasons"]["sol"] == "selector won seat review"

    # 5. Explicit fly_requested -> triggers fly re-bootstrap and clears flag
    saved = {"fly_snapshot": 5, "fly_requested": True}
    calls = _patched_run(monkeypatch, saved, current_fly={"id": 5, "meta": {}})
    out = pipeline.run()
    assert calls == [("selector", "sol", True), ("fly", "sol", True)] and out["fly_snapshot"] == 8 and not out["fly_requested"]


def test_spawn_child_runs_isolated_process_and_terminates_on_stop(tmp_path, monkeypatch):
    import sys
    import threading
    from fly_trader import config
    saved = {}
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "state", lambda: dict(saved))
    monkeypatch.setattr(pipeline, "_save", lambda **kv: saved.update(kv) or dict(saved))

    # Fast successful subprocess returns 0 and clears child_pid
    rc = pipeline._spawn_child([sys.executable, "-c", "print('ok')"], None, chain="rh", step="selector")
    assert rc == 0 and saved["child_pid"] is None and (tmp_path / "train_slow_rh.log").read_text().strip() == "ok"

    # Setting stop_event terminates a long-running child cleanly
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    rc2 = pipeline._spawn_child([sys.executable, "-c", "import time; time.sleep(30)"], stop, chain="rh", step="selector")
    assert rc2 == -15 and saved["child_pid"] is None


def test_pipeline_waits_when_external_training_is_active(monkeypatch):
    import pytest
    from fly_trader import markets
    monkeypatch.setattr(mature, "build_complete", lambda: (True, "ok"))
    monkeypatch.setattr(markets, "enabled", lambda: (markets.SOL, markets.RH))
    monkeypatch.setattr(pipeline, "state", lambda: {})
    monkeypatch.setattr(pipeline, "_external_training_pids", lambda c: [90972] if c == "sol" else [])
    with pytest.raises(pipeline.NotReady, match="external training already running: sol \\(pid 90972\\)"):
        pipeline.run(isolated=True)


def test_seat_review_reads_handover_last_review(db_conn):
    from fly_trader.agent import handover
    from fly_trader.db.connection import transaction
    with transaction() as conn:
        handover.record_review(conn, {"at": 1_800_000_000.0, "lead": "selector", "changed": True}, "sol")
    try:
        rev = pipeline._seat_review("sol")
        assert rev is not None and rev["lead"] == "selector" and rev["changed"] is True
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key = 'handover_review'")


def test_only_a_profitable_selector_that_beats_random_is_deployable():
    assert deploy_decision({"n": 500, "mean": 0.01}, {"mean": -0.03})[0]
    assert not deploy_decision({"n": 500, "mean": -0.005}, {"mean": -0.03})[0]                    # lost money
    assert not deploy_decision({"n": 500, "mean": 0.01}, {"mean": 0.02})[0]                       # no better than random
    assert not deploy_decision({"n": 20, "mean": 0.05}, {"mean": -0.03})[0]                       # too few trades
    assert is_deployable({"data": DATA_VERSION, "deployable": True}) and not is_deployable({"data": {"agg": 1}, "deployable": True})
    legacy = {**{k: v for k, v in DATA_VERSION.items() if k != "cols"}, "fly": "flynet-1"}       # saved before the split and the column hash
    assert is_deployable({"data": legacy, "deployable": True})
    assert not is_deployable({"data": {**DATA_VERSION, "cols": "00000000"}, "deployable": True})   # other input columns
    assert not is_deployable({"data": {**legacy, "features": -1}, "deployable": True})


def test_build_complete_needs_every_feature_day(tmp_path, monkeypatch):
    monkeypatch.setattr(mature, "MATURE_DIR", tmp_path / "mature"); monkeypatch.setattr(mature, "MATURE_FEAT_DIR", tmp_path / "feat")
    from fly_trader import config
    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path / "replay")          # the real archive's pool_id gap must not leak in
    monkeypatch.setattr(mature, "SKILL_DIR", tmp_path / "skill")            # nor the frozen wallet-skill tables: this test is about missing parts
    monkeypatch.setattr(mature, "days_ready", lambda: [])
    t = pa.table({"mint": ["A"], "close": [1.0]})
    for d in ("2026-09-01", "2026-09-02"):
        mature.write_part(t, tmp_path / "mature" / f"{d}.parquet", mature.AGG_VERSION)
    ok, why = mature.build_complete()
    assert not ok and "features still to build" in why                                            # 09-02 has no feature part
    mature.write_part(t, tmp_path / "feat" / "2026-09-02" / "part.parquet", mature.FEATURE_VERSION, {"fly_agg": mature.AGG_VERSION})
    assert mature.build_complete()[0]
    mature.write_part(t, tmp_path / "feat" / "2026-09-02" / "part.parquet", mature.FEATURE_VERSION)    # built before the aggregation stamp
    assert not mature.build_complete()[0]
