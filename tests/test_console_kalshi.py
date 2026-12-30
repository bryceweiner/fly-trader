"""Regression tests confirming Kalshi prediction markets are officially deprecated and retired (2026-12-21):

- The retired Kalshi console API modules and unrouted React pages are deleted (CLEAN-03).
- None of the former Kalshi console topics or actions are registered.
- All Kalshi routes, navigation entries, and worker cards are removed from the dashboard.
- Supervisor and CLI worker registries exclude every ``kalshi_*`` worker.
- Deprecated worker ``main()`` entry points and ``subaccount_create`` / ``fund`` refuse to run.
"""
import re
from pathlib import Path

import pytest

from fly_trader import config
from fly_trader.ops import procs, supervisor
from fly_trader.ui import hub, state as ui_state

ROOT = Path(__file__).resolve().parents[1]
TOPICS = [
    ("kalshi_overview.summary", {}),
    ("kalshi_overview.positions", {}),
    ("kalshi_trades.settled", {"book": "paper_kalshi_taker"}),
    ("kalshi_trades.orders", {"book": "paper_kalshi_maker"}),
    ("kalshi_trades.fills", {"book": "live_kalshi_taker"}),
    ("kalshi_trades.decisions", {"book": "paper_kalshi_taker"}),
    ("kalshi_model.stack", {}),
    ("kalshi_model.retraining", {}),
    ("kalshi_model.visual_fly", {}),
    ("kalshi_model.history", {}),
    ("kalshi_data.pipelines", {}),
    ("brain.flies", {}),
    ("inspector.market", {"ticker": "KXTEST-1"}),
    ("safety.kalshi_account", {}),
]
ACTIONS = [
    ("kalshi_model.retrain", {}),
    ("kalshi_model.train_stop", {}),
    ("kalshi_model.fly_command", {"cmd": "pause"}),
    ("kalshi_model.fly_rebootstrap", {}),
    ("kalshi_model.fly_reset", {}),
    ("safety.reset_kalshi_fly", {}),
]
KALSHI_WORKERS = ("kalshi_runner", "kalshi_stream", "kalshi_train", "kalshi_history")
REMOVED_FILES = (
    ROOT / "console" / "src" / "pages" / "KalshiOverview.tsx",
    ROOT / "console" / "src" / "pages" / "KalshiTrades.tsx",
    ROOT / "console" / "src" / "pages" / "KalshiModel.tsx",
    ROOT / "console" / "src" / "pages" / "KalshiData.tsx",
    ROOT / "fly_trader" / "ui" / "api" / "kalshi_overview.py",
    ROOT / "fly_trader" / "ui" / "api" / "kalshi_trades.py",
    ROOT / "fly_trader" / "ui" / "api" / "kalshi_model.py",
    ROOT / "fly_trader" / "ui" / "api" / "kalshi_data.py",
)


def test_retired_kalshi_topics_and_actions_are_removed_even_with_credentials(console, monkeypatch):
    monkeypatch.setattr(config, "KALSHI_API_KEY_ID", "test-key-id")
    assert config.KALSHI_DEPRECATED is True
    assert config.KALSHI_ENABLED is False
    assert ui_state.kalshi_enabled() is False
    assert "Kalshi is deprecated and disabled" in config.kalshi_live_prerequisites_missing()
    for p in REMOVED_FILES:
        assert not p.exists(), f"dead Kalshi file still exists: {p}"
    for name, params in TOPICS:
        assert name not in hub.TOPICS
        r = console.topic(name, **params)
        assert r.status_code == 400 and "no topic" in r.json()["error"].lower(), (name, r.text)
    for name, body in ACTIONS:
        assert name not in hub.ACTIONS
        r = console.act(name, body)
        assert r.status_code == 404 and "no action" in r.json()["error"].lower(), (name, r.text)
    assert not hasattr(ui_state, "kalshi_state") and not hasattr(ui_state, "kalshi_widgets")
    assert console.get("/api/brain/activity/kalshi/20261016T1400").status_code == 404
    assert console.get("/api/brain/neuron/kalshi/0").status_code == 404
    assert console.sup.calls == []


def test_navigation_and_routes_exclude_kalshi():
    src = (ROOT / "console" / "src" / "components" / "Layout.tsx").read_text()
    groups = re.findall(r"\{ label: '([^']+)', icon: '[^']+',(?: when: [^,]+,)? items: \[(.*?)\] \}", src, re.S)
    assert [g[0] for g in groups] == ["Memecoins", "Spot", "Perps", "System"]
    assert "/kalshi" not in src and "Prediction markets" not in src
    app = (ROOT / "console" / "src" / "App.tsx").read_text()
    for path in ("/kalshi", "/kalshi-trades", "/kalshi-model", "/kalshi-data"):
        assert f'path="{path}"' not in app
    safety = (ROOT / "console" / "src" / "pages" / "Safety.tsx").read_text()
    assert "KalshiAccount" not in safety and "reset_kalshi_fly" not in safety


def test_kalshi_workers_removed_from_supervisor_and_procs():
    for w in KALSHI_WORKERS:
        assert w not in supervisor.WORKERS
        assert w not in procs.WORKERS
        assert w not in ui_state.WORKER_INFO
        assert w not in ui_state.worker_order()


def test_deprecated_kalshi_entrypoints_noop():
    from fly_trader.kalshi import client, engine, history, pipeline, stream

    engine.main()
    stream.main()
    history.main()
    pipeline.main()
    with pytest.raises(RuntimeError, match="deprecated"):
        client.subaccount_create(write_env=False)
    with pytest.raises(RuntimeError, match="deprecated"):
        client.fund(1.0, to_subaccount=1)
