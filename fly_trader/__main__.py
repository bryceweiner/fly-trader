"""fly-trader command line. Every command is a thin wrapper over library functions that the
operator console also calls. Always run as ``.venv/bin/python -m fly_trader <command>``."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import sys


@contextmanager
def _advisory_lock(lock_key: int, busy_msg: str):
    """Acquire a non-blocking Postgres session advisory lock before running a mutating CLI command."""
    from .db.connection import connect
    lock_conn = connect(autocommit=True)
    locked = False
    try:
        row = lock_conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (int(lock_key),)).fetchone()
        locked = bool(row and row["ok"])
        if not locked:
            raise SystemExit(busy_msg)
        yield lock_conn
    finally:
        if locked:
            try:
                lock_conn.execute("SELECT pg_advisory_unlock(%s)", (int(lock_key),))
            except Exception as e:
                print(f"advisory unlock failed for key {lock_key:#x}: {e}", file=sys.stderr)
        try:
            lock_conn.close()
        except Exception as e:
            print(f"advisory lock connection close failed: {e}", file=sys.stderr)


def _cmd_init_db(args):
    from .db import schema
    from .db.connection import database_name
    created = schema.ensure_database()
    version = schema.apply_schema()
    tables = schema.table_names()
    print(f"database={database_name()} created={created} schema_version={version} tables={len(tables)}")
    for t in tables:
        print(f"  {t}")


def _cmd_wallet(args):
    from .chain import keys
    if args.action == "new":
        print(keys.create_wallet())
    else:
        print(keys.show_wallet())


def _cmd_discover(args):
    from .ingest import discovery
    if args.once:
        discovery.run_once()
    else:
        discovery.run_forever()


def _cmd_build_connectome(args):
    from .brain import connectome_build
    connectome_build.main(annotations=args.annotations)


def _cmd_migrate_connectome(args):
    import json
    from .brain import connectome
    try:
        res = connectome.migrate_connectome_v2(
            path=args.path,
            geometry_dir=args.geometry_dir,
            write_sha256_sidecar=True,
        )
    except FileNotFoundError:
        if args.quiet_missing:
            return
        raise
    print(json.dumps(res))


def _cmd_run(args):
    from .agent import runner
    runner.main()


def _cmd_swap_smoke(args):
    from .execution import broker_live
    broker_live.swap_smoke(args.sol)


def _cmd_status(args):
    from .db import queries
    queries.print_status()


def _cmd_reset_circuit(args):
    from .agent import rails
    rails.reset_circuit(kill=args.kill)


def _cmd_pause(args):
    from .agent import rails
    rails.set_entries_paused(True)


def _cmd_resume(args):
    from .agent import rails
    rails.set_entries_paused(False)


def _cmd_reset_training(args):
    from .agent.runner import RUNNER_LOCK_KEY
    from .ops.reset import reset_training_state
    with _advisory_lock(
        RUNNER_LOCK_KEY,
        "the trading engine is running (runner advisory lock held): stop the console or runner before reset-training",
    ):
        print(json.dumps(reset_training_state(reason="cli", archive=not args.no_archive), indent=1))


def _cmd_reset_paper(args):
    """Zero the paper race books' stats (ops/reset.reset_paper_books), refused while a trading engine holds its lock."""
    from .agent.runner import RUNNER_LOCK_KEY
    from .ops.reset import reset_paper_books
    chains = [c.strip() for c in args.chain.split(",") if c.strip()]
    with _advisory_lock(
        RUNNER_LOCK_KEY,
        "the trading engine is running: stop the console (or the runner) first",
    ):
        print(json.dumps(reset_paper_books(chains, reason=args.reason), indent=1, default=str))


def _cmd_ui(args):
    from .ops.supervisor import run_console
    run_console(port=args.port, host=args.host, observe=args.observe)


def _cmd_verify_fills(args):
    from .execution import ledger
    ledger.verify_fills()


def _cmd_close_atas(args):
    from .db.connection import transaction
    from .execution import broker_live, ledger
    with transaction() as conn:                          # a held token's account is never empty, but its buy may be landing
        held = {p["mint"] for p in ledger.open_positions(conn, "live")}
    r = broker_live.close_empty_atas(skip_mints=held)
    print(f"closed {r['closed']} of {r['candidates']} empty token accounts, {r['credited']:+.9f} SOL booked; failed {len(r['failed'])}")


def _cmd_replay_pull(args):
    from .ingest import replay_pull
    replay_pull.main()


def _cmd_pumpstream(args):
    from .ingest import pumpstream
    pumpstream.main()


def _cmd_relay_check(args):
    import json
    from .ingest import relay_feed
    print(json.dumps(relay_feed.check(args.seconds), indent=1))


def _cmd_rpc_coherency_check(args):
    from . import config
    from .chain import rpc_check
    wallet = args.wallet or rpc_check.default_wallet()
    target = args.rpc_url or (config.solana_http_url() if hasattr(config, "solana_http_url") else config.helius_http_url())
    out = rpc_check.check_coherency(target, wallet, ref_url=args.ref_url, max_slot_lag=args.max_slot_lag)
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


def _cmd_build_corpus_features(args):
    from .train import corpus_features
    corpus_features.main()


def _cmd_matched_pair(args):
    from .train import matched_pair
    out = matched_pair.cli(args)
    print(json.dumps(out, default=str, indent=1))
    return 1 if out.get("stopped") else 0


def _cmd_rh_build_corpus(args):
    from .logging_setup import setup
    from .rh import corpus
    setup("rh_corpus")
    print(f"rh corpus: {corpus.run_locked(max_days=args.days)}")


def _cmd_rh_train_mr(args):
    import json as _json
    from .logging_setup import setup
    from .rh.mr_train import train
    setup("rh_train_mr")
    out = train(
        holdout_days=args.holdout_days,
        size_sol_eq=args.size_sol_eq,
        max_positions=args.max_positions,
        stop_loss_override=args.stop_loss,
        allow_sl_5=bool(args.allow_sl_5),
        save=not bool(args.no_save),
    )
    print(_json.dumps({
        "snapshot_id": out.get("snapshot_id"),
        "selected": out["selected"],
        "diagnostics": [{"strategy": d["strategy"], "stop_loss_frac": d["stop_loss_frac"],
                         "dev_clip_bp": d["dev"]["clip_bp"], "holdout_clip_bp": d["holdout"]["clip_bp"],
                         "holdout_sl_pct": d["holdout"]["sl_pct"]} for d in out["diagnostics"]],
        "elapsed_s": out["elapsed_s"],
    }, indent=1, default=str))


def _cmd_rh_v4_backfill(args):
    from .rh import v4_universe
    out = v4_universe.backfill_main(keys=not args.no_keys, history=not args.no_history)
    print(f"rh v4 backfill: {out.get('keys', 0)} pool keys imported; history of {out.get('pools', 0)} live pools in {out.get('steps', 0)} steps; "
          f"{out.get('outcomes', 0)} first-hour outcomes")


def _cmd_rh_v4_facts(args):
    from .logging_setup import setup
    from .rh import v4_facts
    setup("rh_v4_facts")
    print(f"rh v4 facts: {v4_facts.run_locked(limit=args.limit)}")


def _cmd_refetch_archive(args):
    from .ingest import replay_pull
    out = replay_pull.refetch_main()
    print(f"archive refetch: {out['done']} of {out['planned']} hours rewritten, {out['failed']} failed")


def _cmd_refetch_pool_ids(args):
    from .ingest import replay_pull
    print(f"{replay_pull.refetch_missing_pool_id()} archive hours marked for re-download (run the replay worker or fly-trader replay-pull)")


def _cmd_fit_wallet_skill(args):
    from .logging_setup import setup
    from .train import wallet_skill
    setup("train")
    out = wallet_skill.fit(days=args.days)
    print(json.dumps({k: out.get(k) for k in ("h", "L", "selection", "evaluation", "baseline", "beats_baseline", "candidates", "stopped")}, indent=1, default=str))


def _cmd_train_selector(args):
    from .logging_setup import setup
    from .train import selector
    setup("train")
    selector.main(days=args.days, chain=getattr(args, "chain", None))


def _use_device(args) -> None:
    """--device overrides DEVICE from the environment for this command (brain/device.py resolves it)."""
    if getattr(args, "device", None):
        from . import config
        from .brain import device
        config.DEVICE = args.device; device.reset()


def _cmd_train_fly_selector(args):
    from .logging_setup import setup
    from .train import fly_selector
    setup("train"); _use_device(args)
    fly_selector.main(days=args.days, epochs=args.epochs, chain=getattr(args, "chain", None))


def _cmd_fly_replay(args):
    from .logging_setup import setup
    from .train import fly_replay
    setup("train"); _use_device(args)
    out = fly_replay.main(days=args.days, start_day=args.start_day,
                          only_chains=tuple(args.chains.split(",")) if args.chains else None,
                          chain=getattr(args, "chain", None))
    print(json.dumps({k: out.get(k) for k in ("chain", "S", "passed", "reason", "alpha", "half_life_days", "evaluation", "random", "frozen", "plastic_beats_frozen", "chains")}, indent=1, default=str))


def _cmd_selector_eval(args):
    from .train import selector_eval
    selector_eval.main(chain=getattr(args, "chain", "sol") or "sol")


def _cmd_build_mature(args):
    from .train import mature
    return mature.main(meta=args.meta)


def _cmd_build_corpus_meta(args):
    from .train import corpus_meta
    corpus_meta.main()


def _cmd_assemble_replay(args):
    from .train import replay_assemble
    replay_assemble.main()


def _cmd_backtest_corpus(args):
    from .train import corpus_backtest
    argv = ["--fees", args.fees]
    if args.max_tokens: argv += ["--max-tokens", str(args.max_tokens)]
    if args.days: argv += ["--days", str(args.days)]
    if args.only: argv += ["--only", args.only]
    argv += ["--universe", args.universe]
    corpus_backtest.main(argv)


def _cmd_worker(args):
    from .ops import procs
    procs.worker_cli(args.action, args.name)


def _cmd_kalshi_history(args):
    from .kalshi import history
    history.main()


def _cmd_kalshi_build(args):
    from .kalshi import mature
    mature.main()


def _cmd_kalshi_train_selector(args):
    from .kalshi import selector
    from .logging_setup import setup
    setup("kalshi_train")
    out = selector.main(days=args.days, holdout_days=args.holdout_days)
    print(json.dumps({k: out.get(k) for k in ("snapshot_id", "deployable", "deploy_reason")}, indent=1, default=str))


def _cmd_kalshi_train_fly(args):
    from .kalshi import fly
    from .logging_setup import setup
    setup("kalshi_train"); _use_device(args)
    out = fly.main(days=args.days, epochs=args.epochs)
    print(json.dumps({k: out.get(k) for k in ("snapshot_id", "S", "lines", "calibration", "diagnostics", "gates_ok", "gate_failures", "teacher")}, indent=1, default=str))


def _cmd_kalshi_fly_replay(args):
    from .kalshi import fly_replay
    from .logging_setup import setup
    setup("kalshi_train"); _use_device(args)
    out = fly_replay.main(days=args.days, start_day=args.start_day)
    print(json.dumps({k: out.get(k) for k in ("S", "passed", "reason", "alpha", "half_life_days", "evaluation", "random", "frozen", "plastic_beats_frozen", "fallback_to_frozen")}, indent=1, default=str))


def _cmd_kalshi_train(args):
    from .kalshi import pipeline
    pipeline.main()


def _cmd_kalshi_stream(args):
    from .kalshi import stream
    stream.main()


def _cmd_kalshi_run(args):
    from .kalshi import engine
    engine.main()


def _cmd_kalshi_subaccount(args):
    from .kalshi import client
    if args.action == "create":
        print(f"subaccount {client.subaccount_create()} created and written to .env")
    else:
        print(json.dumps(client.rest().subaccount_balances(), indent=1, default=str))


def _cmd_kalshi_fund(args):
    from .kalshi import client
    print(json.dumps(client.fund(args.usd), indent=1, default=str))


def _cmd_rh_backfill(args):
    from .rh import stream
    stream.main()


def _cmd_rh_status(args):
    from .rh import stream
    print(json.dumps(stream.status(), indent=1, default=str))


def _cmd_rh_probe(args):
    from .rh import probe
    print(json.dumps(probe.run(sample=args.sample), indent=1, default=str))


def _cmd_rh_wallet(args):
    from .rh import smoke
    if args.action == "new":
        print(f"RH bot wallet {smoke.new_key()} written to .env (RH_BOT_PRIVATE_KEY, RH_BOT_ADDRESS). Fund it with ETH on Robinhood Chain.")
    else:
        from . import config
        from .rh.rpc import RhRpc
        addr = (config.RH_BOT_ADDRESS or "").lower()
        print(json.dumps({"address": addr or None, "eth": RhRpc().get_balance(addr) / 1e18 if addr else None,
                          "live_prerequisites_missing": config.rh_live_prerequisites_missing()}, indent=1))


def _cmd_rh_spot_wallet(args):
    """Read-only RH Spot bot wallet printout (address + ETH balance; never prints private key)."""
    from . import config
    from .rh import spot_guard
    from .rh.rpc import RhRpc
    addr = (config.RH_SPOT_BOT_ADDRESS or "").strip().lower()
    key_verified = False
    key_error = None
    try:
        _key, derived_addr = spot_guard.pinned_key()
        del _key
        addr = derived_addr
        key_verified = True
    except spot_guard.SigningRefused as e:
        key_error = str(e)
    distinct = bool(addr and (not config.RH_BOT_ADDRESS or addr != config.RH_BOT_ADDRESS.strip().lower()))
    eth = (RhRpc().get_balance(addr) / 1e18) if addr else None
    print(json.dumps({
        "address": addr or None,
        "eth": eth,
        "distinct_from_memecoin_wallet": distinct if addr else None,
        "private_key_configured": bool(config.env_str("RH_SPOT_BOT_PRIVATE_KEY")),
        "key_verified": key_verified,
        "key_error": key_error,
        "live_prerequisites_missing": config.rh_spot_live_prerequisites_missing(),
    }, indent=1))


def _cmd_rh_smoke(args):
    if not args.yes:
        raise SystemExit("rh-smoke sends real Robinhood Chain transactions: pass --yes")
    from .rh import smoke
    print(json.dumps(smoke.run(args.size, args.cap), indent=1, default=str))


def _cmd_ely_stream(args):
    from . import ely
    ely.run_stream()


def _cmd_ely_status(args):
    from . import ely
    print(json.dumps(ely.stream_status(), indent=1, default=str))


def _cmd_ely_build_corpus(args):
    from .logging_setup import setup
    from . import ely
    setup("ely_corpus")
    print(f"ely corpus: {ely.build_corpus_locked(max_days=args.days)}")


def _cmd_ely_v4_backfill(args):
    from . import ely
    out = ely.v4_backfill(keys=not args.no_keys, history=not args.no_history)
    print(f"ely v4 backfill: {out.get('keys', 0)} pool keys imported; history of {out.get('pools', 0)} live pools in {out.get('steps', 0)} steps; "
          f"{out.get('outcomes', 0)} first-hour outcomes")


def _cmd_ely_v4_facts(args):
    from .logging_setup import setup
    from . import ely
    setup("ely_v4_facts")
    print(f"ely v4 facts: {ely.v4_facts_locked(limit=args.limit)}")


def _cmd_ely_wallet(args):
    from . import config, ely
    from .evm import rpc, smoke
    if args.action == "new":
        print(f"Elysium bot wallet {smoke.new_key(ely.ELY_SPEC)} written to .env (ELY_BOT_PRIVATE_KEY, ELY_BOT_ADDRESS). Fund it with HYPE on Elysium.")
    else:
        addr = (config.ELY_BOT_ADDRESS or "").lower()
        print(json.dumps({"address": addr or None, "hype": rpc.EvmChainRpc(ely.ELY_SPEC).get_balance(addr) / 1e18 if addr else None,
                          "live_prerequisites_missing": config.ely_live_prerequisites_missing()}, indent=1))


def _cmd_ely_swap_smoke(args):
    if not args.yes:
        raise SystemExit("ely-swap-smoke sends real Elysium transactions: pass --yes")
    from . import ely
    from .evm import smoke
    print(json.dumps(smoke.run(ely.ELY_SPEC, args.size, args.cap), indent=1, default=str))


def _cmd_ely_withdraw(args):
    if not args.yes:
        raise SystemExit("ely-withdraw sends real HYPE on Elysium: pass --yes")
    from . import ely
    print(json.dumps(ely.withdraw_hype(args.amount, args.to), indent=1, default=str))


def _cmd_kalshi_status(args):
    from .kalshi import client
    print(json.dumps(client.status(), indent=1, default=str))


def _cmd_kalshi_pause(args):
    from .agent import rails
    rails.set_entries_paused(True, rails.KALSHI_CIRCUIT)


def _cmd_kalshi_resume(args):
    from .agent import rails
    rails.set_entries_paused(False, rails.KALSHI_CIRCUIT)


def _cmd_kalshi_reset_circuit(args):
    from .agent import rails
    rails.reset_circuit(kill=args.kill, circuit_id=rails.KALSHI_CIRCUIT)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fly-trader")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db").set_defaults(fn=_cmd_init_db)
    w = sub.add_parser("wallet"); w.add_argument("action", choices=["new", "show"]); w.set_defaults(fn=_cmd_wallet)
    d = sub.add_parser("discover"); d.add_argument("--once", action="store_true"); d.set_defaults(fn=_cmd_discover)
    sub.add_parser("replay-pull").set_defaults(fn=_cmd_replay_pull)
    sub.add_parser("refetch-pool-ids", help="mark archive hours without pool_id for re-download").set_defaults(fn=_cmd_refetch_pool_ids)
    fw = sub.add_parser("fit-wallet-skill", help="fit the wallet-skill tables' hold and lookback by the selector's objective (one-off, many hours, resumable)")
    fw.add_argument("--days", type=int, default=None, help="most recent days only (default: the whole corpus)"); fw.set_defaults(fn=_cmd_fit_wallet_skill)
    sub.add_parser("pumpstream").set_defaults(fn=_cmd_pumpstream)
    rc = sub.add_parser("relay-check", help="connect to the stream relay (STREAM_RELAY_URL) for a while and report what arrives; switches nothing")
    rc.add_argument("--seconds", type=float, default=30.0); rc.set_defaults(fn=_cmd_relay_check)
    sub.add_parser("build-corpus-features").set_defaults(fn=_cmd_build_corpus_features)
    sub.add_parser("assemble-replay").set_defaults(fn=_cmd_assemble_replay)
    sub.add_parser("build-corpus-meta").set_defaults(fn=_cmd_build_corpus_meta)
    p_bm = sub.add_parser("build-mature", help="one corpus build round (the console's replay worker runs it as a child process)")
    p_bm.add_argument("--meta", action="store_true", help="rebuild corpus_meta first (the replay worker's round)")
    p_bm.set_defaults(fn=_cmd_build_mature)
    from . import markets
    chain_choices = list(markets.MARKETS)
    p_mp = sub.add_parser("matched-pair", help="train a selector and a fly on exactly the same pinned corpus into a scratch folder and score both on the "
                                               "holdout (no registry rows; run apart from the console, under nice)")
    p_mp.add_argument("out", help="the scratch folder (a rerun resumes it)")
    p_mp.add_argument("--last-day", required=True, help="the corpus's last day, pinned (YYYY-MM-DD)")
    p_mp.add_argument("--chain", choices=chain_choices, default="sol", help="chain to train on (default: sol; chains are never pooled)")
    p_mp.add_argument("--epochs", type=int, default=None, help="each fly's epoch cap (default fly_selector.EPOCHS; early stopping decides below it)")
    p_mp.add_argument("--match-days", type=int, default=None, help="match the fly's lines on its last N training days only (default: all of them)")
    p_mp.add_argument("--replay", action="store_true", help="also replay the blind fly's learning over the holdout days")
    p_mp.add_argument("--no-blind-fly", action="store_true", help="skip the test fly: the report scores the selector's book alone, and the full fly's "
                                                                   "evidence is the blind selector's holdout picks (it trades them at bootstrap)")
    p_mp.set_defaults(fn=_cmd_matched_pair)
    p_rc = sub.add_parser("rh-build-corpus", help="build the due Robinhood Chain corpus days (the stream starts it as a child process)")
    p_rc.add_argument("--days", type=int, default=31, help="days at most per run (each run reads every minute's fee once)")
    p_rc.set_defaults(fn=_cmd_rh_build_corpus)
    p_mr = sub.add_parser("rh-train-mr", help="walk-forward train the Robinhood Chain 1h mean-reversion track (ETH + multihop quote_class costs)")
    p_mr.add_argument("--holdout-days", type=int, default=45, help="blind holdout length in days at the end of the RH corpus")
    p_mr.add_argument("--size-sol-eq", type=float, default=None, help="position size in SOL-equiv (default: config.RH_MR_SIZE_SOL_EQ)")
    p_mr.add_argument("--max-positions", type=int, default=None, help="max concurrent open positions (0 = uncapped)")
    p_mr.add_argument("--stop-loss", type=float, default=None, help="pin a single stop_loss_frac in [0, 1) instead of searching (0.0, 0.25, 0.35)")
    p_mr.add_argument("--allow-sl-5", action="store_true", help="include 0.05 in the selectable stop-loss grid (diagnostic only by default)")
    p_mr.add_argument("--no-save", action="store_true", help="evaluate without writing artifact or brain_snapshots row")
    p_mr.set_defaults(fn=_cmd_rh_train_mr)
    p_v4 = sub.add_parser("rh-v4-backfill", help="import every Robinhood Chain v4 pool key, then backfill the live v4 pools' history (run apart from the console, under nice)")
    p_v4.add_argument("--no-keys", action="store_true", help="skip the pool-key import")
    p_v4.add_argument("--no-history", action="store_true", help="skip the live pools' history")
    p_v4.set_defaults(fn=_cmd_rh_v4_backfill)
    p_vf = sub.add_parser("rh-v4-facts", help="find the launch facts of plain v4 coins near the universe's age (the stream starts it as a child process)")
    p_vf.add_argument("--limit", type=int, default=20)
    p_vf.set_defaults(fn=_cmd_rh_v4_facts)
    sub.add_parser("refetch-archive", help="download older archive hours again to keep every venue's SOL legs (run apart from the console, under nice)").set_defaults(fn=_cmd_refetch_archive)
    se_ = sub.add_parser("selector-eval"); se_.add_argument("--chain", choices=chain_choices, default="sol"); se_.set_defaults(fn=_cmd_selector_eval)
    ts_ = sub.add_parser("train-selector"); ts_.add_argument("--days", type=int, default=None, help="most recent days only (default: the whole corpus)")
    ts_.add_argument("--chain", choices=chain_choices, default=None, help="train only this chain on its own curve (default: every enabled chain independently)")
    ts_.set_defaults(fn=_cmd_train_selector)
    tf_ = sub.add_parser("train-fly-selector"); tf_.add_argument("--days", type=int, default=None, help="most recent days only (default: the whole corpus)")
    tf_.add_argument("--chain", choices=chain_choices, default=None, help="bootstrap only this chain's fly (default: every enabled chain independently)")
    tf_.add_argument("--epochs", type=int, default=None, help="cap on full passes over the distillation rows (default: until the fit stops improving)")
    tf_.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N | rocm | rocm:N | mps (default: DEVICE from .env, auto)")
    tf_.set_defaults(fn=_cmd_train_fly_selector)
    fr = sub.add_parser("fly-replay", help="bootstrap the fly once, let it learn over the corpus, judge it (the gate before it trades)")
    fr.add_argument("--days", type=int, default=None, help="most recent days only (default: the whole corpus)")
    fr.add_argument("--chain", choices=chain_choices, default=None, help="replay only this chain on its own curve (default: every enabled chain independently)")
    fr.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N | rocm | rocm:N | mps (default: DEVICE from .env, auto)")
    fr.add_argument("--start-day", type=int, default=None,
                    help="day index of the bootstrap (the selector teaches on the days before it); default: adaptive per chain length")
    fr.add_argument("--chains", default=None, help="comma list of chains to replay independently (e.g. rh)")
    fr.set_defaults(fn=_cmd_fly_replay)
    bc = sub.add_parser("backtest-corpus"); bc.add_argument("--max-tokens", type=int, default=None); bc.add_argument("--days", type=int, default=None)
    bc.add_argument("--fees", default="0.003,0.0055"); bc.add_argument("--only", default=None); bc.add_argument("--universe", default="graduation", choices=["graduation", "mature"]); bc.set_defaults(fn=_cmd_backtest_corpus)
    b = sub.add_parser("build-connectome"); b.add_argument("--annotations", default=None); b.set_defaults(fn=_cmd_build_connectome)
    mc = sub.add_parser("migrate-connectome", help="verify and upgrade an authentic pre-v2 connectome archive to v2 canonical content_sha256 + sidecar")
    mc.add_argument("--path", default=None, help="explicit connectome .npz path (default: current.txt)")
    mc.add_argument("--geometry-dir", default=None, help="static brain geometry directory to sync (default: fly_trader/ui/static/brain)")
    mc.add_argument("--quiet-missing", action="store_true", help="exit 0 quietly when no connectome is installed yet")
    mc.set_defaults(fn=_cmd_migrate_connectome)
    sub.add_parser("run").set_defaults(fn=_cmd_run)
    s = sub.add_parser("swap-smoke"); s.add_argument("--sol", type=float, default=0.01); s.set_defaults(fn=_cmd_swap_smoke)
    sub.add_parser("status").set_defaults(fn=_cmd_status)
    r = sub.add_parser("reset-circuit"); r.add_argument("--kill", action="store_true"); r.set_defaults(fn=_cmd_reset_circuit)
    sub.add_parser("pause-entries").set_defaults(fn=_cmd_pause)
    sub.add_parser("resume-entries").set_defaults(fn=_cmd_resume)
    u = sub.add_parser("ui", help="the operator console: hosts the workers and serves the dashboard on 127.0.0.1:PORT")
    u.add_argument("--port", type=int, default=8501)
    u.add_argument("--host", default=None, help="address to bind (default CONSOLE_HOST, else 127.0.0.1; the container binds 0.0.0.0)")
    u.add_argument("--observe", action="store_true", help="serve the dashboard without hosting workers (a preview next to a running console; controls are refused)")
    u.set_defaults(fn=_cmd_ui)
    rp = sub.add_parser("reset-paper", help="zero the paper race books' stats (they restart from CAPITAL_SOL / RH_CAPITAL_ETH); the fly's learning is kept")
    rp.add_argument("--chain", default="sol,rh,ely"); rp.add_argument("--reason", default="live funds arrived"); rp.set_defaults(fn=_cmd_reset_paper)
    rt = sub.add_parser("reset-training"); rt.add_argument("--no-archive", action="store_true"); rt.set_defaults(fn=_cmd_reset_training)
    sub.add_parser("verify-fills").set_defaults(fn=_cmd_verify_fills)
    rc = sub.add_parser("rpc-coherency-check", help="read-only check of candidate RPC getBalance/getTokenAccounts/simulateTransaction vs mainnet")
    rc.add_argument("--rpc-url", default=None, help="candidate RPC URL (default: configured Solana RPC)")
    rc.add_argument("--ref-url", default="https://api.mainnet-beta.solana.com", help="reference mainnet RPC URL")
    rc.add_argument("--wallet", default=None, help="wallet pubkey (default: bot wallet)")
    rc.add_argument("--max-slot-lag", type=int, default=150)
    rc.set_defaults(fn=_cmd_rpc_coherency_check)
    sub.add_parser("close-empty-atas").set_defaults(fn=_cmd_close_atas)
    ar = sub.add_parser("apply-release", help="install a verified release's models (the bootstrap calls this)")
    ar.add_argument("dir"); ar.add_argument("--bootstrap", action="store_true"); ar.set_defaults(fn=_cmd_apply_release)
    ps = sub.add_parser("pin-selector", help="pin the selector one chain trades (or both): ID, none (that chain follows its newest deployable selector) or clear (drop that chain's own pin); no argument shows them")
    ps.add_argument("what", nargs="?", default=None); ps.add_argument("--chain", choices=chain_choices, default=None, help="one chain (default: the pin all share)")
    ps.set_defaults(fn=_cmd_pin_selector)
    sub.add_parser("health", help="exit 0 when the database answers and workers run (container HEALTHCHECK)").set_defaults(fn=_cmd_health)
    sub.add_parser("ready-for-restart", help="exit 0 when no order is in flight").set_defaults(fn=_cmd_ready)
    doc = sub.add_parser("doctor", help="check .env, providers, models, database, update state, and restart safety (never prints secrets)")
    doc.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    doc.add_argument("--offline", action="store_true", help="skip remote provider and Hugging Face checks")
    doc.add_argument("--env-file", default=None, help="path to .env (default: repo root .env)")
    doc.add_argument("--window-min", type=int, default=60, help="restart-safety exit window in minutes (default: 60)")
    doc.add_argument("--skip-table-hash", action="store_true", help="skip SHA-256 verification of the wallet-skill parquet")
    doc.set_defaults(fn=_cmd_doctor)
    crs = sub.add_parser("check-restart-safety", help="exit 0 only when no live open position is within WINDOW minutes of exit (or unknown) and no orders are in flight")
    crs.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    crs.add_argument("--window-min", type=int, default=60, help="exit window in minutes (default: 60)")
    crs.set_defaults(fn=_cmd_check_restart_safety)
    mc = sub.add_parser("models", help="convert: rewrite this machine's own .joblib selectors as .skops (pickles can run code)")
    mc.add_argument("action", choices=["convert"])
    mc.add_argument("--sha256", action="append", default=[], help="required verified SHA-256 digest (64-hex, id=64-hex, path=64-hex, or JSON object)")
    mc.set_defaults(fn=_cmd_models)
    wk = sub.add_parser("worker"); wk.add_argument("action", choices=["start", "stop", "status"]); wk.add_argument("name", nargs="?"); wk.set_defaults(fn=_cmd_worker)
    # ---- Kalshi prediction markets (fly_trader/kalshi) ----
    ks = sub.add_parser("kalshi-subaccount", help="create the fly's dedicated Kalshi subaccount (writes KALSHI_SUBACCOUNT to .env) or list balances")
    ks.add_argument("action", choices=["create", "list"]); ks.set_defaults(fn=_cmd_kalshi_subaccount)
    kf = sub.add_parser("kalshi-fund", help="move dollars from the primary Kalshi account into the fly's subaccount"); kf.add_argument("--usd", type=float, required=True); kf.set_defaults(fn=_cmd_kalshi_fund)
    sub.add_parser("rh-backfill", help="the Robinhood Chain index from Pons V2's deployment to the head, then live (the rh_stream worker)").set_defaults(fn=_cmd_rh_backfill)
    sub.add_parser("rh-status", help="Robinhood Chain index cursors, row counts and stream status").set_defaults(fn=_cmd_rh_status)
    rp = sub.add_parser("rh-probe", help="read-only check of the Robinhood Chain path: contracts, Kyber / v4 routability and gas on recent Pons graduates")
    rp.add_argument("--sample", type=int, default=12); rp.set_defaults(fn=_cmd_rh_probe)
    rw = sub.add_parser("rh-wallet", help="new: create the RH bot key in .env (refuses to replace one); show: its address, ETH and what live trading still needs")
    rw.add_argument("action", choices=["new", "show"]); rw.set_defaults(fn=_cmd_rh_wallet)
    sub.add_parser("rh-spot-wallet", help="read-only RH Spot bot wallet address, ETH balance, and live prerequisites (never prints private key)").set_defaults(fn=_cmd_rh_spot_wallet)
    rs = sub.add_parser("rh-smoke", help="three tiny real RH round trips (Kyber, v4 fallback, non-ETH quote) booked and reconciled to the wei")
    rs.add_argument("--size", type=float, default=0.002); rs.add_argument("--cap", type=float, default=0.01); rs.add_argument("--yes", action="store_true")
    rs.set_defaults(fn=_cmd_rh_smoke)
    # ---- Elysium L2 / Montra (fly_trader/ely) ----
    sub.add_parser("ely-stream", help="the Elysium index from Montra's deployment to the head, then live (the ely_stream worker)").set_defaults(fn=_cmd_ely_stream)
    sub.add_parser("ely-status", help="Elysium index cursors, row counts and stream status").set_defaults(fn=_cmd_ely_status)
    p_ec = sub.add_parser("ely-build-corpus", help="build the due Elysium corpus days (the stream starts it as a child process)")
    p_ec.add_argument("--days", type=int, default=31); p_ec.set_defaults(fn=_cmd_ely_build_corpus)
    p_ev4 = sub.add_parser("ely-v4-backfill", help="import Elysium plain v4 pool keys and backfill live v4 pool history")
    p_ev4.add_argument("--no-keys", action="store_true"); p_ev4.add_argument("--no-history", action="store_true")
    p_ev4.set_defaults(fn=_cmd_ely_v4_backfill)
    p_evf = sub.add_parser("ely-v4-facts", help="find the launch facts of Elysium plain v4 coins near the universe's age")
    p_evf.add_argument("--limit", type=int, default=20); p_evf.set_defaults(fn=_cmd_ely_v4_facts)
    ew = sub.add_parser("ely-wallet", help="new: create the Elysium bot key in .env (refuses to replace one); show: its address, HYPE and live prerequisites")
    ew.add_argument("action", choices=["new", "show"]); ew.set_defaults(fn=_cmd_ely_wallet)
    es = sub.add_parser("ely-swap-smoke", help="tiny real Elysium round trips booked and reconciled to the wei")
    es.add_argument("--size", type=float, default=0.02); es.add_argument("--cap", type=float, default=0.1); es.add_argument("--yes", action="store_true")
    es.set_defaults(fn=_cmd_ely_swap_smoke)
    ewd = sub.add_parser("ely-withdraw", help="withdraw HYPE from the Elysium bot wallet to an allowlisted address (ELY_FUNDING_ADDRESSES)")
    ewd.add_argument("--amount", type=float, default=None); ewd.add_argument("--to", required=True); ewd.add_argument("--yes", action="store_true")
    ewd.set_defaults(fn=_cmd_ely_withdraw)
    sub.add_parser("kalshi-status", help="exchange status, subaccount balance, resting orders, positions, settlements").set_defaults(fn=_cmd_kalshi_status)
    sub.add_parser("kalshi-history", help="the Kalshi corpus worker: dataset seed, settled markets, candles, trades").set_defaults(fn=_cmd_kalshi_history)
    sub.add_parser("kalshi-build", help="build the Kalshi feature parts from the corpus").set_defaults(fn=_cmd_kalshi_build)
    kts = sub.add_parser("kalshi-train-selector", help="fit the Kalshi strategy stack walk-forward and save it"); kts.add_argument("--days", type=int, default=None)
    kts.add_argument("--holdout-days", type=int, default=None, help="last days withheld from every fit and scored once (default 21)")
    kts.set_defaults(fn=_cmd_kalshi_train_selector)
    ktf = sub.add_parser("kalshi-train-fly", help="bootstrap the Kalshi fly (optic lobes) from the deployable Kalshi selector")
    ktf.add_argument("--days", type=int, default=None); ktf.add_argument("--epochs", type=int, default=None); ktf.add_argument("--device", default=None)
    ktf.set_defaults(fn=_cmd_kalshi_train_fly)
    kfr = sub.add_parser("kalshi-fly-replay", help="bootstrap the Kalshi fly once, let it learn from settlements over the corpus, judge it")
    kfr.add_argument("--days", type=int, default=None); kfr.add_argument("--device", default=None); kfr.add_argument("--start-day", type=int, default=None)
    kfr.set_defaults(fn=_cmd_kalshi_fly_replay)
    sub.add_parser("kalshi-train", help="the Kalshi training pipeline worker (selector weekly, fly bootstrap when needed)").set_defaults(fn=_cmd_kalshi_train)
    sub.add_parser("kalshi-stream", help="the Kalshi live feed worker (websocket → kalshi_minutes / kalshi_quotes)").set_defaults(fn=_cmd_kalshi_stream)
    sub.add_parser("kalshi-run", help="the Kalshi trading engine worker (the visual fly's paper arms, live mirror behind KALSHI_LIVE_ENABLED)").set_defaults(fn=_cmd_kalshi_run)
    sub.add_parser("kalshi-pause-entries").set_defaults(fn=_cmd_kalshi_pause)
    sub.add_parser("kalshi-resume-entries").set_defaults(fn=_cmd_kalshi_resume)
    kr = sub.add_parser("kalshi-reset-circuit"); kr.add_argument("--kill", action="store_true"); kr.set_defaults(fn=_cmd_kalshi_reset_circuit)
    sub.add_parser("train-worker", help="run the training pipeline worker standalone (for fly-trader-train.service outside the console cgroup)").set_defaults(fn=_cmd_train_worker)
    hp = sub.add_parser("hl-probe", help="measure warm WS latency across Hyperliquid + Binance/Bybit/OKX/Coinbase and clock skew")
    hp.add_argument("--asset", default="BTC"); hp.add_argument("--seconds", type=float, default=15.0); hp.set_defaults(fn=_cmd_hl_probe)
    hu = sub.add_parser("hl-sync-universe", help="sync Hyperliquid /info universe, fees, OI, L2 depth, and scheduleCancel probe")
    hu.add_argument("--max-assets", type=int, default=None); hu.set_defaults(fn=_cmd_hl_sync_universe)
    hb = sub.add_parser("hl-backfill", help="backfill real Hyperliquid fundingHistory + 1m perp OHLCV for top-N liquid perps")
    hb.add_argument("--days", type=int, default=180); hb.add_argument("--max-assets", type=int, default=None)
    hb.add_argument("--assets", default=None, help="comma-separated asset override")
    hb.add_argument("--skip-existing", action="store_true", help="skip assets that already have sufficient parquet rows")
    hb.add_argument("--incremental", action="store_true", help="append recent minutes onto existing 1m parquet files")
    hb.set_defaults(fn=_cmd_hl_backfill)
    hbm = sub.add_parser("hl-backfill-max", help="incrementally backfill max-depth Binance 4h OHLCV (+ buy/sell vol) + funding + HL overlay")
    hbm.add_argument("--assets", default=None, help="comma-separated asset override")
    hbm.set_defaults(fn=_cmd_hl_backfill_max)
    ht = sub.add_parser("hl-train", help="run Hyperliquid v2 purged CPCV + PBO/DSR/SPA/bootstrap/2x-friction validation")
    ht.add_argument("--days", type=int, default=180); ht.add_argument("--resample", default="15min")
    ht.add_argument("--horizon-bars", type=int, default=None, help="forward hold in bars (default: 16 on 15m=4h, 8 on 1h=8h, 6 on 4h=24h)")
    ht.add_argument("--assets", default=None, help="comma-separated asset override")
    ht.set_defaults(fn=_cmd_hl_train)
    hte = sub.add_parser("hl-train-ensemble", help="train & validate hl-v2-8 adapt_full3s_kelly (4h rolling refits + OHLC + half-Kelly)")
    hte.add_argument("--holdout-days", type=int, default=180)
    hte.add_argument("--assets", default=None, help="comma-separated asset override")
    hte.set_defaults(fn=_cmd_hl_train_ensemble)
    hti = sub.add_parser("hl-train-intraday", help="train & validate hl-intraday-v2 ohlc_mtf_15m_kelly (15m/1h OHLC + half-Kelly)")
    hti.add_argument("--days", type=int, default=180)
    hti.add_argument("--holdout-days", type=int, default=30)
    hti.add_argument("--assets", default=None, help="comma-separated asset override")
    hti.set_defaults(fn=_cmd_hl_train_intraday)
    htr = sub.add_parser("hl-train-rules", help="validate TradingView + Britpip7 TMS deterministic Go/No-Go playbooks across 15m/4h/1D")
    htr.add_argument("--timeframes", default="15min,4h,1D", help="comma-separated timeframes (15min,4h,1D)")
    htr.add_argument("--days-15m", type=int, default=180)
    htr.add_argument("--holdout-days-15m", type=int, default=30)
    htr.add_argument("--holdout-days-htf", type=int, default=180)
    htr.add_argument("--no-aoc", action="store_true", help="disable winner-only Add-On Candles")
    htr.add_argument("--taker", action="store_true", help="evaluate taker IOC instead of maker-first Alo")
    htr.add_argument("--assets", default=None, help="comma-separated asset override")
    htr.set_defaults(fn=_cmd_hl_train_rules)
    hfr = sub.add_parser("hl-fly-replay", help="train & validate segregated HL Fly (Sweet/Bitter GRN + PAM/PPL1 dopamine) with threshold calibration")
    hfr.add_argument("--timeframe", default="1D", choices=("1D", "4h"))
    hfr.add_argument("--holdout-days", type=int, default=180)
    hfr.add_argument("--epochs", type=int, default=16)
    hfr.add_argument("--no-aoc", action="store_true")
    hfr.add_argument("--taker", action="store_true")
    hfr.add_argument("--assets", default=None)
    hfr.add_argument("--seed", type=int, default=7)
    hfr.set_defaults(fn=_cmd_hl_fly_replay)
    sub.add_parser("hl-run", help="run the unified Hyperliquid v2 execution contract worker").set_defaults(fn=_cmd_hl_run)
    sub.add_parser("hl-reconcile", help="reconcile live Hyperliquid positions, equity, and open orders").set_defaults(fn=_cmd_hl_reconcile)
    hf = sub.add_parser("hl-flatten", help="Tier-3 emergency cancelAll + reduceOnly flatten for Hyperliquid v2")
    hf.add_argument("--yes", action="store_true"); hf.set_defaults(fn=_cmd_hl_flatten)
    hss = sub.add_parser("hl-spot-sync", help="sync Hyperliquid Spot USDC universe from /info (optional L2 depth & DB persist)")
    hss.add_argument("--l2", action="store_true", help="fetch L2 books for eligible streaming pairs")
    hss.add_argument("--no-persist", action="store_true", help="do not write snapshot rows to Postgres")
    hss.set_defaults(fn=_cmd_hl_spot_sync)
    hsb = sub.add_parser("hl-spot-backfill", help="backfill native Hyperliquid Spot candleSnapshot OHLCV to Parquet")
    hsb.add_argument("--intervals", default="1h,15m,1m", help="comma-separated intervals (default: 1h,15m,1m)")
    hsb.add_argument("--pairs", default=None, help="comma-separated pair or hl_coin override (e.g. HYPE/USDC,PURR/USDC)")
    hsb.add_argument("--min-vol", type=float, default=0.0, help="minimum 24h notional volume USD filter")
    hsb.add_argument("--max-pairs", type=int, default=None, help="cap number of pairs ranked by 24h volume")
    hsb.set_defaults(fn=_cmd_hl_spot_backfill)
    sub.add_parser("hl-spot-stream", help="run the Hyperliquid Spot WS recorder worker (candles_1m, trades, l2)").set_defaults(fn=_cmd_hl_spot_stream)
    hsm = sub.add_parser("hl-spot-train-mr", help="walk-forward multi-timeframe train Hyperliquid Spot (15m/1h/4h/1d, DSR/NW/2x-fric/15m)")
    hsm.add_argument("--timeframes", default="15m,1h,4h,1d", help="comma-separated timeframes (default: 15m,1h,4h,1d)")
    hsm.add_argument("--top-n", type=int, default=None, help="causal Top-K majors cap (default: config.HL_SPOT_MR_TOP_N)")
    hsm.add_argument("--holdout-days", type=int, default=None, help="override blind holdout length in UTC days (default: timeframe-native)")
    hsm.add_argument("--max-positions", type=int, default=None, help="max concurrent open positions (default: config.HL_SPOT_MR_MAX_POSITIONS)")
    hsm.add_argument("--capital", type=float, default=None, help="starting portfolio capital USD (default: config.HL_SPOT_CAPITAL_USD)")
    hsm.add_argument("--min-vol24", type=float, default=None, help="minimum trailing 24h USD volume (default: config.HL_SPOT_MR_MIN_VOL24_USD)")
    hsm.add_argument("--allow-sl-5", action="store_true", help="include 0.05 in the selectable stop-loss grid (diagnostic only by default)")
    hsm.add_argument("--no-save", action="store_true", help="evaluate without writing artifact or brain_snapshots row")
    hsm.set_defaults(fn=_cmd_hl_spot_train_mr)
    return p



def _cmd_pin_selector(args) -> None:
    """Each chain trades its own selector (agent/selector_session.deployed): its pin, else its newest deployable one. A model
    the console's engines run is switched within 10 minutes, mid-minute (agent/minute_engine MODEL_CHECK_S), no restart."""
    import json as _json
    import time as _time
    from . import markets
    from .agent.selector_session import chain_deployable, chain_pin, deployed, pin_key
    from .db.connection import transaction
    from .train import selector as sel
    key = pin_key(args.chain)
    all_chains = list(markets.MARKETS)
    with transaction() as conn:
        if args.what is not None:
            w = args.what.strip().lower()
            if w == "clear":
                if args.chain is None:
                    raise SystemExit("clear drops one chain's own pin: name it with --chain (none unpins the shared pin)")
                conn.execute("DELETE FROM ui_settings WHERE key = %s", (key,))
            else:
                sid = None if w == "none" else int(w)
                if sid is not None:
                    m = sel.load_snapshot(sid)
                    if m is None:
                        raise SystemExit(f"no selector snapshot #{sid} with its file on this machine")
                    for c in ([args.chain] if args.chain else all_chains):
                        ok, why = chain_deployable(m, c, pinned=True)
                        if not ok:
                            print(f"warning: #{sid} may not trade {c} ({why}); that chain's book will refuse it")
                val = {"id": sid, "why": "operator (fly-trader pin-selector)", "pinned_at": _time.strftime("%Y-%m-%d %H:%M")}
                conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                             (key, _json.dumps(val)))
        for c in all_chains:
            r = deployed(conn, c); pin = chain_pin(conn, c)
            print(f"{c}: trades #{r['id'] if r else '—'}" + (" (pinned)" if pin is not None else " (its newest deployable selector)"))


def _cmd_apply_release(args) -> None:
    from pathlib import Path
    from .ops import release
    print(release.apply_release(Path(args.dir), bootstrap=args.bootstrap))


def _cmd_health(args) -> None:
    from .ops import release
    ok, why = release.health(); print(why)
    raise SystemExit(0 if ok else 1)


def _parse_model_sha256_args(items: list[str] | None) -> str | dict[str, str] | None:
    vals = [s.strip() for s in (items or []) if s and s.strip()]
    if not vals:
        return None
    if len(vals) == 1 and "=" not in vals[0] and not vals[0].startswith("{"):
        return vals[0]
    mapping: dict[str, str] = {}
    for item in vals:
        if item.startswith("{"):
            parsed = json.loads(item)
            if not isinstance(parsed, dict):
                raise SystemExit("--sha256 JSON must be an object mapping snapshot id/path -> hex sha256")
            for k, v in parsed.items():
                mapping[str(k)] = str(v)
        elif "=" in item:
            k, v = item.split("=", 1)
            mapping[k.strip()] = v.strip()
        else:
            raise SystemExit(f"invalid --sha256 entry {item!r}: expected 64-hex, id=64-hex, or JSON object")
    return mapping


def _cmd_models(args) -> None:
    from .train import model_io
    expected = _parse_model_sha256_args(getattr(args, "sha256", None))
    for r in model_io.convert_legacy(expected_sha256=expected):
        print(f"selector #{r['id']} -> {r['path']}")


def _cmd_ready(args) -> None:
    from .ops import release
    ok, why = release.ready_for_restart(); print(why)
    raise SystemExit(0 if ok else 1)


def _cmd_doctor(args) -> None:
    from pathlib import Path
    from .ops import doctor
    env_p = Path(args.env_file) if args.env_file else None
    report = doctor.run_doctor(env_file=env_p, offline=args.offline, window_min=args.window_min, verify_table_hash=not args.skip_table_hash)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(doctor.format_report(report))
    raise SystemExit(0 if report["ok"] else 1)


def _cmd_check_restart_safety(args) -> None:
    from .ops import doctor
    res = doctor.check_restart_safety(window_min=args.window_min)
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        if res["unknown_state"]:
            print(f"UNSAFE (unknown state): {res['error']}")
        elif not res["safe"]:
            print(f"UNSAFE: {len(res['unsafe_live'])} live position(s) within {res['window_min']}m or unknown exit; {len(res['in_flight'])} in-flight group(s).")
        else:
            print(f"SAFE: no live positions within {res['window_min']}m and no in-flight orders.")
            if res["paper_within_window"]:
                print(f"NOTE: {len(res['paper_within_window'])} paper position(s) within {res['window_min']}m.")
    raise SystemExit(0 if res["safe"] else 2)


def _current_argv() -> list[str]:
    """Return the actual OS argv for the current process (preferring ``/proc/self/cmdline`` on Linux)."""
    from pathlib import Path
    proc_cmd = Path("/proc/self/cmdline")
    if proc_cmd.is_file():
        try:
            raw = proc_cmd.read_bytes()
            parts = [a.decode("utf-8", "replace") for a in raw.split(b"\x00") if a]
            if parts:
                return parts
        except OSError:
            pass
    return [sys.executable, *sys.argv]


def _cmd_train_worker(args) -> int:
    """Standalone training pipeline daemon for its own systemd cgroup (never shares fly-trader.service's MemoryMax)."""
    import os
    import signal
    import threading
    from .db.connection import transaction
    from .logging_setup import setup
    from .ops import procs
    from .train import pipeline

    setup("train")
    stop_event = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _s, _f: stop_event.set())

    lock_conn = pipeline.acquire_train_lock()
    cmd = _current_argv()
    row_id = None
    code = 0
    try:
        with transaction() as conn:
            stale = conn.execute(
                "SELECT id, pid, cmd, create_time FROM processes WHERE name = 'train' AND stopped_at IS NULL FOR UPDATE"
            ).fetchall()
            for r in stale:
                if procs._is_ours(r["pid"], "train", expected_cmd=r.get("cmd"), expected_create_time=r.get("create_time")):
                    raise RuntimeError(f"train-worker already running (pid {r['pid']}, row {r['id']})")
                conn.execute("UPDATE processes SET stopped_at = now(), exit_code = -1 WHERE id = %s", (r["id"],))
            my_pid = os.getpid()
            my_pgid = procs.proc_pgid(my_pid)
            my_ct = procs.proc_create_time(my_pid)
            row = conn.execute(
                "INSERT INTO processes (name, pid, pgid, cmd, log_path, started_by, create_time) "
                "VALUES ('train', %s, %s, %s, 'logs/train.log', 'systemd', %s) RETURNING id",
                (my_pid, my_pgid, cmd, my_ct),
            ).fetchone()
            row_id = int(row["id"])
        pipeline.main(stop_event=stop_event, lock_conn=lock_conn)
    except Exception:
        code = 1
        raise
    finally:
        if row_id is not None:
            try:
                with transaction() as conn:
                    conn.execute("UPDATE processes SET stopped_at = now(), exit_code = %s WHERE id = %s", (code, row_id))
            except Exception as e:
                print(f"train-worker: failed to mark row {row_id} stopped: {e}", file=sys.stderr)
        try:
            lock_conn.close()
        except Exception as e:
            print(f"train-worker: failed to close lock connection: {e}", file=sys.stderr)
    return code


def _cmd_hl_probe(args) -> None:
    import json as _json
    from .hl.venue import measure_ws_latency
    print(_json.dumps(measure_ws_latency(asset=args.asset, duration_s=args.seconds), indent=2))


def _cmd_hl_sync_universe(args) -> None:
    import json as _json
    from .db.connection import transaction
    from .hl.venue import persist_universe, sync_venue_state
    st = sync_venue_state(max_assets=args.max_assets, fetch_l2=True)
    with transaction() as conn:
        n = persist_universe(conn, st)
    print(_json.dumps({
        "synced": n, "eligible": st.eligible_assets,
        "maker_fee_bps": round(st.account.maker_fee * 1e4, 2),
        "taker_fee_bps": round(st.account.taker_fee * 1e4, 2),
        "schedule_cancel_supported": st.schedule_cancel_supported,
        "schedule_cancel_reason": st.schedule_cancel_reason,
    }, indent=2))


def _cmd_hl_backfill(args) -> None:
    import json as _json
    from .hl.recorder import backfill_universe
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    print(_json.dumps(backfill_universe(days=args.days, max_assets=args.max_assets, assets=assets, skip_existing=args.skip_existing, incremental=args.incremental), indent=2))


def _cmd_hl_backfill_max(args) -> None:
    import json as _json
    from .hl.recorder import backfill_max_4h
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    print(_json.dumps(backfill_max_4h(assets=assets), indent=2))


def _cmd_hl_train(args) -> None:
    import json as _json
    from .hl.alpha import train_and_validate
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    print(_json.dumps(train_and_validate(days=args.days, resample_rule=args.resample, horizon_bars=args.horizon_bars, assets=assets), indent=2, default=str))


def _cmd_hl_train_ensemble(args) -> None:
    import json as _json
    from .hl.ensemble import train_and_validate_ensemble
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    print(_json.dumps(train_and_validate_ensemble(assets=assets, holdout_days=args.holdout_days), indent=2, default=str))


def _cmd_hl_train_intraday(args) -> None:
    import json as _json
    from .hl.intraday import train_and_validate_intraday
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    print(_json.dumps(train_and_validate_intraday(days=args.days, holdout_days=args.holdout_days, assets=assets), indent=2, default=str))


def _cmd_hl_train_rules(args) -> None:
    import json as _json
    from .hl.rules_engine import train_and_validate_rules
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    tfs = tuple(t.strip() for t in args.timeframes.split(",") if t.strip())
    print(_json.dumps(train_and_validate_rules(
        timeframes=tfs, days_15m=args.days_15m,
        holdout_days_15m=args.holdout_days_15m, holdout_days_htf=args.holdout_days_htf,
        use_aoc=not args.no_aoc, use_maker=not args.taker, assets=assets,
    ), indent=2, default=str))


def _cmd_hl_fly_replay(args) -> None:
    import json as _json
    from .hl.fly_replay import run_hl_fly_replay
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else None
    print(_json.dumps(run_hl_fly_replay(
        timeframe=args.timeframe, holdout_days=args.holdout_days, epochs=args.epochs,
        use_aoc=not args.no_aoc, use_maker=not args.taker, assets=assets, seed=args.seed,
    ), indent=2, default=str))


def _cmd_hl_run(args) -> None:
    from .hl import engine
    engine.main()


def _cmd_hl_reconcile(args) -> None:
    import json as _json
    from .hl.reconciler import reconcile_live_account
    from .hl.venue import sync_venue_state
    print(_json.dumps(reconcile_live_account(sync_venue_state(fetch_l2=False)), indent=2))


def _cmd_hl_flatten(args) -> None:
    import json as _json
    import math as _math
    from .agent import rails
    from .db.connection import transaction
    from .hl.engine import HL_ENGINE_LOCK_KEY, HyperliquidV2Engine
    from .hl.venue import sync_venue_state
    if not args.yes:
        raise SystemExit("Refusing to flatten without --yes")
    with _advisory_lock(
        HL_ENGINE_LOCK_KEY,
        "hl_engine is running (advisory lock held): stop hl_engine first or queue flatten via the console (hl.flatten)",
    ):
        with transaction() as conn:
            rails.pause_entries(conn, "CLI hl-flatten", circuit_id=rails.HYPERLIQUID_CIRCUIT)
        eng = HyperliquidV2Engine()
        eng.state = sync_venue_state(fetch_l2=False)
        with transaction() as conn:
            eng.restore(conn)
        mids = {a: s.mid_px for a, s in eng.state.assets.items() if _math.isfinite(s.mid_px) and s.mid_px > 0}
        print(_json.dumps({"book": eng.book, "flattened": eng.flatten_all(mids, reason="cli_flatten")}))


def _cmd_hl_spot_sync(args) -> None:
    import math as _math
    from . import config
    from .hl_spot.venue import sync_spot_universe
    l2_n = config.HL_SPOT_MAX_STREAM_PAIRS if args.l2 else 0
    specs = sync_spot_universe(fetch_l2_top_n=l2_n, persist=not args.no_persist)
    eligible = sorted((s for s in specs.values() if s.eligible), key=lambda s: (-s.day_ntl_vlm, s.pair))
    print(json.dumps({
        "total_usdc_pairs": len(specs),
        "eligible_count": len(eligible),
        "persisted": not args.no_persist,
        "l2_fetched": bool(args.l2),
        "top_eligible": [
            {
                "pair": s.pair,
                "hl_coin": s.hl_coin,
                "spot_idx": s.spot_idx,
                "mark_px": round(s.mark_px, 8) if _math.isfinite(s.mark_px) else None,
                "day_ntl_vlm": round(s.day_ntl_vlm, 2) if _math.isfinite(s.day_ntl_vlm) else None,
                "spread_bps": round(s.spread_bps, 2) if _math.isfinite(s.spread_bps) else None,
                "l2_depth_usd": round(s.l2_depth_usd, 2) if _math.isfinite(s.l2_depth_usd) else None,
            }
            for s in eligible[:15]
        ],
    }, indent=2))


def _cmd_hl_spot_backfill(args) -> None:
    from .hl_spot.backfill import backfill_spot
    ivs = tuple(x.strip() for x in args.intervals.split(",") if x.strip())
    pairs = [x.strip() for x in args.pairs.split(",") if x.strip()] if args.pairs else None
    out = backfill_spot(intervals=ivs, pairs=pairs, min_day_vol_usd=args.min_vol, max_pairs=args.max_pairs)
    print(json.dumps(out, indent=2, default=str))


def _cmd_hl_spot_stream(args) -> None:
    from .hl_spot import stream
    stream.main()


def _cmd_hl_spot_train_mr(args) -> None:
    from .logging_setup import setup
    from .hl_spot.mr_train import train
    setup("hl_spot_train_mr")
    tfs = tuple(t.strip() for t in str(args.timeframes).split(",") if t.strip())
    out = train(
        timeframes=tfs,
        top_n=args.top_n,
        holdout_days=args.holdout_days,
        capital_usd=args.capital,
        max_positions=args.max_positions,
        min_vol24_usd=args.min_vol24,
        allow_sl_5=bool(args.allow_sl_5),
        save=not bool(args.no_save),
    )
    by_tf_summary: dict = {}
    for tf_name, entry in out.get("by_timeframe", {}).items():
        if not entry.get("available"):
            by_tf_summary[tf_name] = {"available": False, "reason": entry.get("reason")}
            continue
        by_tf_summary[tf_name] = {
            "available": True,
            "diagnostic_only": entry.get("diagnostic_only"),
            "split_day": entry["corpus"]["split_day"],
            "last_day": entry["corpus"]["last_day"],
            "n_eff": entry["n_eff"],
            "dev_winner": entry["dev_winner_strategy"],
            "strategies": {
                sname: {
                    "sl": v["stop_loss_frac"],
                    "deployable": v["deployable"],
                    "dev_gate_ok": v.get("dev_gate_ok"),
                    "reason": v["reason"],
                    "dev_n": v["dev_trade"]["n"],
                    "dev_bp": v["dev_trade"]["clip_bp"],
                    "dev_pf": v["dev_trade"]["pf"],
                    "dev_ret_pct": v["dev_port"]["net_return_pct"],
                    "dev_dd_pct": v["dev_port"]["max_dd_pct"],
                    "nw_t": v["dev_port"]["nw_t"],
                    "dsr": v["dsr"],
                    "dev_2x_pct": v["stress_2x"]["dev_port"]["net_return_pct"],
                    "dev_lat1_bp": v["stress_lat1"]["dev_trade"]["clip_bp"],
                    "cv_pos": sum(1 for f in v["cv_4fold_purged"] if f.get("net_return_pct", 0.0) > 0.0),
                    "hld_n": v["hld_trade"]["n"],
                    "hld_bp": v["hld_trade"]["clip_bp"],
                    "hld_pf": v["hld_trade"]["pf"],
                    "hld_p": v["hld_trade"]["p"],
                    "hld_ret_pct": v["hld_port"]["net_return_pct"],
                    "hld_dd_pct": v["hld_port"]["max_dd_pct"],
                    "hld_2x_pct": v["stress_2x"]["hld_port"]["net_return_pct"],
                    "hld_lat1_pct": v["stress_lat1"]["hld_port"]["net_return_pct"],
                    "maker_fee_only_hld_pct": v["diag_maker_fee_only_hld"]["hld_port"]["net_return_pct"],
                    "crash_guard_hld_pct": v["ablation_btc_crash_guard"]["hld_port"]["net_return_pct"],
                    "xchk_15m": v["crosscheck_15m"],
                }
                for sname, v in entry["per_strategy"].items()
            },
        }
    summary = {
        "snapshot_id": out.get("snapshot_id"),
        "data_version": out.get("data_version"),
        "top_n": out["config"]["top_n"],
        "min_vol24_usd": out["config"]["min_vol24_usd"],
        "primary_timeframe": out["corpus"]["primary_timeframe"],
        "selected": {
            "timeframe": out["selected"]["timeframe"],
            "strategy": out["selected"]["strategy"],
            "stop_loss_frac": out["selected"]["stop_loss_frac"],
            "deployable": out["selected"]["deployable"],
            "reason": out["selected"]["reason"],
        },
        "by_timeframe": by_tf_summary,
        "elapsed_s": out["elapsed_s"],
    }
    print(json.dumps(summary, indent=2, default=str))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    rc = args.fn(args)
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main())
