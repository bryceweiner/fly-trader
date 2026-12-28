# fly-trader rules

## Live money first and fast over paper, always

When live money is on the line, live orders execute first and fast; the pipeline makes way for them and every paper
trade comes after. In each minute the live exits go out at the minute boundary (they depend on nothing but time) and
the live entries the moment the fly has decided, before any other book's scoring, paper fill, learning, mark, state
or status write. No change may put paper, learning or bookkeeping work in front of a live order; check live order
latency first when designing or reviewing any change to the minute pipeline.

## One selector, one FlyNet, and one replay per chain — never pool chains

Every enabled chain (Solana, Robinhood Chain, and every future chain added to `markets.MARKETS`) MUST train and serve its
own independent selector, `FlyNet` bootstrap, and `fly_replay` strictly on its own rows and curve (`decisions.build(..., chain=c)`,
`selector.data_version(c)`, `fly_selector.fly_version(c)`, `markets.for_chain(c).replay_key`). Never pool multiple chains into a
shared selector or shared `FlyNet`, and never let one chain load or pin a snapshot trained for another chain. See
`docs/ML_AGENT_GUARDRAILS.md` §5.0.

## Single source of truth for all calculations and UI statistics

Every statistic displayed anywhere in the UI — per book, per chain, and when totalled across chains on Home/Overview — MUST
come from one canonical backend helper, never re-queried or recomputed separately in individual API topics or React components:
- Per-book/chain memecoin metrics (`wealth`, `exposure`, `drawdown`, `n_open`, `open_cost`, `closed`, `wins`, `win_rate`,
  `avg_ret`, `closed_pnl`, `realized`, `pnl_since_start`): `fly_trader/ops/book_stats.py` (with `CLOSED_FILTER`).
- Live wallet money (`start`, `realized`, `pnl_since_start`): `fly_trader/ops/wallets.py:money()`.
- Seat review, race window, tie band, daily race bars, and Fly Achievements gates: `fly_trader/agent/handover.py`
  (`window_since`, `tally_book`, `tally_books`, `daily_pnl`, `evaluate`, `race_context`).
- Cross-chain totals must sum the exact facet values produced by those helpers.

## No second-order issues when fixing or deploying code

Before restarting services, bumping versions, or applying a fix, audit EVERY downstream consequence on the running live system:
- Check stale `ui_settings` pins (`pinned_selector_snapshot*`), verdicts (`fly_replay*`), circuit flags, and handovers that could block a newly deployed model from taking over or silently revert behavior.
- Check UI/monitoring state transitions during version cutovers (e.g., funded live wallets and open live positions with `Sell Now` must stay visible on Overview/Trades even when a chain's fly is temporarily `not trading`).
- Never leave a live trading/UI daemon running inside a temporary sandbox proxy/CA environment — verify live stream and RPC connectivity after any restart.
- Trace every caller and test of any state flag you change before editing.

## ML, selector, and connectome fly guardrails

Before modifying any training, feature, selector, connectome fly, plasticity, replay, calibration, or Kalshi code, read:

- `docs/ML_AGENT_GUARDRAILS.md` — mandatory rules against leakage, hindsight filtering, unclipped outliers, bogus baselines, and crutching the fly behind the selector.
- `docs/CONNECTOME_FLY_ARCHITECTURE.md` — empirically verified FAFB783 connectome hop depths (`K_STEPS=6`, `KALSHI_K_STEPS=7`), degree-normalized `s_km` init, end-to-end `D` propagation, and multi-strategy masked diagnostics.
- `docs/BACKTEST_AND_DEPLOYMENT_CHECKLIST.md` — required offline backtest, parity, and test verification before deploying any code or model changes.
